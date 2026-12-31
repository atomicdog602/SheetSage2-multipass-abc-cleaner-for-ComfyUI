#!/usr/bin/env python3
"""Clean SheetSage2 ABC before it is fed to YuE2 Generate Music.

Aligns any number of ABC passes bar-by-bar, keeps the majority-agreed
notes, and strips mid-tune meter switches, multi-bar Z rests, and long
rest runs that cause hitches and drift.

Usage:
    python abc_cleaner.py pass1.abc pass2.abc [...] -o cleaned.abc [--report report.txt]

    python abc_cleaner.py --stitch half1.abc half2.abc -o song.abc   (v1.6.0 split mode)

    Add --vocal-to-ins to move Vocal pitched notes into Ins after cleaning or stitching
    (v1.7.0, for instrumental covers).

A single input runs cleanup only (no consensus). The core is also
importable as clean_abc(list_of_strings, **opts) -> (abc_str, report_str).

2.2.2 (v12.2): warnings from a discarded split half are tagged and not promoted; clearer fallback
wording; possible-odd-meter warning; inline-meter caution; rebar_odd_meter "found nothing" line; stitch
Tempo line shows pre-lock readings; reset_to_defaults_after_run (node + web/js/abc_cleaner_reset.js).

2.2.1 (v12.1): report opens with a one-line OK/CHECK verdict and a HINTS
block; tempo check counts all removed lead bars and a final held note;
drop_inserted_repeats (off), split_shift_s (multipass), half-2 key sanity
check, auto-save of ABC + report, timed lyric tags. See README "New in 2.2.1".
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Iterable, Optional

__version__ = "0.13.10"

DEFAULT_MAX_DURATION_S = 420  # v2.3.0 (was 300)
DEFAULT_BPM = 120.0  # ABC standard default when Q: is missing
__all__ = [
    "clean_abc",
    "parse_tune",
    "Tune",
    "Bar",
    "Token",
    "expected_bar_units",
    "parse_meter",
    "parse_length",
    "detect_aberrations",
    "bar_confidence",
    "parse_q_bpm",
    "minority_keep_min",
    "phrase_shuffle_similarity",
    "repair_invalid_ties",
    "lock_mixed_phrases",
    "refill_sparse_bars",
    "copy_ins_melody_to_vocal",
    "move_vocal_notes_to_ins",
    "stitch_abc",
    "plan_split",
    "OverlapMismatchError",
    # v2.1.0
    "silence_bounds",
    "rest_out_silent_edges",
    "tempo_duration_check",
    "find_outlier_passes",
    "cleanliness",
    "meters_compatible",
    "reference_tiebreak",
    "cap_trailing_rest_slots",
    "summarize_parse_notes",
    # v2.2.1
    "verdict_line",
    "collect_report_hints",
    "recommended_max_duration",
    "find_inserted_repeats",
    "drop_inserted_repeat_bars",
    "apply_tempo_length_check",
    "half_key_decision",
    "split_shift_hint_lines",
    "split_section_note",
    "send_run_done_event",
    "mark_discarded_text",
    "fallback_line",
    "odd_meter_disagreement_lines",
    "odd_cycle_none_lines",
    "DISCARDED_MARK",
    "shift_split_point",
    "timed_tag_lines",
    "save_output_files",
    "song_file_stem",
    # v0.13.5
    "canon_2_4_4_4",
    "plan_same_tempo_meter_fix",
    "convert_tune_meter",
    "convert_bars_meter",
    "convert_abc_meter",
    "plan_halves_meter_fix",
    "split_raw_passes",
    "odd_fold_suspected",
    "meter_fix_lines",
    "tempo_change_info",
    "tempo_change_warning_lines",
    "point_tempo_warnings_to_change",
    "odd_padded_warning_lines",
    # v0.13.6
    "odd_padding_info",
    "rest_vocal_duplicate_bars",
    "collapse_stacked_chord_labels",
    "apply_instrumental_output",
    "apply_output_options",
    "scrub_rogue_section_markers",
    "clean_near_empty_vocal",
    "align_reference_section_markers",
    "INSTRUMENTAL_OUTPUT_CHOICES",
]


# ---------------------------------------------------------------------------
# Tokens and data structures
# ---------------------------------------------------------------------------

PITCH_LETTERS = set("CDEFGABcdefgab")
DECORATION_CHARS = set(".~HLMOPTUuvJRS")


@dataclass
class Token:
    """One ABC token: a note, rest, chord, bar line, field or other text unit, with its parsed duration."""
    kind: str
    raw: str
    pitch: Optional[str] = None
    duration: Fraction = field(default_factory=lambda: Fraction(0))
    written_duration: str = ""
    field_name: Optional[str] = None
    field_value: Optional[str] = None
    n_bars: int = 0
    tuplet: Optional[tuple] = None  # (p, q, r)


@dataclass
class Bar:
    """One bar of one voice: its tokens, meter, unit length, source pass and bar number. Most of the cleaner works on lists of Bars."""
    tokens: list[Token]
    meter: Optional[tuple[int, int]]
    length: Optional[tuple[int, int]]
    pass_index: int = 0
    source_index: int = 0  # bar index in the source pass (pre-alignment)
    raw: str = ""

    def events(self) -> list[tuple[str, Fraction]]:
        """Pitch/chord + sounding duration pairs for comparison.

        Chord symbols (quoted) are included so two vocal rest bars with
        different chords do not look identical when voting.
        """
        ev = []
        for t in self.tokens:
            if t.kind == "quote" or (t.raw.startswith('"') and t.raw.endswith('"') and t.kind not in ("note", "rest")):
                ev.append((f"chord:{t.raw}", Fraction(0)))
            elif t.kind in ("note", "rest") and t.duration > 0:
                ev.append((t.pitch or t.raw, t.duration))
        return ev

    def has_chords(self) -> bool:
        """True if the bar contains a chord symbol or a stacked (multi-note) chord."""
        return any(
            t.kind == "quote" or (t.raw.startswith('"') and t.raw.endswith('"') and t.kind not in ("note", "rest"))
            for t in self.tokens
        )

    def is_collapsible_rest(self) -> bool:
        """A rest bar with no notes and no chord symbols (safe to drop/collapse)."""
        return self.is_rest_only() and not self.has_chords()

    def duration(self) -> Fraction:
        """Total sounding length of the bar in whole-note fractions (sum of token durations)."""
        return sum((t.duration for t in self.tokens if t.kind in ("note", "rest")), Fraction(0))

    def is_rest_only(self) -> bool:
        """True if the bar holds only rests (no notes)."""
        has_rest = False
        for t in self.tokens:
            if t.kind == "note":
                return False
            if t.kind in ("rest", "multibar_rest"):
                has_rest = True
        return has_rest

    def is_empty(self) -> bool:
        """True if the bar has no events at all."""
        return not any(t.kind in ("note", "rest", "multibar_rest") for t in self.tokens)

    def event_key(self, duration_tol: Fraction = Fraction(0)) -> tuple:
        """Hashable pitch+duration sequence used for near-identical voting."""
        keys = []
        for pitch, dur in self.events():
            keys.append((pitch, dur))
        return tuple(keys)

    key: Optional[str] = None
    voice: Optional[str] = None
    # v2.2.0: meter of a real odd bar that was padded to a full bar (2/4 in
    # 4/4), and the meter to write inline when inline_odd_meters is on.
    odd_meter: Optional[tuple[int, int]] = None
    inline_meter: Optional[tuple[int, int]] = None
    # v0.13.9 (item 8): SheetSage2 structural % section marker (e.g. "intro", "verse", "chorus", "interlude", "outro").
    section: Optional[str] = None

    def render(self, compact: bool = False) -> str:
        """Render the bar back to ABC text; compact=True drops spaces between tokens."""
        parts: list[str] = []
        for t in self.tokens:
            if t.kind in ("ws", "barline"):
                continue
            if t.kind in ("inline_field", "field") and t.field_name in ("M", "V", "L"):
                continue
            if t.kind == "multibar_rest":
                continue
            if t.kind == "tie" or (t.raw.strip() == "-" and t.kind in ("tie", "other")):
                # Attach a single tie to the previous note if it needs one.
                if parts and not parts[-1].endswith("-"):
                    # Only notes (not rests, not fields) should carry a tie.
                    if not parts[-1].startswith("z") and not parts[-1].startswith("x"):
                        parts[-1] = parts[-1] + "-"
                continue
            if not t.raw or t.raw.isspace():
                continue
            raw = t.raw
            # Collapse doubled ties already baked into the token.
            while raw.endswith("--"):
                raw = raw[:-1]
            parts.append(raw)
        if compact:
            return "".join(parts)
        text = " ".join(p for p in parts if p and not p.isspace())
        return " ".join(text.split())


# Internal name for a monophonic (no V:) body stream.
DEFAULT_VOICE = "Melody"

# Official SheetSage2 voice identifiers and default header definitions.
OFFICIAL_VOICES = ("Vocal", "Ins")
OFFICIAL_VOICE_DEFS = {
    "Vocal": 'Vocal clef=treble name="Vocal Melody" snm="Vocal"',
    "Ins": 'Ins clef=treble name="Ins Melody" snm="Inst."',
}


def parse_voice_id(value: str) -> str:
    """Extract the voice identifier from a V: field value."""
    ident = (value or "").strip().split()[0] if (value or "").strip() else ""
    ident = ident.rstrip(",")
    low = ident.lower()
    if low in ("vocal", "voice", "v1", "1"):
        return "Vocal"
    if low in ("ins", "inst", "instrument", "instrumental", "v2", "2"):
        return "Ins"
    return ident or "Vocal"


def voice_defs_from_header(header: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Return (voice_id, raw V: value) pairs from the leading header."""
    defs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, value in header:
        if name != "V":
            continue
        vid = parse_voice_id(value)
        if vid in seen:
            continue
        seen.add(vid)
        defs.append((vid, value))
    return defs


@dataclass
class Tune:
    """One parsed ABC tune (one pass): header fields, per-voice bars, meter changes and parse notes."""
    header: list[tuple[str, str]]  # ordered (name, value) pairs
    header_lines: list[str]
    bars: list[Bar]
    body: str
    raw: str
    meter_changes: int = 0
    z_expansions: list[str] = field(default_factory=list)
    length_changes: int = 0
    pass_index: int = 0
    parse_notes: list[str] = field(default_factory=list)
    voices: dict = field(default_factory=dict)  # name -> list[Bar]
    voice_order: list = field(default_factory=list)
    voice_defs: list = field(default_factory=list)  # (id, raw value)
    multi_voice: bool = False
    hitch_count: Optional[int] = None  # v2.1.0: away-from-main-meter switches (pre-strip)

    def header_value(self, name: str, default: Optional[str] = None) -> Optional[str]:
        """Value of header field name (e.g. "Q", "K"), or default when absent."""
        for n, v in self.header:
            if n == name:
                return v
        return default

    def meter(self) -> Optional[tuple[int, int]]:
        """The tune's M: meter as (numerator, denominator), or None."""
        return parse_meter(self.header_value("M") or "")

    def length(self) -> Optional[tuple[int, int]]:
        """The tune's L: unit note length as (num, den), or None."""
        return parse_length(self.header_value("L") or "") or (1, 8)

    def all_bars(self) -> list:
        """Every bar of every voice in this tune, flat."""
        out: list = []
        for name in self.voice_order or list(self.voices):
            out.extend(self.voices.get(name, []))
        return out or list(self.bars)

    def pair_count(self) -> int:
        """Number of aligned bar pairs (longest voice length)."""
        if not self.voices:
            return len(self.bars)
        return max((len(v) for v in self.voices.values()), default=len(self.bars))


# ---------------------------------------------------------------------------
# Meter / length / duration helpers
# ---------------------------------------------------------------------------

def parse_meter(val: str) -> Optional[tuple[int, int]]:
    """Parse an M: value ("4/4", "C", "C|") into (num, den); None if unreadable."""
    if val is None:
        return None
    val = val.strip()
    if not val or val.lower() == "none":
        return None
    if val in ("C", "c"):
        return (4, 4)
    if val in ("C|", "c|"):
        return (2, 2)
    try:
        if "/" not in val:
            return None
        num_s, den_s = val.split("/", 1)
        den = int(den_s.strip())
        if "+" in num_s:
            num = sum(int(p.strip()) for p in num_s.split("+") if p.strip())
        else:
            num = int(num_s.strip())
        if den <= 0:
            return None
        return (num, den)
    except (TypeError, ValueError):
        return None


def format_meter(meter: tuple[int, int]) -> str:
    """Format a meter tuple as "4/4"."""
    return f"{meter[0]}/{meter[1]}"


def parse_length(val: str) -> Optional[tuple[int, int]]:
    """Parse an L: value ("1/8") into (num, den); None if unreadable."""
    if not val:
        return None
    val = val.strip()
    if "/" not in val:
        try:
            n = int(val)
            return (n, 1) if n > 0 else None
        except ValueError:
            return None
    try:
        n, d = val.split("/", 1)
        num, den = int(n.strip()), int(d.strip())
        if den <= 0:
            return None
        return (num, den)
    except ValueError:
        return None


def format_length(length: tuple[int, int]) -> str:
    """Format a length tuple as "1/8"."""
    return f"{length[0]}/{length[1]}"


def expected_bar_units(
    meter: Optional[tuple[int, int]],
    length: Optional[tuple[int, int]],
) -> Optional[Fraction]:
    """How many L-units fill one bar of this meter."""
    if not meter or not length:
        return None
    mnum, mden = meter
    lnum, lden = length
    if mden <= 0 or lnum <= 0:
        return None
    return Fraction(mnum, mden) / Fraction(lnum, lden)


def parse_duration_suffix(s: str, i: int) -> tuple[Fraction, int]:
    """Parse an ABC duration suffix starting at i. Returns (value in L units, new index)."""
    n = len(s)
    start = i
    num: Optional[int] = None
    den: Optional[int] = None
    if i < n and s[i].isdigit():
        j = i
        while j < n and s[j].isdigit():
            j += 1
        num = int(s[i:j])
        i = j
    if i < n and s[i] == "/":
        slash_start = i
        while i < n and s[i] == "/":
            i += 1
        nslashes = i - slash_start
        if i < n and s[i].isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            den = int(s[i:j])
            i = j
            if nslashes > 1:
                den = den * (2 ** (nslashes - 1))
        else:
            den = 2 ** nslashes
        if num is None:
            num = 1
    if num is None and den is None:
        return Fraction(1), start
    if den is None:
        den = 1
    if den == 0:
        return Fraction(1), i
    return Fraction(num, den), i


def format_duration(frac: Fraction) -> str:
    """Render an L-unit duration as an ABC suffix (empty string means 1)."""
    if frac <= 0:
        return "0"
    frac = Fraction(frac).limit_denominator(128)
    if frac == 1:
        return ""
    if frac.denominator == 1:
        return str(frac.numerator)
    if frac.numerator == 1:
        if frac.denominator == 2:
            return "/"
        if frac.denominator == 4:
            return "//"
        return f"/{frac.denominator}"
    return f"{frac.numerator}/{frac.denominator}"


def render_rest(duration: Fraction) -> str:
    """ABC text for a rest of the given duration (e.g. z8, z/2), splitting into several tokens when needed."""
    if duration <= 0:
        return ""
    return "z" + format_duration(duration)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def _parse_barline_end(s: str, i: int) -> int:
    """Consume a barline starting at i and return the end index."""
    n = len(s)
    if i >= n:
        return i
    # Forms: |, ||, |], [|], |:, :|, ::, :||, ||:, [| , |], and optional repeat digits.
    j = i
    if s[j] == "[":
        if j + 1 < n and s[j + 1] == "|":
            j += 2
            while j < n and s[j] in "|:":
                j += 1
            while j < n and s[j].isdigit():
                j += 1
            return j
        return i
    if s[j] == ":":
        if j + 1 < n and s[j + 1] in "|:":
            while j < n and s[j] in ":|":
                j += 1
            while j < n and s[j].isdigit():
                j += 1
            return j
        return i
    if s[j] == "|":
        j += 1
        while j < n and s[j] in "|:":
            j += 1
        if j < n and s[j] == "]":
            j += 1
        while j < n and s[j].isdigit():
            j += 1
        return j
    return i


def _chord_pitch_id(inner: str) -> str:
    """Stable id string for a chord's pitches (used to compare chords)."""
    return "[" + "".join(inner.split()) + "]"



# v0.13.9 (items 7 & 8): SheetSage2 real % section marker parsing, voting, and instrumental-safe mapping.
_SECTION_LABEL_ALIASES: dict[str, str] = {
    "intro": "intro",
    "verse": "verse",
    "chorus": "chorus",
    "pre-chorus": "pre-chorus",
    "prechorus": "pre-chorus",
    "pre chorus": "pre-chorus",
    "post-chorus": "post-chorus",
    "postchorus": "post-chorus",
    "bridge": "bridge",
    "interlude": "interlude",
    "solo": "solo",
    "outro": "outro",
    "instrumental": "instrumental",
    "inst": "instrumental",
    "break": "break",
    "refrain": "refrain",
    "hook": "hook",
    "coda": "coda",
    "fade": "fade",
}
_VOCAL_SECTION_LABELS: frozenset[str] = frozenset({
    "verse", "chorus", "pre-chorus", "post-chorus", "bridge", "refrain", "hook",
})


def _parse_section_comment(comment_text: str) -> Optional[str]:
    """Return normalized section label if a standalone % comment is a SheetSage2 section marker, else None."""
    s = (comment_text or "").strip().lower()
    if not s:
        return None
    if s in _SECTION_LABEL_ALIASES:
        return _SECTION_LABEL_ALIASES[s]
    m = re.fullmatch(r"([a-z][a-z -]{1,18}?)\s+\d+", s)
    if m and m.group(1).strip() in _SECTION_LABEL_ALIASES:
        return _SECTION_LABEL_ALIASES[m.group(1).strip()]
    return None


def _instrumental_safe_sections(sections: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Map vocal section cues (% verse, % chorus, % bridge, etc.) to instrumental-safe labels and merge adjacent."""
    out: list[tuple[str, int, int]] = []
    for nm, s, e in sections:
        if e <= s:
            continue
        low = (nm or "").strip().lower()
        if low in _VOCAL_SECTION_LABELS:
            mapped = "interlude"
        elif low in ("coda", "fade"):
            mapped = "outro"
        else:
            mapped = low or "interlude"
        if out and out[-1][0] == mapped and out[-1][2] == s:
            out[-1] = (mapped, out[-1][1], e)
        else:
            out.append((mapped, s, e))
    return out


def vote_section_markers(
    aligned_primary: list[list[Optional[Bar]]],
    n_slots: int,
    cleanliness_order: Optional[list[int]] = None,
) -> list[Optional[str]]:
    """Vote SheetSage2 % section markers across aligned passes (v0.13.9, item 8).

    Propagates each pass's active section label across slots, majority-votes the active section
    at each slot (tie-breaking by cleanliness_order), smooths 1-bar flickers, and returns
    transition markers per slot (or all-None when no pass had any section markers).
    """
    if n_slots <= 0 or not aligned_primary:
        return [None] * max(0, n_slots)
    has_any = any(
        b is not None and getattr(b, "section", None)
        for row in aligned_primary
        for b in row[:n_slots]
    )
    if not has_any:
        return [None] * n_slots

    order = list(cleanliness_order) if cleanliness_order else list(range(len(aligned_primary)))
    rank = {p: idx for idx, p in enumerate(order)}

    pass_active: list[list[Optional[str]]] = []
    for p, row in enumerate(aligned_primary):
        cur: Optional[str] = None
        act: list[Optional[str]] = []
        for i in range(n_slots):
            b = row[i] if i < len(row) else None
            if b is not None and getattr(b, "section", None):
                cur = b.section
            act.append(cur)
        pass_active.append(act)

    voted: list[Optional[str]] = []
    for i in range(n_slots):
        counts: dict[str, int] = {}
        best_rank: dict[str, int] = {}
        for p, act in enumerate(pass_active):
            lab = act[i]
            if not lab:
                continue
            counts[lab] = counts.get(lab, 0) + 1
            r = rank.get(p, p)
            if lab not in best_rank or r < best_rank[lab]:
                best_rank[lab] = r
        if not counts:
            voted.append(voted[-1] if voted else None)
        else:
            winner = max(counts.keys(), key=lambda lab: (counts[lab], -best_rank[lab]))
            voted.append(winner)

    cleanest_p = order[0] if order else 0
    for i in range(1, n_slots - 1):
        if voted[i] != voted[i - 1] and voted[i - 1] == voted[i + 1] and voted[i - 1] is not None:
            c_row = aligned_primary[cleanest_p] if cleanest_p < len(aligned_primary) else []
            c_bar = c_row[i] if i < len(c_row) else None
            if not (c_bar is not None and getattr(c_bar, "section", None) == voted[i]):
                voted[i] = voted[i - 1]

    markers: list[Optional[str]] = [None] * n_slots
    prev: Optional[str] = None
    for i in range(n_slots):
        lab = voted[i]
        if lab and lab != prev:
            markers[i] = lab
            prev = lab
    return markers


def align_reference_section_markers(
    out_voices: dict[str, list[Bar]],
    voice_names: list[str],
    reference_abc: Optional[str],
    meter,
    length,
) -> tuple[bool, list[str]]:
    """v0.13.10 (item 4): Align and copy % section markers from the full-song reference pass in split mode.

    When the full-song reference pass has real SheetSage2 % markers and aligns cleanly with the
    stitched output, copying them prevents Half 1 / Half 2 clip-edge artifacts (e.g. a false
    % outro at the split seam or missing Half 2 markers). Returns (applied, report_notes)."""
    if not (reference_abc or "").strip() or not voice_names:
        return False, []
    primary = voice_names[0]
    p_out = out_voices.get(primary) or []
    n_out = len(p_out)
    if n_out == 0:
        return False, []
    try:
        rt = parse_tune(reference_abc)
    except Exception:
        return False, []
    ref_m = rt.meter()
    if ref_m and meter and canon_2_4_4_4(ref_m) and canon_2_4_4_4(meter) and canon_2_4_4_4(ref_m) != canon_2_4_4_4(meter):
        try:
            sig = key_signature(rt.header_value("K") or "C")
            rebar_tune_24_44(rt, canon_2_4_4_4(ref_m), canon_2_4_4_4(meter), sig)
        except Exception:
            pass
    rv = rt.voices.get(primary) or rt.bars
    n_ref = len(rv)
    if n_ref == 0:
        return False, []
    ref_marks = [(i, b.section) for i, b in enumerate(rv) if getattr(b, "section", None)]
    if not ref_marks:
        return False, []
    ratio = n_ref / float(n_out)
    if ratio < 0.80 or ratio > 1.25:
        return False, []

    scale_tune_to_length(rt, length)
    ref_v_norm = [_norm_bar_for_stitch(b) for b in rv]
    out_v_norm = [_norm_bar_for_stitch(b) for b in p_out]
    best_shift = 0
    best_score = -1.0
    max_search = min(6, max(2, abs(n_out - n_ref) + 2))
    for shift in range(-max_search, max_search + 1):
        tot = 0.0
        cnt = 0
        for oi in range(n_out):
            ri = oi - shift
            if 0 <= ri < n_ref:
                ob, rb = out_v_norm[oi], ref_v_norm[ri]
                if ob is not None and rb is not None and (not ob.is_rest_only() or not rb.is_rest_only()):
                    tot += bar_similarity(ob, rb)
                    cnt += 1
        sc = (tot / cnt) if cnt else 0.0
        pen = 0.002 * abs(shift)
        if sc - pen > best_score:
            best_score = sc - pen
            best_shift = shift

    if best_score < 0.25 and abs(n_ref - n_out) > max(4, int(0.06 * n_out)):
        return False, []

    for b in p_out:
        if b is not None:
            b.section = None
    mapped = 0
    for ri, sec in ref_marks:
        if abs(n_ref - n_out) <= max(4, int(0.05 * n_out)):
            oi = ri + best_shift
        else:
            oi = int(round(ri * (n_out / float(n_ref)))) + best_shift
        oi = max(0, min(n_out - 1, oi))
        if p_out[oi] is not None and p_out[oi].section is None:
            p_out[oi].section = sec
            mapped += 1
    if not mapped:
        return False, []
    return True, [f"Section markers: aligned {mapped} % section marker(s) from the full-song reference pass (shift {best_shift:+d})."]


def scrub_rogue_section_markers(
    voices: dict[str, list[Bar]],
    voice_names: list[str],
    *,
    half1_end: Optional[int] = None,
) -> list[str]:
    """v0.13.10 (item 4): Belt-and-suspenders scrubber for rogue % intro / % outro tags.

    - Scrubs any % intro past the start of the song (or anywhere in Half 2 in split mode).
    - Scrubs any % outro coming from Half 1 (before half1_end), any % outro followed by another
      % section marker, or any % outro that starts an instrumental break followed by more sung
      V: Vocal bars (converting it to % interlude if it starts an instrumental break, or removing
      the bogus tag otherwise).
    - Deduplicates consecutive identical % markers.
    - Emits a soft informational note (not a warning) if a remaining real % outro starts before
      70% of the song length (keeping the tag intact for legitimate long outros like Hey Jude)."""
    if not voice_names:
        return []
    primary = voice_names[0]
    p_bars = voices.get(primary) or []
    n = len(p_bars)
    if n == 0 or not any(getattr(b, "section", None) for b in p_bars):
        return []

    v_bars = voices.get("Vocal") or []
    i_bars = voices.get("Ins") or []
    has_vocal_notes_overall = any(_bar_has_notes(b) for b in v_bars)
    notes: list[str] = []

    def _starts_instrumental_break(idx: int) -> bool:
        if not v_bars or not i_bars:
            return False
        end = min(n, idx + 4)
        v_empty = all(j >= len(v_bars) or v_bars[j] is None or v_bars[j].is_rest_only() for j in range(idx, end))
        i_active = any(j < len(i_bars) and i_bars[j] is not None and _bar_has_notes(i_bars[j]) for j in range(idx, end))
        return v_empty and i_active

    # Pass 1: scrub rogue % intro past the opening
    seen_non_intro = False
    seen_vocal_note = False
    for idx, b in enumerate(p_bars):
        if b is None:
            continue
        sec = getattr(b, "section", None)
        if sec == "intro":
            in_half2 = half1_end is not None and idx >= half1_end
            past_start = idx > 0 and (in_half2 or seen_non_intro or (seen_vocal_note and idx >= 2))
            if past_start:
                b.section = None
                notes.append(f"Section markers: scrubbed rogue % intro at bar {idx + 1}.")
                sec = None
        if sec and sec != "intro":
            seen_non_intro = True
        if idx < len(v_bars) and v_bars[idx] is not None and _bar_has_notes(v_bars[idx]):
            seen_vocal_note = True

    # Pass 2: scrub rogue % outro
    marks = [(idx, b.section) for idx, b in enumerate(p_bars) if b is not None and getattr(b, "section", None)]
    for idx, sec in marks:
        if sec != "outro":
            continue
        in_half1 = half1_end is not None and idx < half1_end
        has_later_section = any(j > idx for j, _ in marks)
        inst_break_then_singing = False
        if has_vocal_notes_overall and _starts_instrumental_break(idx):
            k = idx
            while k < n and (k >= len(v_bars) or v_bars[k] is None or v_bars[k].is_rest_only()):
                k += 1
            sung_after = sum(
                1 for j in range(k, n)
                if j < len(v_bars) and v_bars[j] is not None and _bar_has_notes(v_bars[j])
            )
            if sung_after >= 4:
                inst_break_then_singing = True

        if in_half1 or has_later_section or inst_break_then_singing:
            if _starts_instrumental_break(idx):
                p_bars[idx].section = "interlude"
                notes.append(
                    f"Section markers: scrubbed rogue % outro at bar {idx + 1} (converted to % interlude)."
                )
            else:
                p_bars[idx].section = None
                notes.append(f"Section markers: scrubbed rogue % outro at bar {idx + 1} (removed).")

    # Pass 3: deduplicate consecutive identical % markers
    prev_sec: Optional[str] = None
    for b in p_bars:
        if b is None:
            continue
        s = getattr(b, "section", None)
        if s:
            if s == prev_sec:
                b.section = None
            else:
                prev_sec = s

    # Pass 4: soft heads-up if a remaining real % outro starts before 70% of the song
    if n >= 12:
        for idx, b in enumerate(p_bars):
            if b is not None and getattr(b, "section", None) == "outro":
                pct = idx / float(n)
                if pct < 0.70:
                    notes.append(
                        f"Note: % outro starts early at bar {idx + 1} of {n} ({int(round(100 * pct))}% of the song) "
                        "— fine for songs with long outros (e.g. Hey Jude), worth a quick glance otherwise."
                    )
                break
    return notes


def tokenize_body(body: str) -> list[Token]:
    """Split an ABC body string into Tokens (notes, rests, chords, bar lines, fields, decorations); handles ties, tuplets and broken rhythms in later passes."""
    s = body.replace("\r\n", "\n").replace("\r", "\n")
    tokens: list[Token] = []
    i = 0
    n = len(s)

    def at_line_start(idx: int) -> bool:
        """Local helper: True if idx is at the start of a line (so a field line like "K:" is recognised)."""
        if idx == 0:
            return True
        if s[idx - 1] == "\n":
            return True
        return bool(tokens and tokens[-1].kind == "ws" and "\n" in tokens[-1].raw)

    while i < n:
        ch = s[i]

        if ch == "%":
            j = s.find("\n", i)
            end = n if j < 0 else j
            if at_line_start(i):
                sec = _parse_section_comment(s[i + 1 : end])
                if sec:
                    tokens.append(Token("section", s[i:end], field_value=sec))
            i = end
            continue

        if ch.isspace():
            j = i + 1
            while j < n and s[j].isspace():
                j += 1
            tokens.append(Token("ws", s[i:j]))
            i = j
            continue

        if ch == '"':
            j = i + 1
            while j < n and s[j] != '"':
                if s[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
            if j < n:
                j += 1
            tokens.append(Token("quote", s[i:j]))
            i = j
            continue

        if ch == "!":
            j = s.find("!", i + 1)
            if j >= 0 and "\n" not in s[i:j]:
                tokens.append(Token("decoration", s[i : j + 1]))
                i = j + 1
                continue
            tokens.append(Token("other", ch))
            i += 1
            continue

        if ch == "+":
            j = s.find("+", i + 1)
            if (
                j >= 0
                and 1 < (j - i) < 32
                and "\n" not in s[i:j]
                and s[i + 1 : j].replace("_", "").replace("-", "").isalpha()
            ):
                tokens.append(Token("decoration", s[i : j + 1]))
                i = j + 1
                continue

        if ch == "{":
            j = s.find("}", i + 1)
            if j < 0:
                j = n - 1
            tokens.append(Token("grace", s[i : j + 1]))
            i = j + 1
            continue

        if ch == "[":
            if i + 1 < n and s[i + 1] == "|":
                j = _parse_barline_end(s, i)
                tokens.append(Token("barline", s[i:j]))
                i = j
                continue
            if i + 2 < n and s[i + 1].isalpha() and s[i + 2] == ":":
                j = s.find("]", i + 1)
                if j < 0:
                    j = n - 1
                raw = s[i : j + 1]
                name = s[i + 1].upper()
                value = s[i + 3 : j].strip()
                tokens.append(Token("inline_field", raw, field_name=name, field_value=value))
                i = j + 1
                continue
            j = s.find("]", i + 1)
            if j < 0:
                tokens.append(Token("other", ch))
                i += 1
                continue
            inner = s[i + 1 : j]
            j += 1
            dur, j2 = parse_duration_suffix(s, j)
            raw = s[i:j2]
            tokens.append(
                Token(
                    "note",
                    raw,
                    pitch=_chord_pitch_id(inner),
                    duration=dur,
                    written_duration=s[j:j2],
                )
            )
            i = j2
            continue

        if ch in "|" or (ch == ":" and i + 1 < n and s[i + 1] in "|:"):
            j = _parse_barline_end(s, i)
            if j > i:
                tokens.append(Token("barline", s[i:j]))
                i = j
                continue

        # Information fields: line-start X: / M: / K: / V: etc., and mid-line
        # voice changes (`V: Ins` after a barline, or `[V:Ins]` handled above).
        # Mid-line V: must be recognized even without brackets — real SheetSage2
        # puts `V: Vocal` on its own line, but a previous cleaner bug inlined
        # `V: Ins` into bar text.
        if ch.isalpha() and i + 1 < n and s[i + 1] == ":":
            name = ch.upper()
            at_start = at_line_start(i)
            if at_start or name == "V":
                if name == "V" and not at_start:
                    # Mid-line: consume only `V:` + the voice id (first word).
                    j = i + 2
                    while j < n and s[j] in " \t":
                        j += 1
                    k = j
                    while k < n and (s[k].isalnum() or s[k] in "_-"):
                        k += 1
                    raw = s[i:k]
                    value = s[i + 2 : k].strip()
                    tokens.append(Token("field", raw, field_name="V", field_value=value))
                    i = k
                    continue
                j = i
                while j < n and s[j] != "\n":
                    j += 1
                raw = s[i:j]
                value = s[i + 2 : j].strip()
                tokens.append(Token("field", raw, field_name=name, field_value=value))
                i = j
                continue

        if ch == "(":
            if i + 1 < n and s[i + 1].isdigit():
                j = i + 1
                while j < n and s[j].isdigit():
                    j += 1
                for _ in range(2):
                    if j < n and s[j] == ":":
                        j += 1
                        while j < n and s[j].isdigit():
                            j += 1
                inner = s[i + 1 : j]
                parts = inner.split(":")
                p = int(parts[0])
                if len(parts) >= 2 and parts[1] != "":
                    q = int(parts[1])
                else:
                    q = 3 if p in (2, 4, 8) else 2
                if len(parts) >= 3 and parts[2] != "":
                    r = int(parts[2])
                else:
                    r = p
                tokens.append(Token("tuplet", s[i:j], tuplet=(p, q, r)))
                i = j
                continue
            tokens.append(Token("slur", "("))
            i += 1
            continue

        if ch == ")":
            tokens.append(Token("slur", ")"))
            i += 1
            continue

        if ch == "Z":
            j = i + 1
            while j < n and s[j].isdigit():
                j += 1
            num = int(s[i + 1 : j] or "1")
            tokens.append(Token("multibar_rest", s[i:j], n_bars=num, pitch="Z"))
            i = j
            continue

        if ch in "zx":
            dur, j2 = parse_duration_suffix(s, i + 1)
            tokens.append(
                Token(
                    "rest",
                    s[i:j2],
                    pitch="z" if ch == "z" else "x",
                    duration=dur,
                    written_duration=s[i + 1 : j2],
                )
            )
            i = j2
            continue

        if ch in "<>":
            j = i
            while j < n and s[j] == ch:
                j += 1
            tokens.append(Token("broken", s[i:j]))
            i = j
            continue

        if ch == "-":
            tokens.append(Token("tie", "-"))
            i += 1
            continue

        if ch in "^_=" or ch in PITCH_LETTERS:
            j = i
            while j < n and s[j] in "^_=":
                j += 1
            if j < n and s[j] in PITCH_LETTERS:
                j += 1
                while j < n and s[j] in ",'":
                    j += 1
                pitch = s[i:j]
                dur, j2 = parse_duration_suffix(s, j)
                tokens.append(
                    Token(
                        "note",
                        s[i:j2],
                        pitch=pitch,
                        duration=dur,
                        written_duration=s[j:j2],
                    )
                )
                i = j2
                continue

        if ch in DECORATION_CHARS:
            tokens.append(Token("decoration", ch))
            i += 1
            continue

        tokens.append(Token("other", ch))
        i += 1

    _apply_broken_rhythms(tokens)
    _apply_tuplets(tokens)
    return tokens


def _event_indices(tokens: list[Token]) -> list[int]:
    """Indices of tokens that carry a duration (notes, rests, chords)."""
    return [i for i, t in enumerate(tokens) if t.kind in ("note", "rest")]


def _apply_broken_rhythms(tokens: list[Token]) -> None:
    """Apply broken-rhythm markers (> and <) to the neighbouring tokens' durations in place."""
    ev = _event_indices(tokens)
    ev_set = {idx: k for k, idx in enumerate(ev)}
    for i, t in enumerate(tokens):
        if t.kind != "broken":
            continue
        # previous event and next event
        prev = next_ = None
        for j in range(i - 1, -1, -1):
            if tokens[j].kind in ("note", "rest"):
                prev = tokens[j]
                break
        for j in range(i + 1, len(tokens)):
            if tokens[j].kind in ("note", "rest"):
                next_ = tokens[j]
                break
        n = len(t.raw)
        long = Fraction(2) - Fraction(1, 2 ** n)
        short = Fraction(1, 2 ** n)
        if t.raw[0] == ">":
            if prev is not None:
                prev.duration *= long
            if next_ is not None:
                next_.duration *= short
        else:
            if prev is not None:
                prev.duration *= short
            if next_ is not None:
                next_.duration *= long


def _apply_tuplets(tokens: list[Token]) -> None:
    """Apply tuplet markers like (3 to the next tokens' durations in place."""
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.kind == "tuplet" and t.tuplet:
            p, q, r = t.tuplet
            factor = Fraction(q, p) if p else Fraction(1)
            seen = 0
            j = i + 1
            while j < len(tokens) and seen < r:
                if tokens[j].kind in ("note", "rest"):
                    tokens[j].duration *= factor
                    seen += 1
                j += 1
        i += 1


# ---------------------------------------------------------------------------
# Header / body split and bar grouping
# ---------------------------------------------------------------------------

def split_header_body(text: str) -> tuple[list[tuple[str, str]], list[str], str]:
    """Split ABC text into header fields, leading lines and body text; returns (fields, other lines, body)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    header: list[tuple[str, str]] = []
    header_lines: list[str] = []
    body_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("%") or stripped == "":
            if not header or not any(n == "K" for n, _ in header):
                header_lines.append(line)
                body_start = i + 1
                continue
        if len(stripped) >= 2 and stripped[0].isalpha() and stripped[1] == ":":
            name = stripped[0].upper()
            value = stripped[2:].strip()
            header.append((name, value))
            header_lines.append(line)
            body_start = i + 1
            if name == "K":
                break
        else:
            body_start = i
            break
    else:
        body_start = len(lines)
    body = "\n".join(lines[body_start:])
    return header, header_lines, body


def _strip_edge_ws(tokens: list[Token]) -> list[Token]:
    """Strip leading/trailing whitespace-only tokens from a token list."""
    a, b = 0, len(tokens)
    while a < b and tokens[a].kind == "ws":
        a += 1
    while b > a and tokens[b - 1].kind == "ws":
        b -= 1
    return tokens[a:b]


def _has_events(tokens: list[Token]) -> bool:
    """True if any token is a note, rest or chord."""
    return any(t.kind in ("note", "rest", "multibar_rest") for t in tokens)


def _make_full_rest_bar(
    n_units: Fraction,
    meter,
    length,
    pass_index: int = 0,
    source_index: int = 0,
    voice: Optional[str] = None,
    key: Optional[str] = None,
) -> Bar:
    """Build a bar that is one full-bar rest of n_units length units; used to pad or fill gaps."""
    tok = Token(
        "rest",
        render_rest(n_units),
        pitch="z",
        duration=n_units,
        written_duration=format_duration(n_units),
    )
    bar = Bar(
        tokens=[tok],
        meter=meter,
        length=length,
        pass_index=pass_index,
        source_index=source_index,
        key=key,
        voice=voice,
    )
    bar.raw = bar.render()
    return bar


def tokens_to_voices(
    tokens: list[Token],
    header_meter: Optional[tuple[int, int]],
    header_length: Optional[tuple[int, int]],
    pass_index: int = 0,
    default_voice: Optional[str] = None,
    header_key: Optional[str] = None,
) -> tuple[dict[str, list[Bar]], list[str], int, int, list[str], bool]:
    """Group body tokens into per-voice bar streams.

    Voice changes (`V: Vocal`, `V: Ins`, mid-line `V: Ins`, `[V:...]`) never
    become bar content. `Zn` expands to n full-bar rests in the *current*
    voice only. `%` comments are dropped at tokenize time.
    """
    voices: dict[str, list[Bar]] = {}
    voice_order: list[str] = []
    current_voice = default_voice
    current: list[Token] = []
    meter = header_meter
    length = header_length or (1, 8)
    # v2.1.0: bars carry the key in effect at their start (header K: first),
    # so mid-tune key changes survive voting, stitching and vocal_to_ins.
    current_key: Optional[str] = (header_key or "").strip() or None
    bar_key: Optional[str] = None
    pending_section: Optional[str] = None
    meter_changes = 0
    length_changes = 0
    notes: list[str] = []
    saw_voice_field = False

    def ensure_voice(name: str) -> str:
        """Local helper: register a voice name and return it."""
        if name not in voices:
            voices[name] = []
            voice_order.append(name)
        return name

    def active_voice() -> str:
        """Local helper: name of the voice currently being filled."""
        if current_voice:
            return ensure_voice(current_voice)
        return ensure_voice(default_voice or DEFAULT_VOICE)

    def append_bar(bar: Bar) -> None:
        """Local helper: append a finished bar to the active voice."""
        nonlocal pending_section
        name = bar.voice or active_voice()
        ensure_voice(name)
        bar.voice = name
        bar.source_index = len(voices[name])
        if pending_section is not None:
            bar.section = pending_section
            pending_section = None
        bar.raw = bar.render()
        voices[name].append(bar)

    def flush() -> None:
        """Local helper: close the bar under construction at a bar line or end of text."""
        nonlocal current, bar_key
        useful = _strip_edge_ws(current)
        # Strip any V:/M: field tokens that slipped in.
        useful = [
            tok
            for tok in useful
            if not (tok.kind in ("inline_field", "field") and tok.field_name in ("V", "M", "L"))
        ]
        if _has_events(useful):
            bar = Bar(
                tokens=useful,
                meter=meter,
                length=length,
                pass_index=pass_index,
                source_index=0,
                key=bar_key if bar_key is not None else current_key,
                voice=active_voice(),
            )
            append_bar(bar)
        current = []
        bar_key = None

    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.kind == "section":
            if _has_events(current):
                flush()
            else:
                current = []
            pending_section = t.field_value
            i += 1
            continue
        if t.kind in ("inline_field", "field") and t.field_name == "V":
            if _has_events(current):
                flush()
            else:
                current = []
            saw_voice_field = True
            current_voice = parse_voice_id(t.field_value or "")
            ensure_voice(current_voice)
            i += 1
            continue

        if t.kind == "barline":
            flush()
            i += 1
            continue

        if t.kind in ("inline_field", "field") and t.field_name == "M":
            meter_changes += 1
            new_meter = parse_meter(t.field_value or "")
            notes.append(f"meter switch {t.raw}")
            if _has_events(current):
                flush()
            if new_meter is not None:
                meter = new_meter
            i += 1
            continue

        if t.kind in ("inline_field", "field") and t.field_name == "L":
            length_changes += 1
            new_L = parse_length(t.field_value or "")
            if _has_events(current):
                flush()
            if new_L is not None:
                length = new_L
            i += 1
            continue

        if t.kind in ("inline_field", "field") and t.field_name == "K":
            # Body-line / inline key: record for the upcoming (or current) bar.
            # Mid-bar [K:] is also kept as a token so we can drop or emit it later.
            val = (t.field_value or "").strip()
            if val:
                if any(x.kind == "note" for x in current):
                    # Mid-bar change after notes: it takes effect from the next bar.
                    if bar_key is None:
                        bar_key = current_key
                else:
                    bar_key = val
                if val != current_key:
                    notes.append(f"key change K:{val}")
                current_key = val
            # Do not keep body-line K: as bar content; mid-bar [K:] (inline_field)
            # is noted on the bar.key and stripped from the body on write unless
            # we later decide to emit a group-level K:.
            i += 1
            continue

        if t.kind == "multibar_rest":
            if _has_events(current):
                flush()
            n = max(1, t.n_bars)
            units = expected_bar_units(meter, length) or Fraction(8)
            name = active_voice()
            for _ in range(n):
                append_bar(_make_full_rest_bar(units, meter, length, pass_index, 0, name, current_key))
            notes.append(f"expanded {t.raw} to {n} full-bar rest(s) in {name}")
            i += 1
            continue

        # Ignore body-line fields that are not musically needed (lyrics, etc.)
        if t.kind in ("inline_field", "field") and t.field_name in ("W", "w", "N", "I", "P"):
            i += 1
            continue

        if bar_key is None and t.kind not in ("ws",):
            bar_key = current_key
        current.append(t)
        i += 1

    flush()
    return voices, voice_order, meter_changes, length_changes, notes, saw_voice_field


def tokens_to_bars(
    tokens: list[Token],
    header_meter: Optional[tuple[int, int]],
    header_length: Optional[tuple[int, int]],
    pass_index: int = 0,
) -> tuple[list[Bar], int, int, list[str]]:
    """Backward-compatible: return the first (or only) voice's bars."""
    voices, order, mc, lc, notes, _ = tokens_to_voices(
        tokens, header_meter, header_length, pass_index=pass_index
    )
    bars = voices[order[0]] if order else []
    return bars, mc, lc, notes


def parse_tune(text: str, pass_index: int = 0) -> Tune:
    """Parse one ABC text into a Tune (pass_index records which pass it came from); strips mid-tune M: switches and counts them in meter_changes."""
    header, header_lines, body = split_header_body(text)
    header_meter = parse_meter(next((v for n, v in header if n == "M"), "") or "")
    header_length = parse_length(next((v for n, v in header if n == "L"), "") or "") or (1, 8)
    vdefs = voice_defs_from_header(header)
    default_voice = vdefs[0][0] if vdefs else None
    header_key = next((v for n, v in header if n == "K"), None)
    tokens = tokenize_body(body)
    voices, order, meter_changes, length_changes, notes, saw_v = tokens_to_voices(
        tokens,
        header_meter,
        header_length,
        pass_index=pass_index,
        default_voice=default_voice,
        header_key=header_key,
    )
    # If the body never switched voices, keep a single monophonic stream
    # even when the header lists V: definitions (some hand-written ABC).
    # Real SheetSage2 always emits body `V: Vocal` / `V: Ins` blocks; those
    # set saw_v True. Header-only defs still mark official names so a
    # scrambled score that starts with music then `V: Ins` can default the
    # opening bars to Vocal.
    multi = saw_v or (len([n for n in order if n in OFFICIAL_VOICES]) >= 2)
    if not order:
        order = [default_voice or DEFAULT_VOICE]
        voices[order[0]] = []
    # Primary bars list: first voice (monophonic tests use tune.bars).
    bars = list(voices.get(order[0], []))
    z_notes = [n for n in notes if n.startswith("expanded ")]
    tune = Tune(
        header=header,
        header_lines=header_lines,
        bars=bars,
        body=body,
        raw=text,
        meter_changes=meter_changes,
        z_expansions=z_notes,
        length_changes=length_changes,
        pass_index=pass_index,
        parse_notes=notes,
        voices=voices,
        voice_order=order,
        voice_defs=vdefs,
        multi_voice=multi,
    )
    return tune


# ---------------------------------------------------------------------------
# Similarity and alignment
# ---------------------------------------------------------------------------

def bar_similarity(a: Optional[Bar], b: Optional[Bar]) -> float:
    """Similarity in [0, 1] based on pitch+duration sequences."""
    if a is None and b is None:
        return 1.0
    if a is None or b is None:
        return 0.0
    ev_a = a.events()
    ev_b = b.events()
    if not ev_a and not ev_b:
        return 1.0
    if not ev_a or not ev_b:
        return 0.0
    if ev_a == ev_b:
        return 1.0

    # Event-level Needleman-Wunsch, then normalize to [0, 1].
    n, m = len(ev_a), len(ev_b)
    gap = -0.4

    def ev_score(i: int, j: int) -> float:
        """Local helper: event-level similarity (0-1) of bars i and j for the alignment score."""
        pa, da = ev_a[i]
        pb, db = ev_b[j]
        if pa == pb:
            if da == db:
                return 1.0
            ratio = float(min(da, db) / max(da, db)) if max(da, db) else 0.0
            return 0.5 + 0.5 * ratio
        # both rests but one is z and one is x — already normalized to pitch 'z'/'x'
        if pa in ("z", "x") and pb in ("z", "x"):
            if da == db:
                return 0.95
            ratio = float(min(da, db) / max(da, db)) if max(da, db) else 0.0
            return 0.4 * ratio
        return -0.4

    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        H[i][0] = i * gap
    for j in range(1, m + 1):
        H[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            H[i][j] = max(
                H[i - 1][j - 1] + ev_score(i - 1, j - 1),
                H[i - 1][j] + gap,
                H[i][j - 1] + gap,
            )
    raw = H[n][m]
    # Theoretical max is min(n, m) if all match at 1.0; min is gap * (n+m).
    max_s = float(max(n, m))
    min_s = gap * (n + m)
    if max_s == min_s:
        return 0.0
    norm = (raw - min_s) / (max_s - min_s)
    return max(0.0, min(1.0, norm))


def bars_near_identical(a: Bar, b: Bar, threshold: float = 0.92) -> bool:
    """True if two bars are near-identical (similarity >= threshold); used to merge repeated readings."""
    if a.event_key() == b.event_key():
        return True
    return bar_similarity(a, b) >= threshold


def needleman_wunsch_align(
    n: int,
    m: int,
    score_fn: Callable[[int, int], float],
    gap: float = -0.4,
    structure_aware: bool = False,
    phrase: int = 4,
    window_sim: Optional[Callable[[int, int, int, str], float]] = None,
    shuffle_thresh: float = 0.70,
    keep_thresh: float = 0.85,
) -> list[tuple[Optional[int], Optional[int]]]:
    """Global alignment. Returns list of (i_or_None, j_or_None) pairs.

    When ``structure_aware`` and ``window_sim`` are set, also considers
    2–4 bar "phrase skip" moves: if a window is a shuffled/near variant of
    a neighbouring phrase and the *other* sequence does not also have it,
    jump over those bars so they become insertions rather than shifting
    the rest of the grid. A window that both sequences share (similarity
    >= ``keep_thresh``) is never skipped.
    """
    # ptr: 0 diag, 1 up (1 ref), 2 left (1 query),
    #      10+k skip k query, 20+k skip k ref.
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    ptr = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        H[i][0] = i * gap
        ptr[i][0] = 1
    for j in range(1, m + 1):
        H[0][j] = j * gap
        ptr[0][j] = 2

    def _try(best, p, cand, newp):
        """Local helper: try a candidate alignment and keep it if it scores better."""
        if cand > best + 1e-12:
            return cand, newp
        return best, p

    phrase_ks = (2, 3, 4) if phrase else ()

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = H[i - 1][j - 1] + score_fn(i - 1, j - 1)
            up = H[i - 1][j] + gap
            left = H[i][j - 1] + gap
            best, p = diag, 0
            best, p = _try(best, p, up, 1)
            best, p = _try(best, p, left, 2)

            if structure_aware and window_sim is not None:
                for k in phrase_ks:
                    # Skip k query bars (insertion vs. the reference).
                    if j >= k:
                        q_vs_upcoming = window_sim(i, j - k, k, "q_vs_ref")
                        # "the other sequence already has this window"
                        if q_vs_upcoming < keep_thresh:
                            prev_sim = window_sim(i, j - k, k, "q_vs_prev_ref")
                            ahead = window_sim(i, j, k, "q_vs_ref")  # after the skip
                            if prev_sim >= shuffle_thresh and ahead >= prev_sim - 0.05:
                                # Prefer inserting a repeated/shuffled phrase
                                # rather than matching it against the next line.
                                cand = H[i][j - k] + k * gap
                                best, p = _try(best, p, cand, 10 + k)
                    # Skip k ref bars (deletion in the query / extra in the ref).
                    if i >= k:
                        r_vs_query = window_sim(i - k, j, k, "q_vs_ref")
                        if r_vs_query < keep_thresh:
                            prev_sim = window_sim(i - k, j, k, "ref_vs_prev_ref")
                            ahead = window_sim(i, j, k, "q_vs_ref")
                            if prev_sim >= shuffle_thresh and ahead >= r_vs_query + 0.05:
                                cand = H[i - k][j] + k * gap
                                best, p = _try(best, p, cand, 20 + k)

            H[i][j] = best
            ptr[i][j] = p

    i, j = n, m
    path: list[tuple[Optional[int], Optional[int]]] = []
    while i > 0 or j > 0:
        p = ptr[i][j] if i >= 0 and j >= 0 else 0
        if i > 0 and j > 0 and p == 0:
            path.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif p >= 20 and i >= (p - 20):
            k = p - 20
            for r in range(k):
                path.append((i - 1 - r, None))
            i -= k
        elif p >= 10 and j >= (p - 10):
            k = p - 10
            for q in range(k):
                path.append((None, j - 1 - q))
            j -= k
        elif i > 0 and (j == 0 or p == 1):
            path.append((i - 1, None))
            i -= 1
        else:
            path.append((None, j - 1))
            j -= 1
    path.reverse()
    return path


def _pair_score(a: Bar, b: Bar) -> float:

    """Map similarity in [0,1] to a NW score in [-1, 1]."""
    return 2.0 * bar_similarity(a, b) - 1.0


def _meter_hitch_count(tune: Tune, meter: Optional[tuple[int, int]]) -> int:
    """Number of places a pass switched *away* from the main meter.

    v2.1.0: SheetSage2 writes each switch once per voice block and also
    writes the switch back (``M:3/4`` ... ``M:4/4`` in both voices = 4 fields
    for one odd bar), so counting raw ``M:`` fields over-penalized ordinary
    passes. This counts the away-switches in the busiest voice instead.
    """
    names = list(tune.voice_order or []) or [DEFAULT_VOICE]
    best = 0
    for v in names:
        bars = (tune.voices or {}).get(v) or (tune.bars if v == names[0] else [])
        cnt = 0
        prev_odd = False
        for b in bars:
            odd = bool(b.meter and meter and b.meter != meter)
            if odd and not prev_odd:
                cnt += 1
            prev_odd = odd
        best = max(best, cnt)
    if best == 0 and tune.meter_changes:
        # Bars already stripped (or meter only re-stated): fall back to the
        # field count per voice, which over-counts by the switch-back.
        best = max(0, tune.meter_changes // max(2, 2 * len(names)))
    return best


def cleanliness(tune: Tune, dominant_meter: Optional[tuple[int, int]] = None) -> float:
    """Cleanliness score in [0, 1] (v2.2.0: capped at 1.0; see :func:`cleanliness_raw`)."""
    return max(0.0, min(1.0, cleanliness_raw(tune, dominant_meter)))


def cleanliness_raw(tune: Tune, dominant_meter: Optional[tuple[int, int]] = None) -> float:
    """Higher is cleaner: fewer rests, meter hitches, and odd-length bars.

    v2.2.0: this is the uncapped value (a tiny length bonus can push a perfect
    pass just above 1.0); it is only used to order passes. Reports show
    :func:`cleanliness`, which is capped at 1.0.

    For two-voice scores a slot counts as a rest only when *both* voices are
    collapsible rests (no notes, no chord symbols). A silent vocal over a
    playing instrument is not a rest bar.

    v2.1.0: penalties are *rates* per bar, so near-identical passes get
    near-identical scores. ``Z`` multi-bar rests no longer cost anything
    (SheetSage2 writes every silent Ins block as ``Z4``; the rest bars
    themselves are already counted). Meter hitches count once per place
    the pass left the main meter (see :func:`_meter_hitch_count`, computed
    on parse in ``tune.hitch_count`` before hitch bars are stripped).
    """
    meter = dominant_meter or tune.meter()
    length = tune.length()
    expected = expected_bar_units(meter, length)
    if tune.multi_voice and tune.voices:
        names = list(tune.voice_order)
        n = max(tune.pair_count(), 1)
        rest_bars = 0
        odd = 0
        for i in range(n):
            slot = []
            for v in names:
                bars = tune.voices.get(v, [])
                slot.append(bars[i] if i < len(bars) else None)
            if all(b is None or b.is_collapsible_rest() for b in slot):
                rest_bars += 1
            if expected is not None:
                for b in slot:
                    if b is None:
                        continue
                    if b.meter and meter and b.meter != meter:
                        odd += 1
                        break
                    if b.duration() != expected:
                        odd += 1
                        break
        rest_frac = rest_bars / n
        odd_frac = odd / n
        size = n
    else:
        n = max(len(tune.bars), 1)
        rest_bars = sum(1 for b in tune.bars if b.is_rest_only())
        rest_frac = rest_bars / n
        odd = 0
        if expected is not None:
            for b in tune.bars:
                if b.duration() != expected:
                    odd += 1
        odd_frac = odd / n
        size = len(tune.bars)
    hitches = getattr(tune, "hitch_count", None)
    if hitches is None:
        hitches = _meter_hitch_count(tune, meter)
    hitch_rate = min(1.0, hitches / float(max(size, 1)))
    score = (
        1.0
        - 0.50 * rest_frac
        - 0.25 * odd_frac
        - 0.50 * hitch_rate
        - 0.01 * min(hitches, 5)
    )
    score += 0.0005 * min(size, 64)
    return score


_Z_NOTE_RE = re.compile(r"^expanded (\S+) to (\d+) full-bar rest\(s\) in (\S+)$")


def summarize_parse_notes(notes: list[str]) -> str:
    """One compact line per pass (v2.1.0).

    Repeated ``expanded Z4 to 4 full-bar rest(s) in Ins`` notes become one
    count (``expanded 14 Z rests (52 bars)``); meter switches and key
    changes are listed once each with a count.
    """
    z_n = 0
    z_bars = 0
    meters: Counter = Counter()
    keys: list[str] = []
    other: list[str] = []
    for n in notes or []:
        m = _Z_NOTE_RE.match(n)
        if m:
            z_n += 1
            z_bars += int(m.group(2))
            continue
        if n.startswith("meter switch "):
            meters[n[len("meter switch "):].strip()] += 1
            continue
        if n.startswith("key change "):
            keys.append(n[len("key change "):].strip())
            continue
        other.append(n)
    parts: list[str] = []
    if meters:
        parts.append("meter switches " + ", ".join(
            f"{m}" + (f" x{c}" if c > 1 else "") for m, c in meters.items()))
    if keys:
        parts.append("key change(s) " + ", ".join(keys))
    if z_n:
        parts.append(f"expanded {z_n} Z rest(s) ({z_bars} bar(s))")
    parts.extend(other)
    return "; ".join(parts)


def _pass_bar_keys(tune: Tune, names: list[str]) -> Counter:
    """Multiset of slot contents (notes only, chord symbols ignored) for pass agreement."""
    out: Counter = Counter()
    n = tune.pair_count()
    for i in range(n):
        parts = []
        sounding = False
        for v in names:
            bars = tune.voices.get(v, []) if tune.voices else tune.bars
            b = bars[i] if i < len(bars) else None
            if b is None:
                parts.append("")
                continue
            ev = tuple((p, d) for p, d in b.events() if not str(p).startswith("chord:"))
            if any(p not in ("z", "x") for p, _ in ev):
                sounding = True
            parts.append(repr(ev))
        if sounding:
            out["|".join(parts)] += 1
    return out


OUTLIER_CLEAN_DROP = 0.25    # cleanliness this far below the median ...
OUTLIER_CLEAN_RATIO = 0.6    # ... and below this share of it
OUTLIER_AGREE_DROP = 0.30    # agreement with the other passes this far below the median ...
OUTLIER_AGREE_RATIO = 0.5    # ... and below this share of it


def find_outlier_passes(tunes: list[Tune], scores: list[float], names: list[str]) -> tuple[list[int], list[dict]]:
    """Passes to drop before voting (v2.1.0), worst first, never a majority.

    A pass is an outlier when its cleanliness is far below the median of all
    passes (``< median - 0.25`` and ``< 0.6 x median``), or its agreement with
    the other passes (median share of identical sounding bars) is far below
    the median agreement (``< median - 0.30`` and ``< 0.5 x median``). Both
    tests are relative, so a song where every pass is messy rejects nothing.
    Needs at least 3 passes; at most ``(n - 1) // 2`` are rejected.
    """
    n = len(tunes)
    info: list[dict] = [{"pass": i + 1, "cleanliness": scores[i]} for i in range(n)]
    if n < 3:
        return [], info
    keys = [_pass_bar_keys(t, names) for t in tunes]
    agree: list[float] = []
    for i in range(n):
        vals = []
        for j in range(n):
            if i == j:
                continue
            denom = max(sum(keys[i].values()), sum(keys[j].values()), 1)
            vals.append(sum((keys[i] & keys[j]).values()) / denom)
        agree.append(_median(vals) if vals else 1.0)
    med_c = _median(list(scores))
    med_a = _median(agree)
    flagged: list[tuple[float, int, str]] = []
    for i in range(n):
        info[i]["agreement"] = agree[i]
        why = []
        if scores[i] < med_c - OUTLIER_CLEAN_DROP and scores[i] < OUTLIER_CLEAN_RATIO * med_c:
            why.append(f"cleanliness {scores[i]:.3f} vs median {med_c:.3f}")
        if agree[i] < med_a - OUTLIER_AGREE_DROP and agree[i] < OUTLIER_AGREE_RATIO * med_a:
            why.append(f"agreement with the other passes {agree[i]:.2f} vs median {med_a:.2f}")
        if why:
            sev = (med_c - scores[i]) + (med_a - agree[i])
            flagged.append((sev, i, "; ".join(why)))
            info[i]["why"] = "; ".join(why)
    flagged.sort(reverse=True)
    cap = (n - 1) // 2
    rejected = [i for _, i, _ in flagged[:cap]]
    for _, i, _ in flagged[cap:]:
        info[i]["kept_by_cap"] = True
    return sorted(rejected), info


def align_all_to_reference(
    tunes: list[Tune],
    ref_index: int,
) -> list[list[Optional[Bar]]]:
    """Center-star alignment: align every pass to the reference, then merge.

    Returns a list of columns; each column has one Optional[Bar] per pass
    (same order as `tunes`).
    """
    n_passes = len(tunes)
    ref_bars = tunes[ref_index].bars
    # Independent alignments of each pass to the reference.
    # For each ref bar (plus insertions before/after/between), collect bars.
    # We merge insertions by position along the reference.

    # For each pass, a list of (ref_idx or None, pass_idx or None)
    alignments: list[list[tuple[Optional[int], Optional[int]]]] = []
    for pi, tune in enumerate(tunes):
        if pi == ref_index:
            alignments.append([(i, i) for i in range(len(ref_bars))])
            continue

        def score_fn(i: int, j: int, _rb=ref_bars, _ob=tune.bars) -> float:
            """Local helper: pairwise score used when aligning passes."""
            return _pair_score(_rb[i], _ob[j])

        path = needleman_wunsch_align(len(ref_bars), len(tune.bars), score_fn)
        alignments.append(path)

    # Walk the reference from -1 (leading insertions) through each ref bar.
    # At each boundary, gather insertion runs from every pass and pad them
    # into parallel columns (left-aligned within the insertion group).
    def insertions_before(path: list[tuple[Optional[int], Optional[int]]], ref_i: int) -> list[int]:
        """Pass-bar indices inserted immediately before reference bar ref_i
        (or after the last ref bar when ref_i == len(ref_bars))."""
        out: list[int] = []
        # Find the path region just before the pair whose ref index is ref_i,
        # or after the last ref-aligned pair if ref_i == len(ref).
        # Easier: scan the path in order, collect consecutive (None, p) runs
        # that occur before ref_i appears (or at the end).
        seen_target = False
        # We want insertions whose preceding aligned ref is ref_i-1
        # (or -1 for leading).
        prev_ref = -1
        bucket: dict[int, list[int]] = defaultdict(list)
        for r, p in path:
            if r is None and p is not None:
                bucket[prev_ref + 1].append(p)  # insertions sitting before prev_ref+1
            elif r is not None:
                prev_ref = r
        return bucket

    # Build insertion buckets for every pass: key = "before this ref index"
    # (len(ref_bars) means trailing).
    buckets: list[dict[int, list[int]]] = []
    for pi, path in enumerate(alignments):
        bkt: dict[int, list[int]] = defaultdict(list)
        if pi == ref_index:
            buckets.append(bkt)
            continue
        prev_ref = -1
        for r, p in path:
            if r is None and p is not None:
                bkt[prev_ref + 1].append(p)
            elif r is not None:
                prev_ref = r
        buckets.append(bkt)

    columns: list[list[Optional[Bar]]] = []
    n_ref = len(ref_bars)
    for boundary in range(n_ref + 1):
        # insertion columns just before ref bar `boundary` (or trailing if == n_ref)
        max_ins = 0
        for pi in range(n_passes):
            max_ins = max(max_ins, len(buckets[pi].get(boundary, [])))
        for k in range(max_ins):
            col: list[Optional[Bar]] = [None] * n_passes
            for pi in range(n_passes):
                ins = buckets[pi].get(boundary, [])
                if k < len(ins):
                    col[pi] = tunes[pi].bars[ins[k]]
            columns.append(col)
        if boundary < n_ref:
            col = [None] * n_passes
            col[ref_index] = ref_bars[boundary]
            for pi in range(n_passes):
                if pi == ref_index:
                    continue
                # find the pass bar aligned to this ref bar
                for r, p in alignments[pi]:
                    if r == boundary and p is not None:
                        col[pi] = tunes[pi].bars[p]
                        break
            columns.append(col)
    return columns


# ---------------------------------------------------------------------------
# Consensus
# ---------------------------------------------------------------------------

def majority_pick(
    col: list[Optional[Bar]],
    cleanliness_order: list[int],
    near_threshold: float = 0.92,
) -> tuple[Optional[Bar], int, int, str, list[int]]:
    """Pick a bar from a column by majority vote of near-identical versions.

    Preference: notes over rest-only bars. Ties break by medoid similarity,
    then by the cleanest pass.

    Returns (chosen_bar, votes, n_present, reason, voter_pass_indices).
    """
    present = [(i, b) for i, b in enumerate(col) if b is not None]
    if not present:
        return None, 0, 0, "empty slot", []

    noted = [(i, b) for i, b in present if not b.is_rest_only()]
    pool = noted if noted else present
    n_present = len(present)
    used_notes_preference = bool(noted) and len(noted) < len(present)

    # Cluster near-identical bars.
    clusters: list[list[tuple[int, Bar]]] = []
    for i, b in pool:
        placed = False
        for cluster in clusters:
            if any(bars_near_identical(b, cb, near_threshold) for _, cb in cluster):
                cluster.append((i, b))
                placed = True
                break
        if not placed:
            clusters.append([(i, b)])

    # Majority: largest cluster. Tie-break by medoid-of-cluster quality,
    # then cleanest pass among the cluster.
    def cluster_key(cluster: list[tuple[int, Bar]]) -> tuple:
        """Local helper: sort key for a cluster of bars (size, then best cleanliness rank)."""
        size = len(cluster)
        # medoid quality: mean similarity of the best member to the rest of the *pool*
        best_medoid_sim = 0.0
        if len(pool) > 1:
            for _, b in cluster:
                sims = [bar_similarity(b, other) for j, other in pool if other is not b]
                if sims:
                    best_medoid_sim = max(best_medoid_sim, sum(sims) / len(sims))
        else:
            best_medoid_sim = 1.0
        # cleanest pass index in this cluster (lower rank in cleanliness_order is better)
        rank = min(cleanliness_order.index(i) if i in cleanliness_order else 99 for i, _ in cluster)
        return (size, best_medoid_sim, -rank)

    clusters.sort(key=cluster_key, reverse=True)
    winner = clusters[0]
    votes = len(winner)

    # Inside the winning cluster, pick the medoid (most similar to others
    # in the pool / cluster), tie-break by cleanest pass.
    def member_key(item: tuple[int, Bar]) -> tuple:
        """Local helper: sort key for one member of a cluster."""
        i, b = item
        others = [ob for j, ob in winner if j != i] or [ob for j, ob in pool if j != i]
        if others:
            sim = sum(bar_similarity(b, ob) for ob in others) / len(others)
        else:
            sim = 1.0
        rank = cleanliness_order.index(i) if i in cleanliness_order else 99
        return (sim, -rank)

    chosen_i, chosen = max(winner, key=member_key)
    voters = [i for i, _ in winner]
    reason_parts = []
    if used_notes_preference:
        reason_parts.append("preferred notes over rest-only")
    reason_parts.append(f"majority {votes}/{n_present}")
    return chosen, votes, n_present, "; ".join(reason_parts), voters


# ---------------------------------------------------------------------------
# Post-process
# ---------------------------------------------------------------------------

def _clone_rest_bar(duration: Fraction, meter, length, pass_index: int = -1) -> Bar:
    """Build an all-rest bar of the given duration (pass_index -1 = synthetic)."""
    tok = Token(
        "rest",
        render_rest(duration),
        pitch="z",
        duration=duration,
        written_duration=format_duration(duration),
    )
    bar = Bar(tokens=[tok], meter=meter, length=length, pass_index=pass_index, source_index=-1)
    bar.raw = bar.render()
    return bar


def _set_token_duration(t: Token, new_dur: Fraction) -> None:
    """Set a token's duration in place and rewrite its text to match."""
    t.duration = new_dur
    t.written_duration = format_duration(new_dur)
    # Rebuild raw: strip old duration suffix and append the new one.
    if t.kind == "rest":
        letter = t.raw[0] if t.raw and t.raw[0] in "zx" else "z"
        t.raw = letter + t.written_duration
        t.pitch = "z" if letter == "z" else "x"
        return
    if t.kind == "note":
        # Strip a trailing duration suffix from raw (digits and slashes at end).
        # Preserve a trailing tie marker.
        base = t.raw
        tied = base.endswith("-")
        if tied:
            base = base[:-1]
        k = len(base)
        while k > 0 and (base[k - 1].isdigit() or base[k - 1] == "/"):
            k -= 1
        t.raw = base[:k] + t.written_duration + ("-" if tied else "")


def trim_internal_rests(bar: Bar, max_internal: Fraction) -> bool:
    """Shorten rests longer than max_internal. Returns True if anything changed."""
    changed = False
    events = [t for t in bar.tokens if t.kind in ("note", "rest")]
    # An "internal" rest has a note somewhere after it, or we trim any long rest.
    for idx, t in enumerate(bar.tokens):
        if t.kind != "rest":
            continue
        if t.duration > max_internal:
            _set_token_duration(t, max_internal)
            changed = True
    if changed:
        bar.raw = bar.render()
    return changed


def pad_trim_bar(bar: Bar, expected: Fraction) -> str:
    """Force the bar to exactly `expected` L units. Returns a short action note."""
    dur = bar.duration()
    if dur == expected:
        return ""
    if dur < expected:
        missing = expected - dur
        tok = Token(
            "rest",
            render_rest(missing),
            pitch="z",
            duration=missing,
            written_duration=format_duration(missing),
        )
        bar.tokens = list(bar.tokens) + [tok]
        bar.raw = bar.render()
        return f"padded {format_duration(missing) or '1'} L"
    # Too long: first shorten/remove trailing rests, then trailing notes.
    overflow = dur - expected
    tokens = list(bar.tokens)
    for t in reversed(tokens):
        if overflow <= 0:
            break
        if t.kind not in ("note", "rest"):
            continue
        if t.duration <= overflow:
            overflow -= t.duration
            t.duration = Fraction(0)
            t.raw = ""
        else:
            _set_token_duration(t, t.duration - overflow)
            overflow = Fraction(0)
    bar.tokens = [t for t in tokens if not (t.kind in ("note", "rest") and t.duration <= 0 and t.raw == "")]
    # If we still somehow overflow (non-event tokens only), leave it.
    # Drop now-empty leftover rests we zeroed.
    bar.tokens = [t for t in bar.tokens if t.raw != ""]
    bar.raw = bar.render()
    return "trimmed to meter"


def is_full_bar_rest(bar: Bar, expected: Optional[Fraction]) -> bool:
    """True if the bar is a single full-bar rest for the expected bar length."""
    if not bar.is_rest_only():
        return False
    if expected is None:
        return True
    return bar.duration() == expected


def collapse_rest_runs(bars: list[Bar], max_rest_bars: int, expected: Optional[Fraction]) -> tuple[list[Bar], int]:
    """Keep at most max_rest_bars consecutive full-bar rests. 0 drops them all."""
    if max_rest_bars < 0:
        return bars, 0
    out: list[Bar] = []
    run = 0
    removed = 0
    for b in bars:
        if is_full_bar_rest(b, expected):
            run += 1
            if run <= max_rest_bars:
                out.append(b)
            else:
                removed += 1
        else:
            run = 0
            out.append(b)
    return out, removed



# ---------------------------------------------------------------------------
# Length normalization, hitch removal, rest merging, two-voice layout
# ---------------------------------------------------------------------------

def _copy_token(t: Token) -> Token:
    """Deep-copy one token."""
    return Token(
        t.kind, t.raw, t.pitch, t.duration, t.written_duration,
        t.field_name, t.field_value, t.n_bars, t.tuplet,
    )


def copy_bar(bar: Bar, **overrides) -> Bar:
    """Deep-copy one bar (tokens copied, so edits do not touch the original)."""
    b = Bar(
        tokens=[_copy_token(t) for t in bar.tokens],
        meter=bar.meter,
        length=bar.length,
        pass_index=bar.pass_index,
        source_index=bar.source_index,
        raw=bar.raw,
        key=bar.key,
        voice=bar.voice,
        odd_meter=bar.odd_meter,
        inline_meter=bar.inline_meter,
        section=bar.section,
    )
    for k, v in overrides.items():
        setattr(b, k, v)
    return b


def length_frac(length: Optional[tuple[int, int]]) -> Fraction:
    """Convert a (num, den) unit length to a Fraction."""
    if not length:
        return Fraction(1, 8)
    return Fraction(length[0], length[1])


def finest_length(tunes: list[Tune]) -> tuple[int, int]:
    """The finest (shortest) unit length among the passes, e.g. 1/32 over 1/16."""
    best = None
    best_frac = None
    for tune in tunes:
        candidates = [tune.length() or (1, 8)]
        for b in tune.all_bars():
            if b.length:
                candidates.append(b.length)
        for L in candidates:
            fr = length_frac(L)
            if best_frac is None or fr < best_frac:
                best_frac = fr
                best = L
    return best or (1, 8)


def scale_bar_to_length(bar: Bar, target: tuple[int, int]) -> None:
    """Rescale every token duration in a bar so it is written with unit length target; sounding lengths are unchanged."""
    src = bar.length or target
    if src == target:
        bar.length = target
        return
    factor = length_frac(src) / length_frac(target)
    if factor == 1:
        bar.length = target
        return
    for t in bar.tokens:
        if t.kind in ("note", "rest") and t.duration > 0:
            _set_token_duration(t, t.duration * factor)
    bar.length = target
    bar.raw = bar.render()


def scale_tune_to_length(tune: Tune, target: tuple[int, int]) -> None:
    """Rescale a whole tune to unit length target (the finest L among the passes)."""
    for b in tune.all_bars():
        scale_bar_to_length(b, target)
    # Also update header L so later reads stay consistent.
    new_header = []
    seen = False
    for n, v in tune.header:
        if n == "L" and not seen:
            new_header.append(("L", format_length(target)))
            seen = True
        else:
            new_header.append((n, v))
    if not seen:
        new_header.append(("L", format_length(target)))
    tune.header = new_header


def merge_consecutive_rests(bar: Bar) -> bool:
    """Merge adjacent rest tokens into one (does not merge across chords/notes)."""
    out: list[Token] = []
    changed = False
    for t in bar.tokens:
        if t.kind == "ws":
            continue
        if t.kind == "rest" and out and out[-1].kind == "rest":
            _set_token_duration(out[-1], out[-1].duration + t.duration)
            changed = True
            continue
        out.append(t)
    if changed or any(t.kind == "ws" for t in bar.tokens):
        bar.tokens = out
        bar.raw = bar.render()
        return True
    return False


def cleanup_ties(bar: Bar) -> None:
    """Ensure at most one '-' is attached to a note; rests never carry a tie."""
    out: list[Token] = []
    for t in bar.tokens:
        if t.kind == "tie" or t.raw.strip() == "-":
            # find previous note in out
            prev_note = next((tok for tok in reversed(out) if tok.kind in ("note", "rest")), None)
            if prev_note is not None and prev_note.kind == "note":
                if not prev_note.raw.endswith("-"):
                    prev_note.raw = prev_note.raw + "-"
            continue
        if t.kind == "rest" and t.raw.endswith("-"):
            t.raw = t.raw.rstrip("-")
        if t.kind == "note":
            while t.raw.endswith("--"):
                t.raw = t.raw[:-1]
        out.append(t)
    bar.tokens = out
    bar.raw = bar.render()


def _first_note(bar: Optional[Bar]) -> Optional[Token]:
    """First note token of a bar, or None."""
    if bar is None:
        return None
    for t in bar.tokens:
        if t.kind == "note":
            return t
    return None


def _last_note(bar: Optional[Bar]) -> Optional[Token]:
    """Last note token of a bar, or None."""
    if bar is None:
        return None
    for t in reversed(bar.tokens):
        if t.kind == "note":
            return t
    return None


def _note_is_tied(t: Optional[Token], bar: Optional[Bar] = None) -> bool:
    """True if the note is tied into the next one (inside or across the bar)."""
    if t is None:
        return False
    if t.kind == "note" and t.raw.endswith("-"):
        return True
    if bar is None:
        return False
    # A following bare '-' token also marks a tie (SheetSage2 writes 'd4-').
    seen = False
    for tok in bar.tokens:
        if tok is t:
            seen = True
            continue
        if not seen:
            continue
        if tok.kind == "tie" or tok.raw.strip() == "-":
            return True
        if tok.kind in ("note", "rest"):
            return False
    return False


def _leading_rest_units(bar: Bar) -> Fraction:
    """Length of the rests at the start of the bar, in whole-note fractions."""
    units = Fraction(0)
    for t in bar.tokens:
        if t.kind == "rest":
            units += t.duration
        elif t.kind == "note":
            break
    return units


def _trailing_rest_units(bar: Bar) -> Fraction:
    """Length of the rests at the end of the bar."""
    units = Fraction(0)
    for t in reversed(bar.tokens):
        if t.kind == "rest":
            units += t.duration
        elif t.kind == "note":
            break
    return units


def _has_opening_chord(bar: Bar) -> bool:
    """True if the bar starts with a chord."""
    for t in bar.tokens:
        if t.kind == "quote" or (t.raw.startswith('"') and t.kind not in ("note", "rest")):
            return True
        if t.kind in ("note", "rest"):
            return False
    return False


def _strip_trailing_tie(bar: Bar) -> None:
    """Remove a tie from the bar's last note (in place)."""
    for t in reversed(bar.tokens):
        if t.kind == "tie" or t.raw.strip() == "-":
            bar.tokens = [x for x in bar.tokens if x is not t]
            bar.raw = bar.render()
            return
        if t.kind == "note" and t.raw.endswith("-"):
            t.raw = t.raw[:-1]
            bar.raw = bar.render()
            return
        if t.kind in ("note", "rest"):
            return


def _first_sounding(bar: Optional[Bar]) -> Optional[Token]:
    """First sounding (note or chord) token, or None."""
    if bar is None:
        return None
    for t in bar.tokens:
        if t.kind in ("note", "rest") and t.duration > 0:
            return t
    return None


def _next_sounding_after(bar: Bar, note: Token) -> Optional[Token]:
    """The next sounding token after note in the bar, or None."""
    seen = False
    for t in bar.tokens:
        if t is note:
            seen = True
            continue
        if seen and t.kind in ("note", "rest") and t.duration > 0:
            return t
    return None


def _drop_tie_on_note(bar: Bar, note: Token) -> None:
    """Remove a '-' on `note` and any bare tie token immediately after it."""
    if note.kind == "note" and note.raw.endswith("-"):
        note.raw = note.raw.rstrip("-")
    out: list[Token] = []
    skip_ties = False
    for t in bar.tokens:
        if t is note:
            out.append(t)
            skip_ties = True
            continue
        if skip_ties and (t.kind == "tie" or t.raw.strip() == "-"):
            continue
        skip_ties = False
        out.append(t)
    bar.tokens = out
    cleanup_ties(bar)
    bar.raw = bar.render()


def repair_invalid_ties(voices: dict[str, list[Bar]], voice_names: list[str]) -> list[str]:
    """Drop ties that do not continue into the same pitch.

    Mixing bars from different passes can leave a note tied into a rest
    or into a different pitch (e.g. ``d4-|z12g8`` or ``g4-|f8g8``). Those
    are invalid ABC and can hitch YuE2; the tie is stripped, the notes stay.
    A tie into the same pitch, including across a barline, is kept.
    """
    notes: list[str] = []
    for v in voice_names:
        bars = voices.get(v) or []
        for i, bar in enumerate(bars):
            # Same-bar invalid ties (note- then a rest or a different pitch).
            for tok in list(bar.tokens):
                if tok.kind != "note":
                    continue
                if not (tok.raw.endswith("-") or _note_is_tied(tok, bar)):
                    continue
                nxt = _next_sounding_after(bar, tok)
                if nxt is None:
                    continue
                if nxt.kind == "rest":
                    _drop_tie_on_note(bar, tok)
                    notes.append(f"{v} bar {i + 1}: dropped same-bar tie into a rest")
                elif nxt.kind == "note" and tok.pitch and nxt.pitch and tok.pitch != nxt.pitch:
                    _drop_tie_on_note(bar, tok)
                    notes.append(f"{v} bar {i + 1}: dropped same-bar tie into a different pitch")
            # Cross-bar: last note tied into a rest or a different pitch.
            last = _last_note(bar)
            if last is None or not _note_is_tied(last, bar):
                continue
            if i + 1 >= len(bars):
                _strip_trailing_tie(bar)
                notes.append(f"{v} bar {i + 1}: dropped dangling tie at end of voice")
                continue
            first = _first_sounding(bars[i + 1])
            if first is None or first.kind == "rest":
                _strip_trailing_tie(bar)
                notes.append(f"{v} bar {i + 1}: dropped tie into a rest in the next bar")
            elif (
                first.kind == "note"
                and last.pitch
                and first.pitch
                and last.pitch != first.pitch
            ):
                _strip_trailing_tie(bar)
                notes.append(
                    f"{v} bar {i + 1}: dropped tie into a different pitch "
                    f"({last.pitch}- vs {first.pitch}) in the next bar"
                )
    return notes


def _bar_note_density(bar: Optional[Bar], expected: Fraction) -> float:
    """Notes per unit of bar length: a density measure used to find sparse bars."""
    if bar is None or expected <= 0:
        return 0.0
    units = sum((tok.duration for tok in bar.tokens if tok.kind == "note"), Fraction(0))
    return float(units / expected)


def _longest_rest(bar: Optional[Bar]) -> Fraction:
    """Longest single rest in the bar, as a fraction."""
    if bar is None:
        return Fraction(0)
    rests = [tok.duration for tok in bar.tokens if tok.kind == "rest"]
    return max(rests) if rests else Fraction(0)


def _primary_voice(voice_names: list[str]) -> str:
    """Pick the voice treated as the main melody (Vocal when present)."""
    if "Ins" in voice_names:
        return "Ins"
    if "Vocal" in voice_names:
        return "Vocal"
    return voice_names[-1] if voice_names else DEFAULT_VOICE


def _voice_has_notes(bars: list[Bar]) -> bool:
    """True if any bar in the list has notes."""
    return any(b is not None and not b.is_rest_only() for b in bars)


def lock_mixed_phrases(
    chosen_voices: dict[str, list[Bar]],
    voice_cols_per_slot: list[dict[str, list[Optional[Bar]]]],
    kept_meta: list[dict],
    voice_names: list[str],
    n_passes: int,
    *,
    phrase_len: int = 4,
    expected: Fraction = Fraction(32),
    cleanliness_order: Optional[list[int]] = None,
    dominant_meter=None,
    dominant_length=None,
    min_mean_votes: float = 3.0,
    near_threshold: float = 0.92,
) -> list[str]:
    """Replace a mixed, low-confidence 4-bar window with one pass's phrase.

    v2.2.0: a bar where the locked pass's reading is a lone 1-vote reading
    (no other pass wrote it) while the current winner has 2+ votes keeps the
    current winner; the phrase lock never pulls in a 1/N bar.

    Per-bar majority can stitch incompatible bars from different passes.
    When a window's winning sources disagree and votes are weak, the whole
    window is taken from the single non-dropout pass that best matches the
    current winners and has the highest note density. The voice that already
    carries the melody (Vocal if it has notes, otherwise Ins) is the one
    scored; both voices stay locked to the same pass.
    """
    notes: list[str] = []
    if phrase_len < 2 or n_passes < 2 or not voice_names:
        return notes
    # Prefer the voice that actually carries the tune.
    if "Vocal" in voice_names and _voice_has_notes(chosen_voices.get("Vocal") or []):
        primary = "Vocal"
    else:
        primary = _primary_voice(voice_names)
    n = max((len(chosen_voices.get(v) or []) for v in voice_names), default=0)
    order = list(cleanliness_order or range(n_passes))
    i = 0
    while i + phrase_len <= n:
        metas = []
        for k in range(phrase_len):
            voices_m = (kept_meta[i + k].get("voices") or {}) if i + k < len(kept_meta) else {}
            metas.append(voices_m.get(primary) or {})
        sources = [m.get("source") for m in metas]
        votes = [int(m.get("votes") or 0) for m in metas]
        nsrcs = len({s for s in sources if s is not None})
        mean_votes = (sum(votes) / phrase_len) if votes else 0.0
        mixed = nsrcs > 1
        weak = mean_votes < min_mean_votes or (mixed and min(votes) <= 1)
        if not (mixed and weak):
            i += 1
            continue
        best: Optional[tuple] = None
        for p in range(n_passes):
            present = 0
            dens = 0.0
            sim = 0.0
            for k in range(phrase_len):
                col = voice_cols_per_slot[i + k] if i + k < len(voice_cols_per_slot) else None
                bars_p = (col or {}).get(primary) or []
                b = bars_p[p] if p < len(bars_p) else None
                if b is not None and not b.is_rest_only():
                    present += 1
                    dens += _bar_note_density(b, expected)
                winner = chosen_voices[primary][i + k] if i + k < len(chosen_voices[primary]) else None
                if b is not None and winner is not None:
                    sim += bar_similarity(b, winner)
                elif (b is None or b.is_rest_only()) and winner is not None and winner.is_rest_only():
                    sim += 1.0
            if present < phrase_len - 1:
                continue
            rank = order.index(p) if p in order else 99
            score = (present, sim, dens, -rank)
            if best is None or score > best[0]:
                best = (score, p)
        if best is None:
            i += 1
            continue
        p = best[1]
        if all(s == p for s in sources):
            i += phrase_len
            continue
        kept_lone: list[int] = []
        for k in range(phrase_len):
            col = voice_cols_per_slot[i + k] if i + k < len(voice_cols_per_slot) else None
            # v2.2.0: never take a lone 1-vote reading over a 2+-vote winner.
            pcol = (col or {}).get(primary) or []
            pb = pcol[p] if p < len(pcol) else None
            if pb is not None and _bar_has_notes(pb) and votes[k] >= 2 and sources[k] != p \
                    and _reading_votes(pb, pcol, near_threshold) <= 1:
                kept_lone.append(i + k)
                continue
            for v in voice_names:
                bars_p = (col or {}).get(v) or []
                src = bars_p[p] if p < len(bars_p) else None
                if src is None:
                    src = _make_full_rest_bar(
                        expected, dominant_meter, dominant_length, p, i + k, v, None
                    )
                _old_sec = getattr(chosen_voices[v][i + k], "section", None) if i + k < len(chosen_voices[v]) else None
                _new_b = copy_bar(
                    src, meter=dominant_meter, length=dominant_length
                )
                if _old_sec and not _new_b.section:
                    _new_b.section = _old_sec
                chosen_voices[v][i + k] = _new_b
            if i + k < len(kept_meta):
                vm = kept_meta[i + k].setdefault("voices", {})
                for v in voice_names:
                    entry = vm.setdefault(v, {})
                    entry["source"] = p
                    entry["reason"] = f"phrase-lock to pass {_pn(p)}"
        notes.append(
            f"bars {i + 1}-{i + phrase_len}: locked mixed/low-conf phrase to pass {_pn(p)}"
            + (f" (kept the voted bar {_bar_ranges(kept_lone)}: pass {_pn(p)}'s reading had only 1 vote)"
               if kept_lone else "")
        )
        i += phrase_len
    return notes


def refill_sparse_bars(
    chosen_voices: dict[str, list[Bar]],
    voice_cols_per_slot: list[dict[str, list[Optional[Bar]]]],
    kept_meta: list[dict],
    voice_names: list[str],
    n_passes: int,
    *,
    expected: Fraction = Fraction(32),
    keep_min: int = 3,
    dominant_meter=None,
    dominant_length=None,
    gap_units: Fraction = Fraction(20),
    denser_by: float = 0.25,
) -> list[str]:
    """Replace a low-vote gappy bar with a denser bar from another pass.

    Majority-agreed rests (e.g. a chorus hook ``d8z24``) are left alone.
    The melody-carrying voice is the one scored; both voices stay in sync.
    """
    notes: list[str] = []
    if n_passes < 2 or not voice_names:
        return notes
    if "Vocal" in voice_names and _voice_has_notes(chosen_voices.get("Vocal") or []):
        primary = "Vocal"
    else:
        primary = _primary_voice(voice_names)
    n = len(chosen_voices.get(primary) or [])
    for i in range(n):
        meta = ((kept_meta[i].get("voices") or {}).get(primary) or {}) if i < len(kept_meta) else {}
        votes = int(meta.get("votes") or 0)
        if votes >= keep_min:
            continue
        bar = chosen_voices[primary][i]
        # v0.13.8 (item 3 / 4b): never overwrite an agreed rest-only short bar (e.g. Rosanna's M:2/4 rest bar)
        # with stray notes from a minority pass.
        if (all(i < len(chosen_voices.get(v, [])) and chosen_voices[v][i] is not None
                and (chosen_voices[v][i].is_rest_only() or chosen_voices[v][i].is_empty())
                for v in voice_names)
                and any(i < len(chosen_voices.get(v, [])) and chosen_voices[v][i] is not None
                        and getattr(chosen_voices[v][i], "odd_meter", None)
                        and chosen_voices[v][i].odd_meter != dominant_meter
                        for v in voice_names)):
            continue
        dens = _bar_note_density(bar, expected)
        gap = _longest_rest(bar)
        if gap < gap_units and dens > 0:
            continue
        col = voice_cols_per_slot[i] if i < len(voice_cols_per_slot) else None
        bars_p = (col or {}).get(primary) or []
        candidates: list[tuple[int, Bar, float, float]] = []
        for p_i, b in enumerate(bars_p):
            if b is None or b.is_rest_only():
                continue
            d = _bar_note_density(b, expected)
            if d >= dens + denser_by:
                neigh = 0.0
                n_n = 0
                for j in (i - 1, i + 1):
                    if 0 <= j < n:
                        neigh += bar_similarity(b, chosen_voices[primary][j])
                        n_n += 1
                candidates.append((p_i, b, d, neigh / n_n if n_n else 0.0))
        if not candidates:
            continue
        p_i, src, d, _neigh = max(candidates, key=lambda it: (it[3], it[2], -it[0]))
        for v in voice_names:
            vcol = (col or {}).get(v) or []
            vsrc = vcol[p_i] if p_i < len(vcol) else None
            if vsrc is None:
                vsrc = _make_full_rest_bar(
                    expected, dominant_meter, dominant_length, p_i, i, v, None
                )
            _old_sec = getattr(chosen_voices[v][i], "section", None) if i < len(chosen_voices[v]) else None
            _new_b = copy_bar(vsrc, meter=dominant_meter, length=dominant_length)
            if _old_sec and not _new_b.section:
                _new_b.section = _old_sec
            chosen_voices[v][i] = _new_b
        if i < len(kept_meta):
            for v in voice_names:
                entry = kept_meta[i].setdefault("voices", {}).setdefault(v, {})
                entry["source"] = p_i
                entry["reason"] = f"refilled sparse bar from pass {_pn(p_i)}"
        notes.append(
            f"{primary} bar {i + 1}: refilled sparse/gappy bar from pass {_pn(p_i)} "
            f"(density {dens:.2f} -> {d:.2f})"
        )
    return notes


# v0.13.7 (item 1): a Vocal line with only a few stray notes over a long stretch of music counts as empty.
VOCAL_NEAR_EMPTY_MIN_INS_BARS = 8      # judge only when Ins has notes in at least this many bars
VOCAL_NEAR_EMPTY_MAX_BAR_SHARE = 0.15  # ... Vocal has notes in at most 15% as many bars as Ins ...
VOCAL_NEAR_EMPTY_MAX_NOTES_PER_BAR = 0.25  # ... and at most 1 Vocal note per 4 Ins bars (stray scraps)


def _bar_note_count(bar: Optional[Bar]) -> int:
    """Number of note tokens in a bar (a chord counts once)."""
    if bar is None:
        return 0
    return sum(1 for t in bar.tokens if t.kind == "note")


def vocal_near_empty(vocal: list, ins: list) -> Optional[dict]:
    """v0.13.7 (item 1): {'v_bars', 'v_notes', 'ins_bars'} when Vocal is nearly empty, else None.

    Nearly empty = Ins has notes in at least VOCAL_NEAR_EMPTY_MIN_INS_BARS bars, while Vocal has notes in
    at most VOCAL_NEAR_EMPTY_MAX_BAR_SHARE of that many bars and holds at most
    VOCAL_NEAR_EMPTY_MAX_NOTES_PER_BAR notes per Ins bar (e.g. 28 bars of Ins music: up to 4 Vocal bars
    with up to 7 stray notes in all). A Vocal line with no notes at all is not 'nearly' empty (it is empty).
    """
    ins_bars = sum(1 for b in ins if b is not None and not b.is_rest_only() and not b.is_empty())
    v_idx = [i for i, b in enumerate(vocal) if b is not None and not b.is_rest_only() and not b.is_empty()]
    if not v_idx or ins_bars < VOCAL_NEAR_EMPTY_MIN_INS_BARS:
        return None
    v_notes = sum(_bar_note_count(vocal[i]) for i in v_idx)
    if len(v_idx) > VOCAL_NEAR_EMPTY_MAX_BAR_SHARE * ins_bars:
        return None
    if v_notes > VOCAL_NEAR_EMPTY_MAX_NOTES_PER_BAR * ins_bars:
        return None
    return {"v_bars": len(v_idx), "v_notes": v_notes, "ins_bars": ins_bars, "v_idx": v_idx}



def _insert_timed_quotes(bar: Bar, timed_quotes: list[tuple[Fraction, Token]]) -> Bar:
    """Insert chord quote tokens at their exact time offsets into bar (v0.13.9, item 8).

    Splits a spanning rest (or ties a spanning note) if a chord falls inside an event,
    preserving exact bar duration and chord beat spacing.
    """
    if not timed_quotes:
        return bar
    pending = sorted(timed_quotes, key=lambda x: x[0])
    out: list[Token] = []
    cur_t = Fraction(0)
    qi = 0
    n_q = len(pending)

    def _split_token(tok: Token, d1: Fraction, d2: Fraction) -> tuple[Token, Token]:
        t1 = _copy_token(tok)
        t2 = _copy_token(tok)
        _set_token_duration(t1, d1)
        _set_token_duration(t2, d2)
        if tok.kind == "note":
            if not t1.raw.endswith("-"):
                t1.raw = t1.raw + "-"
        return t1, t2

    for tok in bar.tokens:
        if tok.kind not in ("note", "rest") or tok.duration <= 0:
            out.append(tok)
            continue
        while qi < n_q and pending[qi][0] <= cur_t:
            out.append(_copy_token(pending[qi][1]))
            qi += 1
        rem_tok = tok
        rem_start = cur_t
        rem_end = cur_t + tok.duration
        while qi < n_q and rem_start < pending[qi][0] < rem_end:
            split_at = pending[qi][0]
            d1 = split_at - rem_start
            d2 = rem_end - split_at
            t1, rem_tok = _split_token(rem_tok, d1, d2)
            out.append(t1)
            rem_start = split_at
            while qi < n_q and pending[qi][0] <= rem_start:
                out.append(_copy_token(pending[qi][1]))
                qi += 1
        out.append(rem_tok)
        cur_t = rem_end

    while qi < n_q:
        out.append(_copy_token(pending[qi][1]))
        qi += 1

    bar.tokens = out
    bar.raw = bar.render()
    return bar


def _split_rest_units(total: Fraction, count: int) -> list[Fraction]:
    """Partition total rest duration across count chords cleanly on beat/L-unit boundaries."""
    if count <= 1:
        return [total]
    if total.denominator == 1:
        tot_i = int(total)
        if tot_i >= count:
            if tot_i % count == 0:
                return [Fraction(tot_i // count)] * count
            if count == 3 and tot_i % 4 == 0:
                q = tot_i // 4
                return [Fraction(q), Fraction(q), Fraction(tot_i - 2 * q)]
            base = tot_i // count
            rem = tot_i % count
            return [Fraction(base)] * (count - 1) + [Fraction(base + rem)]
    part = total / count
    return [part] * count


def _space_stacked_chords_on_rest_bar(bar: Bar) -> Bar:
    """Space distinct stacked chord quotes across a rest-only bar (v0.13.9, item 8).

    Turns e.g. "Dm""Dm/E""Dm/F""Ebmaj7"z16 into "Dm"z4"Dm/E"z4"Dm/F"z4"Ebmaj7"z4
    and "F""Bb"z12 into "F"z6"Bb"z6. Collapses exact consecutive same-tick duplicates.
    Only touches rest-only bars; bars with pitched notes are unchanged.
    """
    if not bar.is_rest_only():
        return bar
    toks = [t for t in bar.tokens if t.kind != "ws"]
    out: list[Token] = []
    changed = False
    i = 0
    n = len(toks)
    while i < n:
        if _is_quote_token(toks[i]):
            qgroup: list[Token] = []
            while i < n and _is_quote_token(toks[i]):
                if not qgroup or qgroup[-1].raw != toks[i].raw:
                    qgroup.append(_copy_token(toks[i]))
                else:
                    changed = True
                i += 1
            if len(qgroup) >= 2 and i < n and toks[i].kind == "rest" and toks[i].duration > 0:
                parts = _split_rest_units(toks[i].duration, len(qgroup))
                for qtok, dur in zip(qgroup, parts):
                    out.append(qtok)
                    out.append(_make_rest_token(dur))
                i += 1
                changed = True
            else:
                out.extend(qgroup)
        else:
            out.append(toks[i])
            i += 1
    if not changed:
        return bar
    nb = copy_bar(bar)
    nb.tokens = out
    nb.raw = nb.render()
    return _collapse_repeated_chords_on_rest_bar(nb)


def _collapse_repeated_chords_on_rest_bar(bar: Bar) -> Bar:
    """v0.13.10 (item 8): Collapse identical consecutive chord labels separated only by rests on rest-only bars.

    Turns e.g. "G"z8"G"z8 into "G"z16 and "Gm"z16"Gm"z16 into "Gm"z32 (common after 2/4 -> 4/4
    re-barring), while preserving distinct beat-spaced chords like "E6"z8"F#7"z8."""
    if bar is None or not bar.is_rest_only():
        return bar
    last_quote: Optional[str] = None
    out: list[Token] = []
    changed = False
    for tok in bar.tokens:
        if _is_quote_token(tok):
            if tok.raw == last_quote:
                changed = True
                continue
            last_quote = tok.raw
            out.append(_copy_token(tok))
        elif tok.kind == "note":
            last_quote = None
            out.append(_copy_token(tok))
        else:
            out.append(_copy_token(tok))
    if not changed:
        return bar
    nb = copy_bar(bar)
    nb.tokens = out
    merge_consecutive_rests(nb)
    nb.raw = nb.render()
    return nb


def clean_near_empty_vocal(
    voices: dict[str, list[Bar]],
    voice_names: list[str],
    *,
    expected: Optional[Fraction] = None,
    dominant_meter=None,
    dominant_length=None,
) -> list[str]:
    """v0.13.10 (item 5): Clean up nearly-empty V: Vocal on vocal songs (Red House fix).

    When copy_ins_to_vocal is OFF and V: Vocal is >= 95% rests (<= 5% of bars hold stray vocal notes
    while V: Ins carries the song), move those few stray notes into V: Ins (where V: Ins is resting)
    and leave V: Vocal cleanly 100% chords + rests (preserving chord labels and bar.section)."""
    if "Vocal" not in voices or "Ins" not in voices:
        return []
    if "Vocal" not in voice_names or "Ins" not in voice_names:
        return []
    v_bars = voices.get("Vocal") or []
    i_bars = voices.get("Ins") or []
    n = max(len(v_bars), len(i_bars))
    if n < 16:
        return []
    v_idx = [i for i, b in enumerate(v_bars) if b is not None and not b.is_rest_only() and not b.is_empty()]
    if not v_idx:
        return []
    ins_bars = sum(1 for b in i_bars if b is not None and not b.is_rest_only() and not b.is_empty())
    if ins_bars < VOCAL_NEAR_EMPTY_MIN_INS_BARS:
        return []
    if len(v_idx) > max(1, int(0.05 * n)):
        return []
    v_notes = sum(_bar_note_count(v_bars[i]) for i in v_idx)
    if v_notes > VOCAL_NEAR_EMPTY_MAX_NOTES_PER_BAR * ins_bars:
        return []

    moved_to_ins = 0
    dropped_blips = 0
    for i in v_idx:
        vbar = v_bars[i]
        ibar = i_bars[i] if i < len(i_bars) else None
        if ibar is None or ibar.is_rest_only():
            nb_ins = _notes_only_copy(vbar)
            nb_ins.voice = "Ins"
            nb_ins.meter = (ibar.meter if ibar is not None and ibar.meter is not None else dominant_meter)
            nb_ins.length = (ibar.length if ibar is not None and ibar.length is not None else dominant_length)
            nb_ins.key = (ibar.key if ibar is not None and ibar.key else vbar.key)
            nb_ins.section = ibar.section if ibar is not None else None
            if i < len(voices["Ins"]):
                voices["Ins"][i] = nb_ins
            else:
                voices["Ins"].append(nb_ins)
            moved_to_ins += 1
        else:
            dropped_blips += 1
        rested_v = _rest_bar_keep_chords(vbar)
        rested_v.section = vbar.section
        voices["Vocal"][i] = rested_v

    repair_invalid_ties(voices, voice_names)
    detail = []
    if moved_to_ins:
        detail.append(f"moved to Ins on {moved_to_ins} bar(s)")
    if dropped_blips:
        detail.append(f"dropped {dropped_blips} stray blip(s) where Ins already had notes")
    return [
        f"Vocal was nearly empty ({v_notes} stray note(s) in {len(v_idx)} of {n} bars, <= 5%): "
        + "; ".join(detail)
        + "; Vocal is now cleanly 100% chords + rests (chords & % markers kept)"
    ]


def copy_ins_melody_to_vocal(
    voices: dict[str, list[Bar]],
    voice_names: list[str],
    *,
    expected: Optional[Fraction] = None,
    dominant_meter=None,
    dominant_length=None,
) -> list[str]:
    """Copy Ins notes onto Vocal only when Vocal is entirely rest-only (or nearly empty, v0.13.7).

    Official SheetSage2 melody-mode scores of instrumental sources leave
    Vocal as ``z32`` and put the tune on Ins. YuE2 melody mode may key off
    Vocal, so those empty-Vocal scores get a copy of Ins. If Vocal already
    has real notes (typical of a real song with singing), Vocal is left
    completely unchanged — including rest-only intro bars.

    v0.13.7 (item 1): a Vocal line that is only a few stray notes across a long stretch of Ins music
    (see vocal_near_empty; e.g. Red House half 2) is treated as empty: Ins is copied into its rest-only
    bars and into the bars that only hold the stray notes (where Ins has notes). Judged per call, so per
    half in split mode.
    """
    if "Vocal" not in voices or "Ins" not in voices:
        return []
    if "Vocal" not in voice_names or "Ins" not in voice_names:
        return []
    near = None
    if _voice_has_notes(voices.get("Vocal") or []):
        near = vocal_near_empty(list(voices.get("Vocal") or []), list(voices.get("Ins") or []))
        if near is None:
            return []
    n = max(len(voices["Vocal"]), len(voices["Ins"]))
    copied = 0
    replaced = 0
    for i in range(n):
        vbar = voices["Vocal"][i] if i < len(voices["Vocal"]) else None
        ibar = voices["Ins"][i] if i < len(voices["Ins"]) else None
        if ibar is None or ibar.is_rest_only():
            continue
        stray = False
        if vbar is not None and not vbar.is_rest_only():
            if near is None or vbar.is_empty():
                continue
            stray = True
        new = copy_bar(ibar, meter=dominant_meter, length=dominant_length)
        if vbar is not None:
            # v0.13.9 (item 8): preserve each chord symbol's beat offset instead of piling all chords on beat 1.
            timed_quotes = _quotes_at_times(vbar)
            if timed_quotes:
                _insert_timed_quotes(new, timed_quotes)
            # v0.13.10 (item 3): preserve % section marker from original Vocal bar.
            if vbar.section and not new.section:
                new.section = vbar.section
        if i < len(voices["Vocal"]):
            voices["Vocal"][i] = new
        else:
            voices["Vocal"].append(new)
        copied += 1
        replaced += 1 if stray else 0
    if not copied:
        return []
    if near is not None:
        return [f"Vocal was nearly empty ({near['v_notes']} stray note(s) in {near['v_bars']} bar(s) across "
                f"{near['ins_bars']} bars of Ins music), so it was treated as empty: copied Ins melody into Vocal "
                f"on {copied} bar(s) ({replaced} of them only held the stray notes)"]
    return [f"copied Ins melody into Vocal on {copied} rest-only Vocal bar(s)"]


# ---------------------------------------------------------------------------
# vocal_to_ins: move Vocal pitched notes into Ins (instrumental covers)
# ---------------------------------------------------------------------------

_LETTER_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _parse_pitch_list(inner: str) -> list[str]:
    """Split an ABC chord body (``CEG``, ``^FAcd``, ``C,E,G``) into pitch ids."""
    pitches: list[str] = []
    s = "".join((inner or "").split())
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j < n and s[j] in "^_=":
            j += 1
        if j < n and s[j] in PITCH_LETTERS:
            j += 1
            while j < n and s[j] in ",'":
                j += 1
            pitches.append(s[i:j])
            i = j
            continue
        i += 1
    return pitches


def _note_pitches(token: Token) -> list[str]:
    """List of pitch strings of a note or chord token."""
    if token.kind != "note":
        return []
    p = token.pitch or ""
    if p.startswith("[") and p.endswith("]"):
        return _parse_pitch_list(p[1:-1])
    raw = token.raw or ""
    if raw.startswith("["):
        end = raw.find("]")
        if end > 0:
            return _parse_pitch_list(raw[1:end])
    return [p] if p else []


def _pitch_height(p: str) -> int:
    """Rough MIDI-ish height for sorting chord tones (C = 0, c = 12)."""
    i = 0
    acc = 0
    while i < len(p) and p[i] in "^_=":
        if p[i] == "^":
            acc += 1
        elif p[i] == "_":
            acc -= 1
        i += 1
    if i >= len(p):
        return 0
    letter = p[i]
    rest = p[i + 1 :]
    octave = 0 if letter.isupper() else 1
    octave -= rest.count(",")
    octave += rest.count("'")
    step = _LETTER_STEPS.get(letter.upper(), 0)
    return octave * 12 + step + acc


def _pitch_letter_octave(p: str) -> tuple[str, str]:
    """('^f'' -> ('f', "'")): letter + octave marks without accidentals."""
    acc, letter, octv = _split_pitch(p)
    return letter, octv


def _unique_pitches(*groups: list[str]) -> list[str]:
    """Union of pitch ids, Vocal first then Ins, then sorted low-to-high.

    v2.1.0: a pitch with the same letter and octave as one already taken but
    a different accidental (``f'`` vs ``^f'``) is dropped, so a merge never
    stacks a clashing ``[f'^f']`` (the earlier group, Vocal, wins).
    """
    seen: set[str] = set()
    letters: set[tuple[str, str]] = set()
    out: list[str] = []
    for group in groups:
        for p in group:
            if not p or p in seen:
                continue
            lo = _pitch_letter_octave(p)
            if lo[0] and lo in letters:
                continue
            seen.add(p)
            letters.add(lo)
            out.append(p)
    out.sort(key=_pitch_height)
    return out


def _make_note_token(pitches: list[str], duration: Fraction, tied: bool) -> Token:
    """Build a note or chord token from pitches and a duration (tied optional)."""
    pitches = [p for p in pitches if p]
    dur_s = format_duration(duration)
    tie = "-" if tied else ""
    if not pitches:
        return Token(
            "rest",
            render_rest(duration),
            pitch="z",
            duration=duration,
            written_duration=dur_s,
        )
    if len(pitches) == 1:
        raw = pitches[0] + dur_s + tie
        return Token("note", raw, pitch=pitches[0], duration=duration, written_duration=dur_s)
    inner = "".join(pitches)
    raw = "[" + inner + "]" + dur_s + tie
    return Token(
        "note",
        raw,
        pitch=_chord_pitch_id(inner),
        duration=duration,
        written_duration=dur_s,
    )


def _make_rest_token(duration: Fraction) -> Token:
    """Build a rest token of the given duration."""
    return Token(
        "rest",
        render_rest(duration),
        pitch="z",
        duration=duration,
        written_duration=format_duration(duration),
    )


def _is_quote_token(t: Token) -> bool:
    """True if the token is a quoted chord symbol such as "Am"."""
    return t.kind == "quote" or (
        t.raw.startswith('"') and t.raw.endswith('"') and t.kind not in ("note", "rest")
    )


def _sounding_events(bar: Bar) -> list[dict]:
    """Note/rest events with start time, pitches, tie flag, and leading annotations."""
    events: list[dict] = []
    t = Fraction(0)
    pending: list[Token] = []
    for tok in bar.tokens:
        if tok.kind in ("decoration", "grace"):
            pending.append(tok)
            continue
        if tok.kind in ("note", "rest"):
            events.append({
                "start": t,
                "duration": tok.duration if tok.duration > 0 else Fraction(0),
                "kind": tok.kind,
                "pitches": _note_pitches(tok) if tok.kind == "note" else [],
                "tied": _note_is_tied(tok, bar),
                "ann": pending,
            })
            pending = []
            t += tok.duration
            continue
        if tok.kind == "tie" or tok.raw.strip() == "-":
            if events and events[-1]["kind"] == "note":
                events[-1]["tied"] = True
            continue
    return events


def _quotes_at_times(bar: Bar) -> list[tuple[Fraction, Token]]:
    """Chord symbols in a bar with the time offset each one starts at."""
    t = Fraction(0)
    quotes: list[tuple[Fraction, Token]] = []
    for tok in bar.tokens:
        if _is_quote_token(tok):
            quotes.append((t, _copy_token(tok)))
        elif tok.kind in ("note", "rest"):
            t += tok.duration
    return quotes


def _event_at(events: list[dict], t: Fraction) -> Optional[dict]:
    """The event of an event list that is sounding at time t, or None."""
    for e in events:
        if e["duration"] <= 0:
            continue
        if e["start"] <= t < e["start"] + e["duration"]:
            return e
    return None


def _vocal_bar_to_rests(bar: Bar) -> Bar:
    """Replace pitched notes with rests of the same duration; keep quoted chords."""
    new = copy_bar(bar)
    out: list[Token] = []
    for tok in new.tokens:
        if tok.kind == "note":
            if tok.duration > 0:
                out.append(_make_rest_token(tok.duration))
            continue
        if tok.kind in ("decoration", "grace", "tie", "slur", "tuplet", "broken", "ws", "barline"):
            continue
        out.append(tok)
    new.tokens = out
    merge_consecutive_rests(new)
    cleanup_ties(new)
    if new.duration() == 0 and not any(_is_quote_token(t) for t in new.tokens):
        # Empty after stripping — keep a rest so the bar still exists.
        expected = new.duration()
        # duration is 0; caller pad_trims. Leave a placeholder if tokens are empty.
        if not new.tokens:
            new.tokens = [_make_rest_token(Fraction(0))]
    new.raw = new.render()
    return new


def _merge_vocal_into_ins(vbar: Bar, ibar: Bar, expected: Optional[Fraction]) -> Bar:
    """Merge one Vocal bar's notes into the Ins bar.

    Rule (Ins is a single-line voice):
    * Vocal note, Ins rest (or empty): take the Vocal note.
    * Both notes, same start and duration (rhythms align): ABC chord of the
      union of pitches (duplicates dropped). Identical pitches stay a single note.
    * Both notes, rhythms do not align: prefer the Vocal melody for that span
      (Ins notes that only partly overlap a Vocal note are split; the
      overlapping part is dropped).
    * Vocal rest, Ins note: keep the Ins note.
    Quoted chord symbols on Ins are kept at their original times; Vocal
    quoted symbols stay on Vocal (see move_vocal_notes_to_ins). Decorations
    and grace notes that immediately precede a kept note travel with it.
    """
    ve = _sounding_events(vbar)
    ie = _sounding_events(ibar)
    bounds: set[Fraction] = {Fraction(0)}
    for e in ve + ie:
        bounds.add(e["start"])
        bounds.add(e["start"] + e["duration"])
    if expected is not None and expected > 0:
        bounds.add(expected)
    times = sorted(b for b in bounds if expected is None or b <= expected or expected <= 0)
    if expected is not None and expected > 0 and (not times or times[-1] != expected):
        # Include only up to expected if both voices already fit.
        total = max(
            (e["start"] + e["duration"] for e in ve + ie),
            default=Fraction(0),
        )
        if total > 0:
            times = sorted(set(times + [total if total < expected else expected]))
        elif expected not in times:
            times = sorted(set(times + [expected]))

    segments: list[dict] = []
    for t0, t1 in zip(times, times[1:]):
        if t1 <= t0:
            continue
        ev = _event_at(ve, t0)
        ei = _event_at(ie, t0)
        vnote = ev is not None and ev["kind"] == "note" and ev["pitches"]
        inote = ei is not None and ei["kind"] == "note" and ei["pitches"]
        if vnote and inote:
            ev_end = ev["start"] + ev["duration"]
            ei_end = ei["start"] + ei["duration"]
            if ev["start"] == ei["start"] and ev["duration"] == ei["duration"]:
                pitches = _unique_pitches(ev["pitches"], ei["pitches"])
                tied = bool(ev["tied"] or ei["tied"]) if t1 == ev_end else True
                ann = list(ev["ann"]) if t0 == ev["start"] else (list(ei["ann"]) if t0 == ei["start"] else [])
            else:
                # Rhythms do not align: prefer Vocal for this span.
                pitches = list(ev["pitches"])
                tied = bool(ev["tied"]) if t1 == ev_end else True
                ann = list(ev["ann"]) if t0 == ev["start"] else []
        elif vnote:
            ev_end = ev["start"] + ev["duration"]
            pitches = list(ev["pitches"])
            tied = bool(ev["tied"]) if t1 == ev_end else True
            ann = list(ev["ann"]) if t0 == ev["start"] else []
        elif inote:
            ei_end = ei["start"] + ei["duration"]
            pitches = list(ei["pitches"])
            tied = bool(ei["tied"]) if t1 == ei_end else True
            ann = list(ei["ann"]) if t0 == ei["start"] else []
        else:
            pitches = []
            tied = False
            ann = []
        segments.append({
            "start": t0,
            "duration": t1 - t0,
            "pitches": pitches,
            "tied": tied if pitches else False,
            "ann": ann,
        })

    # Merge adjacent rests always; merge adjacent same-pitch note spans when
    # the earlier span was tied into the later one (a split of one source note).
    merged: list[dict] = []
    for seg in segments:
        if merged:
            prev = merged[-1]
            same = prev["pitches"] == seg["pitches"]
            if same and not prev["pitches"]:
                prev["duration"] += seg["duration"]
                continue
            if same and prev["pitches"] and prev["tied"]:
                prev["duration"] += seg["duration"]
                prev["tied"] = seg["tied"]
                continue
        merged.append({
            "start": seg["start"],
            "duration": seg["duration"],
            "pitches": list(seg["pitches"]),
            "tied": seg["tied"],
            "ann": list(seg["ann"]),
        })

    quotes = _quotes_at_times(ibar)
    q_i = 0
    tokens: list[Token] = []
    t = Fraction(0)
    for seg in merged:
        while q_i < len(quotes) and quotes[q_i][0] <= t:
            tokens.append(quotes[q_i][1])
            q_i += 1
        for ann in seg["ann"]:
            tokens.append(_copy_token(ann))
        if not seg["pitches"] or seg["duration"] <= 0:
            if seg["duration"] > 0:
                tokens.append(_make_rest_token(seg["duration"]))
        else:
            tokens.append(_make_note_token(seg["pitches"], seg["duration"], seg["tied"]))
        t += seg["duration"]
    while q_i < len(quotes):
        tokens.append(quotes[q_i][1])
        q_i += 1

    out = copy_bar(ibar)
    out.tokens = tokens or [_make_rest_token(expected or Fraction(0))]
    merge_consecutive_rests(out)
    cleanup_ties(out)
    if expected is not None and expected > 0:
        pad_trim_bar(out, expected)
        merge_consecutive_rests(out)
        cleanup_ties(out)
    out.raw = out.render()
    return out


def move_vocal_notes_to_ins(
    voices: dict[str, list[Bar]],
    voice_names: list[str],
    *,
    expected: Optional[Fraction] = None,
    dominant_meter=None,
    dominant_length=None,
    ins_votes: Optional[list[Optional[int]]] = None,
    n_passes: int = 0,
) -> list[str]:
    """Move pitched notes from Vocal into Ins; leave rests (and quotes) on Vocal.

    v2.1.0: with ``ins_votes`` (per-bar Ins vote counts) and at least 3
    passes, an Ins bar that only 1 pass voted for is dropped (rested, chord
    symbols kept) wherever the Vocal has notes in that bar, so junk Ins
    notes are never chorded into the real melody. Same-letter notes with
    different accidentals are never stacked (see :func:`_unique_pitches`).

    A final post-processing step for instrumental covers: YuE2's instrumental
    LoRA should see the melody on Ins and silence on Vocal. Quoted chord
    symbols stay on Vocal with the replacement rests — that is the official
    SheetSage2 layout the LoRA was trained on.

    Ins is a single-line voice. Where Ins has a rest and Vocal has a note,
    the Vocal note is taken. Where both have notes of the same start and
    duration, they are combined into an ABC chord ``[..]`` (duplicate pitches
    are dropped). Where both have notes but the rhythms do not line up, the
    Vocal melody is kept for that span.

    Bar counts, meters, keys and each bar's total length are preserved.
    No-ops when either official voice is missing, or when Vocal is already
    entirely rest-only (Ins is left untouched).
    """
    if "Vocal" not in voices or "Ins" not in voices:
        return []
    if "Vocal" not in voice_names or "Ins" not in voice_names:
        return []
    n = max(len(voices.get("Vocal") or []), len(voices.get("Ins") or []))
    if n == 0:
        return []
    if not _voice_has_notes(voices.get("Vocal") or []):
        return ["vocal_to_ins: Vocal already rest-only, nothing to move"]

    moved = 0
    chorded = 0
    preferred = 0
    dropped_weak: list[int] = []
    for i in range(n):
        vbar = voices["Vocal"][i] if i < len(voices["Vocal"]) else None
        ibar = voices["Ins"][i] if i < len(voices["Ins"]) else None
        exp = expected
        if exp is None:
            if vbar is not None and vbar.duration() > 0:
                exp = vbar.duration()
            elif ibar is not None and ibar.duration() > 0:
                exp = ibar.duration()
        if vbar is None:
            vbar = _make_full_rest_bar(
                exp or Fraction(0), dominant_meter, dominant_length, -1, i, "Vocal", None
            )
        if ibar is None:
            ibar = _make_full_rest_bar(
                exp or Fraction(0), dominant_meter, dominant_length, -1, i, "Ins",
                vbar.key if vbar is not None else None,
            )
        if vbar.is_rest_only():
            # Nothing to move in this bar; leave both voices as they are.
            if i >= len(voices["Vocal"]):
                voices["Vocal"].append(vbar)
            if i >= len(voices["Ins"]):
                voices["Ins"].append(ibar)
            continue
        iv = ins_votes[i] if ins_votes is not None and i < len(ins_votes) else None
        if (n_passes >= 3 and iv is not None and iv <= 1 and _bar_has_notes(ibar)):
            ibar = _rest_bar_keep_chords(ibar)
            dropped_weak.append(i)

        # Count merge kinds for the report (before mutation).
        ve = _sounding_events(vbar)
        ie = _sounding_events(ibar)
        for ev in ve:
            if ev["kind"] != "note" or not ev["pitches"]:
                continue
            ei = None
            for cand in ie:
                if cand["kind"] == "note" and cand["start"] == ev["start"] and cand["duration"] == ev["duration"] and cand["pitches"]:
                    ei = cand
                    break
            overlap_ins = any(
                cand["kind"] == "note" and cand["pitches"]
                and cand["start"] < ev["start"] + ev["duration"]
                and ev["start"] < cand["start"] + cand["duration"]
                for cand in ie
            )
            if ei is not None:
                chorded += 1
            elif overlap_ins:
                preferred += 1

        new_v = _vocal_bar_to_rests(vbar)
        if exp is not None and exp > 0:
            pad_trim_bar(new_v, exp)
            merge_consecutive_rests(new_v)
            cleanup_ties(new_v)
            new_v.raw = new_v.render()
        new_i = _merge_vocal_into_ins(vbar, ibar, exp)
        # Preserve slot metadata.
        new_v.meter = vbar.meter if vbar.meter is not None else dominant_meter
        new_v.length = vbar.length if vbar.length is not None else dominant_length
        new_v.key = vbar.key
        new_v.voice = "Vocal"
        if vbar.section and not new_v.section:
            new_v.section = vbar.section
        new_i.meter = ibar.meter if ibar.meter is not None else dominant_meter
        new_i.length = ibar.length if ibar.length is not None else dominant_length
        new_i.key = ibar.key or (vbar.key if vbar is not None else None)
        new_i.voice = "Ins"
        if i < len(voices["Vocal"]):
            voices["Vocal"][i] = new_v
        else:
            voices["Vocal"].append(new_v)
        if i < len(voices["Ins"]):
            voices["Ins"][i] = new_i
        else:
            voices["Ins"].append(new_i)
        moved += 1

    parts = [f"moved Vocal pitched notes into Ins on {moved} bar(s); Vocal is rest-only"]
    extra = []
    if chorded:
        extra.append(f"{chorded} aligned span(s) combined into chord(s)")
    if preferred:
        extra.append(f"{preferred} misaligned span(s) kept the Vocal melody")
    if dropped_weak:
        extra.append(
            f"dropped weak Ins notes (1/{n_passes} votes) under the Vocal on bar(s) {_bar_ranges(dropped_weak)}"
        )
    if extra:
        parts.append("; ".join(extra))
    return [". ".join(parts) + ". Quoted chord symbols stayed on Vocal"]


def _prepend_replacing_leading_rests(bar: Bar, hitch_tokens: list[Token], consume: Fraction) -> None:
    """Put hitch tokens at the start of a bar in place of its leading rests (consume = how much rest to remove)."""
    remaining = consume
    rest: list[Token] = []
    started = False
    for t in bar.tokens:
        if not started and t.kind == "rest" and remaining > 0:
            if t.duration <= remaining:
                remaining -= t.duration
                continue
            nt = _copy_token(t)
            _set_token_duration(nt, t.duration - remaining)
            remaining = Fraction(0)
            rest.append(nt)
            started = True
            continue
        if t.kind == "note":
            started = True
        rest.append(_copy_token(t))
    prefix = [_copy_token(t) for t in hitch_tokens if t.kind not in ("ws", "barline")]
    # Hitch ties into a next bar that we folded into: if the last hitch note
    # is tied and the first remaining note is the same pitch, drop the hitch
    # tie (the continuation note is already in `rest`).
    bar.tokens = prefix + rest
    cleanup_ties(bar)
    merge_consecutive_rests(bar)
    bar.raw = bar.render()


def _append_replacing_trailing_rests(bar: Bar, hitch_tokens: list[Token], consume: Fraction) -> None:
    """Put hitch tokens at the end of a bar in place of its trailing rests."""
    remaining = consume
    kept: list[Token] = []
    # Drop trailing rests totaling `consume` first (walk back), then append hitch.
    tmp = [_copy_token(t) for t in bar.tokens]
    i = len(tmp) - 1
    while i >= 0 and remaining > 0:
        t = tmp[i]
        if t.kind == "rest":
            if t.duration <= remaining:
                remaining -= t.duration
                tmp[i] = None  # type: ignore
                i -= 1
                continue
            _set_token_duration(t, t.duration - remaining)
            remaining = Fraction(0)
            break
        if t.kind == "note":
            break
        i -= 1
    kept = [t for t in tmp if t is not None]
    suffix = [_copy_token(t) for t in hitch_tokens if t.kind not in ("ws", "barline")]
    bar.tokens = kept + suffix
    cleanup_ties(bar)
    merge_consecutive_rests(bar)
    bar.raw = bar.render()


def _fold_hitch_into_neighbor(
    hitch: Optional[Bar], nxt: Optional[Bar], prv: Optional[Bar]
) -> str:
    """Fold or drop a non-dominant-meter hitch bar. Mutates nxt/prv."""
    if hitch is None or hitch.is_empty():
        return "dropped empty hitch"
    if hitch.is_rest_only():
        # Rest-only (chords allowed). Drop. If it carries chords and the next
        # bar has none at the start, copy the chord symbols onto the next bar.
        if hitch.has_chords() and nxt is not None and not _has_opening_chord(nxt):
            chords = [_copy_token(t) for t in hitch.tokens if t.kind == "quote"]
            if chords:
                nxt.tokens = chords + [_copy_token(t) for t in nxt.tokens]
                nxt.raw = nxt.render()
                return "dropped rest hitch; copied chords onto next bar"
        return "dropped rest hitch"
    last = _last_note(hitch)
    first_next = _first_note(nxt)
    if (
        nxt is not None
        and _note_is_tied(last, hitch)
        and first_next is not None
        and last is not None
        and last.pitch == first_next.pitch
    ):
        # The hitch note is a short continuation that already lives at the
        # start of the next bar. Drop the hitch; keep the next bar as-is.
        return "dropped hitch (tied note continues in the next bar)"
    consume = hitch.duration()
    hitch_tokens = [t for t in hitch.tokens if t.kind not in ("ws", "barline")]
    if nxt is not None and _leading_rest_units(nxt) >= consume:
        _prepend_replacing_leading_rests(nxt, hitch_tokens, consume)
        return "folded hitch into next bar (replaced leading rests)"
    if prv is not None and _trailing_rest_units(prv) >= consume:
        _append_replacing_trailing_rests(prv, hitch_tokens, consume)
        return "folded hitch into previous bar (replaced trailing rests)"
    if prv is not None:
        _strip_trailing_tie(prv)
        return "dropped hitch notes (could not fold); stripped dangling tie on previous bar"
    return "dropped hitch notes (could not fold)"


def real_hitch_candidates(tune: Tune, dominant_meter: tuple[int, int]) -> dict[int, dict]:
    """Odd-meter slots that look like real music (v2.1.0).

    A slot whose meter differs from the main meter is a candidate when some
    voice has notes and the slot is at least half a main-meter bar long but
    shorter than a full one (a 3/4 lead-in inside 4/4; never an M:1/4 sliver).
    Returns {slot index: {"meter", "bars": {voice: Bar}, "full": bool}}.
    """
    names = list(tune.voice_order) or [DEFAULT_VOICE]
    n = max((len(tune.voices.get(v, [])) for v in names), default=0)
    out: dict[int, dict] = {}
    # v0.13.7 (item 4b): a short bar that is ALL rest (Rosanna's 2-beat rest bar after each chorus) can be
    # real too. It must sit after the first note of the song (never intro silence), exactly fill its own
    # meter and be at least half a main bar long; consensus_real_hitches then needs most passes to show a
    # rest bar of the same meter at about the same point in the song.
    first_note = next((i for i in range(n) if any(
        i < len(tune.voices.get(v, [])) and not tune.voices[v][i].is_rest_only()
        and not tune.voices[v][i].is_empty() for v in names)), n)
    pos = Fraction(0)
    for i in range(n):
        slot = {v: tune.voices.get(v, [])[i] for v in names if i < len(tune.voices.get(v, []))}
        here = pos
        L = next((b.length for b in slot.values() if b.length), None) or tune.length()
        dur = max((b.duration() for b in slot.values()), default=Fraction(0))
        try:
            pos += dur * Fraction(L[0], L[1]) if L else Fraction(0)
        except (TypeError, ZeroDivisionError):
            pass
        odd_m = next((b.meter for b in slot.values() if b.meter and b.meter != dominant_meter), None)
        if odd_m is None:
            continue
        rest_only = not any(not b.is_rest_only() and not b.is_empty() for b in slot.values())
        if rest_only and i <= first_note:
            continue
        exp = expected_bar_units(dominant_meter, L)
        own = expected_bar_units(odd_m, L)
        if exp is None:
            continue
        if exp / 2 <= dur < exp:
            full = own is not None and dur == own
            if rest_only and not full:
                continue
            out[i] = {"meter": odd_m, "bars": slot, "full": full, "rest": rest_only, "pos": here}
    return out


def consensus_real_hitches(tunes: list[Tune], dominant_meter: tuple[int, int],
                           near: float = 0.8) -> list[set[int]]:
    """Per pass, the odd-meter slots to pad instead of drop (v2.1.0).

    SheetSage2 also writes odd bars as timing glitches in single passes; only
    an odd bar that a majority of passes wrote (same meter, similar notes) is
    treated as real music. With a single pass, a candidate that exactly fills
    its own meter counts as real.
    """
    cands = [real_hitch_candidates(t, dominant_meter) for t in tunes]
    n = len(tunes)
    if n == 1:
        return [{i for i, c in cands[0].items() if c["full"]}]
    need = n // 2 + 1
    out: list[set[int]] = []
    for p, cp in enumerate(cands):
        keep: set[int] = set()
        for i, c in cp.items():
            votes = 1
            for q, cq in enumerate(cands):
                if q == p:
                    continue
                for c2 in cq.values():
                    if c2["meter"] != c["meter"]:
                        continue
                    if c.get("rest"):
                        # v0.13.7 (item 4b): a rest-only short bar counts as shown by another pass when that
                        # pass has a rest-only bar of the same meter at about the same point in the song.
                        if c2.get("rest") and _near_song_pos(c.get("pos"), c2.get("pos"), dominant_meter):
                            votes += 1
                            break
                        continue
                    sims = [bar_similarity(c["bars"][v], c2["bars"].get(v)) for v in c["bars"]
                            if not c["bars"][v].is_rest_only()]
                    if sims and min(sims) >= near:
                        votes += 1
                        break
            if votes >= need:
                keep.add(i)
        out.append(keep)
    return out


REST_SHORT_BAR_POS_TOL_BARS = 1      # v0.13.7: rest-only short bars match across passes within 1 main bar ...
REST_SHORT_BAR_POS_TOL_SHARE = 0.02  # ... plus 2% of the song position (small tempo differences between passes)


def _near_song_pos(a, b, meter) -> bool:
    """True when two song positions (in whole notes) are within the rest-short-bar tolerance (v0.13.7)."""
    if a is None or b is None:
        return False
    try:
        bar = Fraction(meter[0], meter[1]) if meter else Fraction(1)
    except (TypeError, ZeroDivisionError):
        bar = Fraction(1)
    tol = bar * REST_SHORT_BAR_POS_TOL_BARS + Fraction(max(a, b)) * Fraction(REST_SHORT_BAR_POS_TOL_SHARE).limit_denominator(1000)
    return abs(Fraction(a) - Fraction(b)) <= tol


def strip_meter_hitches(tune: Tune, dominant_meter: tuple[int, int],
                        pad_slots: Optional[set[int]] = None) -> list[str]:
    """Remove non-dominant-meter bars (e.g. inserted M:1/4) from all voices together.

    If a hitch bar contains real notes, try to fold them into a neighboring
    bar (replace leading/trailing rests, or drop a hitch that only carries a
    tie-continuation already present in the next bar).
    """
    actions: list[str] = []
    names = list(tune.voice_order) or [DEFAULT_VOICE]
    n = max((len(tune.voices.get(v, [])) for v in names), default=len(tune.bars))
    hitch_indices = []
    for i in range(n):
        is_hitch = False
        for v in names:
            bars = tune.voices.get(v, [])
            if i < len(bars) and bars[i].meter and bars[i].meter != dominant_meter:
                is_hitch = True
                break
        if is_hitch:
            hitch_indices.append(i)
    # v2.1.0: a meter switch that wraps a *real* bar (notes, and at least half
    # a main-meter bar long, e.g. a 3/4 lead-in inside 4/4) is padded with
    # rests to a full bar instead of being dropped. Short slivers (M:1/4)
    # keep the old fold-or-drop handling.
    real_hitches: set[int] = {i for i in (pad_slots or set()) if i in hitch_indices}
    for i in sorted(real_hitches):
        odd_m = None
        for v in names:
            bars = tune.voices.get(v, [])
            if i >= len(bars):
                continue
            b = bars[i]
            odd_m = odd_m or b.meter
            L = b.length or tune.length()
            exp = expected_bar_units(dominant_meter, L)
            before = b.duration()
            b.tokens = [t for t in b.tokens if t.kind != "multibar_rest"]
            if before == 0 or not any(t.kind in ("note", "rest") for t in b.tokens):
                b.tokens = [_make_rest_token(exp)]
            else:
                pad_trim_bar(b, exp)
            merge_consecutive_rests(b)
            b.meter = dominant_meter
            b.odd_meter = odd_m or b.meter  # v2.2.0: remembered for inline_odd_meters
            b.raw = b.render()
        missing = None
        try:
            L0 = tune.length()
            missing = (expected_bar_units(dominant_meter, L0) or Fraction(0)) - (
                expected_bar_units(odd_m, L0) or Fraction(0)) if odd_m else None
        except Exception:  # noqa: BLE001
            missing = None
        actions.append(
            f"pass {_pn(tune.pass_index)} bar {i + 1}: padded M:{format_meter(odd_m) if odd_m else '?'} bar with "
            f"{'only rests' if _slot_rest_only(tune, names, i) else 'notes'} to a full M:{format_meter(dominant_meter)} bar"
            + (f" (+{format_duration(missing) or '1'} L rest)" if missing else "")
            + " instead of dropping it"
        )
    hitch_indices = [i for i in hitch_indices if i not in real_hitches]
    # Process from the end so neighbor indices stay valid after later deletions.
    for i in reversed(hitch_indices):
        for v in names:
            bars = tune.voices.get(v, [])
            hitch = bars[i] if i < len(bars) else None
            nxt = bars[i + 1] if i + 1 < len(bars) else None
            prv = bars[i - 1] if i - 1 >= 0 else None
            action = _fold_hitch_into_neighbor(hitch, nxt, prv)
            actions.append(f"pass {_pn(tune.pass_index)} {v} bar {i + 1}: {action}")
        for v in names:
            bars = tune.voices.get(v, [])
            if i < len(bars):
                del bars[i]
    if hitch_indices:
        # Refresh primary bars list and source indices.
        if tune.voice_order:
            tune.bars = list(tune.voices.get(tune.voice_order[0], []))
        for v, bars in tune.voices.items():
            for j, b in enumerate(bars):
                b.source_index = j
    return actions


def _slot_rest_only(tune: Tune, names: list, i: int) -> bool:
    """True when no voice has a note in slot i (v0.13.7)."""
    return not any(i < len(tune.voices.get(v, [])) and not tune.voices[v][i].is_rest_only()
                   and not tune.voices[v][i].is_empty() for v in names)


def equalize_voice_lengths(
    voices: dict[str, list[Bar]],
    voice_order: list[str],
    meter,
    length,
    expected: Fraction,
) -> None:
    """Make every voice the same number of bars by padding the shorter ones with full-bar rests."""
    n = max((len(voices.get(v, [])) for v in voice_order), default=0)
    for v in voice_order:
        voices.setdefault(v, [])
        while len(voices[v]) < n:
            voices[v].append(
                _make_full_rest_bar(expected, meter, length, -1, len(voices[v]), v, None)
            )


def collapse_pair_rest_runs(
    voices: dict[str, list[Bar]],
    voice_order: list[str],
    max_rest_bars: int,
) -> int:
    """Collapse runs of slots where EVERY voice is a collapsible rest (no chords)."""
    if max_rest_bars < 0 or not voice_order:
        return 0
    n = max((len(voices.get(v, [])) for v in voice_order), default=0)
    keep: list[bool] = []
    run = 0
    removed = 0
    for i in range(n):
        collapsible = True
        for v in voice_order:
            bars = voices.get(v, [])
            b = bars[i] if i < len(bars) else None
            if b is None or not b.is_collapsible_rest():
                collapsible = False
                break
        if collapsible:
            run += 1
            if run <= max_rest_bars:
                keep.append(True)
            else:
                keep.append(False)
                removed += 1
        else:
            run = 0
            keep.append(True)
    if removed:
        for v in voice_order:
            voices[v] = [b for b, k in zip(voices[v], keep) if k]
    return removed


def postprocess_bar(
    src: Bar,
    expected: Fraction,
    max_internal: Fraction,
    dominant_meter,
    dominant_length,
) -> tuple[Bar, list[str]]:
    """Post-process one chosen bar: fit it to the expected length, shorten over-long rests, report what changed; returns (bar, notes)."""
    bar = copy_bar(src, meter=dominant_meter, length=dominant_length)
    notes: list[str] = []
    cleanup_ties(bar)
    merge_consecutive_rests(bar)
    if trim_internal_rests(bar, max_internal):
        notes.append("trimmed long internal rest(s)")
    action = pad_trim_bar(bar, expected)
    if action:
        notes.append(action)
    merge_consecutive_rests(bar)
    cleanup_ties(bar)
    bar.raw = bar.render()
    return bar, notes


def collect_voice_names(tunes: list[Tune]) -> list[str]:
    """Voice names found across all tunes, in a stable order (official Vocal/Ins first)."""
    names: list[str] = []
    any_official = any(
        n in (t.voices or {}) for t in tunes for n in OFFICIAL_VOICES
    )
    for official in OFFICIAL_VOICES:
        if any(official in (t.voices or {}) for t in tunes):
            names.append(official)
    for t in tunes:
        for n in t.voice_order or []:
            mapped = "Vocal" if (any_official and n in (DEFAULT_VOICE, "Melody", "default")) else n
            if mapped not in names:
                names.append(mapped)
    if not names:
        names = [DEFAULT_VOICE]
    return names


def tune_voice_bars(tune: Tune, names: list[str]) -> dict[str, list[Bar]]:
    """Return bars for each requested voice, mapping Melody -> Vocal when needed."""
    out: dict[str, list[Bar]] = {}
    for n in names:
        if n in tune.voices:
            out[n] = list(tune.voices[n])
        elif n == "Vocal" and DEFAULT_VOICE in tune.voices:
            out[n] = list(tune.voices[DEFAULT_VOICE])
        else:
            out[n] = []
    return out


def build_pairs(voices: dict[str, list[Bar]], names: list[str]) -> list[dict]:
    """Pair up the voices' bars into aligned slots (one dict per bar position)."""
    n = max((len(voices.get(v, [])) for v in names), default=0)
    pairs = []
    for i in range(n):
        slot = {}
        for v in names:
            bars = voices.get(v, [])
            slot[v] = bars[i] if i < len(bars) else None
        pairs.append(slot)
    return pairs


def pair_similarity(a: dict, b: dict, names: list[str]) -> float:
    """Similarity (0-1) of two slots, averaged over the named voices."""
    sims: list[float] = []
    for v in names:
        ba, bb = a.get(v), b.get(v)
        if ba is None and bb is None:
            continue
        sims.append(bar_similarity(ba, bb))
    return sum(sims) / len(sims) if sims else 1.0


def pair_is_collapsible(slot: dict) -> bool:
    """True if a slot is all-rest/empty and may be merged away."""
    bars = [b for b in slot.values()]
    if not bars:
        return True
    return all(b is None or b.is_collapsible_rest() for b in bars)


def pair_has_notes(slot: dict) -> bool:
    """True if a slot has notes in any voice."""
    return any(b is not None and not b.is_rest_only() for b in slot.values())


def minority_keep_min(
    n_passes: int,
    minimum: int = 0,
    threshold: Optional[float] = None,
) -> int:
    """Slots present in fewer than this many passes are dropped.

    Default is ``ceil(n_passes / 2)`` (a majority must have the slot).
    ``minimum`` (if >= 1) is an absolute override. ``threshold`` (if 0 < t <= 1)
    uses ``ceil(n_passes * threshold)``.
    """
    n = max(1, int(n_passes))
    if minimum is not None and int(minimum) > 0:
        return min(n, max(1, int(minimum)))
    if threshold is not None and float(threshold) > 0:
        return min(n, max(1, math.ceil(n * float(threshold))))
    return min(n, max(1, math.ceil(n / 2.0)))


def cheap_bar_similarity(a, b) -> float:
    """Fast [0,1] similarity for structure-aware windows (no nested NW)."""
    if a is None and b is None:
        return 1.0
    if a is None or b is None:
        return 0.0
    if isinstance(a, dict) or isinstance(b, dict):
        da = a if isinstance(a, dict) else {"_": a}
        db = b if isinstance(b, dict) else {"_": b}
        names = [n for n in ("Ins", "Vocal") if n in da or n in db]
        if not names:
            names = list({*da, *db})
        sims = [cheap_bar_similarity(da.get(n), db.get(n)) for n in names]
        return sum(sims) / len(sims) if sims else 0.0
    ka, kb = a.event_key(), b.event_key()
    if ka == kb:
        return 1.0
    if not ka and not kb:
        return 1.0
    if not ka or not kb:
        return 0.0
    pa = [p for p, _ in ka if p not in ("z", "x")]
    pb = [p for p, _ in kb if p not in ("z", "x")]
    sa, sb = set(pa), set(pb)
    if not sa and not sb:
        return 0.8
    if not sa or not sb:
        return 0.0
    jacc = len(sa & sb) / len(sa | sb)
    n = min(len(ka), len(kb))
    match = sum(1 for i in range(n) if ka[i][0] == kb[i][0]) / max(len(ka), len(kb))
    return 0.5 * jacc + 0.5 * match


def _slot_or_bar_similarity(a, b, names: Optional[list[str]] = None) -> float:
    """Similarity of two entries that may be slots or bars."""
    return cheap_bar_similarity(a, b)


def phrase_shuffle_similarity(
    win_a: list,
    win_b: list,
    names: Optional[list[str]] = None,
) -> float:
    """Best similarity of two equal-length windows, in order or shuffled."""
    if not win_a or not win_b or len(win_a) != len(win_b):
        return 0.0
    n = len(win_a)
    ordered = sum(_slot_or_bar_similarity(win_a[i], win_b[i], names) for i in range(n)) / n
    # Greedy assignment (order-insensitive). Full permutation search is too
    # expensive inside Needleman-Wunsch; greedy + in-order is enough to
    # recognise a shuffled chorus line.
    used = [False] * n
    greedy = 0.0
    for i in range(n):
        best_j, best = -1, -1.0
        for j in range(n):
            if used[j]:
                continue
            s = _slot_or_bar_similarity(win_a[i], win_b[j], names)
            if s > best:
                best, best_j = s, j
        if best_j >= 0:
            used[best_j] = True
            greedy += best
    greedy /= n
    return max(ordered, greedy)


def _choose_reference(tunes: list["Tune"], scores: list[float]) -> int:
    """Cleanest pass whose bar count is close to the median (4-bar-grid prior)."""
    n = len(tunes)
    if n == 1:
        return 0
    counts = [t.pair_count() for t in tunes]
    median = sorted(counts)[n // 2]
    near = [i for i in range(n) if abs(counts[i] - median) <= 2]
    pool = near or list(range(n))
    return max(pool, key=lambda i: (scores[i], -abs(counts[i] - median), -i))


def _make_window_sim(ref, seq, names: Optional[list[str]] = None):
    """Build a window_sim(i, j, k, kind) for structure-aware NW.

    i, j are the start indices in ref/query for the *current* cursor
    (the number of bars already consumed, i.e. the H-matrix indices).
    """

    def _win(seq_, start, k):
        """Local helper: k items of seq_ starting at start, or None when the window runs outside the sequence."""
        if start < 0 or start + k > len(seq_):
            return None
        return seq_[start : start + k]

    cache: dict[tuple, float] = {}

    def window_sim(i: int, j: int, k: int, kind: str) -> float:
        """Local helper: similarity of the k-bar windows starting at i and j for the given kind of comparison."""
        key = (kind, i, j, k)
        if key in cache:
            return cache[key]
        if kind == "q_vs_ref":
            a, b = _win(seq, j, k), _win(ref, i, k)
        elif kind == "q_vs_prev_ref":
            a = _win(seq, j, k)
            # Prefer the immediately preceding k-bar (or 4-bar) phrase.
            prev_start = i - k
            if prev_start < 0:
                prev_start = i - 4 if i >= 4 else 0
            b = _win(ref, prev_start, k)
            if b is None and i > 0:
                b = _win(ref, max(0, i - k), min(k, i))
        elif kind == "ref_vs_prev_ref":
            a = _win(ref, i, k)
            prev_start = i - k
            if prev_start < 0:
                prev_start = i - 4 if i >= 4 else 0
            b = _win(ref, prev_start, k)
        else:
            cache[key] = 0.0
            return 0.0
        if not a or not b or len(a) != len(b):
            cache[key] = 0.0
            return 0.0
        val = phrase_shuffle_similarity(a, b, names)
        cache[key] = val
        return val

    return window_sim



def tighten_phrase_insertions(
    path: list[tuple[Optional[int], Optional[int]]],
    ref,
    seq,
    names: Optional[list[str]] = None,
    phrase: int = 4,
    shuffle_thresh: float = 0.70,
    keep_thresh: float = 0.85,
) -> list[tuple[Optional[int], Optional[int]]]:
    """Rewrite a standard NW path so a shifted duplicate phrase becomes gaps.

    Conservative: only peel k = 2, 3, or 4 query (or ref) bars off a
    run of diagonals when those bars are a shuffled/near variant of the
    previous phrase *and* the following window matches the current
    reference window better. A window both sequences share is left alone.
    This is O(n) and uses cheap (non-NW) window similarity.
    """
    if not path:
        return path
    out: list[tuple[Optional[int], Optional[int]]] = []
    idx = 0
    n_ref, n_seq = len(ref), len(seq)

    def win(seq_, start, k):
        """Local helper: window of k items from seq_ (clamped at the ends)."""
        if start is None or start < 0 or start + k > len(seq_):
            return None
        return seq_[start : start + k]

    while idx < len(path):
        r, q = path[idx]
        peeled = False
        if r is not None and q is not None:
            for k in (4, 3, 2):
                # Query insertion: next k query bars look like the previous
                # ref phrase, and q[k:] matches the current ref better.
                q_dup = win(seq, q, k)
                prev = win(ref, r - k, k) or win(ref, r - phrase, k)
                ahead_q = win(seq, q + k, min(phrase, n_seq - (q + k)))
                ahead_r = win(ref, r, min(phrase, n_ref - r))
                cur_q = win(seq, q, min(phrase, n_seq - q))
                cur_r = win(ref, r, min(phrase, n_ref - r))
                if q_dup and prev and ahead_q and ahead_r and len(ahead_q) == len(ahead_r):
                    dup_sim = phrase_shuffle_similarity(q_dup, prev, names)
                    # Don't peel a phrase the query also shares with this ref window.
                    shared = phrase_shuffle_similarity(q_dup, win(ref, r, k) or [], names)
                    if dup_sim >= shuffle_thresh and shared < keep_thresh:
                        ahead_sim = phrase_shuffle_similarity(ahead_q, ahead_r, names)
                        cur_sim = phrase_shuffle_similarity(cur_q, cur_r, names) if cur_q and cur_r and len(cur_q) == len(cur_r) else 0.0
                        if ahead_sim >= cur_sim + 0.05:
                            for j in range(k):
                                out.append((None, q + j))
                            # Skip any path entries that consumed those query bars
                            # (and any ref they were wrongly paired with — those
                            # ref indices will be re-emitted by later path items
                            # or by continuing from the same r).
                            # Drop the next path items that use q .. q+k-1; keep
                            # this (r, ?) to be retried with q+k by not
                            # advancing past this idx... we emit insertions
                            # then re-process (r, q+k) if present later.
                            consumed = 0
                            jdx = idx
                            while jdx < len(path) and consumed < k:
                                rr, qq = path[jdx]
                                if qq is not None and q <= qq < q + k:
                                    consumed += 1
                                    jdx += 1
                                else:
                                    break
                            idx = jdx
                            peeled = True
                            break
                if peeled:
                    break
                # Ref extra: next k ref bars look like the previous phrase
                # and the query's upcoming window matches ref[r+k:] better.
                r_dup = win(ref, r, k)
                prev_r = win(ref, r - k, k) or win(ref, r - phrase, k)
                ahead_r2 = win(ref, r + k, min(phrase, n_ref - (r + k)))
                ahead_q2 = win(seq, q, min(phrase, n_seq - q))
                if r_dup and prev_r and ahead_r2 and ahead_q2 and len(ahead_r2) == len(ahead_q2):
                    dup_sim = phrase_shuffle_similarity(r_dup, prev_r, names)
                    shared = phrase_shuffle_similarity(r_dup, win(seq, q, k) or [], names)
                    if dup_sim >= shuffle_thresh and shared < keep_thresh:
                        ahead_sim = phrase_shuffle_similarity(ahead_q2, ahead_r2, names)
                        cur_sim = phrase_shuffle_similarity(ahead_q2, r_dup, names) if len(ahead_q2) == len(r_dup) else 0.0
                        if ahead_sim >= cur_sim + 0.05:
                            for i in range(k):
                                out.append((r + i, None))
                            consumed = 0
                            jdx = idx
                            while jdx < len(path) and consumed < k:
                                rr, qq = path[jdx]
                                if rr is not None and r <= rr < r + k:
                                    consumed += 1
                                    jdx += 1
                                else:
                                    break
                            idx = jdx
                            peeled = True
                            break
        if peeled:
            continue
        out.append((r, q))
        idx += 1
    return out


def align_all_sequences(
    sequences: list[list],
    ref_index: int,
    item_score,
    structure_aware: bool = True,
    voice_names: Optional[list[str]] = None,
) -> list[list]:
    """Center-star alignment of N sequences. item_score(a, b) -> [-1, 1]."""
    n_passes = len(sequences)
    ref = sequences[ref_index]
    alignments: list[list] = []
    for pi, seq in enumerate(sequences):
        if pi == ref_index:
            alignments.append([(i, i) for i in range(len(ref))])
            continue

        def score_fn(i: int, j: int, _r=ref, _s=seq) -> float:
            """Local helper: pairwise score used by the structure-aware aligner."""
            return item_score(_r[i], _s[j])

        path = needleman_wunsch_align(len(ref), len(seq), score_fn)
        if structure_aware and len(ref) != len(seq):
            path = tighten_phrase_insertions(path, ref, seq, voice_names)
        alignments.append(path)

    buckets: list[dict] = []
    for pi, path in enumerate(alignments):
        bkt: dict = defaultdict(list)
        if pi == ref_index:
            buckets.append(bkt)
            continue
        prev_ref = -1
        for r, p in path:
            if r is None and p is not None:
                bkt[prev_ref + 1].append(p)
            elif r is not None:
                prev_ref = r
        buckets.append(bkt)

    columns: list[list] = []
    n_ref = len(ref)
    for boundary in range(n_ref + 1):
        max_ins = 0
        for pi in range(n_passes):
            max_ins = max(max_ins, len(buckets[pi].get(boundary, [])))
        for k in range(max_ins):
            col = [None] * n_passes
            for pi in range(n_passes):
                ins = buckets[pi].get(boundary, [])
                if k < len(ins):
                    col[pi] = sequences[pi][ins[k]]
            columns.append(col)
        if boundary < n_ref:
            col = [None] * n_passes
            col[ref_index] = ref[boundary]
            for pi in range(n_passes):
                if pi == ref_index:
                    continue
                for r, p in alignments[pi]:
                    if r == boundary and p is not None:
                        col[pi] = sequences[pi][p]
                        break
            columns.append(col)
    return columns


def render_header(
    tune: Tune,
    dominant_meter: tuple[int, int],
    dominant_length: tuple[int, int],
    voice_names: Optional[list[str]] = None,
) -> str:
    """Render the output ABC header (X:, T:, M:, L:, Q:, V: lines, K:) from the chosen tune and dominant settings."""
    lines: list[str] = []
    seen_m = False
    seen_l = False
    has_any = bool(tune.header)
    multi = bool(voice_names and any(v in OFFICIAL_VOICES for v in voice_names)) or tune.multi_voice
    if not has_any:
        lines = [
            "X:1",
            "T:Cleaned ABC",
            f"M:{format_meter(dominant_meter)}",
            f"L:{format_length(dominant_length)}",
        ]
        if multi:
            for vid in (voice_names or OFFICIAL_VOICES):
                if vid in OFFICIAL_VOICE_DEFS:
                    lines.append(f"V: {OFFICIAL_VOICE_DEFS[vid]}")
        lines.append("K:C")
        return "\n".join(lines)

    wrote_k = False
    emitted_v = False

    def emit_voice_defs() -> None:
        """Local helper: write the V: definition lines."""
        nonlocal emitted_v
        if emitted_v or not multi:
            return
        defs = {vid: val for vid, val in (tune.voice_defs or [])}
        names = [v for v in (voice_names or list(OFFICIAL_VOICES)) if v in OFFICIAL_VOICES or v in defs]
        if not names:
            names = list(OFFICIAL_VOICES)
        for vid in names:
            val = defs.get(vid) or OFFICIAL_VOICE_DEFS.get(vid) or vid
            lines.append(f"V: {val}")
        emitted_v = True

    for name, value in tune.header:
        if name == "M":
            lines.append(f"M:{format_meter(dominant_meter)}")
            seen_m = True
            continue
        if name == "L":
            lines.append(f"L:{format_length(dominant_length)}")
            seen_l = True
            continue
        if name == "V":
            # Voice defs are re-emitted in official order just before K:.
            continue
        if name == "K":
            if not seen_m:
                lines.append(f"M:{format_meter(dominant_meter)}")
                seen_m = True
            if not seen_l:
                lines.append(f"L:{format_length(dominant_length)}")
                seen_l = True
            emit_voice_defs()
            lines.append(f"K:{value}")
            wrote_k = True
            continue
        # X, T, Q, C, etc.  Keep a space after V-like fields only; others as "N:value".
        if name in ("T", "Q", "C", "X", "Z"):
            lines.append(f"{name}:{value}")
        else:
            lines.append(f"{name}:{value}")
    if not wrote_k:
        if not seen_m:
            lines.append(f"M:{format_meter(dominant_meter)}")
        if not seen_l:
            lines.append(f"L:{format_length(dominant_length)}")
        emit_voice_defs()
        lines.append("K:C")
    return "\n".join(lines)


def _norm_key(k: Optional[str]) -> Optional[str]:
    """Normalise a key string to a canonical form, or None."""
    k = (k or "").strip()
    return k or None


def _slot_has_notes(voices: dict[str, list[Bar]], names: list[str], i: int) -> bool:
    """True if the voted slot i has notes in any voice."""
    for v in names:
        bars = voices.get(v, [])
        if i < len(bars) and bars[i] is not None and _bar_has_notes(bars[i]):
            return True
    return False


def prune_silent_key_changes(
    keys: list[Optional[str]],
    voices: dict[str, list[Bar]],
    names: list[str],
    start_key: Optional[str],
) -> list[Optional[str]]:
    """Drop key changes that no note ever plays in (v2.1.0).

    SheetSage2 sometimes ends a song with ``"Bb"z4[K:Em]z12|``: a revert to
    the opening key on a final rest bar. A key change whose stretch (up to
    the next change) has no notes in any voice is junk; those slots keep the
    previous key.
    """
    out = list(keys)
    changed = True
    while changed:
        changed = False
        prev = start_key
        i = 0
        n = len(out)
        while i < n:
            k = out[i] or prev
            if prev is not None and k != prev:
                j = i
                while j < n and (out[j] or k) == k:
                    j += 1
                if not any(_slot_has_notes(voices, names, x) for x in range(i, j)):
                    for x in range(i, j):
                        out[x] = prev
                    changed = True
                    i = j
                    continue
            prev = k
            i += 1
    return out


def compute_slot_keys(
    voices: dict[str, list[Bar]],
    names: list[str],
    start_key: Optional[str] = None,
    votes: Optional[list[Optional[Counter]]] = None,
) -> list[Optional[str]]:
    """Key in effect at the start of each slot (v2.1.0).

    Uses ``votes[i]`` (a Counter of keys over all passes and voices) when
    given, else the majority of the slot's bar keys; unknown slots inherit
    the previous slot's key. Silent key changes are pruned.
    """
    n = max((len(voices.get(v, [])) for v in names), default=0)
    if start_key is None:
        for i in range(n):
            for v in names:
                bars = voices.get(v, [])
                if i < len(bars) and bars[i] is not None and _norm_key(bars[i].key):
                    start_key = _norm_key(bars[i].key)
                    break
            if start_key is not None:
                break
    keys: list[Optional[str]] = []
    prev = start_key
    for i in range(n):
        cnt: Counter = Counter()
        if votes is not None and i < len(votes) and votes[i]:
            cnt = Counter({k: c for k, c in votes[i].items() if _norm_key(k)})
        if not cnt:
            for v in names:
                bars = voices.get(v, [])
                if i < len(bars) and bars[i] is not None and _norm_key(bars[i].key):
                    cnt[_norm_key(bars[i].key)] += 1
        if cnt:
            best = max(cnt.values())
            tied = [k for k, c in cnt.items() if c == best]
            k = prev if prev in tied else sorted(tied)[0]
        else:
            k = prev
        keys.append(k)
        prev = k
    return prune_silent_key_changes(keys, voices, names, start_key)


def key_change_list(keys: list[Optional[str]], start_key: Optional[str]) -> list[tuple[int, str]]:
    """[(0-based slot, new key)] wherever the slot key differs from the previous one."""
    out = []
    prev = start_key
    for i, k in enumerate(keys):
        if k and prev and k != prev:
            out.append((i, k))
        if k:
            prev = k
    return out


def apply_slot_keys(voices: dict[str, list[Bar]], names: list[str], keys: list[Optional[str]]) -> None:
    """Write the slot keys back onto every voice's bars (so later re-renders keep them)."""
    for v in names:
        for i, b in enumerate(voices.get(v, [])):
            if b is not None and i < len(keys) and keys[i]:
                b.key = keys[i]


def inline_meter_changes(voices: dict[str, list[Bar]], names: list[str]) -> dict[int, tuple[int, int]]:
    """{slot: meter} where an inline ``[M:..]`` must be written (v2.2.0, inline_odd_meters).

    Bars marked ``inline_meter`` get their own meter; the bar after such a run
    switches back to the main meter. Empty when no bar is marked (output as before).
    """
    n = max((len(voices.get(v, [])) for v in names), default=0)
    ms: list[Optional[tuple[int, int]]] = []
    for i in range(n):
        m = None
        for v in names:
            bars = voices.get(v, [])
            if i < len(bars) and bars[i] is not None and bars[i].inline_meter:
                m = bars[i].inline_meter
                break
        ms.append(m)
    if not any(ms):
        return {}
    base = None
    for i in range(n):
        if ms[i] is None:
            for v in names:
                bars = voices.get(v, [])
                if i < len(bars) and bars[i] is not None and bars[i].meter:
                    base = bars[i].meter
                    break
        if base:
            break
    base = base or (4, 4)
    out: dict[int, tuple[int, int]] = {}
    cur = base
    for i, m in enumerate(ms):
        want = m or base
        if want != cur:
            out[i] = want
            cur = want
    return out


def render_body(bars: list[Bar], bars_per_line: int = 4, compact: bool = False,
                slot_keys: Optional[list[Optional[str]]] = None,
                header_key: Optional[str] = None) -> str:
    """Render the voted bars to ABC body text, bars_per_line per line; compact removes spaces."""
    if not bars:
        return ""
    names = ["_"]
    if slot_keys is None:
        slot_keys = compute_slot_keys({"_": bars}, names, _norm_key(header_key))
    prev = _norm_key(header_key) or (slot_keys[0] if slot_keys else None)
    m_changes = inline_meter_changes({"_": bars}, names)
    rendered = []
    for i, b in enumerate(bars):
        text = b.render(compact=compact)
        if not text.strip():
            text = render_rest(b.duration() or Fraction(0)) or "z"
        if i in m_changes:
            text = f"[M:{format_meter(m_changes[i])}]" + ("" if compact else " ") + text
        k = slot_keys[i] if i < len(slot_keys) else None
        if k and prev and k != prev:
            text = f"[K:{k}]" + ("" if compact else " ") + text
        if k:
            prev = k
        rendered.append(text)
    lines = []
    bpl = max(1, bars_per_line)
    for i in range(0, len(rendered), bpl):
        chunk = rendered[i : i + bpl]
        if compact:
            lines.append("".join(c + "|" for c in chunk))
        else:
            lines.append(" | ".join(chunk) + " |")
    return "\n".join(lines)


def render_two_voice_body(
    voices: dict[str, list[Bar]],
    voice_order: list[str],
    bars_per_line: int = 4,
    slot_keys: Optional[list[Optional[str]]] = None,
    header_key: Optional[str] = None,
) -> str:
    """Official two-voice layout.

    v2.1.0: a mid-tune key change is written as an inline ``[K:..]`` at the
    start of the bar where it happens, in every voice (YuE2 honours it), not
    as a ``K:`` line at the next 4-bar group.
    """
    names = [v for v in OFFICIAL_VOICES if v in voice_order] or list(voice_order)
    n = max((len(voices.get(v, [])) for v in names), default=0)
    if n == 0:
        return ""
    if slot_keys is None:
        slot_keys = compute_slot_keys(voices, names, _norm_key(header_key))
    first = next((k for k in slot_keys if k), None)
    start = _norm_key(header_key) or first
    changes = dict(key_change_list(slot_keys, start))
    m_changes = inline_meter_changes(voices, names)
    bpl = max(1, bars_per_line)
    # v0.13.9 (item 8): preserve real SheetSage2 % section markers when present on primary voice.
    primary_bars = voices.get(names[0], [])
    sec_starts: dict[int, str] = {}
    for i in range(min(n, len(primary_bars))):
        s = getattr(primary_bars[i], "section", None) if primary_bars[i] is not None else None
        if s:
            sec_starts[i] = s

    if sec_starts:
        cuts = sorted({0, n} | set(sec_starts.keys()))
        spans = [(sec_starts.get(a), a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    else:
        spans = [(None, 0, n)]

    lines: list[str] = []
    for sec_label, span_s, span_e in spans:
        if sec_label:
            lines.append(f"% {sec_label}")
        for start_i in range(span_s, span_e, bpl):
            end = min(span_e, start_i + bpl)
            for vname in names:
                lines.append(f"V: {vname}")
                chunk = []
                bars = voices.get(vname, [])
                for i in range(start_i, end):
                    if i < len(bars) and bars[i] is not None:
                        text = bars[i].render(compact=True)
                        if not text.strip():
                            text = render_rest(bars[i].duration() or Fraction(0)) or "z"
                    else:
                        text = "z"
                    if i in m_changes:
                        text = f"[M:{format_meter(m_changes[i])}]" + text
                    if i in changes:
                        text = f"[K:{changes[i]}]" + text
                    chunk.append(text)
                lines.append("".join(c + "|" for c in chunk))
    return "\n".join(lines)


def body_has_v_inside_bars(abc: str) -> bool:
    """True if a V: field appears mid-line after a barline (the original bug)."""
    import re
    _, _, body = split_header_body(abc)
    return re.search(r"\|[^|\n]*V\s*:", body) is not None


def body_has_meter_switch(abc: str) -> bool:
    """True if the ABC body switches meter mid-tune (an [M:..] or M: line after the header)."""
    _, _, body = split_header_body(abc)
    # inline [M:...] or line-start M:
    import re

    if re.search(r"\[M:", body):
        return True
    for line in body.splitlines():
        if line.strip().startswith("M:"):
            return True
    return False


def body_has_z(abc: str) -> bool:
    """True if the ABC body uses Z multi-bar rests."""
    _, _, body = split_header_body(abc)
    # Z as multi-bar rest, not a pitch (Z is not a pitch letter in ABC).
    import re

    return re.search(r"(^|[^A-Za-z])Z\d*", body) is not None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class CleanOptions:
    """Bundle of the cleaner's options (documentation / defaults holder)."""
    max_rest_bars: int = 1
    max_internal_rest: Optional[float] = None  # L units; None = half a dominant bar
    bars_per_line: int = 4
    near_threshold: float = 0.92
    drop_minority_rest_insertions: bool = True
    drop_minority_insertions: bool = True
    drop_minority_min: int = 0
    structure_aware: bool = True
    phrase_vote: bool = True
    phrase_len: int = 4
    refill_sparse: bool = True
    copy_ins_to_vocal: bool = False
    vocal_to_ins: bool = False


def too_few_voters_warning(n_voting: int, n_passes: int) -> str:
    """WARNING when leaving out messy passes left fewer than 3 passes to vote (v0.13.4, item 11)."""
    if n_passes >= 5:
        tip = ("try moving the split point a few seconds with split_shift_s, or turn split_mode off, "
               "and keep the run with the better grade")
    else:
        tip = "try the default 5 passes"
    return (f"WARNING: only {n_voting} of {n_passes} passes were left to vote after messy passes were left "
            f"out, so the vote is thin; {tip}.")


def normalize_compatible_meters(tunes: list, dominant_meter: Optional[tuple[int, int]]) -> list[int]:
    """Relabel bars (and the M: header) whose meter has the same bar length as the main meter (v0.13.4).

    SheetSage2 writes a waltz as M:3/4 on some passes and M:6/8 on others. Both bars hold the same
    music, but the hitch / cleanliness code compared labels, so a whole pass looked like one long
    meter hitch, scored cleanliness 0.000 and was rejected. Bars whose meter is compatible
    (meters_compatible) become the main meter. Genuinely different bar lengths (M:3/8 inside 3/4,
    M:1/4 slivers inside 4/4) are not touched. Returns the indexes of the passes that were relabelled.
    """
    if not dominant_meter:
        return []
    changed: list[int] = []
    for ti, tune in enumerate(tunes):
        hit = False
        seen: set = set()
        groups = [list(tune.bars or [])] + [list(bs or []) for bs in (tune.voices or {}).values()]
        for bars in groups:
            for b in bars:
                if id(b) in seen:
                    continue
                seen.add(id(b))
                m = getattr(b, "meter", None)
                if m and tuple(m) != tuple(dominant_meter) and meters_compatible(tuple(m), tuple(dominant_meter)):
                    b.meter = dominant_meter
                    hit = True
        hm = tune.meter()
        if hm and hm != tuple(dominant_meter) and meters_compatible(hm, tuple(dominant_meter)):
            tune.header = [(n, (format_meter(dominant_meter) if n == "M" else v)) for n, v in tune.header]
            hit = True
        if hit:
            changed.append(ti)
    return changed



# ---------------------------------------------------------------------------
# v0.13.5 (items 1 and 2): 2/4 vs 4/4 read at the same tempo
# ---------------------------------------------------------------------------
SAME_TEMPO_TOL = 0.075         # v0.13.6: passes/halves "agree on tempo" within 7.5% (was 3%; WYWH halves read 59 vs 62)
SMALL_TEMPO_NOTE_MIN = 0.015   # v0.13.6: tempos further apart than this get the "small tempo mismatch" report line
ODD_FOLD_MIN_SHARE = 0.2       # a pass whose bars are this often an odd number of beats ...
ODD_FOLD_MIN_BARS = 3          # ... (and at least this many bars) looks like a folded 5/4 or 7/4 song
_M24 = (2, 4)
_M44 = (4, 4)


def canon_2_4_4_4(m) -> Optional[tuple[int, int]]:
    """(2, 4) for 2/4 or 4/8, (4, 4) for 4/4 or 2/2, None for any other meter (v0.13.5)."""
    if not m:
        return None
    try:
        m = (int(m[0]), int(m[1]))
    except (TypeError, ValueError, IndexError):
        return None
    if m[1] <= 0:
        return None
    if Fraction(m[0], m[1]) == Fraction(2, 4):
        return _M24
    if Fraction(m[0], m[1]) == Fraction(4, 4):
        return _M44
    return None


def quarter_bpm(q: Optional[str]) -> Optional[float]:
    """Tempo of a Q: field in quarter notes per minute (Q:1/8=148 -> 74), or None when there is no Q:."""
    if not q:
        return None
    try:
        beat, bpm, assumed = parse_tempo(q)
    except Exception:  # noqa: BLE001
        return None
    if assumed or not bpm or bpm <= 0:
        return None
    return float(bpm) * float(beat) * 4.0


def _busiest_voice_bars(tune: "Tune") -> list:
    """Bars of the voice with the most notes (the plain bar list for a one-voice tune)."""
    best = list(tune.bars or [])
    best_n = -1
    for v in list(tune.voice_order or []) or list(tune.voices or {}):
        bs = (tune.voices or {}).get(v) or []
        n = sum(1 for b in bs for t in b.tokens if t.kind == "note")
        if n > best_n:
            best, best_n = list(bs), n
    return best


def pass_main_meter(tune: "Tune") -> Optional[tuple[int, int]]:
    """The meter that covers the most time in a pass (its busiest voice); falls back to the M: header."""
    hm = tune.meter()
    unit = tune.length() or (1, 8)
    dur: dict = defaultdict(lambda: Fraction(0))
    for b in _busiest_voice_bars(tune):
        m = b.meter or hm
        if m:
            L = b.length or unit
            dur[tuple(m)] += b.duration() * Fraction(L[0], L[1])
    if not dur:
        return hm
    return max(dur.items(), key=lambda kv: (kv[1], kv[0] == _M44))[0]


def odd_fold_evidence(tune: "Tune") -> tuple[int, int]:
    """(odd bars, bars) in a pass: bars whose meter is an odd number of quarter beats (1/4, 3/4, 5/4, 7/4).

    2/4 and 4/4 bars can never add up to 5 or 7 beats, so SheetSage2 can only fold a 5/4 or 7/4 song
    by also writing odd-beat bars (4/4 + 3/4, 2/4 + 3/4, 4/4 + 1/4 ...). A pass full of them is the
    sign of a real odd meter; a stray M:1/4 or M:1/8 sliver is not.
    """
    hm = tune.meter()
    n = odd = 0
    for b in _busiest_voice_bars(tune):
        m = b.meter or hm
        if not m or m[1] <= 0:
            continue
        n += 1
        q = Fraction(m[0], m[1]) * 4
        if q.denominator == 1 and q.numerator % 2 == 1:
            odd += 1
    return odd, n


def odd_fold_passes(tunes: list) -> list[int]:
    """Indexes of the passes that look like a folded 5/4 or 7/4 song (see odd_fold_evidence)."""
    out = []
    for i, t in enumerate(tunes):
        try:
            odd, n = odd_fold_evidence(t)
        except Exception:  # noqa: BLE001
            continue
        if n and odd >= ODD_FOLD_MIN_BARS and odd / n >= ODD_FOLD_MIN_SHARE:
            out.append(i)
    return out


def odd_fold_suspected(tunes: list) -> bool:
    """True when enough passes look folded: 2 or more (1 when there are only 1-2 passes)."""
    hits = odd_fold_passes(tunes)
    need = 2 if len(tunes) >= 3 else 1
    return len(hits) >= need


def _ref_meter_from_abc(reference_abc: Optional[str]) -> Optional[tuple[int, int]]:
    """Main meter of the full-song reference pass, or None."""
    if not (reference_abc or "").strip():
        return None
    try:
        return pass_main_meter(parse_tune(reference_abc))
    except Exception:  # noqa: BLE001
        return None


def plan_same_tempo_meter_fix(tunes: list, reference_meter: Optional[tuple[int, int]] = None,
                              tol: float = SAME_TEMPO_TOL) -> dict:
    """Decide whether some passes read 4/4 and others 2/4 at the same tempo (v0.13.5, item 1).

    Returns {"action": None} when there is nothing to do, {"action": "skipped", "reason": ...} when the
    passes look like a real folded odd meter (then the old odd-meter warning stays), or
    {"action": "convert", "target": meter, "convert": [pass indexes], ...}. The majority (by pass count)
    wins; a tie goes to the full-song reference pass's meter when it is 2/4 or 4/4, otherwise 4/4.
    Only passes whose tempo is within tol of the others take part.
    """
    rows = []
    for i, t in enumerate(tunes):
        c = canon_2_4_4_4(pass_main_meter(t))
        if c:
            rows.append((i, c, quarter_bpm(t.header_value("Q"))))
    if {c for _i, c, _b in rows} != {_M24, _M44}:
        return {"action": None}
    bpms = [b for _i, _c, b in rows if b]
    med = None
    if bpms:
        sb = sorted(bpms)
        med = sb[len(sb) // 2] if len(sb) % 2 else (sb[len(sb) // 2 - 1] + sb[len(sb) // 2]) / 2.0
        same = [r for r in rows if r[2] and abs(r[2] / med - 1.0) <= tol]
    else:
        same = list(rows)
    if {c for _i, c, _b in same} != {_M24, _M44}:
        return {"action": None, "reason": "tempo"}
    if odd_fold_suspected(tunes):
        return {"action": "skipped", "reason": "odd", "passes": odd_fold_passes(tunes)}
    n24 = sum(1 for r in same if r[1] == _M24)
    n44 = sum(1 for r in same if r[1] == _M44)
    tie_rule = None
    if n24 > n44:
        target = _M24
    elif n44 > n24:
        target = _M44
    else:
        rc = canon_2_4_4_4(reference_meter)
        target = rc or _M44
        tie_rule = "reference" if rc else "default"
    convert = [i for i, c, _b in same if c != target]
    keep = [i for i, c, _b in same if c == target]
    sb_same = sorted(b for _i, _c, b in same if b)
    return {"action": "convert", "target": target, "source": _M44 if target == _M24 else _M24,
            "convert": convert, "keep": keep, "bpm": med, "tie_rule": tie_rule,
            "bpm_lo": sb_same[0] if sb_same else None, "bpm_hi": sb_same[-1] if sb_same else None}


def small_tempo_note(lo, hi, how: str) -> str:
    """v0.13.6 (item 1): plain sentence when the tempos that were treated as the same differ a little."""
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return ""
    if lo <= 0 or hi / lo - 1.0 <= SMALL_TEMPO_NOTE_MIN:
        return ""
    return (f" Small tempo mismatch caught: the readings were a little different ({lo:g} and {hi:g} BPM, "
            f"{(hi / lo - 1.0) * 100:.0f}% apart), which is normal; they were treated as the same tempo ({how}).")


def _pad_bar_to(bar: "Bar", units: Fraction) -> "Bar":
    """Copy of a bar with a rest added at the end when it is shorter than units."""
    nb = copy_bar(bar)
    short = units - nb.duration()
    if short > 0:
        nb.tokens = [t for t in nb.tokens if t.kind != "barline"] + [_make_rest_token(short)]
        nb.raw = nb.render()
    return nb


def _token_split_bar(bar: "Bar", half: Fraction) -> list:
    """Split one bar into two at half units by tokens (fallback when re-barring cannot read the bar)."""
    parts: list = [[], []]
    pos = Fraction(0)
    for t in bar.tokens:
        if t.kind == "barline":
            continue
        d = t.duration if t.kind in ("note", "rest") else Fraction(0)
        if d > 0 and not t.tuplet and pos < half < pos + d:
            a = _copy_token(t)
            _set_token_duration(a, half - pos)
            if a.kind == "note" and not a.raw.endswith("-"):
                a.raw += "-"
            b = _copy_token(t)
            _set_token_duration(b, pos + d - half)
            parts[0].append(a)
            parts[1].append(b)
        else:
            parts[0 if pos < half else 1].append(t)
        pos += d
    out = []
    for toks in parts:
        nb = Bar(tokens=list(toks), meter=bar.meter, length=bar.length, pass_index=bar.pass_index,
                 voice=bar.voice, key=bar.key)
        got = nb.duration()
        if got < half:
            nb.tokens.append(_make_rest_token(half - got))
        nb.raw = nb.render()
        out.append(nb)
    return out


def _token_join_bars(a: "Bar", b: "Bar", half: Fraction) -> "Bar":
    """Join two bars into one by tokens (fallback when re-barring cannot read them)."""
    def _keep(t) -> bool:
        """Local helper: drop bar lines and inline M:/L: fields."""
        return t.kind != "barline" and not (t.kind in ("inline_field", "field") and t.field_name in ("M", "L"))
    pa = _pad_bar_to(a, half)
    pb = _pad_bar_to(b, half)
    toks = [t for t in pa.tokens if _keep(t)] + [t for t in pb.tokens if _keep(t)]
    nb = Bar(tokens=toks, meter=a.meter, length=a.length, pass_index=a.pass_index, voice=a.voice, key=a.key)
    nb.raw = nb.render()
    return nb


def _rebar_group(group: list, n_out: int, target, length, sig: Optional[dict], voice) -> Optional[list]:
    """Re-bar a few bars (already padded to full length) into exactly n_out bars of target.

    Uses the same note-safe re-barring as rebar_odd_meter (notes over a new bar line are split and
    tied, accidentals are re-written for the new bars). Returns None when the bars cannot be read.
    """
    if sig is None:
        return None
    expected = expected_bar_units(target, length)
    if expected is None or expected <= 0:
        return None
    ev = _flatten_voice_ex(group, sig)
    if ev is None:
        return None
    key = group[0].key if group else None
    out = _rebar_events_ex(ev, expected, sig, target, length, voice, key)
    if not out:
        return None
    while len(out) > n_out:  # an overlong source bar stays overlong (as it was) instead of adding a bar
        extra = out.pop()
        out[-1].tokens.extend(extra.tokens)
        out[-1].raw = out[-1].render()
    while len(out) < n_out:
        out.append(_make_full_rest_bar(expected, target, length, -1, 0, voice, out[-1].key if out else key))
    return out


def convert_bars_meter(bars: list, source, target, length, sig: Optional[dict],
                       header_meter=None, units: Optional[list] = None) -> tuple:
    """Re-bar the 2/4 or 4/4 bars of one voice into the other meter (v0.13.5).

    4/4 -> 2/4: every 4/4 bar becomes two 2/4 bars. 2/4 -> 4/4: each pair of 2/4 bars becomes one
    4/4 bar; a leftover odd bar is padded with rest. Bars of any other meter (M:1/8 slivers, real
    M:3/4 bars and the like) are left alone for the hitch and odd-bar steps. Each bar (or pair) is
    re-barred on its own so a timing glitch never moves the bars after it.
    Returns (new bars, number of source bars changed).
    """
    unit = length or (1, 8)
    src_units = expected_bar_units(source, unit)
    tgt_units = expected_bar_units(target, unit)
    if not src_units or not tgt_units:
        return list(bars), 0
    out: list = []
    changed = 0
    i = 0
    n = len(bars)

    def is_src(b) -> bool:
        """Local helper: the bar is written in the meter being converted."""
        return canon_2_4_4_4(b.meter or header_meter) == canon_2_4_4_4(source)

    if units and canon_2_4_4_4(source) == _M24 and all(is_src(b) for b in bars):
        # v0.13.7 (item 4a): group by the planned units (pairs, kept lone 2/4 bars, a front-padded first bar).
        for kind, idx in units:
            src = [bars[k] for k in idx if k < n]
            if not src:
                continue
            b = src[0]
            if kind == "lone":
                nb = _pad_bar_to(b, tgt_units)
                nb.meter = target
                nb.odd_meter = canon_2_4_4_4(source)
                nb.pass_index = b.pass_index
                nb.section = getattr(b, "section", None)
                out.append(nb)
                changed += 1
                continue
            if kind == "front":
                group = [_make_full_rest_bar(src_units, b.meter, unit, b.pass_index, 0, b.voice, b.key),
                         _pad_bar_to(b, src_units)]
            elif len(src) > 1:
                group = [_pad_bar_to(src[0], src_units), _pad_bar_to(src[1], src_units)]
            else:
                group = [_pad_bar_to(b, src_units),
                         _make_full_rest_bar(src_units, b.meter, unit, b.pass_index, 0, b.voice, b.key)]
            new = _rebar_group(group, 1, target, unit, sig, b.voice)
            if new is None:
                new = [_token_join_bars(group[0], group[1], src_units)]
            _src_sec = next((getattr(x, "section", None) for x in src if getattr(x, "section", None)), None)
            for _ni, nb in enumerate(new):
                nb = _collapse_repeated_chords_on_rest_bar(nb)
                nb.meter = target
                nb.pass_index = b.pass_index
                if _ni == 0 and _src_sec and not nb.section:
                    nb.section = _src_sec
                new[_ni] = nb
            out.extend(new)
            changed += len(src)
        for j, nb in enumerate(out):
            nb.source_index = j
        return out, changed

    while i < n:
        b = bars[i]
        if not is_src(b):
            out.append(b)
            i += 1
            continue
        if canon_2_4_4_4(source) == _M44:  # split one 4/4 bar into two 2/4 bars
            group = [_pad_bar_to(b, src_units)]
            new = _rebar_group(group, 2, target, unit, sig, b.voice)
            if new is None:
                new = _token_split_bar(group[0], tgt_units)
            _b_sec = getattr(b, "section", None)
            for _ni, nb in enumerate(new):
                nb.meter = target
                nb.pass_index = b.pass_index
                if _ni == 0 and _b_sec and not nb.section:
                    nb.section = _b_sec
            out.extend(new)
            changed += 1
            i += 1
        else:  # join two 2/4 bars into one 4/4 bar
            nxt = bars[i + 1] if i + 1 < n and is_src(bars[i + 1]) else None
            group = [_pad_bar_to(b, src_units)]
            if nxt is not None:
                group.append(_pad_bar_to(nxt, src_units))
            else:
                group.append(_make_full_rest_bar(src_units, b.meter, unit, b.pass_index, 0, b.voice, b.key))
            new = _rebar_group(group, 1, target, unit, sig, b.voice)
            if new is None:
                new = [_token_join_bars(group[0], group[1], src_units)]
            _pair_sec = getattr(b, "section", None) or (getattr(nxt, "section", None) if nxt is not None else None)
            for _ni, nb in enumerate(new):
                nb = _collapse_repeated_chords_on_rest_bar(nb)
                nb.meter = target
                nb.pass_index = b.pass_index
                if _ni == 0 and _pair_sec and not nb.section:
                    nb.section = _pair_sec
                new[_ni] = nb
            out.extend(new)
            changed += 2 if nxt is not None else 1
            i += 2 if nxt is not None else 1
    for j, nb in enumerate(out):
        nb.source_index = j
    return out, changed


# ---------------------------------------------------------------------------
# v0.13.7 (item 4a): keep real lone 2/4 bars when a 2/4 half is re-barred to 4/4
# ---------------------------------------------------------------------------

LONE_MATCH_BASE = 0.35   # a matched half-bar pair scores its similarity minus this
LONE_GAP = 0.6           # cost of leaving a bar unmatched in the reference alignment
LONE_MIN_MEAN_SIM = 0.45 # the alignment is trusted only when the matched bars are this similar on average ...
LONE_MIN_COVER = 0.5     # ... and at least half of the half's bars found a partner in the reference
LONE_PENALTY = 1.5       # keeping a lone 2/4 bar must beat plain pairing by more than this
FRONT_PENALTY = 0.5      # same for padding the half's first bar in front (half starts mid-bar)


def _lone_sig(bar) -> Counter:
    """Pitch-height multiset of a bar (chords count each tone) for the reference alignment."""
    c: Counter = Counter()
    if bar is None:
        return c
    for t in bar.tokens:
        if t.kind == "note":
            for p in _note_pitches(t):
                c[_pitch_height(p)] += 1
    return c


def _lone_sim(a: dict, b: dict) -> float:
    """Similarity (0-1) of two half-bars given as {voice: Counter}; rests against rests count a little."""
    vals = []
    for v in set(a) | set(b):
        x, y = a.get(v) or Counter(), b.get(v) or Counter()
        if not x and not y:
            continue
        if not x or not y:
            vals.append(0.0)
            continue
        inter = sum((x & y).values())
        vals.append(2.0 * inter / (sum(x.values()) + sum(y.values())))
    if not vals:
        return 0.4
    return sum(vals) / len(vals)


def _reference_half_bars(ref: "Tune") -> list:
    """The full-song reference pass cut into 2-beat pieces: [(flag, {voice: Counter})] (v0.13.7).

    flag 'DB' = first half of a 4/4 bar (a downbeat), 'OFF' = its second half, 'LONE' = a real 2/4 bar of
    the reference (a downbeat followed by another downbeat). Other bars (M:1/4, M:3/8 slivers) are skipped.
    """
    names = list(ref.voice_order or list(ref.voices)) or [DEFAULT_VOICE]
    vb = {v: list(ref.voices.get(v) or (ref.bars if v == names[0] else [])) for v in names}
    n = max((len(b) for b in vb.values()), default=0)
    hm = ref.meter()
    out = []
    for i in range(n):
        slot = {v: vb[v][i] for v in names if i < len(vb[v]) and vb[v][i] is not None}
        if not slot:
            continue
        any_b = next(iter(slot.values()))
        L = any_b.length or ref.length() or (1, 8)
        m = next((b.meter for b in slot.values() if b.meter), None) or hm
        full = expected_bar_units(_M44, L)
        if not full:
            continue
        half = full / 2
        dur = max(b.duration() for b in slot.values())
        cm = canon_2_4_4_4(m)
        if cm == _M44 and dur == full:
            parts = {v: _token_split_bar(_pad_bar_to(b, full), half) for v, b in slot.items()}
            out.append(("DB", {v: _lone_sig(p[0]) for v, p in parts.items()}))
            out.append(("OFF", {v: _lone_sig(p[1]) for v, p in parts.items()}))
        elif cm == _M24 and dur == half:
            out.append(("LONE", {v: _lone_sig(b) for v, b in slot.items()}))
    return out


def plan_lone_24_bars(half_abc: str, reference_abc: Optional[str]) -> dict:
    """Where pairing a 2/4 half into 4/4 bars must keep a lone 2/4 bar (v0.13.7, item 4a).

    Rosanna: half 2 came back in 2/4 and every pair of 2/4 bars was joined into one 4/4 bar, straight
    through the song's real lone 2/4 bars, so everything after them sat 2 beats off the downbeat. The
    half's 2-beat bars are aligned (in order, with gaps) to the full-song reference pass cut into 2-beat
    pieces, so each bar learns whether the reference has a downbeat there. A small dynamic programme then
    groups the bars into pairs, keeping a bar on its own ('lone') only where the reference has a real 2/4
    bar nearby and the downbeats after it line up better that way, and padding the first bar in front when
    the half starts on the second half of a 4/4 bar. With no usable reference (none, not 4/4, or a weak
    match) the result is the plain pairing.
    Returns {"units": [(kind, [bar indexes])] or None, "lone": [bar indexes], "front": bool, "match": float,
    "reason": str}; kind is 'pair', 'lone', 'front' or 'last'.
    """
    res: dict = {"units": None, "lone": [], "front": False, "match": None, "reason": ""}
    if not (reference_abc or "").strip():
        res["reason"] = "no reference"
        return res
    try:
        ref = parse_tune(reference_abc)
        half = _tune_for_stitch(half_abc)
    except Exception as exc:  # noqa: BLE001
        res["reason"] = f"unreadable ({type(exc).__name__})"
        return res
    if canon_2_4_4_4(pass_main_meter(ref)) != _M44:
        res["reason"] = "reference not 4/4"
        return res
    rh = _reference_half_bars(ref)
    if not any(f == "LONE" for f, _s in rh):
        res["reason"] = "the reference has no lone 2/4 bar"
        return res
    names = list(half.voice_order or list(half.voices)) or [DEFAULT_VOICE]
    vb = {v: list(half.voices.get(v) or (half.bars if v == names[0] else [])) for v in names}
    n = max((len(b) for b in vb.values()), default=0)
    hm = half.meter()
    if n < 4:
        res["reason"] = "too short"
        return res
    for v in names:
        for b in vb[v]:
            if b is not None and canon_2_4_4_4(b.meter or hm) != _M24:
                res["reason"] = "the half has bars in other meters"
                return res
    hs = [{v: _lone_sig(vb[v][j] if j < len(vb[v]) else None) for v in names} for j in range(n)]
    m = len(rh)
    sim = [[_lone_sim(hs[j], rh[r][1]) for r in range(m)] for j in range(n)]
    NEG = float("-inf")
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, n + 1):
        D[j][0] = -LONE_GAP * j
        B[j][0] = 1
        for r in range(1, m + 1):
            best, how = D[j - 1][r - 1] + sim[j - 1][r - 1] - LONE_MATCH_BASE, 0
            x = D[j - 1][r] - LONE_GAP
            if x > best:
                best, how = x, 1
            x = D[j][r - 1] - (LONE_GAP if j < n else 0.0)
            if x > best:
                best, how = x, 2
            D[j][r], B[j][r] = best, how
    r = max(range(m + 1), key=lambda c: D[n][c])
    j = n
    mapping: list = [None] * n
    while j > 0:
        how = B[j][r] if r > 0 else 1
        if how == 0:
            mapping[j - 1] = r - 1
            j, r = j - 1, r - 1
        elif how == 1:
            j -= 1
        else:
            r -= 1
    matched = [(jj, rr) for jj, rr in enumerate(mapping) if rr is not None]
    if not matched:
        res["reason"] = "no match with the reference"
        return res
    mean = sum(sim[jj][rr] for jj, rr in matched) / len(matched)
    res["match"] = round(mean, 3)
    if mean < LONE_MIN_MEAN_SIM or len(matched) < LONE_MIN_COVER * n:
        res["reason"] = f"weak match with the reference ({mean:.2f})"
        return res

    def ev(jj: int) -> float:
        rr = mapping[jj]
        if rr is None:
            return 0.0
        w = 1.0 if sim[jj][rr] >= 0.5 else (0.5 if sim[jj][rr] >= 0.3 else 0.0)
        return -w if rh[rr][0] == "OFF" else w

    def near_lone(jj: int) -> bool:
        for k in (jj, jj - 1, jj + 1):
            if 0 <= k < n and mapping[k] is not None:
                rr = mapping[k] + (jj - k)
                for q in (rr - 1, rr, rr + 1):
                    if 0 <= q < m and rh[q][0] == "LONE":
                        return True
        return False

    E = [ev(jj) for jj in range(n)]
    best = [0.0] * (n + 2)
    choice: list = [None] * (n + 1)
    for jj in range(n - 1, -1, -1):
        opts = []
        if jj + 1 < n:
            opts.append((E[jj] - E[jj + 1] + best[jj + 2], "pair"))
        else:
            opts.append((E[jj] + best[jj + 1], "last"))
        if jj + 1 < n and near_lone(jj):
            opts.append((E[jj] - LONE_PENALTY + best[jj + 1], "lone"))
        if jj == 0 and n > 1:
            opts.append((-E[0] - FRONT_PENALTY + best[1], "front"))
        sc, kind = opts[0]
        for o in opts[1:]:
            if o[0] > sc + 1e-9:
                sc, kind = o
        best[jj], choice[jj] = sc, kind
    units = []
    jj = 0
    while jj < n:
        kind = choice[jj]
        if kind == "pair":
            units.append(("pair", [jj, jj + 1]))
            jj += 2
        else:
            units.append((kind, [jj]))
            jj += 1
    lone = [u[1][0] for u in units if u[0] == "lone"]
    front = bool(units and units[0][0] == "front")
    if not lone and not front:
        res["reason"] = "plain pairing already lines up with the reference"
        return res
    res.update(units=units, lone=lone, front=front, reason="ok")
    return res


def units_output_index(units: list, kind: str) -> list:
    """0-based output bar indexes of the units of one kind (v0.13.7)."""
    return [k for k, u in enumerate(units or []) if u[0] == kind]


def _regrid_by_units(lst: Optional[list], units: list, lone_meter=(2, 4)) -> Optional[list]:
    """Map per-bar values of a 2/4 half onto its 4/4 re-barring by units (v0.13.7, item 4a).

    A pair keeps the weaker value (as _regrid_per_bar does); a kept lone 2/4 bar keeps its own value and,
    for vote dicts, is marked '_odd' so the stitch treats it like any other real short bar.
    """
    if not lst:
        return lst
    out: list = []
    for kind, idx in units:
        vals = [lst[i] if i < len(lst) else None for i in idx]
        if kind == "pair":
            out.extend(_regrid_per_bar(vals, 2.0) or [None])
        elif kind == "lone":
            v = vals[0]
            if isinstance(v, dict):
                v = dict(v)
                v["_odd"] = tuple(lone_meter)
            out.append(v)
        else:
            out.append(vals[0])
    return out



def convert_tune_meter(tune: "Tune", target, units: Optional[list] = None) -> int:
    """Re-bar a whole pass (every voice) from 2/4 to 4/4 or back (v0.13.5); returns source bars changed."""
    target = canon_2_4_4_4(target)
    if target is None:
        return 0
    source = _M44 if target == _M24 else _M24
    length = tune.length() or (1, 8)
    hm = tune.meter()
    try:
        sig = key_signature(tune.header_value("K") or "C")
    except Exception:  # noqa: BLE001
        sig = None
    total = 0
    if tune.voices:
        for v in list(tune.voices):
            nb, c = convert_bars_meter(list(tune.voices[v] or []), source, target, length, sig, hm, units=units)
            tune.voices[v] = nb
            total = max(total, c)
        first = (tune.voice_order or list(tune.voices))[0]
        tune.bars = list(tune.voices.get(first, []))
    else:
        tune.bars, total = convert_bars_meter(list(tune.bars or []), source, target, length, sig, hm, units=units)
    tune.header = [(n, (format_meter(target) if n == "M" else v)) for n, v in tune.header]
    return total


def _pass_list_text(nums: list) -> str:
    """'pass 1', 'passes 1 and 3', 'passes 2, 4 and 5'."""
    nums = [str(x) for x in nums]
    if len(nums) == 1:
        return f"pass {nums[0]}"
    return "passes " + ", ".join(nums[:-1]) + " and " + nums[-1]


def meter_fix_lines(plan: dict, pass_numbers: list) -> list:
    """Plain-English 'Removed/normalized' line for the 2/4 vs 4/4 fix inside one run (v0.13.5, item 1)."""
    if not plan or plan.get("action") != "convert" or not plan.get("convert"):
        return []
    tgt = format_meter(plan["target"])
    src = format_meter(plan["source"])
    conv = [pass_numbers[i] for i in plan["convert"]]
    keep = [pass_numbers[i] for i in plan["keep"]]
    bpm = plan.get("bpm")
    at = f" ({bpm:g} BPM)" if bpm else ""
    how = ("each 4/4 bar was split into two 2/4 bars" if plan["target"] == _M24
           else "each pair of 2/4 bars was joined into one 4/4 bar")
    tie = ""
    if plan.get("tie_rule") == "reference":
        tie = f" It was an even split, so the full-song reference pass decided: {tgt}."
    elif plan.get("tie_rule") == "default":
        tie = " It was an even split, so 4/4 was used."
    verb = "reads" if len(conv) == 1 else "read"
    small = small_tempo_note(plan.get("bpm_lo"), plan.get("bpm_hi"),
                             f"the middle reading, {bpm:g} BPM, was used" if bpm else "the middle reading was used")
    return [f"Meter fix: {_pass_list_text(conv)} {verb} the song as {src}, while {_pass_list_text(keep)} "
            f"read it as {tgt}, all at the same tempo{at}. That is the same music counted two ways, so "
            f"{_pass_list_text(conv)} {'was' if len(conv) == 1 else 'were'} re-barred to {tgt} ({how}) "
            f"before the vote, instead of being left out.{tie}{small}"]


def split_raw_passes(raw_text: str) -> list:
    """The pass texts in a raw_passes block (between '======= ... pass N/M ... =======' lines)."""
    import re as _re
    parts: list = []
    cur = None
    for ln in (raw_text or "").split("\n"):
        if _re.match(r"^=======\s.*pass\s+\d+/\d+.*=======\s*$", ln):
            if cur is not None:
                parts.append("\n".join(cur).strip())
            cur = []
            continue
        if ln.startswith("#######"):
            if cur is not None:
                parts.append("\n".join(cur).strip())
            cur = None
            continue
        if cur is not None:
            cur.append(ln)
    if cur is not None:
        parts.append("\n".join(cur).strip())
    return [p for p in parts if p and p != "(empty)"]


def convert_abc_meter(abc_text: str, target, units: Optional[list] = None) -> Optional[str]:
    """Re-bar a cleaned ABC from 2/4 to 4/4 or back (v0.13.5, item 2). None when it cannot be done.

    v0.13.7 (item 4a): ``units`` (plan_lone_24_bars) groups the 2/4 bars, keeping real lone 2/4 bars."""
    try:
        t = _tune_for_stitch(abc_text)
    except Exception:  # noqa: BLE001
        return None
    target = canon_2_4_4_4(target)
    if target is None or canon_2_4_4_4(t.meter()) in (None, target):
        return None
    convert_tune_meter(t, target, units=units)
    length = t.length() or (1, 8)
    key = t.header_value("K") or "C"
    names = list(t.voice_order or list(t.voices))
    if any(v in OFFICIAL_VOICES for v in names):
        names = [v for v in OFFICIAL_VOICES if v in names] + [v for v in names if v not in OFFICIAL_VOICES]
    multi = len(names) > 1 or any(v in OFFICIAL_VOICES for v in names)
    expected = expected_bar_units(target, length)
    out = {v: list(t.voices.get(v, [])) for v in names}
    n = max((len(b) for b in out.values()), default=0)
    for v in names:
        while len(out[v]) < n:
            out[v].append(_make_full_rest_bar(expected, target, length, -1, len(out[v]), v, key))
    header = render_header(t, target, length, voice_names=names if multi else None)
    keys = compute_slot_keys(out, names, _norm_key(key))
    if multi:
        body = render_two_voice_body(out, names, slot_keys=keys, header_key=_norm_key(key))
    else:
        body = render_body(out[names[0]], slot_keys=keys, header_key=_norm_key(key))
    return header + "\n" + body + ("\n" if body else "")


def plan_halves_meter_fix(abc1: str, abc2: str, reference_abc: Optional[str] = None,
                          bpm1: Optional[float] = None, bpm2: Optional[float] = None,
                          raw_passes: Optional[list] = None, tol: float = SAME_TEMPO_TOL) -> dict:
    """Split mode: half 1 and half 2 came back as 4/4 and 2/4 (v0.13.5, item 2).

    {"action": None} - not this case (other meters, or the tempos do not match);
    {"action": "odd"} - the passes look like a real folded 5/4 or 7/4 song: keep the old warning and fallback;
    {"action": "convert", "half": 1 or 2, "target": meter, "abc": converted half, "line": report line}.
    """
    try:
        t1, t2 = parse_tune(abc1), parse_tune(abc2)
        m1 = canon_2_4_4_4(t1.meter() or _M44)
        m2 = canon_2_4_4_4(t2.meter() or _M44)
    except Exception:  # noqa: BLE001
        return {"action": None}
    if m1 is None or m2 is None or m1 == m2:
        return {"action": None}
    a = bpm1 if bpm1 else quarter_bpm(t1.header_value("Q"))
    b = bpm2 if bpm2 else quarter_bpm(t2.header_value("Q"))
    if a and b and abs(float(a) / float(b) - 1.0) > tol:
        return {"action": None, "reason": "tempo"}
    tunes = []
    for txt in raw_passes or []:
        try:
            tunes.append(parse_tune(txt))
        except Exception:  # noqa: BLE001
            pass
    if tunes and odd_fold_suspected(tunes):
        return {"action": "odd", "reason": "folded odd-beat bars in the passes"}
    for txt in (abc1, abc2):
        try:
            if detect_odd_cycle(txt).get("detected"):
                return {"action": "odd", "reason": "odd melody cycle"}
        except Exception:  # noqa: BLE001
            pass
    rc = canon_2_4_4_4(_ref_meter_from_abc(reference_abc))
    target = rc or _M44
    half = 1 if m1 != target else 2
    # v0.13.7 (item 4a): a 2/4 half joined into 4/4 keeps the real lone 2/4 bars the reference shows.
    lone_plan: dict = {}
    if target == _M44:
        try:
            lone_plan = plan_lone_24_bars(abc1 if half == 1 else abc2, reference_abc)
        except Exception as exc:  # noqa: BLE001 - keep the plain pairing
            lone_plan = {"units": None, "reason": f"skipped ({type(exc).__name__})"}
    units = lone_plan.get("units") if lone_plan else None
    new = convert_abc_meter(abc1 if half == 1 else abc2, target, units=units)
    if new is None and units:
        units = None
        new = convert_abc_meter(abc1 if half == 1 else abc2, target)
    if new is None:
        return {"action": None, "reason": "convert failed"}
    src = m1 if half == 1 else m2
    # v0.13.6 (item 1): two slightly different readings are averaged for this check.
    bpm = (float(a) + float(b)) / 2.0 if (a and b) else (a or b)
    if bpm:
        bpm = round(float(bpm), 1)
    at = f" ({float(bpm):g} BPM)" if bpm else ""
    small = (small_tempo_note(min(a, b), max(a, b), f"their average, {float(bpm):g} BPM, was used for this check")
             if (a and b) else "")
    why = ("to match the full-song reference pass" if rc
           else "(the full-song reference pass did not settle it, so 4/4 was used)")
    how = ("each 4/4 bar was split into two 2/4 bars" if target == _M24
           else "each pair of 2/4 bars was joined into one 4/4 bar")
    kept = ""
    if units:
        lone_out = units_output_index(units, "lone")
        if lone_out:
            kept += (f" Kept {len(lone_out)} real lone 2/4 bar(s) as short bars instead of pairing through them "
                     f"(half {half} bar(s) {_bar_ranges(lone_out)} after re-barring), because the full-song reference "
                     f"pass has a real 2/4 bar there; the pairing restarts after each, so the downbeats stay in step "
                     f"with the reference.")
        if units_output_index(units, "front"):
            kept += (f" Half {half} started on the second half of a bar, so its first bar got 2 beats of rest in "
                     f"front to keep the downbeats in step.")
    line = (f"Meter fix: half 1 read the song as {format_meter(m1)} and half 2 as {format_meter(m2)}, at the same "
            f"tempo{at}. That is the same music counted two ways, not an odd meter, so half {half} was re-barred "
            f"from {format_meter(src)} to {format_meter(target)} {why} ({how}), and the halves were joined as usual."
            f"{kept}{small}")
    return {"action": "convert", "half": half, "target": target, "source": src, "abc": new, "line": line,
            "rel": 0.5 if target == _M24 else 2.0, "units": units,
            "lone_reason": (lone_plan or {}).get("reason"), "lone_match": (lone_plan or {}).get("match")}


def _dominant_meter_and_length(
    tunes: list[Tune],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Meter and L with the most total musical duration across all bars."""
    meter_dur: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0))
    length_dur: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0))
    for tune in tunes:
        default_m = tune.meter()
        default_l = tune.length() or (1, 8)
        for b in (tune.all_bars() or tune.bars):
            m = b.meter or default_m
            L = b.length or default_l
            # Absolute duration in whole notes = units * L
            units = b.duration()
            abs_dur = units * Fraction(L[0], L[1]) if L else units
            if m:
                meter_dur[m] += abs_dur
            if L:
                length_dur[L] += abs_dur
    if meter_dur:
        dominant_meter = max(meter_dur.items(), key=lambda kv: (kv[1], kv[0] == (4, 4)))[0]
    else:
        dominant_meter = next((t.meter() for t in tunes if t.meter()), None) or (4, 4)
    if length_dur:
        dominant_length = max(length_dur.items(), key=lambda kv: kv[1])[0]
    else:
        dominant_length = next((t.length() for t in tunes if t.length()), None) or (1, 8)
    return dominant_meter, dominant_length



# ---------------------------------------------------------------------------
# Aberration trapping (report-only; does not rewrite the score)
# ---------------------------------------------------------------------------

def parse_q_bpm(q: Optional[str]) -> Optional[float]:
    """Extract a beats-per-minute number from an ABC Q: field."""
    if not q:
        return None
    s = q.strip()
    if "=" in s:
        s = s.split("=")[-1]
    try:
        return float(s.strip())
    except ValueError:
        return None


def bar_confidence(votes: int, n_passes: int, agreement: float) -> float:
    """0–1 score combining majority share and mean similarity to the winner."""
    if n_passes <= 0:
        return 0.0
    frac = max(0.0, min(1.0, votes / float(n_passes)))
    agr = max(0.0, min(1.0, float(agreement)))
    return frac * (0.5 + 0.5 * agr)


def _phrase_similarity(a: list[Bar], b: list[Bar]) -> float:
    """Similarity (0-1) of two phrases (lists of bars)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(bar_similarity(x, y) for x, y in zip(a, b)) / len(a)


def _bar_has_notes(bar: Optional[Bar]) -> bool:
    """True if the bar contains any note."""
    return bar is not None and not bar.is_empty() and not bar.is_rest_only()


def _dominant_phrase_phase(bars: list[Bar], width: int = 4, near: float = 0.9) -> int:
    """Return the bar-index offset (0..width-1) with the most adjacent phrase repeats."""
    n = len(bars)
    if n < width * 2:
        return 0
    best_phase, best_score = 0, -1
    for phase in range(width):
        score = 0
        i = phase
        while i + 2 * width <= n:
            if _phrase_similarity(bars[i : i + width], bars[i + width : i + 2 * width]) >= near:
                score += 1
            i += width
        if score > best_score:
            best_phase, best_score = phase, score
    return best_phase


def detect_aberrations(
    processed: dict[str, list[Bar]],
    voice_names: list[str],
    kept_meta: list[dict],
    tunes: list["Tune"],
    hitch_actions: list[str],
    post_notes: list[str],
    expected: Fraction,
    n_passes: int,
    low_confidence: float = 0.6,
    phrase_near: float = 0.9,
) -> tuple[list[str], list[float]]:
    """Return (flag lines, per-slot confidence scores). Never mutates the score.

    Flags are meant to trap the failures majority vote misses: tempo
    disagreement, minority note-insertions, hitch folds that rewrite a
    bar's duration, long tied holds, off-grid / early-restart duplicated
    phrases, and section lengths that are not a multiple of 4 or 8 bars.
    """
    flags: list[str] = []
    primary = voice_names[-1] if voice_names else DEFAULT_VOICE
    if "Ins" in voice_names:
        primary = "Ins"
    elif "Vocal" in voice_names:
        primary = "Vocal"
    bars = list(processed.get(primary) or [])
    n_out = max((len(processed[v]) for v in voice_names), default=0)
    confs: list[float] = []
    for i in range(n_out):
        meta = kept_meta[i] if i < len(kept_meta) else {}
        vmeta = meta.get("voices") or {}
        # Prefer the primary voice; fall back to the min across voices.
        scores = []
        for v in voice_names:
            vm = vmeta.get(v) or {}
            votes = int(vm.get("votes") or 0)
            agr = float(vm.get("agreement") or 0.0)
            if n_passes <= 1:
                scores.append(1.0)
            else:
                scores.append(bar_confidence(votes, n_passes, agr))
        confs.append(min(scores) if scores else 0.0)

    # --- Tempo / Q disagreement across passes ---
    q_values: list[tuple[int, str, Optional[float]]] = []
    for i, tune in enumerate(tunes):
        raw_q = tune.header_value("Q") or ""
        q_values.append((i, raw_q, parse_q_bpm(raw_q)))
    bpms = {round(bpm, 2) for _, _, bpm in q_values if bpm is not None}
    if len(bpms) > 1:
        shown = ", ".join(
            f"pass {_pn(i)} Q:{raw or '(none)'} ({bpm:.0f} bpm)" if bpm is not None
            else f"pass {_pn(i)} Q:{raw or '(none)'}"
            for i, raw, bpm in q_values
        )
        flags.append(f"tempo/Q disagreement across passes: {shown}")

    # --- Low cross-pass agreement / possible alignment insertions ---
    if n_passes > 1:
        for i in range(n_out):
            meta = kept_meta[i] if i < len(kept_meta) else {}
            vmeta = meta.get("voices") or {}
            conf = confs[i] if i < len(confs) else 0.0
            for v in voice_names:
                vm = vmeta.get(v) or {}
                votes = int(vm.get("votes") or 0)
                n_pres = int(vm.get("n_present") or 0)
                agr = float(vm.get("agreement") or 0.0)
                bar = processed[v][i] if i < len(processed.get(v, [])) else None
                if n_pres and n_pres < n_passes and _bar_has_notes(bar) and n_pres * 2 <= n_passes:
                    flags.append(
                        f"bar {i + 1} {v}: possible alignment insertion "
                        f"(present in {n_pres}/{n_passes} passes, not a rest)"
                    )
                elif conf < low_confidence and v == primary:
                    # v2.3.2: conf is the LOWER of the voices' scores, so a 5/5 primary bar can be "low"
                    # because the other voice is shaky: name the weak voice instead of blaming this one.
                    weak_v, weak_a = v, agr
                    for ov in voice_names:
                        om = vmeta.get(ov) or {}
                        if "agreement" in om and float(om.get("agreement") or 0.0) < weak_a:
                            weak_v, weak_a = ov, float(om.get("agreement") or 0.0)
                    if votes >= n_passes and agr >= 0.99 and weak_v != v:
                        flags.append(
                            f"bar {i + 1} {v}: low confidence {conf:.2f} from the {weak_v} part "
                            f"(all passes agreed on {v}: votes={votes}/{n_passes}, agreement={agr:.2f}; "
                            f"{weak_v} agreement={weak_a:.2f})"
                        )
                    elif votes >= n_passes and agr >= 0.99:
                        flags.append(
                            f"bar {i + 1} {v}: low confidence {conf:.2f} (all passes agreed on the notes, "
                            f"votes={votes}/{n_passes}, agreement={agr:.2f}; the bar's timing fit was weak)"
                        )
                    else:
                        flags.append(
                            f"bar {i + 1} {v}: low confidence {conf:.2f} "
                            f"(votes={votes}/{n_passes}, agreement={agr:.2f})"
                        )

    # --- Hitch fold / drop and post-process pad/trim (duration mutations) ---
    for a in hitch_actions:
        al = a.lower()
        if "folded hitch" in al or "dropped hitch notes" in al or "tied note continues" in al:
            flags.append(f"hitch duration change: {a}")
        elif "dropped rest hitch" in al:
            # Rest-only hitches are the intended cleanup; keep them in the
            # hitch-actions list but do not raise an aberration.
            pass
    for note in post_notes:
        nl = note.lower()
        if "pad" in nl or "trim" in nl or "fold" in nl:
            flags.append(f"duration padded/trimmed: {note}")

    # --- Long ties / held notes that can stretch a section ---
    # Whole-bar notes (C32, f32) are normal; only flag a pitch tied across a
    # bar line whose combined duration is at least one full bar.
    min_chain = expected if expected else Fraction(32)
    seen_holds: set[tuple[int, int]] = set()
    for i, bar in enumerate(bars):
        last = _last_note(bar)
        if last is None or not _note_is_tied(last, bar):
            continue
        total = last.duration
        end = i
        j = i + 1
        pitch = last.pitch
        while j < len(bars):
            nxt = bars[j]
            added = Fraction(0)
            still_tied = False
            for tok in nxt.tokens:
                if tok.kind == "tie":
                    continue
                if tok.kind == "rest" and tok.duration > 0:
                    break
                if tok.kind != "note" or tok.duration <= 0:
                    continue
                if pitch and tok.pitch and tok.pitch == pitch:
                    added += tok.duration
                    still_tied = _note_is_tied(tok, nxt)
                    if still_tied:
                        # e.g. f24- f4 in the same bar: keep adding
                        continue
                    break
                break
            if added <= 0:
                break
            total += added
            end = j
            if not still_tied:
                break
            j += 1
        key = (i, end)
        if total >= min_chain and end > i and key not in seen_holds:
            seen_holds.add(key)
            flags.append(
                f"bars {i + 1}-{end + 1} {primary}: long tied hold of {pitch} "
                f"spanning {end - i + 1} bars ({total} L-units)"
            )

    # --- Remaining invalid ties (should already have been repaired) ---
    for i, bar in enumerate(bars):
        last = _last_note(bar)
        if last is None or not _note_is_tied(last, bar):
            continue
        if i + 1 >= len(bars):
            flags.append(f"bar {i + 1} {primary}: dangling tie at end of voice")
            continue
        first = _first_sounding(bars[i + 1])
        if first is None or first.kind == "rest":
            flags.append(f"bar {i + 1} {primary}: tie into a rest in the next bar")
        elif first.kind == "note" and last.pitch and first.pitch and last.pitch != first.pitch:
            flags.append(
                f"bar {i + 1} {primary}: tie into a different pitch "
                f"({last.pitch}- vs {first.pitch})"
            )

    # --- Self-similarity: early-restart / off-grid duplicated phrases ---
    width = 4
    if len(bars) >= width * 2:
        phase = _dominant_phrase_phase(bars, width=width, near=phrase_near)
        # Early restart: a 4-bar phrase reappears after only 2 or 3 bars.
        i = 0
        while i <= len(bars) - width - 2:
            if not any(_bar_has_notes(b) for b in bars[i : i + width]):
                i += 1
                continue
            hit = False
            for restart in (2, 3):
                j = i + restart
                if j + width > len(bars):
                    continue
                sim = _phrase_similarity(bars[i : i + width], bars[j : j + width])
                if sim >= phrase_near:
                    # A repeating 2-bar riff (ABABAB) matches a 4-bar
                    # window shifted by 2; that is a normal ostinato, not
                    # an insertion.
                    if restart == 2 and _phrase_similarity(
                        bars[i : i + 2], bars[i + 2 : i + 4]
                    ) >= phrase_near:
                        continue
                    # v2.2.0 (item 11): the same for a 3-bar riff that keeps
                    # going (ABCABCABC, three full rounds) and a 1-bar riff
                    # (AAAA): periodic material, not an insertion. Two rounds
                    # and a restart (ABCABCA) is still flagged.
                    if restart == 3 and i + 9 <= len(bars) and _phrase_similarity(
                        bars[i : i + 3], bars[i + 3 : i + 6]
                    ) >= phrase_near and _phrase_similarity(
                        bars[i + 3 : i + 6], bars[i + 6 : i + 9]
                    ) >= phrase_near:
                        continue
                    if _phrase_similarity(bars[i : i + width - 1], bars[i + 1 : i + width]) >= phrase_near:
                        continue
                    flags.append(
                        f"bars {j + 1}-{j + width} {primary}: duplicated phrase "
                        f"(similarity {sim:.2f} with bars {i + 1}-{i + width}, "
                        f"restarted after {restart} bars; possible insertion)"
                    )
                    i = j
                    hit = True
                    break
            if not hit:
                i += 1
        # Adjacent 4-bar repeats that start off the dominant 4-bar grid.
        i = 0
        while i + 2 * width <= len(bars):
            sim = _phrase_similarity(bars[i : i + width], bars[i + width : i + 2 * width])
            if sim >= phrase_near and any(_bar_has_notes(b) for b in bars[i : i + 2 * width]):
                if (i % width) != phase:
                    flags.append(
                        f"bars {i + 1}-{i + 2 * width} {primary}: adjacent 4-bar repeat "
                        f"starts off the dominant {width}-bar grid "
                        f"(phase {i % width}, expected {phase})"
                    )
            i += 1 if (i % width) != phase else width

    # --- Section-length sanity (phrases of 4/8 bars) ---
    if n_out > 0 and n_out % 4 != 0:
        rem = n_out % 4
        flags.append(
            f"section-length: {n_out} bars is {rem} off a 4-bar grid "
            f"(phrases are typically 4 or 8 bars; remainder {rem} bar(s) may be "
            f"an insertion, a hitch fold, or a short tag)"
        )
    elif n_out > 0 and n_out % 8 != 0:
        # Multiple of 4 but not 8: informational, only if we also saw phrase issues.
        pass

    # Dedup while preserving order (early-restart can fire on sliding windows).
    seen: set[str] = set()
    uniq: list[str] = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return uniq, confs


# --- v2.1.0: split-mode tie-break from the full-song reference pass ---------

REF_TIE_MAX_VOTES = 2      # bars with at most this many votes can be re-decided
REF_TIE_MIN_MATCH = 0.8    # the reference must match the surrounding bars this well
REF_TIE_MARGIN = 0.10      # and the new reading must beat the current one by this much
REF_TIE_SEARCH = 6         # bars searched either side of the expected offset
REF_TIE_WINDOW = 4         # bars either side of the tie bar used to check the local match


def _informative_window(A: list[dict], R: list[dict], names: list[str], i: int, s: int,
                        half: int, skip: Optional[int] = None) -> Optional[float]:
    """Agreement score of a window of the full-song reference versus the half, ignoring skipped bars; None when too few informative bars."""
    tot = 0.0
    cnt = 0
    for j in range(i - half, i + half + 1):
        if j == skip or j < 0 or j >= len(A) or j + s < 0 or j + s >= len(R):
            continue
        sc, w, info = _slot_stitch_score(A[j], R[j + s], names)
        if info <= 0 or w <= 0:
            continue
        tot += sc / w
        cnt += 1
    if cnt < 3:
        return None
    return tot / cnt


def reference_tiebreak(
    chosen_voices: dict[str, list[Bar]],
    kept_meta: list[dict],
    names: list[str],
    reference_abc: str,
    reference_offset: Optional[int],
    meter,
    length,
    expected: Fraction,
    n_passes: int,
    pass_q: Optional[str] = None,
) -> list[str]:
    """Let the full-song pass break ties on weak bars (split mode, v2.1.0).

    v2.2.0: a reference with a finer ``L:`` is rescaled instead of skipped
    (item 3); when the passes read double/half the reference's tempo the
    reference is re-barred to the passes' grid first and the offset scaled
    (item 22); a small tempo difference (a later re-lock) moves the local
    search centre along the song so the bars stay lined up (item 19).

    For every kept slot where the voices with notes have at most 2 votes,
    the reference pass is aligned locally (offset searched around
    ``reference_offset``); only where it matches the surrounding bars
    strongly (>= 0.8) does it pick, among the passes' own readings of that
    slot, the one closest to it, and only if that reading beats the current
    one by 0.10. Never invents notes: the winner is always one pass's slot.
    Mutates ``chosen_voices`` / ``kept_meta``; returns report lines.
    """
    notes: list[str] = []
    off = int(reference_offset or 0)
    drift = 0.0
    try:
        ref_q = parse_tune(reference_abc).header_value("Q")
        _, ref_bpm, ref_assumed = parse_tempo(ref_q)
        _, pass_bpm, pass_assumed = parse_tempo(pass_q) if pass_q else (None, None, True)
    except Exception:  # noqa: BLE001
        ref_bpm = pass_bpm = None
        ref_assumed = pass_assumed = True
    if not ref_assumed and not pass_assumed and ref_bpm and pass_bpm:
        rel = tempo_relation(ref_bpm, pass_bpm)
        if rel in (0.5, 2.0):
            locked, _ln = lock_abc_tempo(reference_abc, pass_bpm, label="reference")
            if locked != reference_abc:
                reference_abc = locked
                off = int(round(off / rel))
                notes.append(f"reference tie-break: reference re-barred to the passes' {pass_bpm:g} BPM grid "
                             f"({'half' if rel == 0.5 else 'double'}-tempo reference; offset now {off:+d})")
                ref_bpm = ref_bpm / rel
        if ref_bpm and pass_bpm:
            drift = float(ref_bpm) / float(pass_bpm) - 1.0
            if abs(drift) > 0.15:
                drift = 0.0
    try:
        tr = _tune_for_stitch(reference_abc)
    except Exception as exc:  # noqa: BLE001
        return notes + [f"reference tie-break: skipped (reference unreadable: {exc})"]
    if not meters_compatible(tr.meter(), meter):
        return notes + [f"reference tie-break: skipped (reference M:{format_meter(tr.meter() or (4, 4))} "
                        f"vs M:{format_meter(meter)})"]
    # v2.2.0 (item 3): a finer reference L: is rescaled like any other.
    scale_tune_to_length(tr, length)
    ref_voices = {v: [copy_bar(b) for b in tr.voices.get(v, [])] for v in names}
    equalize_voice_lengths(ref_voices, names, meter, length, expected)
    R = _slots(ref_voices, names)
    A = _slots(chosen_voices, names)
    if not R or not A:
        return notes
    # Global offset: best mean match over informative slots.
    best_s, best_g = off, -1.0
    for s in range(off - REF_TIE_SEARCH, off + REF_TIE_SEARCH + 1):
        g = _informative_window(A, R, names, len(A) // 2, s, len(A))
        if g is not None and g - 0.002 * abs(s - off) > best_g:
            best_s, best_g = s, g - 0.002 * abs(s - off)
    # Ties are per voice: a voice with notes and <= 2 votes in that slot.
    ties: list[tuple[int, str]] = []
    for i, meta in enumerate(kept_meta):
        vm = meta.get("voices") or {}
        for v in names:
            if i >= len(chosen_voices.get(v, [])) or not _bar_has_notes(chosen_voices[v][i]):
                continue
            if "votes" in (vm.get(v) or {}) and int(vm[v].get("votes") or 0) <= REF_TIE_MAX_VOTES:
                ties.append((i, v))
    if not ties:
        return notes + [f"reference tie-break: no bars with <= {REF_TIE_MAX_VOTES}/{n_passes} votes "
                        f"(reference offset {best_s:+d}, match {max(best_g, 0.0):.2f})"]
    changed: list[tuple[int, str, int, float, float]] = []
    weak_ref = 0
    for i, v in ties:
        local_best = None
        centre = best_s + int(round((i - len(A) // 2) * drift))
        for s in range(centre - 2, centre + 3):
            sc = _informative_window(A, R, names, i, s, REF_TIE_WINDOW, skip=i)
            if sc is not None and (local_best is None or sc > local_best[1]):
                local_best = (s, sc)
        if local_best is None or local_best[1] < REF_TIE_MIN_MATCH:
            weak_ref += 1
            continue
        ri = i + local_best[0]
        if ri < 0 or ri >= len(R):
            continue
        ref_bar = {v: R[ri].get(v)}
        cur_s, cur_w, _ = _slot_stitch_score({v: A[i].get(v)}, ref_bar, [v])
        cur = cur_s / cur_w if cur_w else 0.0
        col = (kept_meta[i].get("voice_cols") or {}).get(v) or []
        best = None
        for p, b in enumerate(col[:n_passes]):
            if b is None or not _bar_has_notes(b):
                continue
            cs, cw, _ = _slot_stitch_score({v: _norm_bar_for_stitch(b)}, ref_bar, [v])
            sc = cs / cw if cw else 0.0
            if best is None or sc > best[1]:
                best = (p, sc, b)
        if best is None or best[1] < REF_TIE_MIN_MATCH or best[1] < cur + REF_TIE_MARGIN:
            continue
        p, sc, b = best
        _old_sec = getattr(chosen_voices[v][i], "section", None) if i < len(chosen_voices[v]) else None
        _new_b = copy_bar(b)
        if _old_sec and not _new_b.section:
            _new_b.section = _old_sec
        chosen_voices[v][i] = _new_b
        vm = (kept_meta[i].get("voices") or {}).get(v)
        if vm is not None:
            vm["source"] = p
            vm["reason"] = (vm.get("reason", "") + "; " if vm.get("reason") else "") + "reference tie-break"
        A[i] = dict(A[i])
        A[i][v] = _norm_bar_for_stitch(chosen_voices[v][i])
        changed.append((i, v, p, sc, cur))
    notes.append(
        f"reference tie-break: {len(ties)} voice-bar(s) with <= {REF_TIE_MAX_VOTES}/{n_passes} votes; "
        f"{len(changed)} re-decided by the full-song pass (offset {best_s:+d}, overall match "
        f"{max(best_g, 0.0):.2f}; needs a local match >= {REF_TIE_MIN_MATCH:.2f}"
        + (f"; {weak_ref} skipped for a weak local match" if weak_ref else "") + ")"
    )
    for i, v, p, sc, cur in changed:
        notes.append(f"    bar {i + 1} {v}: took pass {_pn(p)}'s reading (reference match {sc:.2f} vs {cur:.2f})")
    return notes


# --- v2.1.0: low-vote edge bars and the trailing rest cap -------------------

# A bar is junk at the song's edges only with at most 1 vote and a slot
# confidence at or below this (1/5 votes and agreement <= 0.5 -> conf <= 0.15).
EDGE_REST_CONF = 0.15
# The intro backup rule looks at most this many bars / this share of the song.
LEAD_REST_MAX_BARS = 16
LEAD_REST_MAX_FRACTION = 0.25


def _bar_ranges(idx: list[int]) -> str:
    """[0, 1, 2, 5] -> '1-3, 6' (1-based)."""
    out: list[str] = []
    idx = sorted(set(idx))
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(f"{idx[i] + 1}" if i == j else f"{idx[i] + 1}-{idx[j] + 1}")
        i = j + 1
    return ", ".join(out)


def _voice_votes(kept_meta: list[dict], i: int, voice: str) -> Optional[int]:
    """Vote count for voice in slot i from the kept metadata, or None."""
    meta = kept_meta[i] if 0 <= i < len(kept_meta) else None
    vm = ((meta or {}).get("voices") or {}).get(voice) or {}
    if "votes" not in vm:
        return None
    try:
        return int(vm.get("votes") or 0)
    except (TypeError, ValueError):
        return None


def _slot_is_low_vote(voices: dict[str, list[Bar]], names: list[str], kept_meta: list[dict],
                      i: int, n_passes: int, conf_max: float = EDGE_REST_CONF) -> Optional[bool]:
    """True: every voice with notes has <= 1 vote and conf <= conf_max. None: slot silent / no meta."""
    meta = kept_meta[i] if 0 <= i < len(kept_meta) else None
    vm_all = (meta or {}).get("voices") or {}
    noted = False
    for v in names:
        b = voices.get(v, [])[i] if i < len(voices.get(v, [])) else None
        if b is None or not _bar_has_notes(b):
            continue
        noted = True
        vm = vm_all.get(v)
        if not vm or "votes" not in vm:
            return False
        votes = int(vm.get("votes") or 0)
        conf = bar_confidence(votes, n_passes, float(vm.get("agreement") or 0.0))
        if votes > 1 or conf > conf_max + 1e-9:
            return False
    return True if noted else None


def lead_low_vote_slots(voices, names, kept_meta, n_passes, conf_max: Optional[float] = None) -> list[int]:
    """Leading bars to rest out: low-vote noted bars before the first well-voted bar.

    v2.2.0 (item 18): the intro side uses LEAD_REST_CONF (~0.2), a bit looser
    than the strict trailing side.
    """
    cm = LEAD_REST_CONF if conf_max is None else conf_max
    n = max((len(voices.get(v, [])) for v in names), default=0)
    limit = min(LEAD_REST_MAX_BARS, int(n * LEAD_REST_MAX_FRACTION))
    out: list[int] = []
    for i in range(min(n, limit)):
        low = _slot_is_low_vote(voices, names, kept_meta, i, n_passes, cm)
        if low is None:
            continue
        if not low:
            break
        out.append(i)
    # Never rest out the whole song.
    return out if len(out) < n else []


def tail_low_vote_slots(voices, names, kept_meta, n_passes, conf_max: Optional[float] = None) -> list[int]:
    """Trailing bars to rest out (the v11 tail rule).

    Walks back from the end over rest bars; a noted bar is rested out only
    with 1 vote and conf <= TAIL_REST_CONF (v2.2.0: 0.22, so a lone 1-vote
    note at 0.21 goes too). The first bar with 2+ votes (a fade bar) stops
    the walk, so a long fade-out is always kept.
    """
    cm = TAIL_REST_CONF if conf_max is None else conf_max
    n = max((len(voices.get(v, [])) for v in names), default=0)
    out: list[int] = []
    for i in range(n - 1, -1, -1):
        low = _slot_is_low_vote(voices, names, kept_meta, i, n_passes, cm)
        if low is None:
            continue
        if not low:
            break
        out.append(i)
        if len(out) >= max(1, n // 4):
            break
    return sorted(out) if len(out) < n else []


def rest_out_slot(voices: dict[str, list[Bar]], names: list[str], i: int, expected: Fraction,
                  meter, length) -> None:
    """Replace slot ``i`` with whole-bar rests in every voice (key kept; chord symbols dropped)."""
    for v in names:
        bars = voices.get(v, [])
        if i >= len(bars):
            continue
        old = bars[i]
        _rb = _make_full_rest_bar(expected, meter, length, -1, i, v, old.key if old is not None else None)
        if old is not None and getattr(old, "section", None):
            _rb.section = old.section
        bars[i] = _rb


def _effective_trailing_rest_keep(
    voices: dict[str, list[Bar]],
    names: list[str],
    keep: int,
    music_end_s: Optional[float] = None,
    sec_per_bar: Optional[float] = None,
) -> tuple[int, int]:
    """v0.13.8 (item 1): keep trailing all-rest bars (e.g. ringing chord-rest outros) inside detected music_end_s.

    Returns (effective_keep, preserved_inside_music). Only excess trailing all-rest bars beyond the
    detected music end are capped.
    """
    base_keep = max(0, int(keep))
    if music_end_s is None or sec_per_bar is None or sec_per_bar <= 0 or not names:
        return base_keep, 0
    n = max((len(voices.get(v, [])) for v in names), default=0)
    if n == 0:
        return base_keep, 0
    run = 0
    for i in range(n - 1, -1, -1):
        if all(i >= len(voices.get(v, [])) or voices[v][i] is None or voices[v][i].is_rest_only()
               or voices[v][i].is_empty() for v in names):
            run += 1
        else:
            break
    if run <= base_keep:
        return base_keep, 0
    music_bars = int(math.ceil(float(music_end_s) / float(sec_per_bar) - 1e-6))
    tail_start = n - run
    inside_tail = max(0, min(n, music_bars) - tail_start)
    eff_keep = max(base_keep, inside_tail)
    preserved = max(0, inside_tail - base_keep)
    return eff_keep, preserved


def cap_trailing_rest_slots(
    voices: dict[str, list[Bar]],
    names: list[str],
    keep: int = 1,
    *,
    music_end_s: Optional[float] = None,
    sec_per_bar: Optional[float] = None,
) -> int:
    """Cap the trailing run of all-rest slots at keep (chord symbols on rests count as rest).

    v0.13.8 (item 1): when music_end_s and sec_per_bar are provided, trailing all-rest bars
    falling inside the detected music duration are preserved and only excess bars beyond it are capped.
    """
    if keep < 0 or not names:
        return 0
    eff_keep, _preserved = _effective_trailing_rest_keep(voices, names, keep, music_end_s, sec_per_bar)
    n = max((len(voices.get(v, [])) for v in names), default=0)
    run = 0
    for i in range(n - 1, -1, -1):
        if all(i >= len(voices.get(v, [])) or voices[v][i] is None or voices[v][i].is_rest_only()
               or voices[v][i].is_empty() for v in names):
            run += 1
        else:
            break
    remove = max(0, min(run - eff_keep, n - 1))
    if remove:
        for v in names:
            voices[v] = voices.get(v, [])[: n - remove]
    return remove


# --- v2.2.0 (v12) helpers ----------------------------------------------------

# Absolute-floor quality warning (item 5): outlier rejection is relative, so a
# song where every pass is weak rejects nothing. These floors only warn.
FLOOR_MEDIAN_CLEANLINESS = 0.55
FLOOR_MEDIAN_PASS_AGREEMENT = 0.25   # median share of identical sounding bars
FLOOR_MEDIAN_BAR_AGREEMENT = 0.60    # median per-bar vote agreement
# Edge rules (items 4, 18): a 1-vote bar at the very end is junk up to this
# confidence (1/4 votes after an outlier drop can reach 0.21-0.25) ...
TAIL_REST_CONF = 0.22
# ... and the intro backup rule accepts 1-vote bars up to this confidence.
LEAD_REST_CONF = 0.20


def _median_or_none(vals: list[float]) -> Optional[float]:
    """Median of the non-None values, or None if there are none."""
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    vals.sort()
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def absolute_floor_warnings(tunes: list["Tune"], scores: list[float], names: list[str]) -> list[str]:
    """WARNING lines when the passes are weak *overall* (v2.2.0, report only).

    Outlier rejection compares passes with each other, so when every pass is
    messy nothing is rejected and nothing is said. This adds an absolute
    floor: a median cleanliness below 0.55 or a median pass-to-pass agreement
    below 0.25 is reported. Busy or odd-meter music can trip it, so the line
    says it could be a false positive.
    """
    out: list[str] = []
    if len(tunes) < 3:
        return out
    med_c = _median_or_none(list(scores))
    try:
        _, info = find_outlier_passes(tunes, scores, names)
        med_a = _median_or_none([i.get("agreement") for i in info if i.get("agreement") is not None])
    except Exception:  # noqa: BLE001 - report only
        med_a = None
    bad = []
    if med_c is not None and med_c < FLOOR_MEDIAN_CLEANLINESS:
        bad.append(f"median pass cleanliness {med_c:.2f} (< {FLOOR_MEDIAN_CLEANLINESS:.2f})")
    if med_a is not None and med_a < FLOOR_MEDIAN_PASS_AGREEMENT:
        bad.append(f"median pass-to-pass agreement {med_a:.2f} (< {FLOOR_MEDIAN_PASS_AGREEMENT:.2f})")
    if bad:
        out.append(
            "WARNING: every pass looks weak overall: " + "; ".join(bad) + ". Outlier rejection only compares "
            "passes with each other, so it cannot help here; listen closely to the result. This could be a "
            "false positive on very busy, quiet or odd-meter music."
        )
    return out


def bar_agreement_floor_warning(agreements: list[Optional[float]]) -> list[str]:
    """Warning lines when the median per-bar agreement is below the floor."""
    med = _median_or_none([a for a in agreements if a is not None])
    if med is None or med >= FLOOR_MEDIAN_BAR_AGREEMENT:
        return []
    return [
        f"WARNING: the median per-bar vote agreement is only {med:.2f} (< {FLOOR_MEDIAN_BAR_AGREEMENT:.2f}); "
        "the passes disagree on most bars. This could be a false positive on busy or odd-meter music."
    ]


def _reading_votes(bar: Optional[Bar], col: list[Optional[Bar]], near: float = 0.92) -> int:
    """How many passes in ``col`` wrote (nearly) this bar, the bar itself included."""
    if bar is None:
        return 0
    n = 0
    for b in col or []:
        if b is None:
            continue
        if b is bar or bars_near_identical(bar, b, near):
            n += 1
    return max(n, 1)


def refresh_chosen_meta(chosen_voices: dict[str, list[Bar]], kept_meta: list[dict], names: list[str],
                        near: float = 0.92) -> int:
    """Re-score votes/agreement for bars a later step replaced (v2.2.0, item 2).

    The phrase lock, sparse refill and reference tie-break can swap the voted
    bar for another pass's reading, but the slot kept the old winner's votes
    and agreement, so the weakest-bars list (and the per-bar listing) scored
    a bar that is not in the output. Returns how many voice-bars were re-scored.
    """
    n_fix = 0
    for i, meta in enumerate(kept_meta):
        cols = meta.get("voice_cols") or {}
        vm_all = meta.get("voices") or {}
        for v in names:
            vm = vm_all.get(v)
            if not vm or i >= len(chosen_voices.get(v, [])):
                continue
            cur = chosen_voices[v][i]
            orig = vm.get("bar")
            if cur is None or orig is None or cur is orig:
                continue
            if cur.render(compact=True) == orig.render(compact=True):
                continue
            col = cols.get(v) or []
            src = vm.get("source")
            src_bar = col[src] if isinstance(src, int) and 0 <= src < len(col) else None
            vm["votes"] = _reading_votes(src_bar if src_bar is not None else cur, col, near)
            pool = [b for b in col if b is not None and b is not src_bar and not b.is_rest_only()]
            if pool and _bar_has_notes(cur):
                vm["agreement"] = sum(bar_similarity(cur, b) for b in pool) / len(pool)
            vm["bar"] = cur
            n_fix += 1
    return n_fix


def fix_riff_octave_flips(chosen_voices: dict[str, list[Bar]], kept_meta: list[dict], names: list[str],
                          near: float = 0.9) -> list[str]:
    """Undo a one-bar octave flip inside a repeating riff (v2.2.0, item 11).

    When the bars before and after a bar are the same riff, and this bar is
    that riff exactly one octave off, the bar is replaced by a pass's reading
    of it in the riff's octave, if any pass wrote one. Nothing is invented.
    """
    notes: list[str] = []
    for v in names:
        bars = chosen_voices.get(v) or []
        for i in range(1, len(bars) - 1):
            cur, prv, nxt = bars[i], bars[i - 1], bars[i + 1]
            if not (_bar_has_notes(cur) and _bar_has_notes(prv) and _bar_has_notes(nxt)):
                continue
            np_, nn = _norm_bar_for_stitch(prv), _norm_bar_for_stitch(nxt)
            if bar_similarity(np_, nn) < near:
                continue
            here = _norm_bar_for_stitch(cur)
            if bar_similarity(here, np_) >= near:
                continue
            flip = 0
            for k in (1, -1):
                if bar_similarity(_norm_bar_for_stitch(transpose_bar_octave(cur, -k)), np_) >= near:
                    flip = k
                    break
            if not flip:
                continue
            col = ((kept_meta[i].get("voice_cols") or {}).get(v) or []) if i < len(kept_meta) else []
            pick = None
            for p, b in enumerate(col):
                if b is not None and _bar_has_notes(b) and bar_similarity(_norm_bar_for_stitch(b), np_) >= near:
                    pick = (p, b)
                    break
            if pick is None:
                notes.append(f"{v} bar {i + 1}: riff bar sits one octave {'above' if flip > 0 else 'below'} "
                             "its neighbours and no pass wrote it in their octave; left as is")
                continue
            bars[i] = copy_bar(pick[1], meter=cur.meter, length=cur.length)
            vm = ((kept_meta[i].get("voices") or {}).get(v)) if i < len(kept_meta) else None
            if vm is not None:
                vm["source"] = pick[0]
                vm["reason"] = (vm.get("reason", "") + "; " if vm.get("reason") else "") + "riff octave fix"
            notes.append(f"{v} bar {i + 1}: riff octave flip fixed (took pass {_pn(pick[0])}'s reading in the "
                         "riff's octave)")
    return notes


def collapse_pair_rest_runs_ex(
    voices: dict[str, list[Bar]],
    voice_order: list[str],
    max_rest_bars: int,
    edges_only: bool = False,
    lead_edge: bool = True,
    tail_edge: bool = True,
) -> tuple[int, list[bool], list[int]]:
    """Rest-run collapse with an edges-only mode (v2.2.0, item 13).

    Like :func:`collapse_pair_rest_runs`, but returns the keep mask and the
    (0-based, pre-collapse) indices of the removed bars. With ``edges_only``
    only the leading run (if ``lead_edge``) and the trailing run (if
    ``tail_edge``) are collapsed; a rest run in the middle of the song is a
    real break and keeps its length, so later bars stay in time with the audio.
    """
    if max_rest_bars < 0 or not voice_order:
        return 0, [], []
    n = max((len(voices.get(v, [])) for v in voice_order), default=0)

    def coll(i: int) -> bool:
        """Local helper: True if slot i is a collapsible all-rest bar in every voice."""
        for v in voice_order:
            bars = voices.get(v, [])
            b = bars[i] if i < len(bars) else None
            if b is None or not b.is_collapsible_rest():
                return False
        return True

    flags = [coll(i) for i in range(n)]
    lead_end = 0
    while lead_end < n and flags[lead_end]:
        lead_end += 1
    tail_start = n
    while tail_start > lead_end and flags[tail_start - 1]:
        tail_start -= 1
    keep = [True] * n
    removed: list[int] = []
    run = 0
    for i in range(n):
        if not flags[i]:
            run = 0
            continue
        run += 1
        if run <= max_rest_bars:
            continue
        if edges_only:
            at_lead = i < lead_end and lead_edge
            at_tail = i >= tail_start and tail_edge
            if not (at_lead or at_tail):
                continue
        keep[i] = False
        removed.append(i)
    if removed:
        for v in voice_order:
            voices[v] = [b for b, k in zip(voices[v], keep) if k]
    return len(removed), keep, removed


# --- v2.2.0: echo licks (item 7) ---------------------------------------------

ECHO_MATCH = 0.85      # Ins bar vs the previous bar's Vocal
ECHO_OTHER_MAX = 0.60  # ... and clearly NOT the current Vocal / a repeating vamp


def _note_count(bar: Optional[Bar]) -> int:
    """Number of notes in a bar."""
    return sum(1 for t in (bar.tokens if bar else []) if t.kind == "note")


def find_echo_licks(voices: dict[str, list[Bar]], names: list[str]) -> list[int]:
    """Slots whose Ins bar echoes the previous bar's Vocal lick (v2.2.0).

    SheetSage2 sometimes writes a sung lick on Vocal and then the same lick
    again on Ins one bar later (a misaligned span). After ``vocal_to_ins``
    the lick plays twice (a stutter). A slot counts when the Ins bar matches
    the previous Vocal bar (>= 0.85, at least 3 notes) but neither the
    current Vocal bar nor a repeat of the previous Vocal (a vamp) explains it.
    """
    if "Vocal" not in names or "Ins" not in names:
        return []
    vb, ib = voices.get("Vocal") or [], voices.get("Ins") or []
    out: list[int] = []
    for i in range(1, min(len(vb), len(ib))):
        ins, pv, cv = ib[i], vb[i - 1], vb[i]
        if _note_count(ins) < 3 or _note_count(pv) < 3:
            continue
        n_ins, n_pv = _norm_bar_for_stitch(ins), _norm_bar_for_stitch(pv)
        if bar_similarity(n_ins, n_pv) < ECHO_MATCH:
            continue
        if _bar_has_notes(cv):
            n_cv = _norm_bar_for_stitch(cv)
            if bar_similarity(n_ins, n_cv) >= ECHO_OTHER_MAX or bar_similarity(n_cv, n_pv) >= ECHO_OTHER_MAX:
                continue
        # The previous Ins bar already doubling that lick means Ins simply holds it (not an echo).
        if i - 1 < len(ib) and _bar_has_notes(ib[i - 1]) and \
                bar_similarity(_norm_bar_for_stitch(ib[i - 1]), n_pv) >= ECHO_MATCH:
            continue
        out.append(i)
    return out


def drop_echo_lick_bars(voices: dict[str, list[Bar]], names: list[str], idx: list[int]) -> None:
    """Turn the Ins bar of each echo slot into rests (chord symbols kept)."""
    for i in idx:
        bars = voices.get("Ins") or []
        if i >= len(bars):
            continue
        bars[i] = _rest_bar_keep_chords(bars[i])


def echo_lick_lines(idx: list[int], enabled: bool, offset: int = 0) -> list[str]:
    """Report lines for Ins bars that only echo the previous Vocal lick (HINT when the option is off)."""
    if not idx:
        return []
    s = _bar_ranges([i + offset for i in idx])
    if enabled:
        return [f"drop_echo_licks: Ins bar(s) {s} echoed the previous bar's Vocal lick; rested out (Vocal kept)."]
    return [
        f"HINT: bar(s) {s} look like an Ins echo of the previous bar's Vocal lick (it would play twice "
        "after vocal_to_ins); this could be a false positive; consider drop_echo_licks = true."
    ]


# --- v2.2.0: real odd-meter bars written inline (item 6) ----------------------

def odd_meter_slots(voices: dict[str, list[Bar]], names: list[str], meter, length) -> list[tuple[int, tuple[int, int]]]:
    """Slots that hold a real odd bar padded to a full bar: [(index, odd meter)].

    The bar must carry ``odd_meter`` (set when a majority-voted odd bar was
    padded) in a voice with notes, and every voice must end in a rest that
    covers the padding, so trimming it removes nothing but the padding.
    """
    out: list[tuple[int, tuple[int, int]]] = []
    n = max((len(voices.get(v, [])) for v in names), default=0)
    full = expected_bar_units(meter, length)
    if full is None:
        return out
    for i in range(n):
        odd = None
        for v in names:
            b = voices.get(v, [])[i] if i < len(voices.get(v, [])) else None
            if b is not None and b.odd_meter and b.odd_meter != meter:
                odd = b.odd_meter
                if _bar_has_notes(b):
                    break
        if odd is None:
            continue
        own = expected_bar_units(odd, length)
        if own is None or own <= 0 or own >= full:
            continue
        pad = full - own
        ok_all = True
        for v in names:
            b = voices.get(v, [])[i] if i < len(voices.get(v, [])) else None
            if b is None:
                continue
            if b.duration() != full or _trailing_rest_units(b) < pad:
                ok_all = False
                break
        if ok_all:
            out.append((i, odd))
    return out


def _trim_trailing_rest(bar: Bar, amount: Fraction) -> Bar:
    """Remove amount of trailing rest from a bar (returns the shortened bar)."""
    nb = copy_bar(bar)
    left = Fraction(amount)
    toks = list(nb.tokens)
    for k in range(len(toks) - 1, -1, -1):
        if left <= 0:
            break
        t = toks[k]
        if t.kind in ("ws", "barline") or _is_quote_token(t):
            continue
        if t.kind != "rest":
            break
        if t.duration <= left:
            left -= t.duration
            toks[k] = None  # type: ignore[call-overload]
        else:
            toks[k] = _make_rest_token(t.duration - left)
            left = Fraction(0)
    nb.tokens = [t for t in toks if t is not None]
    nb.raw = nb.render()
    return nb


def apply_inline_odd_meters(voices: dict[str, list[Bar]], names: list[str],
                            slots: list[tuple[int, tuple[int, int]]], meter, length) -> None:
    """Trim each slot's padding and mark it to be written as an inline [M:..] bar."""
    full = expected_bar_units(meter, length) or Fraction(0)
    for i, odd in slots:
        own = expected_bar_units(odd, length) or full
        for v in names:
            bars = voices.get(v, [])
            if i >= len(bars) or bars[i] is None:
                continue
            nb = _trim_trailing_rest(bars[i], full - own)
            nb.inline_meter = odd
            nb.odd_meter = odd
            bars[i] = nb


def _odd_agree_text(slots: list[tuple[int, tuple[int, int]]], agree: Optional[dict], offset: int = 0) -> str:
    """'; all 5 passes agree on these bars' / '; all 5 passes agree on bar 28' (v2.2.1)."""
    if not agree:
        return ""
    full, n_pass = [], None
    for i, _m in slots:
        a = agree.get(i)
        if not a:
            continue
        votes, n = a
        if n and n >= 2 and votes is not None and votes >= n:
            full.append(i + offset)
            n_pass = n
    if not full:
        return ""
    if len(full) == len(slots):
        return f"; all {n_pass} passes agree on {'this bar' if len(full) == 1 else 'these bars'}"
    return f"; all {n_pass} passes agree on bar(s) {_bar_ranges(full)}"


INLINE_METER_NOTE = ("Note: YuE2 may lose track of the bar count after an inline meter change and repeat a short "
                     "phrase; if the render loops, keep the padded version.")
INLINE_METER_CAUTION = ("Caution: YuE2 may not track bar position reliably across meter changes; if the render loops "
                        "after one of these bars, re-run with inline_odd_meters off.")


# v0.13.7 (item 4c): a real short bar that ALL passes agree on (at least this many passes) is kept as a
# short bar by default (own-line M: in both voices); lower-agreement short bars stay padded unless
# inline_odd_meters is on.
KEEP_SHORT_MIN_PASSES = 3


def odd_slots_all_agree(slots: list, agree: Optional[dict], rest_slots: Optional[set[int]] = None) -> list:
    """The odd slots kept as short bars by default (v0.13.7 item 4c; v0.13.8 item 3/4b).

    Note-bearing short bars require all voting passes to agree (votes >= n >= KEEP_SHORT_MIN_PASSES).
    Rest-only short bars after the first note (rest_slots) are accepted on majority agreement
    (votes >= n // 2 + 1, e.g. 3/5).
    """
    out = []
    rs = rest_slots or set()
    for i, m in slots or []:
        a = (agree or {}).get(i)
        if not a:
            continue
        votes, n = a
        if not (n and n >= KEEP_SHORT_MIN_PASSES and votes is not None):
            continue
        need = (n // 2 + 1) if i in rs else n
        if votes >= need:
            out.append((i, m))
    return out


def odd_slot_agree(i: int, vote_of, voices: list, bars_of) -> Optional[int]:
    """Lowest vote count over the voices with notes in slot i; all voices when it is a rest bar (v0.13.7)."""
    with_notes = [v for v in voices if _bar_has_notes(bars_of(v))]
    use = with_notes or list(voices)
    vs = [vote_of(v) for v in use]
    vs = [x for x in vs if isinstance(x, int)]
    return min(vs) if vs else None


def kept_short_bar_lines(kept: list, offset: int = 0, agree: Optional[dict] = None) -> list:
    """Report line for the real short bars kept by default (v0.13.7 item 4c; v0.13.8 item 3/4b)."""
    if not kept:
        return []
    by_m: dict = defaultdict(list)
    for i, m in kept:
        by_m[m].append(i + offset)
    parts = [f"bar(s) {_bar_ranges(ix)} as M:{format_meter(m)}" for m, ix in by_m.items()]
    agree_s = _odd_agree_text(kept, agree, offset)
    if agree_s:
        agree_tag = agree_s.replace("; all", " (all", 1) + ")"
    elif agree:
        maj = [f"bar {i + offset + 1}: {agree[i][0]}/{agree[i][1]}" for i, _m in kept if i in agree]
        agree_tag = f" (majority agreed: {', '.join(maj)})" if maj else ""
    else:
        agree_tag = ""
    return ["Real short bars kept: " + "; ".join(parts) + agree_tag
            + ". They are written as short bars with the meter change on its own "
            "line in both voices, like plain SheetSage (the main meter resumes after), instead of being "
            "padded with rest."]


def odd_meter_lines(slots: list[tuple[int, tuple[int, int]]], enabled: bool, offset: int = 0,
                    agree: Optional[dict] = None, kept: Optional[list] = None) -> list[str]:
    """Report line for real odd bars; ``agree`` = {slot: (votes, n_passes)} (v2.2.1).

    v0.13.7: ``kept`` = slots kept as short bars by default (all passes agree); they get their own
    'Real short bars kept' line and the HINT covers only the bars that stay padded.
    """
    if not slots:
        return []
    if not enabled and kept:
        ks = {i for i, _m in kept}
        rest = [(i, m) for i, m in slots if i not in ks]
        return kept_short_bar_lines(kept, offset, agree) + (
            odd_meter_lines(rest, False, offset, agree) if rest else [])
    by_m: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, m in slots:
        by_m[m].append(i + offset)
    parts = [f"bar(s) {_bar_ranges(ix)} as M:{format_meter(m)}" for m, ix in by_m.items()]
    agree_s = _odd_agree_text(slots, agree, offset)
    if enabled:
        return ["inline_odd_meters: wrote " + "; ".join(parts)
                + f" (short bars, with the meter change on its own line in both voices; padding rests removed; "
                  f"the main meter resumes after){agree_s}.",
                INLINE_METER_CAUTION]
    return [
        "HINT: " + "; ".join((f"bars {_bar_ranges(ix)} look like real M:{format_meter(m)} bars padded with rest"
                              if len(ix) > 1 else
                              f"bar {_bar_ranges(ix)} looks like a real M:{format_meter(m)} bar padded with rest")
                             for m, ix in by_m.items())
        + agree_s
        + "; consider inline_odd_meters = true. " + INLINE_METER_NOTE
    ]


# v0.13.5: many real 3/4 bars padded to 4/4 = the song may be in 7/4 or 5/4 (a needs-a-look WARNING).
ODD_PAD_WARN_MIN_BARS = 8       # this many padded 3/4 bars always counts as many ...
ODD_PAD_WARN_MIN_SHARE = 0.05   # ... and so does this share of the bars (but never fewer than the floor)
ODD_PAD_WARN_FLOOR = 5
ODD_PAD_WARN_AGREE = 0.6        # a bar counts as agreed when at least 60% of the voting passes have it


def _three_beat(m) -> bool:
    """True for a bar of three quarter beats (3/4, 6/8)."""
    try:
        return m is not None and m[1] > 0 and Fraction(m[0], m[1]) == Fraction(3, 4)
    except (TypeError, IndexError):
        return False


def _one_beat(m) -> bool:
    """True for a bar of one quarter beat (1/4, 2/8) (v0.13.6)."""
    try:
        return m is not None and m[1] > 0 and Fraction(m[0], m[1]) == Fraction(1, 4)
    except (TypeError, IndexError):
        return False


def odd_padded_warning_lines(slots, agree: Optional[dict], n_bars: int, enabled: bool, meter=None) -> list:
    """Plain WARNING when many bars look like real 3/4 bars padded with rest in a 4/4 song (v0.13.5).

    v0.13.6 (item 6): a 2/4 song counts its padded 1-beat bars (M:1/4 padded to 2/4) the same way.

    Fires only when the pattern is strong: at least min(8, 5% of the bars) such bars (never fewer than 5),
    with most of them agreed by most of the voting passes. A song with only a few padded bars stays quiet.
    The HINT that lists the bars stays as it was. Nothing fires when inline_odd_meters is already on.
    """
    if enabled or not slots:
        return []
    cm = canon_2_4_4_4(meter) if meter is not None else _M44
    if cm not in (_M44, _M24):
        return []
    odd = [i for i, m in slots if (_three_beat(m) if cm == _M44 else _one_beat(m))]
    need = max(ODD_PAD_WARN_FLOOR, min(ODD_PAD_WARN_MIN_BARS, int(math.ceil(ODD_PAD_WARN_MIN_SHARE * max(0, n_bars)))))
    if len(odd) < need:
        return []
    if agree:
        good = 0
        for i in odd:
            a = agree.get(i)
            if a and a[1] and a[0] is not None and a[0] >= math.ceil(ODD_PAD_WARN_AGREE * a[1] - 1e-9):
                good += 1
        if good * 2 < len(odd):
            return []
    if cm == _M24:
        return [f"WARNING: This song may have bars of uneven length (like 3/4 or 5/4 parts). SheetSage2 wrote it "
                f"in 2/4, so {len(odd)} bars came out as a 1-beat short bar padded with rest. The ABC may not line "
                "up well. Try turning on inline_odd_meters (advanced). This could be a false positive."]
    return [f"WARNING: This song may be in an odd meter like 7/4 or 5/4. SheetSage2 writes everything in 4/4, "
            f"so {len(odd)} bars came out as a short bar padded with rest. The ABC may not line up well. "
            "Try turning on inline_odd_meters (advanced). This could be a false positive."]


def odd_padding_info(slots, meter, length, inline: bool = False) -> dict:
    """How much rest padding the short bars got, in bars (v0.13.6, item 5).

    slots = odd_meter_slots() result. With inline_odd_meters on the padding is removed, so it is 0.
    Returns {"count": short bars, "bars": padding in whole bars (a 1/4 bar padded to 2/4 adds 0.5)}.
    """
    if inline or not slots:
        return {"count": 0, "bars": 0.0}
    full = expected_bar_units(meter or (4, 4), length or (1, 8))
    if not full:
        return {"count": 0, "bars": 0.0}
    tot = Fraction(0)
    n = 0
    for _i, m in slots:
        own = expected_bar_units(m, length or (1, 8))
        if own is None or own <= 0 or own >= full:
            continue
        tot += (full - own) / full
        n += 1
    return {"count": n, "bars": float(tot)}


# --- v2.2.0: respelling (items 20, 21) -----------------------------------------

_ACC_SEMI = {"^^": 2, "^": 1, "=": 0, "": 0, "_": -1, "__": -2}
_LETTER_ORDER = "CDEFGAB"


def _octave_no(letter: str, marks: str) -> int:
    """Octave number of a pitch letter with its apostrophe/comma marks."""
    return (0 if letter.isupper() else 1) + marks.count("'") - marks.count(",")


def _abs_pitch(letter: str, marks: str, acc: str) -> int:
    """Absolute pitch number from letter, octave marks and accidental."""
    return _octave_no(letter, marks) * 12 + _LETTER_STEPS[letter.upper()] + _ACC_SEMI.get(acc, 0)


def _letter_text(up: str, octave: int) -> str:
    """ABC letter text for a pitch class in an octave."""
    if octave >= 1:
        return up.lower() + "'" * (octave - 1)
    return up + "," * (-octave)


def _spellings(abs_p: int) -> list[tuple[str, int, str]]:
    """Every (letter, octave, acc) with a single or no accidental that sounds ``abs_p``."""
    out = []
    for up in _LETTER_ORDER:
        for acc in ("=", "^", "_"):
            rem = abs_p - _LETTER_STEPS[up] - _ACC_SEMI[acc]
            if rem % 12 == 0:
                out.append((up, rem // 12, acc))
    return out


def _pick_spelling(abs_p: int, sig: dict[str, str], prefer: str = "") -> tuple[str, int, str]:
    """Choose the spelling (letter, accidental) of an absolute pitch that suits the key signature."""
    cands = _spellings(abs_p)

    def rank(c):
        """Local helper: ranking key for a candidate spelling."""
        up, _o, acc = c
        return (0 if sig.get(up, "=") == acc else 1, 0 if acc == "=" else 1, 0 if acc == prefer else 1)

    return min(cands, key=rank)


def respell_bar(bar: Bar, src_sig: dict[str, str], dst_sig: dict[str, str],
                change_key: bool = False, fix_doubles: bool = True) -> tuple[Bar, int]:
    """Rewrite a bar's pitch spellings; the sound never changes (v2.2.0).

    * ``fix_doubles``: ``^^f`` / ``__b`` become a plain note that sounds the
      same (``^^f`` -> ``g``, written ``=g`` when the key alters G).
    * ``change_key``: the bar is re-spelled for ``dst_sig`` (another key),
      preferring a spelling that needs no accidental in the new key.

    Accidentals are resolved with the per-letter bar rule on the way in and
    written explicitly whenever either the per-letter or the per-octave rule
    would read them differently on the way out. Returns (bar, notes changed).
    """
    b = copy_bar(bar)
    read: dict[str, str] = {}
    w_letter: dict[str, str] = {}
    w_oct: dict[tuple[str, int], str] = {}
    changed = 0

    def sub(m: "re.Match") -> str:
        """Local helper: regex substitution callback that respells one note."""
        nonlocal changed
        acc, letter, marks = m.groups()
        up = letter.upper()
        if acc:
            read[up] = acc
        racc = read.get(up, src_sig.get(up, "="))
        octave = _octave_no(letter, marks)
        abs_p = _abs_pitch(letter, marks, racc)
        new_up, new_o, new_acc = up, octave, ("=" if racc in ("", "=") else racc)
        if fix_doubles and racc in ("^^", "__"):
            new_up, new_o, new_acc = _pick_spelling(abs_p, dst_sig, "^" if racc == "^^" else "_")
        elif change_key and new_acc != dst_sig.get(up, "="):
            alt = [c for c in _spellings(abs_p) if dst_sig.get(c[0], "=") == c[2]]
            if alt:
                new_up, new_o, new_acc = alt[0]
        default = dst_sig.get(new_up, "=")
        need = new_acc != w_letter.get(new_up, default) or new_acc != w_oct.get((new_up, new_o), default)
        w_letter[new_up] = new_acc
        w_oct[(new_up, new_o)] = new_acc
        text = (new_acc if need else "") + _letter_text(new_up, new_o)
        if text != m.group(0):
            changed += 1
        return text

    for t in b.tokens:
        if t.kind != "note" or not t.raw:
            continue
        raw = t.raw
        if raw.startswith("["):
            end = raw.find("]")
            if end <= 0:
                continue
            inner = _PITCH_RE.sub(sub, raw[1:end])
            t.raw = "[" + inner + raw[end:]
            t.pitch = _chord_pitch_id(inner)
        else:
            m = _PITCH_RE.search(raw)
            if not m:
                continue
            new = sub(m)
            t.raw = raw[: m.start()] + new + raw[m.end():]
            if t.pitch:
                t.pitch = new
    b.raw = b.render()
    return b, changed


def _bar_has_double_acc(bar: Optional[Bar]) -> bool:
    """True if the bar contains a double sharp or flat."""
    return bar is not None and any(t.kind == "note" and ("^^" in t.raw or "__" in t.raw) for t in bar.tokens)


def respell_double_accidentals(voices: dict[str, list[Bar]], names: list[str],
                               default_key: Optional[str] = None) -> list[tuple[str, int]]:
    """Replace ``^^x`` / ``__x`` with plain notes in every bar (same sound). Returns (voice, bar) list."""
    done: list[tuple[str, int]] = []
    for v in names:
        bars = voices.get(v, [])
        for i, bar in enumerate(bars):
            if not _bar_has_double_acc(bar):
                continue
            sig = key_signature(_norm_key(bar.key) or default_key or "C")
            if sig is None:
                continue
            nb, n = respell_bar(bar, sig, sig, change_key=False, fix_doubles=True)
            if n:
                bars[i] = nb
                done.append((v, i))
    return done


def _slot_key_of(voices: dict[str, list[Bar]], names: list[str], i: int) -> Optional[str]:
    """Key (K:) in force at slot i, or None."""
    cnt: Counter = Counter()
    for v in names:
        bars = voices.get(v, [])
        if i < len(bars) and bars[i] is not None and _norm_key(bars[i].key):
            cnt[_norm_key(bars[i].key)] += 1
    return cnt.most_common(1)[0][0] if cnt else None


def unify_overlap_keys(out: dict[str, list[Bar]], names: list[str], lo: int, hi: int, cut: int,
                       bars_per_line: int = 4) -> list[str]:
    """One key change across the overlap instead of a ping-pong (v2.2.0, item 21).

    When the voted overlap mixes bars from halves in different keys, the
    slot keys flip back and forth (bar 54 K:Eb, 55 K:A, 56 K:Eb ...). The key
    before the overlap and the key after it are kept; one change point is
    chosen inside it (fewest re-spelled bars, then the stitch bar, then a line
    start), and the bars on the wrong side are re-spelled into their side's
    key (same sound). Returns report lines.
    """
    n = max((len(out.get(v, [])) for v in names), default=0)
    lo, hi = max(0, lo), min(n, hi)
    if hi - lo < 2:
        return []
    keys = [_slot_key_of(out, names, i) for i in range(n)]
    prev = keys[lo - 1] if lo > 0 else keys[lo]
    flips = 0
    p_key = prev
    for i in range(lo, min(n, hi + 1)):
        k = keys[i] or p_key
        if k != p_key:
            flips += 1
        p_key = k
    if flips < 2:
        return []
    k_a = prev
    k_b = keys[hi] if hi < n and keys[hi] else (keys[hi - 1] or k_a)
    sa, sb = key_signature(k_a), key_signature(k_b)
    if sa is None or sb is None:
        return [f"Key: the overlap switches keys {flips} times but a key could not be read; left as is."]
    bpl = max(1, int(bars_per_line))
    best = None
    for p in range(lo, hi + 1):
        cost = sum(1 for i in range(lo, p) if (keys[i] or k_a) != k_a) + \
            sum(1 for i in range(p, hi) if (keys[i] or k_b) != k_b)
        rank = (cost, 0 if p == cut else 1, 0 if p % bpl == 0 else 1, abs(p - cut))
        if best is None or rank < best[0]:
            best = (rank, p)
    p = best[1] if k_a != k_b else hi
    resp: list[int] = []
    for i in range(lo, hi):
        want = k_a if i < p else k_b
        have = keys[i] or want
        if have == want:
            continue
        src = key_signature(have)
        dst = sa if want == k_a else sb
        if src is None:
            continue
        for v in names:
            bars = out.get(v, [])
            if i < len(bars) and bars[i] is not None:
                nb, _ = respell_bar(bars[i], src, dst, change_key=True, fix_doubles=True)
                nb.key = want
                bars[i] = nb
        resp.append(i)
    if not resp:
        return []
    where = f"one key change at bar {p + 1} (K:{k_b})" if k_a != k_b and p < n else f"kept K:{k_a} throughout"
    return [f"Key: the overlap switched keys {flips} times (bars {lo + 1}-{hi}); re-spelled bar(s) "
            f"{_bar_ranges(resp)} into the neighbouring key (same notes), {where}."]


# --- v2.2.1: key-change sanity check between split halves (item 8) ----------

KEY_FIT_MARGIN = 0.05        # half 2 fits half 1's key "about as well" within this
KEY_SHIFT_MIN = 0.15         # half 2 must prefer its key this much more than half 1 does
KEY_DOUBLE_PENALTY = 0.15    # ... plus this when half 2 needed double-sharp/flat respelling
KEY_WEAK_EXTRA = 0.10        # a kept change this close to the bar is "weak evidence"
KEY_MIN_NOTES = 12           # fewer pitched notes than this in half 2: no evidence for a change
KEY_MIN_PITCHES = 4          # ... or fewer distinct pitch classes (one-note rap lines)


def _key_scale_pcs(k: Optional[str]) -> Optional[set[int]]:
    """Pitch classes of a key's scale, or None for an unknown key."""
    sig = key_signature(k)
    if sig is None:
        return None
    return {(_LETTER_STEPS[L] + _ACC_SEMI.get(sig.get(L, "="), 0)) % 12 for L in "CDEFGAB"}


def _bar_pitch_classes(bar: Optional[Bar], sig: dict[str, str]) -> list[tuple[int, float]]:
    """(pitch class, weight = duration) of every sounding note, with the per-letter bar accidental rule."""
    out: list[tuple[int, float]] = []
    if bar is None:
        return out
    read: dict[str, str] = {}
    for t in bar.tokens:
        if t.kind != "note" or not t.raw:
            continue
        raw = t.raw
        if raw.startswith("["):
            end = raw.find("]")
            ms = list(_PITCH_RE.finditer(raw[1:end] if end > 0 else raw[1:]))
        else:
            m1 = _PITCH_RE.search(raw)
            ms = [m1] if m1 else []
        w = float(t.duration) if t.duration else 1.0
        for m in ms:
            acc, letter, _marks = m.groups()
            up = letter.upper()
            if acc:
                read[up] = acc
            a = read.get(up, sig.get(up, "="))
            out.append(((_LETTER_STEPS[up] + _ACC_SEMI.get(a, 0)) % 12, w))
    return out


def _pc_histogram(voices: dict[str, list[Bar]], names: list[str], lo: int, hi: int,
                  default_key: str) -> tuple[Counter, int]:
    """Histogram of pitch classes over slots lo..hi; returns (Counter, total notes)."""
    hist: Counter = Counter()
    n_notes = 0
    for v in names:
        for b in voices.get(v, [])[lo:hi]:
            sig = key_signature(_norm_key(b.key) or default_key) or key_signature(default_key) or {}
            for pc, w in _bar_pitch_classes(b, sig):
                hist[pc] += w
                n_notes += 1
    return hist, n_notes


def _key_fit(hist: Counter, k: Optional[str]) -> Optional[float]:
    """How well a pitch histogram fits key k (0-1), or None."""
    pcs = _key_scale_pcs(k)
    tot = sum(hist.values())
    if pcs is None or tot <= 0:
        return None
    return sum(w for pc, w in hist.items() if pc in pcs) / tot


def half_key_decision(v1: dict[str, list[Bar]], v2: dict[str, list[Bar]], names: list[str],
                      k1: str, k2: str, double_respells2: int = 0) -> dict:
    """Should half 2's different key be kept? (v2.2.1, item 8)

    Pitch classes (weighted by duration) of half 2 are scored against both
    keys' scales; the same is done for half 1. Half 2's key is kept only when
    half 2 fits it clearly better (by ``KEY_FIT_MARGIN``) AND half 2 prefers it
    clearly more than half 1 does (by ``KEY_SHIFT_MIN``; a real modulation
    changes the notes, two readings of the same material do not). Double
    sharps/flats that half 2 needed in its key are a red flag (the bar is
    raised by ``KEY_DOUBLE_PENALTY``). Too few notes or pitch classes in half
    2 (one-note rap lines) is no evidence for a change. Returns
    {"keep_change", "weak", "reason", "fit": {...}, "lines"}.
    """
    res: dict = {"keep_change": True, "weak": False, "reason": "", "fit": {}, "lines": []}
    nk1, nk2 = _norm_key(k1) or "C", _norm_key(k2) or "C"
    if nk1 == nk2 or _key_scale_pcs(nk1) is None or _key_scale_pcs(nk2) is None:
        res["reason"] = "keys equal or unreadable"
        return res
    n1 = max((len(v1.get(v, [])) for v in names), default=0)
    n2 = max((len(v2.get(v, [])) for v in names), default=0)
    h1, _c1 = _pc_histogram(v1, names, 0, n1, nk1)
    h2, c2 = _pc_histogram(v2, names, 0, n2, nk2)
    tot2 = sum(h2.values())
    distinct = sum(1 for _pc, w in h2.items() if tot2 and w / tot2 >= 0.03)
    f1k1, f1k2 = _key_fit(h1, nk1), _key_fit(h1, nk2)
    f2k1, f2k2 = _key_fit(h2, nk1), _key_fit(h2, nk2)
    res["fit"] = {"h1": (f1k1, f1k2), "h2": (f2k1, f2k2), "notes2": c2, "pitches2": distinct,
                  "doubles2": int(double_respells2 or 0)}
    red = int(double_respells2 or 0) > 0
    need_shift = KEY_SHIFT_MIN + (KEY_DOUBLE_PENALTY if red else 0.0)
    d1 = (f1k2 - f1k1) if (f1k1 is not None and f1k2 is not None) else 0.0
    d2 = (f2k2 - f2k1) if (f2k1 is not None and f2k2 is not None) else 0.0
    res["fit"].update(d1=d1, d2=d2, shift=d2 - d1, need=need_shift)
    fit_s = (f"half 2 fits K:{nk1} {f2k1 if f2k1 is not None else 0:.2f} vs K:{nk2} "
             f"{f2k2 if f2k2 is not None else 0:.2f}; half 1 fits K:{nk1} {f1k1 if f1k1 is not None else 0:.2f} "
             f"vs K:{nk2} {f1k2 if f1k2 is not None else 0:.2f}")
    red_s = (f"; half 2 needed double-sharp/flat respelling in {int(double_respells2)} voice-bar(s), a red flag"
             if red else "")
    if c2 < KEY_MIN_NOTES or distinct < KEY_MIN_PITCHES:
        res.update(keep_change=False, reason=f"half 2 has too few pitched notes ({c2}) or pitch classes "
                                             f"({distinct}) to show a key change")
    elif d2 <= KEY_FIT_MARGIN:
        res.update(keep_change=False, reason=(f"half 2's notes fit K:{nk1} better than K:{nk2}" if d2 < -KEY_FIT_MARGIN
                                              else f"half 2's notes fit K:{nk1} about as well as K:{nk2}"))
    elif d2 - d1 < need_shift:
        res.update(keep_change=False, reason=f"half 1's notes lean toward K:{nk2} about as much as half 2's "
                                             "(the same material read in two keys, not a modulation)")
    else:
        res["reason"] = f"half 2's notes clearly move toward K:{nk2}"
        res["weak"] = red or (d2 - d1 < need_shift + KEY_WEAK_EXTRA)
    res["fit_text"] = fit_s + red_s
    return res


def respell_voices_to_key(voices: dict[str, list[Bar]], names: list[str], from_key: str, to_key: str) -> int:
    """Re-spell every bar in ``from_key`` (or with no key) into ``to_key``; same sound. Returns bars changed."""
    src, dst = key_signature(from_key), key_signature(to_key)
    if src is None or dst is None:
        return 0
    nf = _norm_key(from_key)
    n = 0
    for v in names:
        bars = voices.get(v, [])
        for i, b in enumerate(bars):
            if b is None or (_norm_key(b.key) not in (None, nf)):
                continue
            nb, _c = respell_bar(b, src, dst, change_key=True, fix_doubles=True)
            nb.key = to_key
            bars[i] = nb
            n += 1
    return n


# --- v2.2.0: odd-meter cycle detection and re-bar (item 24) --------------------

ODD_CYCLE_MIN_STRENGTH = 0.55   # share of onsets that repeat exactly one cycle later
ODD_CYCLE_MARGIN = 0.20         # ... this much better than the bar length itself
ODD_CYCLE_WINDOW_BARS = 8
ODD_CYCLE_MIN_COVERAGE = 0.6    # re-bar only when the cycle holds over most of the song
ODD_CYCLE_MAX_BEATS = 12


def _onset_grid(bars: list[Bar], cell: Fraction) -> tuple[dict[int, int], dict[int, Fraction], int, list[int]]:
    """Onset cell -> top pitch height, onset cell -> duration, total cells, first cell of each bar."""
    onsets: dict[int, int] = {}
    durs: dict[int, Fraction] = {}
    pos = Fraction(0)
    bar_cells: list[int] = []
    tied = False
    for b in bars:
        bar_cells.append(int(pos / cell))
        for t in b.tokens if b is not None else []:
            if t.kind not in ("note", "rest") or t.duration <= 0:
                continue
            if t.kind == "note" and not tied:
                q = pos / cell
                if q.denominator == 1:
                    hs = [_pitch_height(p) for p in _note_pitches(t)]
                    if hs:
                        onsets[int(q)] = max(hs)
                        durs[int(q)] = t.duration
            tied = t.kind == "note" and t.raw.rstrip().endswith("-")
            pos += t.duration
    return onsets, durs, int(pos / cell), bar_cells


def _lag_strength(onsets: dict[int, int], lag: int, lo: int = 0, hi: Optional[int] = None,
                  total: Optional[int] = None) -> Optional[float]:
    """Strength of a repeat at the given lag (in bar onsets) between lo and hi; None when there is not enough data."""
    hits = tot = 0
    for t, h in onsets.items():
        if t < lo or (hi is not None and t >= hi):
            continue
        if total is not None and t + lag >= total:
            continue
        tot += 1
        if onsets.get(t + lag) == h:
            hits += 1
    return hits / tot if tot >= 8 else None


def odd_meter_disagreement_lines(readings: list[tuple[str, Optional[tuple[int, int]]]]) -> list[str]:
    """WARNING when halves or passes disagree between 2/4 and 4/4 (v2.2.2).

    ``readings`` = [(label, meter), ...] (one per half or pass). SheetSage2
    folds a 5/4 or 7/4 song into 2/4 and 4/4 bars, so a split between the two
    meters is a sign of an odd meter. The line says it could be a false positive.
    """
    got = [(lab, m) for lab, m in readings if m]
    metr = {tuple(m) for _l, m in got}
    if not ((2, 4) in metr and (4, 4) in metr):
        return []
    def _g(mm):
        """Local helper: format one group of pass names for the odd-meter warning."""
        return ", ".join(lab for lab, m in got if tuple(m) == mm)
    return [f"WARNING: possible odd meter (5/4 or 7/4): {_g((2, 4))} read M:2/4 but {_g((4, 4))} read M:4/4; "
            "SheetSage2 may fold a 5/4 or 7/4 song into 2/4 and 4/4 bars, which gives a stuttering rhythm in YuE2. "
            "This could be a false positive (one genuine 2/4 bar or a different count of beats per pass can look the same)."]


def detect_odd_cycle(abc_text: str) -> dict:
    """Find a melody cycle that does not fit the bar (v2.2.0, report only).

    SheetSage2 only writes 3 or 4 beats per bar, so a 5/4 song comes out in
    4/4 with its 5-beat figure drifting across the bar lines and lining up
    again only every 5 bars. Note onsets are put on a half-beat grid; for
    each cycle length of 2-12 beats, the share of onsets that repeat (same
    top pitch) exactly one cycle later is measured. A cycle that does not
    divide or fit the bar, is strong (>= 0.55) and clearly beats the bar
    length (by 0.20) is reported, with the 8-bar windows where it holds.
    """
    res = {"detected": False, "cycle_beats": None, "strength": 0.0, "bar_strength": 0.0, "coverage": 0.0,
           "regions": [], "phase_beats": 0, "bar_beats": None, "beat_den": None}
    tune = _analysis_tune(abc_text)
    if tune is None:
        return res
    meter = tune.meter() or (4, 4)
    length = tune.length() or (1, 8)
    names, voices = _tune_voice_lists(tune)
    best_v, best_n = None, 0
    for v in names:
        cnt = sum(1 for b in voices[v] for t in b.tokens if t.kind == "note")
        if cnt > best_n:
            best_v, best_n = v, cnt
    if best_v is None or meter[0] <= 0 or meter[1] <= 0:
        return res
    beat_units = Fraction(1, meter[1]) / Fraction(length[0], length[1])
    cell = beat_units / 2
    if cell <= 0:
        return res
    onsets, durs, total, bar_cells = _onset_grid(voices[best_v], cell)
    if len(onsets) < 24:
        return res
    bar_beats = meter[0]
    res.update(bar_beats=bar_beats, beat_den=meter[1])
    strengths = {}
    for d in range(2, ODD_CYCLE_MAX_BEATS + 1):
        s = _lag_strength(onsets, 2 * d, total=total)
        if s is not None:
            strengths[d] = s
    bar_s = strengths.get(bar_beats, 0.0)
    res["bar_strength"] = bar_s
    fits = lambda d: d % bar_beats == 0 or bar_beats % d == 0  # noqa: E731
    cands = [(d, s) for d, s in strengths.items() if not fits(d)]
    if not cands:
        return res
    top = max(s for _, s in cands)
    d, s = min((x for x in cands if x[1] >= top - 0.05), key=lambda x: x[0])
    res.update(cycle_beats=d, strength=s)
    if s < ODD_CYCLE_MIN_STRENGTH or s < bar_s + ODD_CYCLE_MARGIN:
        return res
    # Where does it hold? 8-bar windows.
    n_bars = len(bar_cells)
    good: list[int] = []
    wins = 0
    for w0 in range(0, max(1, n_bars - ODD_CYCLE_WINDOW_BARS + 1), ODD_CYCLE_WINDOW_BARS // 2):
        lo = bar_cells[w0]
        hi = bar_cells[min(n_bars - 1, w0 + ODD_CYCLE_WINDOW_BARS)] if w0 + ODD_CYCLE_WINDOW_BARS < n_bars else total
        ls = _lag_strength(onsets, 2 * d, lo, hi, total)
        if ls is None:
            continue
        wins += 1
        lb = _lag_strength(onsets, 2 * bar_beats, lo, hi, total) or 0.0
        if ls >= ODD_CYCLE_MIN_STRENGTH and ls >= lb + ODD_CYCLE_MARGIN / 2:
            good.append(w0)
    if not good:
        return res
    regions: list[list[int]] = []
    for w0 in good:
        w1 = min(n_bars, w0 + ODD_CYCLE_WINDOW_BARS)
        if regions and w0 <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], w1)
        else:
            regions.append([w0, w1])
    covered = sum(r[1] - r[0] for r in regions)
    # Phase: the cycle position where the longest notes start is beat 1.
    cyc = 2 * d
    weight = [Fraction(0)] * cyc
    for t, du in durs.items():
        weight[t % cyc] += du
    best_pos = max(range(0, cyc, 2), key=lambda p: (weight[p] + (weight[p + 1] if p + 1 < cyc else 0), -p))
    res.update(detected=True, coverage=covered / max(1, n_bars), regions=[(a, b) for a, b in regions],
               phase_beats=best_pos // 2)
    return res


def odd_cycle_lines(info: dict, enabled: bool, rebarred: Optional[str], why_not: str = "",
                    cannot_help: bool = False) -> list[str]:
    """Report line for an odd-meter cycle.

    v2.2.1: when re-barring would refuse (``cannot_help``: the cycle covers
    too little of the song, or the material cannot be re-barred), the line
    says plainly that rebar_odd_meter can't help, and is not a hint.
    """
    if not info.get("detected"):
        return []
    d, bb, den = info["cycle_beats"], info["bar_beats"], info["beat_den"]
    regs = ", ".join(f"{a + 1}-{b}" for a, b in info["regions"])
    base = (f"the melody repeats every {d} beats over bars {regs} (match {info['strength']:.2f} vs "
            f"{info['bar_strength']:.2f} at the {bb}-beat bar), so the music may be in {d}/{den} folded into "
            f"{bb}/{den} (SheetSage2 only writes 3 or 4 beats per bar)")
    if enabled and rebarred:
        if info.get("section_aware"):
            return [f"rebar_odd_meter (experimental): {base}; re-barred odd-meter section(s) {regs} to M:{d}/{den} "
                    f"while leaving the remaining M:{bb}/{den} section(s) untouched "
                    "(duplicate mid-bar chords cleaned, adjacent rests merged; notes unchanged)."]
        return [f"rebar_odd_meter (experimental): {base}; re-barred the whole song to M:{d}/{den}"
                + f" (the cycle starts {info['phase_beats']} beat(s) into the old bar 1). Bar numbers in the "
                "report above refer to the old bars. Experimental re-bar: listen and check it."]
    if cannot_help or (enabled and why_not):
        return [f"Odd meter: {base}; rebar_odd_meter can't help here ({why_not}), so the song stays in "
                f"{bb}/{den}" + ("; rebar_odd_meter is on but changed nothing" if enabled else "")
                + ". This could be a false positive."]
    return [f"HINT: {base}; this could be a false positive; consider rebar_odd_meter = true (experimental, in Advanced Settings)."]


def _flatten_voice_ex(bars: list[Bar], sig: dict[str, str]) -> Optional[list[dict]]:
    """Like :func:`_flatten_voice`, but chords ``[CEG]`` are kept (as pitch lists)."""
    out: list[dict] = []
    for bar in bars:
        bsig = sig
        bkey = _norm_key(getattr(bar, "key", None))
        if bkey is not None:
            ks = key_signature(bkey)
            if ks is None:
                return None
            bsig = ks
        state = dict(bsig)
        quotes: list[str] = []
        for t in bar.tokens:
            if t.kind in ("ws", "barline", "decoration", "multibar_rest"):
                continue
            if t.kind in ("inline_field", "field"):
                if t.field_name in ("M", "L", "V", "K"):
                    continue
                return None
            if t.kind == "quote" or _is_quote_token(t):
                quotes.append(t.raw)
                continue
            if t.kind == "tie" or (t.kind == "other" and t.raw.strip() == "-"):
                if out and out[-1]["kind"] == "note":
                    out[-1]["tie"] = True
                continue
            if t.kind in ("grace", "broken") or t.tuplet:
                return None
            if t.kind == "rest":
                if t.duration > 0:
                    out.append({"kind": "rest", "dur": t.duration, "quotes": quotes, "tie": False, "key": bkey})
                    quotes = []
                continue
            if t.kind == "note":
                plist = _note_pitches(t)
                if not plist:
                    return None
                pitches = []
                for p in plist:
                    acc, letter, octv = _split_pitch(p.rstrip("-"))
                    if not letter:
                        return None
                    up = letter.upper()
                    if acc:
                        state[up] = acc
                    pitches.append((letter, octv, state.get(up, "=")))
                out.append({"kind": "note", "dur": t.duration, "pitches": pitches,
                            "tie": t.raw.rstrip().endswith("-"), "quotes": quotes, "key": bkey})
                quotes = []
                continue
            if t.kind == "other" and not t.raw.strip():
                continue
            return None
        if quotes:
            out.append({"kind": "rest", "dur": Fraction(0), "quotes": quotes, "tie": False, "key": bkey})
    return out


def _rebar_events_ex(events: list[dict], expected: Fraction, sig: dict[str, str], meter, length,
                     voice: Optional[str], key: Optional[str]) -> list[Bar]:
    """Like :func:`_rebar_events`, for events from :func:`_flatten_voice_ex` (chords allowed)."""
    bars: list[Bar] = []
    cur: list[Token] = []
    pos = Fraction(0)
    bar_key = key
    bar_sig = sig
    last_key = key
    state: dict = dict(sig)

    def close_bar() -> None:
        """Local helper: close the bar being built while re-barring."""
        nonlocal cur, pos, state, bar_key, bar_sig
        if pos < expected:
            cur.append(_make_rest_token(expected - pos))
        nb = Bar(tokens=cur, meter=meter, length=length, pass_index=-1, voice=voice, key=bar_key)
        merge_consecutive_rests(nb)
        nb.raw = nb.render()
        bars.append(nb)
        cur = []
        pos = Fraction(0)
        bar_key = last_key
        bar_sig = (key_signature(bar_key) or sig) if bar_key else sig
        state = dict(bar_sig)

    for ev in events:
        ek = ev.get("key")
        if ek:
            last_key = ek
            if pos == 0 and not cur and ek != bar_key:
                bar_key = ek
                bar_sig = key_signature(ek) or sig
                state = dict(bar_sig)
        for q in ev.get("quotes") or []:
            cur.append(Token("quote", q))
        remaining = ev["dur"]
        while remaining > 0:
            piece = min(expected - pos, remaining)
            remaining -= piece
            if ev["kind"] == "rest":
                cur.append(_make_rest_token(piece))
            else:
                texts = []
                for letter, octv, acc in ev["pitches"]:
                    up = letter.upper()
                    okey = (letter, octv)
                    w = acc if (acc != state.get(up, "=") or acc != state.get(okey, bar_sig.get(up, "="))) else ""
                    state[up] = acc
                    state[okey] = acc
                    texts.append(w + letter + octv)
                tied = remaining > 0 or ev.get("tie", False)
                cur.append(_make_note_token(texts, piece, tied))
            pos += piece
            if pos >= expected:
                close_bar()
    if cur and (pos > 0 or any(t.kind == "quote" for t in cur)):
        close_bar()
    return bars


def _trim_leading_rest(bar: Bar, amount: Fraction) -> Optional[Bar]:
    """Remove amount of leading rest from a bar; None if nothing is left."""
    nb = copy_bar(bar)
    left = Fraction(amount)
    toks: list[Token] = []
    for t in nb.tokens:
        if left > 0 and t.kind == "rest":
            if t.duration <= left:
                left -= t.duration
                continue
            toks.append(_make_rest_token(t.duration - left))
            left = Fraction(0)
            continue
        if left > 0 and t.kind == "note":
            return None
        toks.append(t)
    nb.tokens = toks
    nb.raw = nb.render()
    return nb


def rebar_abc_to_meter(abc_text: str, beats: int, phase_beats: int = 0) -> Optional[str]:
    """Re-bar a whole score into ``beats``/den bars (v2.2.0, opt-in ``rebar_odd_meter``).

    Notes are never changed or moved in time: every voice is flattened to one
    event stream and cut into new bars (notes over a new bar line are split
    and tied). When the cycle starts ``phase_beats`` into the old bar 1, the
    first new bar is a short pickup bar. Returns None when the material
    cannot be re-barred (tuplets, grace notes, unknown key).
    """
    try:
        t = _tune_for_stitch(abc_text)
    except Exception:  # noqa: BLE001
        return None
    meter = t.meter() or (4, 4)
    length = t.length() or (1, 8)
    key = t.header_value("K") or "C"
    sig = key_signature(key)
    if sig is None or beats < 2:
        return None
    new_meter = (int(beats), meter[1])
    expected = expected_bar_units(new_meter, length)
    if expected is None or expected.denominator != 1:
        return None
    names = list(t.voice_order or list(t.voices))
    if any(v in OFFICIAL_VOICES for v in names):
        names = [v for v in OFFICIAL_VOICES if v in names] + [v for v in names if v not in OFFICIAL_VOICES]
    multi = len(names) > 1 or any(v in OFFICIAL_VOICES for v in names)
    beat_units = Fraction(1, meter[1]) / Fraction(length[0], length[1])
    lead = ((int(beats) - int(phase_beats)) % int(beats)) * beat_units
    out: dict[str, list[Bar]] = {}
    for v in names:
        ev = _flatten_voice_ex(t.voices.get(v, []), sig)
        if ev is None:
            return None
        if lead > 0:
            ev = [{"kind": "rest", "dur": lead, "quotes": [], "tie": False, "key": None}] + ev
        out[v] = _rebar_events_ex(ev, expected, sig, new_meter, length, v, key)
    n = max((len(b) for b in out.values()), default=0)
    for v in names:
        while len(out[v]) < n:
            out[v].append(_make_full_rest_bar(expected, new_meter, length, -1, len(out[v]), v, key))
    if lead > 0 and n:
        firsts = {v: _trim_leading_rest(out[v][0], lead) for v in names}
        if all(b is not None for b in firsts.values()):
            for v in names:
                out[v][0] = firsts[v]  # type: ignore[assignment]
                if not out[v][0].tokens:
                    out[v][0].tokens = [_make_rest_token(expected - lead)]
    header = render_header(t, new_meter, length, voice_names=names if multi else None)
    keys = compute_slot_keys(out, names, _norm_key(key))
    if multi:
        body = render_two_voice_body(out, names, slot_keys=keys, header_key=_norm_key(key))
    else:
        body = render_body(out[names[0]], slot_keys=keys, header_key=_norm_key(key))
    return header + "\n" + body + ("\n" if body else "")


def odd_cycle_none_lines(info: dict) -> list[str]:
    """rebar_odd_meter is on but no odd cycle was found: say so (v2.2.2)."""
    bb, den = info.get("bar_beats"), info.get("beat_den")
    bar = f"{bb}/{den}" if bb and den else "4/4"
    if info.get("cycle_beats"):
        why = (f"strongest non-bar repeat: {info['cycle_beats']} beats, match {info['strength']:.2f} vs "
               f"{info['bar_strength']:.2f} at the {bb}-beat bar")
    elif bb:
        why = "no repeat length other than the bar and its divisors to compare"
    else:
        why = "too few notes to measure a cycle"
    return [f"rebar_odd_meter is on but found no steady odd-meter cycle ({why}); the song stays in {bar}."]


def _clean_rebarred_bar(bar: Bar) -> None:
    """v0.13.8 (item 10): clean duplicate mid-bar chord labels and merge adjacent rests after re-barring."""
    last_quote: Optional[str] = None
    toks: list[Token] = []
    for t in bar.tokens:
        if _is_quote_token(t):
            if t.raw == last_quote:
                continue
            last_quote = t.raw
        toks.append(t)
    bar.tokens = toks
    merge_consecutive_rests(bar)
    bar.raw = bar.render()


def rebar_abc_sections_to_meter(
    abc_text: str,
    beats: int,
    regions: list[tuple[int, int]],
    phase_beats: int = 0,
) -> tuple[Optional[str], bool]:
    """v0.13.8 (item 10): section-aware odd-meter re-barring (experimental).

    Re-bars detected odd-meter spans regions (e.g. 7/4 verses in Money) into beats/den while
    leaving main-meter spans (e.g. 4/4 solos) untouched. Cleans duplicate mid-bar chords and merges
    adjacent rests in re-barred bars. Returns (new_abc_or_None, is_section_aware).
    """
    if not regions:
        return None, False
    try:
        t = _tune_for_stitch(abc_text)
    except Exception:  # noqa: BLE001
        return None, False
    meter = t.meter() or (4, 4)
    length = t.length() or (1, 8)
    key = t.header_value("K") or "C"
    sig = key_signature(key)
    if sig is None or beats < 2:
        return None, False
    names = list(t.voice_order or list(t.voices))
    if any(v in OFFICIAL_VOICES for v in names):
        names = [v for v in OFFICIAL_VOICES if v in names] + [v for v in names if v not in OFFICIAL_VOICES]
    multi = len(names) > 1 or any(v in OFFICIAL_VOICES for v in names)
    n_bars = max((len(t.voices.get(v, [])) for v in names), default=0)
    if n_bars == 0:
        return None, False
    merged: list[list[int]] = []
    for a, b in sorted(regions):
        a2, b2 = max(0, int(a)), min(n_bars, int(b))
        if b2 <= a2:
            continue
        if merged and a2 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b2)
        else:
            merged.append([a2, b2])
    if not merged:
        return None, False
    covered = sum(b - a for a, b in merged)
    if covered >= 0.90 * n_bars:
        whole = rebar_abc_to_meter(abc_text, beats, phase_beats)
        if not whole:
            return None, False
        def _clean_fn(voices, vnames, info):
            for v in vnames:
                for b in voices.get(v, []):
                    if b is not None:
                        _clean_rebarred_bar(b)
            info["changed"] = True
            return []
        cleaned_whole, _ = _rewrite_abc(whole, _clean_fn)
        return cleaned_whole, False

    new_meter = (int(beats), meter[1])
    new_exp = expected_bar_units(new_meter, length)
    if new_exp is None or new_exp.denominator != 1:
        return None, False
    segs: list[tuple[str, int, int]] = []
    cur = 0
    for a, b in merged:
        if a > cur:
            segs.append(("main", cur, a))
        segs.append(("odd", a, b))
        cur = b
    if cur < n_bars:
        segs.append(("main", cur, n_bars))

    out: dict[str, list[Bar]] = {v: [] for v in names}
    for kind, a, b in segs:
        if kind == "main":
            for v in names:
                vbars = t.voices.get(v, [])
                for i in range(a, b):
                    if i < len(vbars) and vbars[i] is not None:
                        cb = copy_bar(vbars[i], meter=meter, length=length)
                        cb.inline_meter = None
                        out[v].append(cb)
                    else:
                        exp_main = expected_bar_units(meter, length) or Fraction(32)
                        out[v].append(_make_full_rest_bar(exp_main, meter, length, -1, len(out[v]), v, key))
        else:
            seg_out: dict[str, list[Bar]] = {}
            for v in names:
                vbars = t.voices.get(v, [])[a:b]
                ev = _flatten_voice_ex(vbars, sig)
                if ev is None:
                    return None, False
                rebarred = _rebar_events_ex(ev, new_exp, sig, new_meter, length, v, key)
                for rb in rebarred:
                    rb.meter = new_meter
                    rb.inline_meter = new_meter
                    _clean_rebarred_bar(rb)
                if rebarred and vbars:
                    _n_src = len(vbars)
                    _n_dst = len(rebarred)
                    for _si, _sb in enumerate(vbars):
                        _ss = getattr(_sb, "section", None)
                        if _ss:
                            _di = min(_n_dst - 1, int(round(_si * _n_dst / float(_n_src))))
                            if not rebarred[_di].section:
                                rebarred[_di].section = _ss
                seg_out[v] = rebarred
            seg_n = max((len(sb) for sb in seg_out.values()), default=0)
            for v in names:
                while len(seg_out[v]) < seg_n:
                    fb = _make_full_rest_bar(new_exp, new_meter, length, -1, len(seg_out[v]), v, key)
                    fb.inline_meter = new_meter
                    seg_out[v].append(fb)
                out[v].extend(seg_out[v])

    header = render_header(t, meter, length, voice_names=names if multi else None)
    keys = compute_slot_keys(out, names, _norm_key(key))
    if multi:
        body = render_two_voice_body(out, names, slot_keys=keys, header_key=_norm_key(key))
    else:
        body = render_body(out[names[0]], slot_keys=keys, header_key=_norm_key(key))
    return header + "\n" + body + ("\n" if body else ""), True


def apply_odd_cycle(abc_text: str, enabled: bool) -> tuple[str, list[str], dict]:
    """Detect an odd-meter cycle; with enabled re-bar the song (or its odd sections, v0.13.8). Never raises."""
    try:
        info = detect_odd_cycle(abc_text)
    except Exception as exc:  # noqa: BLE001 - report only
        return abc_text, [f"Odd-meter check: skipped ({type(exc).__name__}: {exc})."], {}
    if not info.get("detected"):
        return abc_text, (odd_cycle_none_lines(info) if enabled else []), info
    regions = info.get("regions") or []
    min_cov = 0.25 if regions else ODD_CYCLE_MIN_COVERAGE
    if info["coverage"] < min_cov:
        info["cannot_help"] = True
        return abc_text, odd_cycle_lines(info, enabled, None,
                                         f"the cycle only covers {info['coverage'] * 100:.0f}% of the song",
                                         cannot_help=True), info
    try:
        new, is_sec = rebar_abc_sections_to_meter(abc_text, info["cycle_beats"], regions, info["phase_beats"])
    except Exception as exc:  # noqa: BLE001
        new, is_sec = None, False
        info["error"] = str(exc)
    if not new:
        info["cannot_help"] = True
        return abc_text, odd_cycle_lines(info, enabled, None, "the material could not be re-barred "
                                         "(tuplets, grace notes or an unreadable key)", cannot_help=True), info
    if not enabled:
        return abc_text, odd_cycle_lines(info, False, None), info
    info["rebarred"] = True
    info["section_aware"] = bool(is_sec)
    return new, odd_cycle_lines(info, True, new), info


# v2.3.2 (Jenkins b): original pass numbers. After outlier rejection clean_abc re-runs on the kept passes;
# _PASS_NUMBERS maps each kept pass's position to its ORIGINAL 1-based number so the report never renumbers.
_PASS_NUMBERS: list[int] = []
_REJECTED_NUMBERS: list[int] = []


def _pn(i: int) -> int:
    """Original 1-based pass number for the pass at position i of the passes being voted (identity if none rejected)."""
    return _PASS_NUMBERS[i] if 0 <= i < len(_PASS_NUMBERS) else i + 1


def clean_abc(
    abc_texts: list[str],
    max_rest_bars: int = 1,
    max_internal_rest: Optional[float] = None,
    bars_per_line: int = 4,
    near_threshold: float = 0.92,
    drop_minority_insertions: bool = True,
    drop_minority_min: int = 0,
    structure_aware: bool = True,
    phrase_vote: bool = True,
    phrase_len: int = 4,
    refill_sparse: bool = True,
    copy_ins_to_vocal: bool = False,
    vocal_to_ins: bool = False,
    max_duration: Optional[float] = DEFAULT_MAX_DURATION_S,
    trim_trailing_rests: Optional[int] = None,
    trim_noisy_tail: bool = False,
    report_banner: bool = True,
    reject_outliers: bool = True,
    tail_rest_out: bool = True,
    lead_rest_out: bool = True,
    cap_trailing_rests: Optional[int] = None,
    reference_abc: Optional[str] = None,
    reference_offset: Optional[int] = None,
    inline_odd_meters: bool = False,
    drop_echo_licks: bool = False,
    rebar_odd_meter: bool = False,
    _outlier_lines: Optional[list[str]] = None,
    _pass_numbers: Optional[list[int]] = None,
    _rejected_numbers: Optional[list[int]] = None,
    _split_half: Optional[str] = None,
    music_end_s: Optional[float] = None,
    **opts,
) -> tuple[str, str]:
    """Clean one or more SheetSage2 ABC strings.

    Two-voice (SheetSage2) scores are aligned and voted *per voice* on a
    shared bar grid so Vocal and Ins never drift apart. Mid-tune ``M:``
    hitches (typically ``M:1/4``) are stripped from both voices together.
    Lengths are normalized to the finest ``L:`` among the passes.
    ``%`` structure comments are dropped. Multi-bar ``Z`` rests are expanded
    on parse and written back as ordinary ``z`` (never ``Z``). Consecutive
    rests inside a bar are merged into one token.

    When several passes are given, slots present in fewer than a majority
    (``ceil(N/2)``, or ``drop_minority_min`` if set) are dropped in both
    voices even if they contain notes, unless ``drop_minority_insertions``
    is false (rest-only minority slots are still dropped). Structure-aware
    alignment prefers a 4-bar phrase grid and treats shuffled/near-duplicate
    insertions as gaps so they can be dropped. A slot that a majority of
    passes agree is present is never dropped.

    After the per-bar vote, mixed/low-confidence 4-bar windows are locked
    to a single non-dropout pass (``phrase_vote``, default on) so adjacent
    bars are not stitched from incompatible phrases. Leftover low-vote bars
    with a long rest gap are refilled from a denser pass (``refill_sparse``,
    default on); majority-agreed rests such as a chorus ``d8z24`` stay.
    If Vocal is entirely rest-only, the Ins melody is copied onto it
    (``copy_ins_to_vocal``, default off as of v0.13.10) so YuE2 melody mode has a vocal line.
    If Vocal already has any real notes, it is left unchanged.

    ``vocal_to_ins`` (default off) is a final post-step for instrumental
    covers: pitched notes are moved from Vocal into Ins and replaced with
    rests of the same duration. Quoted chord symbols stay on Vocal. When
    off, the ABC is unchanged from 1.6.0.

    v2.0.0: ``trim_noisy_tail`` (default off) trims a short chaotic /
    low-agreement run at the very end (see :func:`find_noisy_tail`); off
    leaves the ending untouched. The report starts with a banner listing any
    WARNING/ERROR lines and a weakest-bars summary (``report_banner``);
    ``clean_abc.last_details`` keeps the per-bar agreements for split mode.

    v2.2.0 (v12): three opt-in switches, all off by default (output as in
    2.1.0 apart from the fixes): ``inline_odd_meters`` writes real odd bars
    (a 2/4 bar inside 4/4) as inline ``[M:2/4]`` bars instead of padding them
    with rest; ``drop_echo_licks`` rests out an Ins bar that repeats the
    previous bar's Vocal lick; ``rebar_odd_meter`` re-bars a song whose
    melody cycle does not fit the bar (Take Five's 5 beats in 4/4). When a
    switch is off but would have changed something, the report gives a
    WARNING hint naming the bars. ``_split_half`` is internal (split mode).

    Returns (cleaned_abc, report_text). Extra keyword options are ignored
    so a future ComfyUI wrapper can pass through unused widget values.
    """
    if "drop_minority_insertions" in opts:
        drop_minority_insertions = bool(opts.pop("drop_minority_insertions"))
    if "drop_minority_min" in opts:
        drop_minority_min = int(opts.pop("drop_minority_min") or 0)
    if "structure_aware" in opts:
        structure_aware = bool(opts.pop("structure_aware"))
    if "phrase_vote" in opts:
        phrase_vote = bool(opts.pop("phrase_vote"))
    if "phrase_len" in opts:
        phrase_len = int(opts.pop("phrase_len") or 4)
    if "refill_sparse" in opts:
        refill_sparse = bool(opts.pop("refill_sparse"))
    if "copy_ins_to_vocal" in opts:
        copy_ins_to_vocal = bool(opts.pop("copy_ins_to_vocal"))
    if "vocal_to_ins" in opts:
        vocal_to_ins = bool(opts.pop("vocal_to_ins"))
    if "max_duration" in opts:
        max_duration = opts.pop("max_duration")
    if "trim_trailing_rests" in opts:
        trim_trailing_rests = opts.pop("trim_trailing_rests")
    opts.clear()
    _v11_kw = dict(tail_rest_out=tail_rest_out, lead_rest_out=lead_rest_out,
                   cap_trailing_rests=cap_trailing_rests, reference_abc=reference_abc,
                   reference_offset=reference_offset)
    _v12_kw = dict(inline_odd_meters=bool(inline_odd_meters), drop_echo_licks=bool(drop_echo_licks),
                   rebar_odd_meter=bool(rebar_odd_meter), _split_half=_split_half, music_end_s=music_end_s)
    outlier_lines: list[str] = list(_outlier_lines or [])
    clean_abc.last_details = {"agreements": [], "weakest_lines": [], "bar_starts": []}  # type: ignore[attr-defined]
    texts = [t for t in abc_texts if t is not None and str(t).strip()]
    if not texts:
        return "", "No ABC input provided.\n"

    tunes = [parse_tune(t, pass_index=i) for i, t in enumerate(texts)]
    n_passes = len(tunes)
    _PASS_NUMBERS[:] = list(_pass_numbers) if _pass_numbers and len(_pass_numbers) == n_passes else list(range(1, n_passes + 1))
    _REJECTED_NUMBERS[:] = list(_rejected_numbers or [])
    dominant_meter, _header_L = _dominant_meter_and_length(tunes)
    # Always output in the finest L among the passes (e.g. 1/32 beats 1/16).
    dominant_length = finest_length(tunes)
    for tune in tunes:
        scale_tune_to_length(tune, dominant_length)
    # v0.13.5 (item 1): passes that read 4/4 while the others read 2/4 (or the reverse) at the same tempo
    # are re-barred to the majority meter BEFORE hitch counting, cleanliness, outlier rejection and voting,
    # so they are no longer scored 0.000 and thrown out. A run whose passes are full of odd-beat bars
    # (a folded 5/4 or 7/4 song) is left alone, so the odd-meter warning still fires for it.
    meter_fix: dict = {"action": None}
    if n_passes >= 2:
        try:
            meter_fix = plan_same_tempo_meter_fix(tunes, _ref_meter_from_abc(reference_abc))
            if meter_fix.get("action") == "convert":
                for _mi in meter_fix["convert"]:
                    convert_tune_meter(tunes[_mi], meter_fix["target"])
                dominant_meter = tuple(meter_fix["target"])
        except Exception as exc:  # noqa: BLE001 - never lose a run over the meter fix
            meter_fix = {"action": "error", "error": f"{type(exc).__name__}: {exc}"}
    expected = expected_bar_units(dominant_meter, dominant_length) or Fraction(8)
    # v0.13.4 (item 13): a pass that wrote the same bar length under another label (3/4 vs 6/8, 2/2 vs 4/4,
    # 2/4 vs 4/8) is NOT a meter hitch; relabel it to the main meter before hitch counting, stripping,
    # cleanliness, outlier rejection and voting. Real slivers (M:1/8, M:3/8 in 3/4) are left alone.
    meter_relabels = normalize_compatible_meters(tunes, dominant_meter)

    hitch_actions: list[str] = []
    for tune in tunes:
        tune.hitch_count = _meter_hitch_count(tune, dominant_meter)
    pad_sets = consensus_real_hitches(tunes, dominant_meter)
    for tune, pads in zip(tunes, pad_sets):
        hitch_actions.extend(strip_meter_hitches(tune, dominant_meter, pad_slots=pads))

    voice_names = collect_voice_names(tunes)
    multi = any(t.multi_voice for t in tunes) or any(v in OFFICIAL_VOICES for v in voice_names)
    if not multi:
        voice_names = [DEFAULT_VOICE]
        for tune in tunes:
            if not tune.voices:
                tune.voices = {DEFAULT_VOICE: list(tune.bars)}
                tune.voice_order = [DEFAULT_VOICE]

    for tune in tunes:
        vb = tune_voice_bars(tune, voice_names)
        equalize_voice_lengths(vb, voice_names, dominant_meter, dominant_length, expected)
        tune.voices = vb
        tune.voice_order = list(voice_names)
        tune.bars = list(vb.get(voice_names[0], []))

    raw_scores = [cleanliness_raw(t, dominant_meter) for t in tunes]
    scores = [max(0.0, min(1.0, s)) for s in raw_scores]
    # Judged on ALL passes (before outlier rejection: a pass that read the other meter is often the
    # "messy" one that gets rejected); a re-run after rejection carries the line in _outlier_lines.
    # v2.3.0: junk passes (rejected as outliers, or cleanliness ~0) do not vote here (one garbage pass
    # reading M:2/4 fired the warning on Bohemian and Jenkins).
    _odd_all = []
    if n_passes >= 2 and _outlier_lines is None:
        _junk: set[int] = set()
        if reject_outliers and n_passes >= 3:
            try:
                _junk = set(find_outlier_passes(tunes, scores, voice_names)[0])
            except Exception:  # noqa: BLE001
                _junk = set()
        # v2.3.2 (Jenkins a): every pass rejected as an outlier is left out too, not only the ~0 ones.
        _junk |= {i for i in range(n_passes) if scores[i] <= ODD_METER_JUNK_CLEANLINESS}
        _odd_all = odd_meter_disagreement_lines([(f"pass {_pn(i)}", t.meter()) for i, t in enumerate(tunes)
                                                 if i not in _junk])
    if reject_outliers and n_passes >= 3:
        rejected, _oinfo = find_outlier_passes(tunes, scores, voice_names)
        if rejected:
            kept_idx = [i for i in range(n_passes) if i not in rejected]
            o_lines = list(_outlier_lines or []) + list(_odd_all)
            for i in rejected:
                o_lines.append(f"WARNING: outlier pass {_pn(i)} rejected before voting ({_oinfo[i].get('why')}).")
            if len(kept_idx) < 3:
                o_lines.append(too_few_voters_warning(len(kept_idx), n_passes))
            o_lines.append(
                f"outlier rejection: voted on {len(kept_idx)} of {n_passes} passes ("
                + ", ".join(f"pass {_pn(i)} rejected" for i in rejected)
                + "); the remaining passes keep their original numbers in the rest of this report."
            )
            return clean_abc(
                [texts[i] for i in kept_idx], max_rest_bars=max_rest_bars,
                max_internal_rest=max_internal_rest, bars_per_line=bars_per_line,
                near_threshold=near_threshold, drop_minority_insertions=drop_minority_insertions,
                drop_minority_min=drop_minority_min, structure_aware=structure_aware,
                phrase_vote=phrase_vote, phrase_len=phrase_len, refill_sparse=refill_sparse,
                copy_ins_to_vocal=copy_ins_to_vocal, vocal_to_ins=vocal_to_ins,
                max_duration=max_duration, trim_trailing_rests=trim_trailing_rests,
                trim_noisy_tail=trim_noisy_tail, report_banner=report_banner,
                reject_outliers=False, _outlier_lines=o_lines,
                _pass_numbers=[_pn(i) for i in kept_idx],
                _rejected_numbers=list(_REJECTED_NUMBERS) + [_pn(i) for i in rejected], **_v11_kw, **_v12_kw,
            )
    # v2.2.0: order by the uncapped score (same order as 2.1.0); show the capped one.
    cleanliness_order = sorted(range(n_passes), key=lambda i: (-raw_scores[i], i))
    ref_index = _choose_reference(tunes, raw_scores)
    floor_lines = absolute_floor_warnings(tunes, scores, voice_names) if n_passes >= 3 else []
    cleanest = tunes[ref_index]
    keep_min = minority_keep_min(n_passes, minimum=drop_minority_min)

    # v2.2.2: passes split between 2/4 and 4/4 headers -> possible odd meter (a warning about the song).
    odd_meter_warn = _odd_all
    report_removed: list[str] = list(outlier_lines) + list(floor_lines) + odd_meter_warn
    report_removed.extend(meter_fix_lines(meter_fix, [_pn(i) for i in range(n_passes)]))
    if meter_fix.get("action") == "error":
        report_removed.append(f"meter fix (2/4 vs 4/4): skipped ({meter_fix.get('error')})")
    for i, t in enumerate(tunes):
        summary = summarize_parse_notes(t.parse_notes)
        if t.meter_changes:
            report_removed.append(
                f"pass {_pn(i)}: removed {t.meter_changes} meter switch(es)"
                + (f" ({summary})" if summary else "")
            )
        elif summary:
            report_removed.append(f"pass {_pn(i)}: {summary}")
    if hitch_actions:
        report_removed.append(f"stripped {len(hitch_actions)} voice-hitch action(s):")
        for a in hitch_actions:
            report_removed.append(f"    {a}")

    # Alignment + consensus on shared bar-pair slots.
    slot_meta: list[dict] = []
    chosen_voices: dict[str, list[Bar]] = {v: [] for v in voice_names}
    dropped_slots = 0

    def _agreement(chosen: Optional[Bar], pool: list[Bar], votes: int, n_pres: int) -> float:
        """Local helper: agreement of the chosen bar with the other bars of its column."""
        others = [b for b in pool if b is not chosen]
        if others and chosen is not None:
            return sum(bar_similarity(chosen, b) for b in others) / len(others)
        if n_pres <= 1:
            return 1.0
        return float(votes) / max(n_pres, 1)

    def _vote_voice(col_bars: list[Optional[Bar]]) -> dict:
        """Local helper: majority vote for one voice in one column; returns votes, source pass, agreement."""
        present = [b for b in col_bars if b is not None]
        if not present:
            return {
                "votes": 0, "n_present": 0, "source": None, "reason": "empty",
                "agreement": 0.0, "voters": [], "bar": None,
            }
        chosen, votes, n_pres, reason, voters = majority_pick(
            col_bars, cleanliness_order, near_threshold=near_threshold
        )
        noted = [b for b in present if not b.is_rest_only()]
        pool = noted if noted else present
        agr = _agreement(chosen, pool, votes, n_pres)
        return {
            "votes": votes, "n_present": n_pres, "source": None if chosen is None else chosen.pass_index,
            "reason": reason, "agreement": agr, "voters": voters, "bar": chosen,
        }

    if n_passes == 1:
        n_slots = tunes[0].pair_count()
        for i in range(n_slots):
            meta_voices = {}
            any_content = False
            for v in voice_names:
                bars = tunes[0].voices.get(v, [])
                b = bars[i] if i < len(bars) else None
                if b is not None and not b.is_empty():
                    any_content = True
                meta_voices[v] = {
                    "votes": 1, "n_present": 1, "source": 0,
                    "reason": "single-pass cleanup", "agreement": 1.0,
                    "voters": [0], "bar": b,
                }
            if not any_content:
                dropped_slots += 1
                slot_meta.append({"dropped": True, "voices": meta_voices, "reason": "empty slot"})
                continue
            slot_meta.append({"dropped": False, "voices": meta_voices})
            for v in voice_names:
                bar = meta_voices[v]["bar"]
                if bar is None:
                    bar = _make_full_rest_bar(expected, dominant_meter, dominant_length, 0, i, v, None)
                chosen_voices[v].append(bar)
    else:
        sequences = [build_pairs(t.voices, voice_names) for t in tunes]
        columns = align_all_sequences(
            sequences,
            ref_index,
            lambda a, b: 2.0 * pair_similarity(a, b, voice_names) - 1.0,
            structure_aware=structure_aware,
            voice_names=voice_names,
        )
        for col in columns:
            # col is list[Optional[slot dict]] per pass
            present_idxs = [i for i, s in enumerate(col) if s is not None]
            n_present = len(present_idxs)
            # Build per-voice columns.
            voice_cols = {v: [(s.get(v) if s else None) for s in col] for v in voice_names}
            # Drop minority insertions in both voices together. Rest-only
            # minority slots are always dropped; noted slots are dropped
            # when drop_minority_insertions is on. Never drop a slot that
            # a majority of passes have (n_present >= keep_min).
            all_collapsible = True
            for s in col:
                if s is None:
                    continue
                if not pair_is_collapsible(s):
                    all_collapsible = False
                    break
            is_minority = n_present < keep_min
            drop_this = is_minority and (all_collapsible or drop_minority_insertions)
            if drop_this:
                dropped_slots += 1
                after = max((len(chosen_voices[v]) for v in voice_names), default=0)
                contents = []
                for v in voice_names:
                    preview = ""
                    for s in col:
                        if s and s.get(v) is not None:
                            preview = s[v].render(compact=True)
                            break
                    if len(preview) > 48:
                        preview = preview[:45] + "..."
                    contents.append(f"{v}={preview or '(empty)'}")
                passes_s = ", ".join(str(i + 1) for i in present_idxs) or "none"
                kind = "rest" if all_collapsible else "note"
                reason = (
                    f"dropped minority {kind} insertion after bar {after} "
                    f"(present in pass(es) {passes_s}; {n_present}/{n_passes}): "
                    + "; ".join(contents)
                )
                slot_meta.append({
                    "dropped": True,
                    "voices": {},
                    "reason": reason,
                    "after_bar": after,
                    "present": present_idxs,
                    "kind": kind,
                })
                continue

            meta_voices = {v: _vote_voice(voice_cols[v]) for v in voice_names}
            # If every voice came up empty, skip.
            if all(m["bar"] is None or (m["bar"].is_empty()) for m in meta_voices.values()):
                dropped_slots += 1
                slot_meta.append({"dropped": True, "voices": meta_voices, "reason": "empty slot"})
                continue
            key_votes: Counter = Counter()
            for v in voice_names:
                for b in voice_cols[v]:
                    if b is not None and _norm_key(b.key):
                        key_votes[_norm_key(b.key)] += 1
            slot_meta.append({"dropped": False, "voices": meta_voices, "voice_cols": voice_cols,
                              "key_votes": key_votes})
            for v in voice_names:
                bar = meta_voices[v]["bar"]
                if bar is None:
                    # Fill from the cleanest pass if it has this slot, else a rest.
                    ref_slot = col[ref_index] if col[ref_index] is not None else None
                    if ref_slot and ref_slot.get(v) is not None:
                        bar = ref_slot[v]
                    else:
                        bar = _make_full_rest_bar(
                            expected, dominant_meter, dominant_length, ref_index, -1, v, None
                        )
                chosen_voices[v].append(bar)

    # v0.13.9 (item 8): vote SheetSage2 % section markers across aligned passes and attach to primary voice.
    _primary_v = voice_names[0]
    _aligned_primary = [
        [m["voice_cols"][_primary_v][p] if _primary_v in (m.get("voice_cols") or {}) and p < len(m["voice_cols"][_primary_v]) else None
         for m in slot_meta if not m.get("dropped")]
        for p in range(n_passes)
    ] if n_passes > 1 else [[b for b in chosen_voices[_primary_v]]]
    _voted_sections = vote_section_markers(
        _aligned_primary,
        len(chosen_voices[_primary_v]),
        cleanliness_order=cleanliness_order if n_passes > 1 else [0],
    )
    for _si, _sec in enumerate(_voted_sections):
        if _sec and _si < len(chosen_voices[_primary_v]) and chosen_voices[_primary_v][_si] is not None:
            chosen_voices[_primary_v][_si].section = _sec

    if dropped_slots:
        report_removed.append(
            f"dropped {dropped_slots} alignment slot(s) "
            f"(minority insertions / empty; keep-min={keep_min if n_passes > 1 else 1})"
        )
        for m in slot_meta:
            if m.get("dropped") and m.get("reason"):
                report_removed.append(f"    {m['reason']}")

    if max_internal_rest is None or (isinstance(max_internal_rest, (int, float)) and max_internal_rest < 0):
        # v0.13.9 (item 1): -1 / None = full bar (off for normal in-bar rests; only trims over-full-bar junk rests).
        max_int = expected
    else:
        max_int = Fraction(max_internal_rest).limit_denominator(64)

    phrase_notes: list[str] = []
    if n_passes > 1 and (phrase_vote or refill_sparse):
        kept_for_lock = [m for m in slot_meta if not m.get("dropped")]
        cols_for_lock = [m.get("voice_cols") or {} for m in kept_for_lock]
        if phrase_vote:
            phrase_notes.extend(
                lock_mixed_phrases(
                    chosen_voices,
                    cols_for_lock,
                    kept_for_lock,
                    voice_names,
                    n_passes,
                    phrase_len=max(2, int(phrase_len or 4)),
                    expected=expected,
                    cleanliness_order=cleanliness_order,
                    dominant_meter=dominant_meter,
                    dominant_length=dominant_length,
                    near_threshold=near_threshold,
                )
            )
        if refill_sparse:
            phrase_notes.extend(
                refill_sparse_bars(
                    chosen_voices,
                    cols_for_lock,
                    kept_for_lock,
                    voice_names,
                    n_passes,
                    expected=expected,
                    keep_min=keep_min,
                    dominant_meter=dominant_meter,
                    dominant_length=dominant_length,
                )
            )
        report_removed.extend(phrase_notes)

    if (reference_abc or "").strip() and n_passes >= 3:
        try:
            report_removed.extend(reference_tiebreak(
                chosen_voices, [m for m in slot_meta if not m.get("dropped")], voice_names,
                reference_abc, reference_offset, dominant_meter, dominant_length, expected, n_passes,
                pass_q=cleanest.header_value("Q"),
            ))
        except Exception as exc:  # noqa: BLE001 - never lose the run over the tie-break
            report_removed.append(f"reference tie-break: skipped ({type(exc).__name__}: {exc})")
    if n_passes > 1:
        _km = [m for m in slot_meta if not m.get("dropped")]
        try:
            report_removed.extend(fix_riff_octave_flips(chosen_voices, _km, voice_names))
        except Exception as exc:  # noqa: BLE001
            report_removed.append(f"riff octave check: skipped ({type(exc).__name__}: {exc})")
        # v2.2.0: votes/agreement follow the bar actually chosen (weakest bars, edge rules).
        refresh_chosen_meta(chosen_voices, _km, voice_names, near_threshold)

    processed: dict[str, list[Bar]] = {v: [] for v in voice_names}
    post_notes: list[str] = []
    n_slots = max((len(chosen_voices[v]) for v in voice_names), default=0)
    for i in range(n_slots):
        for v in voice_names:
            src = chosen_voices[v][i] if i < len(chosen_voices[v]) else None
            if src is None:
                src = _make_full_rest_bar(expected, dominant_meter, dominant_length, -1, i, v, None)
            bar, notes = postprocess_bar(src, expected, max_int, dominant_meter, dominant_length)
            for n in notes:
                post_notes.append(f"{v} bar {i + 1}: {n}")
            processed[v].append(bar)

    equalize_voice_lengths(processed, voice_names, dominant_meter, dominant_length, expected)
    # v2.2.0 (item 13): with several passes only rest runs at the song's edges
    # collapse; a rest run inside the song is a real break and keeps its length.
    _pre_n = max((len(processed[v]) for v in voice_names), default=0)
    _first_nc = 0
    while _first_nc < _pre_n and all(
            _first_nc < len(processed[v]) and processed[v][_first_nc].is_collapsible_rest() for v in voice_names):
        _first_nc += 1
    _pre_collapse_secs = [getattr(b, "section", None) for b in processed[voice_names[0]]]
    n_collapsed, collapse_keep, collapsed_idx = collapse_pair_rest_runs_ex(
        processed, voice_names, max_rest_bars, edges_only=n_passes > 1,
        lead_edge=bool(lead_rest_out), tail_edge=bool(tail_rest_out))
    if n_collapsed and any(_pre_collapse_secs):
        _carried = None
        _dst_i = 0
        for _src_i, _keep_flag in enumerate(collapse_keep):
            _s = _pre_collapse_secs[_src_i] if _src_i < len(_pre_collapse_secs) else None
            if _s:
                _carried = _s
            if _keep_flag:
                if _carried and _dst_i < len(processed[voice_names[0]]):
                    if not processed[voice_names[0]][_dst_i].section:
                        processed[voice_names[0]][_dst_i].section = _carried
                _carried = None
                _dst_i += 1
    lead_collapsed = sum(1 for i in collapsed_idx if i < _first_nc)
    tie_notes = repair_invalid_ties(processed, voice_names)
    for n in tie_notes:
        post_notes.append(n)
    _copied_ins_to_vocal = False
    if copy_ins_to_vocal:
        _ci_notes = copy_ins_melody_to_vocal(
            processed,
            voice_names,
            expected=expected,
            dominant_meter=dominant_meter,
            dominant_length=dominant_length,
        )
        if _ci_notes:
            _copied_ins_to_vocal = True
        for n in _ci_notes:
            post_notes.append(n)
    elif not vocal_to_ins:
        # v0.13.10 (item 5): if Vocal is nearly empty (<= 5% stray bars), move stray notes into Ins
        # so Vocal stays cleanly 100% chords + rests like plain SheetSage2.
        for n in clean_near_empty_vocal(
            processed,
            voice_names,
            expected=expected,
            dominant_meter=dominant_meter,
            dominant_length=dominant_length,
        ):
            post_notes.append(n)
    # v0.13.10 (item 4): scrub any rogue % intro / % outro tags and note early % outro.
    for _sn in scrub_rogue_section_markers(processed, voice_names):
        report_removed.append(_sn)
    if n_collapsed:
        report_removed.append(
            f"collapsed {n_collapsed} extra both-voice full-bar rest(s) (max-rest-bars={max_rest_bars}): "
            f"voted bar(s) {_bar_ranges(collapsed_idx)} removed"
            + (" (song edges only; rest runs inside the song keep their length)" if n_passes > 1 else "")
        )

    _spb_for_tail = seconds_per_bar(dominant_meter, cleanest.header_value("Q"), dominant_length)
    if trim_trailing_rests is not None:
        _eff_trim, _ = _effective_trailing_rest_keep(
            processed, voice_names, max(0, int(trim_trailing_rests)),
            music_end_s=music_end_s, sec_per_bar=_spb_for_tail,
        )
        n_trim = trim_trailing_rest_slots(processed, voice_names, keep=_eff_trim)
        if n_trim:
            report_removed.append(
                f"trimmed {n_trim} trailing all-rest bar(s) (end-of-audio padding; kept at most {_eff_trim})"
            )

    # Majority key at each remaining slot, for optional mid-tune K: emission.
    kept_meta = [m for m in slot_meta if not m.get("dropped")]
    # After collapse, shrink kept_meta the same way (both-voice collapsible runs).
    if n_collapsed and len(kept_meta) == n_slots and len(collapse_keep) == n_slots:
        # v2.2.0: shrink the display meta with the same keep mask the collapse used.
        kept_meta = [m for m, k in zip(kept_meta, collapse_keep) if k]
    n_out = max((len(processed[v]) for v in voice_names), default=0)
    if len(kept_meta) < n_out:
        while len(kept_meta) < n_out:
            kept_meta.append({"dropped": False, "voices": {}})
    elif len(kept_meta) > n_out:
        kept_meta = kept_meta[:n_out]


    # --- v2.1.0: low-vote edge bars, trailing rest cap ---
    edge_notes: list[str] = []
    if n_passes >= 3 and lead_rest_out:
        idx = lead_low_vote_slots(processed, voice_names, kept_meta, n_passes)
        for i in idx:
            rest_out_slot(processed, voice_names, i, expected, dominant_meter, dominant_length)
        if idx:
            edge_notes.append(
                f"intro low-vote rest-out: bar(s) {_bar_ranges(idx)} had notes with at most 1/{n_passes} votes "
                f"(conf <= {LEAD_REST_CONF:.2f}) before the music; rested out (backup for leading silence)"
            )
    if n_passes >= 3 and tail_rest_out:
        idx = tail_low_vote_slots(processed, voice_names, kept_meta, n_passes)
        for i in idx:
            rest_out_slot(processed, voice_names, i, expected, dominant_meter, dominant_length)
        if idx:
            edge_notes.append(
                f"tail rule: trailing bar(s) {_bar_ranges(idx)} had only 1/{n_passes} votes and conf <= "
                f"{TAIL_REST_CONF:.2f}; rested out (fade bars with 2+ votes are always kept)"
            )
    if cap_trailing_rests is not None:
        _eff_cap, _pres_cap = _effective_trailing_rest_keep(
            processed, voice_names, max(0, int(cap_trailing_rests)),
            music_end_s=music_end_s, sec_per_bar=_spb_for_tail,
        )
        n_cap = cap_trailing_rest_slots(processed, voice_names, keep=_eff_cap)
        if _pres_cap:
            edge_notes.append(
                f"trailing rest cap: preserved {_pres_cap} trailing outro chord/rest bar(s) inside detected "
                f"music end ({format_mmss_t(music_end_s or 0.0)})"
                + (f"; removed {n_cap} excess bar(s) beyond music end" if n_cap else "")
            )
        elif n_cap:
            edge_notes.append(
                f"trailing rest cap: removed {n_cap} trailing all-rest bar(s); kept {int(cap_trailing_rests)}"
            )
        if n_cap:
            n_out = max((len(processed[v]) for v in voice_names), default=0)
            kept_meta = kept_meta[:n_out]
    report_removed.extend(edge_notes)
    # v2.2.0 (item 7): Ins echo of the previous bar's Vocal lick (opt-in drop, hint otherwise).
    if multi and _split_half is None:
        try:
            echo_idx = find_echo_licks(processed, voice_names)
            if echo_idx and drop_echo_licks:
                drop_echo_lick_bars(processed, voice_names, echo_idx)
            report_removed.extend(echo_lick_lines(echo_idx, bool(drop_echo_licks)))
        except Exception as exc:  # noqa: BLE001
            report_removed.append(f"echo-lick check: skipped ({type(exc).__name__}: {exc})")
    pre_merge_voices = {v: [copy_bar(b) for b in processed[v]] for v in voice_names} if vocal_to_ins else None
    if vocal_to_ins:
        for n in move_vocal_notes_to_ins(
            processed,
            voice_names,
            expected=expected,
            dominant_meter=dominant_meter,
            dominant_length=dominant_length,
            ins_votes=[_voice_votes(kept_meta, i, "Ins") for i in range(n_out)],
            n_passes=n_passes,
        ):
            post_notes.append(n)
        for n in repair_invalid_ties(processed, voice_names):
            post_notes.append(n)

    slot_agreements = slot_agreements_from_meta(kept_meta, processed, voice_names)
    if n_passes <= 1:
        # A single pass has nothing to agree with; only chaos counts for the tail.
        tail_agreements = None
    else:
        tail_agreements = list(slot_agreements)
        # v2.2.0: with item 2 a refilled bar shows its own (lower) agreement; a
        # slot where one voice with notes is a clear majority (> half the
        # passes, agreement >= 0.8) is not trimmed for agreement alone.
        for i in range(min(len(tail_agreements), len(kept_meta))):
            vm_all = kept_meta[i].get("voices") or {}
            for v in voice_names:
                b = processed[v][i] if i < len(processed[v]) else None
                vm = vm_all.get(v) or {}
                if b is not None and _bar_has_notes(b) and int(vm.get("votes") or 0) * 2 > n_passes \
                        and float(vm.get("agreement") or 0.0) >= 0.8 and tail_agreements[i] is not None:
                    tail_agreements[i] = max(tail_agreements[i], float(vm["agreement"]))
    if trim_noisy_tail:
        spb_nom = seconds_per_bar(dominant_meter, cleanest.header_value("Q"), dominant_length)
        starts_nom = [i * spb_nom for i in range(n_out)]
        n_tt, tt_lines, tt_info = trim_noisy_tail_slots(processed, voice_names, tail_agreements, starts_nom)
        report_removed.extend(x.strip() for x in tt_lines)
        if n_tt:
            s0, e0 = tt_info["start"], tt_info["end"]
            kept_meta = kept_meta[:s0] + kept_meta[e0:]
            slot_agreements = slot_agreements[:s0] + slot_agreements[e0:]
            if pre_merge_voices is not None:
                pre_merge_voices = {v: b[:s0] + b[e0:] for v, b in pre_merge_voices.items()}
            n_out = max((len(processed[v]) for v in voice_names), default=0)
    for n in intro_octave_warnings(processed, voice_names, has_reference=bool((reference_abc or "").strip())):
        post_notes.append(n)

    # v2.1.0: key per slot = majority over every pass's bars in that column
    # (both voices), carried forward over synthetic bars; silent changes pruned.
    header_k = _norm_key(cleanest.header_value("K"))
    slot_keys = compute_slot_keys(
        processed, voice_names, header_k,
        votes=[(m.get("key_votes") if isinstance(m, dict) else None) for m in kept_meta],
    )
    apply_slot_keys(processed, voice_names, slot_keys)
    key_changes = key_change_list(slot_keys, header_k)
    # v2.2.0 (item 20): ^^f / __b written as plain notes (same sound).
    _resp = respell_double_accidentals(processed, voice_names, header_k)
    if _resp:
        post_notes.append(
            f"respelled double sharps/flats as plain notes (same sound) in {len(_resp)} voice-bar(s): "
            + "; ".join(f"{v} bar(s) {_bar_ranges([i for vv, i in _resp if vv == v])}"
                        for v in voice_names if any(vv == v for vv, _ in _resp))
        )

    aberration_flags, bar_confidences = detect_aberrations(
        processed,
        voice_names,
        kept_meta,
        tunes,
        hitch_actions,
        post_notes,
        expected,
        n_passes,
    )
    if n_passes >= 3:
        report_removed.extend(bar_agreement_floor_warning(slot_agreements))
    # v2.2.0 (item 6): real odd bars (2/4 inside 4/4) written inline, opt-in.
    odd_slots: list[tuple[int, tuple[int, int]]] = []
    try:
        odd_slots = odd_meter_slots(processed, voice_names, dominant_meter, dominant_length)
    except Exception as exc:  # noqa: BLE001
        report_removed.append(f"odd-meter bar check: skipped ({type(exc).__name__}: {exc})")
    odd_kept: list = []
    if odd_slots and _split_half is None:
        _agree = {}
        for i, _m in odd_slots:
            a = odd_slot_agree(i, lambda v, i=i: _voice_votes(kept_meta, i, v), voice_names,
                               lambda v, i=i: processed[v][i] if i < len(processed[v]) else None)
            if a is not None:
                _agree[i] = (a, n_passes)
        # v0.13.7 (item 4c) + v0.13.8 (item 3/4b): real short bars all passes agree on are kept as short bars
        # by default; rest-only short bars after the first note are kept on majority agreement.
        _first_note_out = next(
            (idx for idx in range(n_out) if any(
                idx < len(processed.get(v, [])) and processed[v][idx] is not None
                and not processed[v][idx].is_rest_only() and not processed[v][idx].is_empty()
                for v in voice_names)),
            n_out,
        )
        _rest_short = {
            idx for idx, _m in odd_slots
            if idx > _first_note_out and all(
                idx >= len(processed.get(v, [])) or processed[v][idx] is None
                or processed[v][idx].is_rest_only() or processed[v][idx].is_empty()
                for v in voice_names)
        }
        odd_kept = [] if inline_odd_meters else odd_slots_all_agree(odd_slots, _agree, rest_slots=_rest_short)
        _inl = odd_slots if inline_odd_meters else odd_kept
        if _inl:
            apply_inline_odd_meters(processed, voice_names, _inl, dominant_meter, dominant_length)
            if pre_merge_voices is not None:
                # v2.2.1: the section map (built from the pre-vocal_to_ins copy) must see the short bars too.
                apply_inline_odd_meters(pre_merge_voices, voice_names, _inl, dominant_meter, dominant_length)
        _ks = {i for i, _m in odd_kept}
        report_removed.extend(odd_padded_warning_lines(
            [(i, m) for i, m in odd_slots if i not in _ks], _agree,
            max((len(processed.get(v, [])) for v in voice_names), default=0),
            bool(inline_odd_meters), dominant_meter))
        report_removed.extend(odd_meter_lines(odd_slots, bool(inline_odd_meters), agree=_agree, kept=odd_kept))
    odd_by_slot = dict(odd_slots)

    header_s = render_header(cleanest, dominant_meter, dominant_length, voice_names=voice_names if multi else None)
    if multi:
        body_s = render_two_voice_body(processed, voice_names, bars_per_line=bars_per_line,
                                       slot_keys=slot_keys, header_key=header_k)
    else:
        body_s = render_body(processed.get(voice_names[0], []), bars_per_line=bars_per_line, compact=False,
                             slot_keys=slot_keys, header_key=header_k)
    abc_out = header_s + "\n" + body_s + ("\n" if body_s else "")
    # v2.2.0 (item 24): odd-meter cycle (5 beats in 4/4); re-bar is opt-in.
    odd_cycle_info: dict = {}
    if _split_half is None and n_out >= 16:
        abc_out, _oc_lines, odd_cycle_info = apply_odd_cycle(abc_out, bool(rebar_odd_meter))
        report_removed.extend(_oc_lines)

    lines: list[str] = []
    _sections: list[dict] = []
    lines.append("SheetSage2 ABC Cleaner Report")
    lines.append("=============================")
    _dur_info: dict = {}
    try:
        _dur_info = abc_duration_info(abc_out)
        _dur_lines = duration_report_lines(_dur_info, max_duration)
    except Exception as exc:  # noqa: BLE001 - report-only
        _dur_lines = [f"ABC duration: (could not compute: {exc})"]
    lines.extend(_dur_lines)
    lines.append(f"Passes: {n_passes}")
    lines.append(
        f"Dominant meter: {format_meter(dominant_meter)}  "
        f"(L:{format_length(dominant_length)}, {expected} L-units/bar)"
    )
    if multi:
        lines.append(f"Voices: {', '.join(voice_names)}  (aligned and voted on a shared bar grid)")
        lines.append(
            "Layout: official SheetSage2 two-voice (V: Vocal / V: Ins blocks of up to "
            f"{bars_per_line} bars). Mid-tune M: stripped; Z expanded to z; "
            "% comments dropped; rests merged; mid-tune key and meter changes written on their own "
            "line (K: / M:) before the bar, in both voices (v0.13.7)."
        )
    if key_changes:
        lines.append("Key changes: " + "; ".join(
            f"bar {i + 1} K:{k}"
            + (f" ({kept_meta[i]['key_votes'][k]}/{sum(kept_meta[i]['key_votes'].values())} pass-voice bars)"
               if i < len(kept_meta) and kept_meta[i].get("key_votes") else "")
            for i, k in key_changes)
            + f" (start K:{header_k or 'C'}); written as a K: line before the bar in both voices.")
    lines.append(
        "Alignment reference: "
        + f"pass {_pn(ref_index)} (cleanliness={scores[ref_index]:.3f}, "
        + f"{cleanest.pair_count()} bars after hitch-strip; "
        + "chosen by cleanliness among near-median-length passes)"
    )
    if n_passes > 1:
        lines.append(
            "Minority insertions: "
            + (
                f"auto-drop ON (keep slots present in >= {keep_min}/{n_passes} passes); "
                if drop_minority_insertions else
                "auto-drop OFF (rest-only minority slots still dropped); "
            )
            + ("structure-aware alignment ON" if structure_aware else "structure-aware alignment OFF")
            + ("; phrase-vote ON" if phrase_vote else "; phrase-vote OFF")
            + ("; refill-sparse ON" if refill_sparse else "; refill-sparse OFF")
            + ("; copy-ins-to-vocal ON" if copy_ins_to_vocal else "; copy-ins-to-vocal OFF")
            + ("; vocal-to-ins ON" if vocal_to_ins else "; vocal-to-ins OFF")
        )
    if n_passes > 1:
        rank_s = ", ".join(f"pass {_pn(i)}={scores[i]:.3f}" for i in range(n_passes))
        if _REJECTED_NUMBERS:
            rank_s += "; " + ", ".join(f"pass {k} rejected" for k in _REJECTED_NUMBERS)
        lines.append(f"Cleanliness: {rank_s}")
    if report_removed:
        lines.append("Removed / normalized:")
        for item in report_removed:
            lines.append(f"  - {item}")
    else:
        lines.append("Removed / normalized: (none)")
    if post_notes:
        lines.append("Post-process:")
        for item in post_notes:
            lines.append(f"  - {item}")
    lines.append("")
    if aberration_flags:
        lines.append(f"Aberrations ({len(aberration_flags)} flag(s)):")
        for item in aberration_flags:
            lines.append(f"  - {item}")
    else:
        lines.append("Aberrations: (none flagged)")
    lines.append("")
    try:
        map_src = abc_out
        if pre_merge_voices is not None and multi:
            # v2.1.0: map the sung line as it was before vocal_to_ins merged it.
            apply_slot_keys(pre_merge_voices, voice_names, slot_keys)
            map_src = header_s + "\n" + render_two_voice_body(
                pre_merge_voices, voice_names, bars_per_line=bars_per_line, slot_keys=slot_keys,
                header_key=header_k) + "\n"
        _sec_an = analyze_sections(map_src)
        _sections = _section_tag_list(_sec_an)
        sm = section_map_lines(_sec_an)
        if map_src is not abc_out:
            sm.insert(1, "  (built from the Vocal line before vocal_to_ins moved it into Ins)")
        lines.extend(sm)
    except Exception as exc:  # noqa: BLE001 - report-only
        lines.append(f"Section map: (could not build: {exc})")
    lines.append("")
    lines.append("Per-bar:")
    if n_out == 0:
        lines.append("  (no bars)")
    for i in range(n_out):
        meta = kept_meta[i] if i < len(kept_meta) else {"voices": {}}
        vmeta = meta.get("voices") or {}
        if multi:
            for vi, v in enumerate(voice_names):
                vm = vmeta.get(v) or {}
                src = vm.get("source")
                src_s = f"pass {_pn(src)}" if isinstance(src, int) and src >= 0 else "synthetic"
                votes = vm.get("votes", 0)
                agr = vm.get("agreement", 0.0)
                bar = processed[v][i] if i < len(processed[v]) else None
                preview = bar.render(compact=True) if bar else ""
                if len(preview) > 50:
                    preview = preview[:47] + "..."
                label = f"{i + 1:>3}" if vi == 0 else "   "
                conf = bar_confidences[i] if i < len(bar_confidences) else 0.0
                # For the primary printed row use the slot confidence; other
                # voices still show their own votes/agreement.
                lines.append(
                    f"  {label}: {v:<6} votes={votes}/{n_passes}  agreement={agr:.2f}  "
                    f"conf={conf:.2f}  source={src_s}  {preview}"
                )
        else:
            v = voice_names[0]
            vm = vmeta.get(v) or {}
            src = vm.get("source")
            src_s = f"pass {_pn(src)}" if isinstance(src, int) and src >= 0 else "synthetic"
            votes = vm.get("votes", 0)
            agr = vm.get("agreement", 0.0)
            bar = processed[v][i]
            preview = bar.render()
            if len(preview) > 60:
                preview = preview[:57] + "..."
            extra = vm.get("reason", "")
            conf = bar_confidences[i] if i < len(bar_confidences) else 0.0
            lines.append(
                f"  {i + 1:>3}: votes={votes}/{n_passes}  agreement={agr:.2f}  "
                f"conf={conf:.2f}  source={src_s}  "
                f"{preview}"
                + (f"  [{extra}]" if extra else "")
            )
    dropped_metas = [m for m in slot_meta if m.get("dropped")]
    if dropped_metas:
        lines.append("")
        lines.append("Dropped alignment slots:")
        for m in dropped_metas:
            lines.append(f"  - {m.get('reason', 'dropped')}")
    lines.append("")
    report = "\n".join(lines)
    starts = _dur_info.get("bar_starts") or []
    weakest = weakest_bars_lines(slot_agreements if n_passes > 1 else [], starts,
                                 tempo_q=cleanest.header_value("Q"))
    if n_passes <= 1:
        weakest = [weakest[0], "  (single pass: no vote agreement to rank)"]
    clean_abc.last_details = {  # type: ignore[attr-defined]
        "agreements": slot_agreements, "weakest_lines": weakest, "bar_starts": starts,
        "n_passes": n_passes,
        # v2.1.0: per-bar votes and confidence for split-mode stitching rules.
        "slot_votes": [dict({v: _voice_votes(kept_meta, i, v) for v in voice_names},
                            **({"_odd": odd_by_slot[i]} if i in odd_by_slot else {}))
                       for i in range(n_out)],
        "confidences": list(bar_confidences),
        "key_changes": [(i + 1, k) for i, k in key_changes],
        # v2.2.0: leading bars the rest collapse removed (tempo check adds them back).
        "lead_collapsed": lead_collapsed,
        "odd_cycle": odd_cycle_info,
        # v2.2.1: sections for the lyric_tags output, double-accidental respells (key check).
        "sections": _sections,
        "lyric_tags": timed_tag_lines(_sections, abc_out) if _sections else [],
        "double_respells": len(_resp or []),
        "copied_ins_to_vocal": _copied_ins_to_vocal,
        # v0.13.6 (item 5): rest padding of short bars (the tempo check takes it into account).
        "odd_padding": (odd_padding_info([(i, m) for i, m in odd_slots if (i, m) not in odd_kept],
                                         dominant_meter, dominant_length, bool(inline_odd_meters))
                        if _split_half is None else {"count": 0, "bars": 0.0}),
    }
    if report_banner:
        report = finalize_report(report, weakest, abc=abc_out)
    return abc_out, report



# ---------------------------------------------------------------------------
# Duration check and section map (v1.5.0; report-only, never rewrites notes)
# ---------------------------------------------------------------------------



def parse_tempo(q: Optional[str]) -> tuple[Fraction, float, bool]:
    """Return (beat note as a whole-note fraction, beats per minute, assumed).

    ``Q:1/4=182`` -> (1/4, 182.0, False). A bare ``Q:182`` is read as quarter
    notes per minute (what SheetSage2 and most players use). Text in quotes is
    ignored. A missing or unreadable Q: gives (1/4, 120, True).
    """
    beat = Fraction(1, 4)
    if not q:
        return beat, DEFAULT_BPM, True
    s = re.sub(r'"[^"]*"', " ", str(q)).strip()
    bpm: Optional[float] = None
    if "=" in s:
        left, right = s.split("=", 1)
        total = Fraction(0)
        for part in left.split():
            m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", part.strip())
            if m and int(m.group(2)) > 0:
                total += Fraction(int(m.group(1)), int(m.group(2)))
        if total > 0:
            beat = total
        m = re.search(r"\d+(?:\.\d+)?", right)
        if m:
            bpm = float(m.group(0))
    else:
        m = re.search(r"\d+(?:\.\d+)?", s)
        if m:
            bpm = float(m.group(0))
    if bpm is None or bpm <= 0:
        return beat, DEFAULT_BPM, True
    return beat, bpm, False


def bar_seconds(units: Fraction, length: tuple[int, int], beat: Fraction, bpm: float) -> float:
    """Seconds for ``units`` L-units at ``beat`` notes per minute = ``bpm``."""
    if bpm <= 0 or beat <= 0:
        return 0.0
    whole = Fraction(units) * Fraction(length[0], length[1])
    return float(whole / beat) * 60.0 / float(bpm)


def seconds_per_bar(
    meter: Optional[tuple[int, int]],
    q: Optional[str],
    length: Optional[tuple[int, int]] = None,
) -> float:
    """Nominal seconds per full bar: beats_per_bar * 60 / BPM.

    ``meter`` (num, den) gives the bar length in whole notes; Q gives the beat
    note and BPM. ``length`` is accepted for symmetry (a full bar does not
    depend on L).
    """
    beat, bpm, _ = parse_tempo(q)
    m = meter or (4, 4)
    if m[1] <= 0:
        m = (4, 4)
    L = length or (1, 8)
    units = Fraction(m[0], m[1]) / Fraction(L[0], L[1])
    return bar_seconds(units, L, beat, bpm)


def format_mmss(seconds: float) -> str:
    """Format seconds as m:ss."""
    s = max(0, int(round(float(seconds))))
    return f"{s // 60}:{s % 60:02d}"


def _analysis_tune(abc_text: str) -> Optional[Tune]:
    """Parse ABC text into a Tune for analysis only; None if it cannot be parsed."""
    try:
        if not abc_text or not str(abc_text).strip():
            return None
        return parse_tune(str(abc_text))
    except Exception:  # noqa: BLE001 - report-only helper must never crash
        return None


def _tune_voice_lists(tune: Tune) -> tuple[list[str], dict[str, list[Bar]]]:
    """Voice names and per-voice bar lists of a tune."""
    if tune.voices:
        names = list(tune.voice_order or tune.voices.keys())
        return names, {n: list(tune.voices.get(n, [])) for n in names}
    return [DEFAULT_VOICE], {DEFAULT_VOICE: list(tune.bars)}


def abc_duration_info(abc_text: str) -> dict:
    """Total length of an ABC score in bars and seconds.

    Each bar slot is timed from its longest voice (its actual content, so a
    short pickup or a one-off meter is respected), converted with L: and Q:.
    Returns a dict with bars, seconds, sec_per_bar (nominal full bar),
    bar_starts (seconds at the start of each bar), bpm, beat, meter,
    length, tempo_assumed. On unparseable input, bars=0 and seconds=0.
    """
    info = {
        "bars": 0,
        "seconds": 0.0,
        "sec_per_bar": 0.0,
        "bar_starts": [],
        "bar_secs": [],
        "bpm": DEFAULT_BPM,
        "beat": Fraction(1, 4),
        "meter": (4, 4),
        "length": (1, 8),
        "q": None,
        "tempo_assumed": True,
    }
    tune = _analysis_tune(abc_text)
    if tune is None:
        return info
    try:
        q = tune.header_value("Q")
        beat, bpm, assumed = parse_tempo(q)
        meter = tune.meter() or (4, 4)
        length = tune.length() or (1, 8)
        names, voices = _tune_voice_lists(tune)
        n = max((len(voices[v]) for v in names), default=0)
        nominal_units = expected_bar_units(meter, length) or Fraction(8)
        starts: list[float] = []
        secs: list[float] = []
        t = 0.0
        for i in range(n):
            best_units = Fraction(0)
            best_len = length
            for v in names:
                bars = voices[v]
                if i < len(bars):
                    b = bars[i]
                    L = b.length or length
                    u = b.duration()
                    if u * Fraction(L[0], L[1]) > best_units * Fraction(best_len[0], best_len[1]):
                        best_units, best_len = u, L
            if best_units <= 0:
                best_units, best_len = nominal_units, length
            d = bar_seconds(best_units, best_len, beat, bpm)
            starts.append(t)
            secs.append(d)
            t += d
        info.update(
            bars=n,
            seconds=t,
            sec_per_bar=seconds_per_bar(meter, q, length),
            bar_starts=starts,
            bar_secs=secs,
            bpm=bpm,
            beat=beat,
            meter=meter,
            length=length,
            q=q,
            tempo_assumed=assumed,
        )
    except Exception:  # noqa: BLE001
        pass
    return info


MAX_DURATION_MARGIN_S = 5  # v2.2.1: one margin for the recommendation and the warning


def recommended_max_duration(seconds: float) -> int:
    """YuE2 max_duration to type in: ABC length + MAX_DURATION_MARGIN_S, rounded up (v2.2.1)."""
    return int(math.ceil(float(seconds or 0.0) + MAX_DURATION_MARGIN_S - 1e-9))


def _bar_length_breakdown(info: dict) -> str:
    """'132 bars x 3.243 s/bar' or, with short/odd bars, '132 bars: 130 x 3.243 s + 2 x 1.622 s' (v2.2.1)."""
    bars = int(info.get("bars") or 0)
    spb = float(info.get("sec_per_bar") or 0.0)
    secs = [float(x) for x in (info.get("bar_secs") or [])]
    if not secs or spb <= 0 or len(secs) != bars:
        return f"{bars} bars x {spb:.3f} s/bar"
    groups: Counter = Counter(round(s, 3) for s in secs)
    if len(groups) == 1 and abs(next(iter(groups)) - spb) < 0.0015:
        return f"{bars} bars x {spb:.3f} s/bar"
    parts = []
    n_full = groups.pop(round(spb, 3), 0)
    if n_full:
        parts.append(f"{n_full} x {spb:.3f} s")
    for s, n in sorted(groups.items(), key=lambda x: -x[0]):
        parts.append(f"{n} x {s:.3f} s")
    return f"{bars} bars: " + " + ".join(parts) + " (short/odd bars counted at their real length)"


def duration_report_lines(info: dict, max_duration: Optional[float] = DEFAULT_MAX_DURATION_S) -> list[str]:
    """Report lines for the duration check (and the max_duration warning).

    v2.2.1: the bar breakdown adds up when inline odd bars (2/4 inside 4/4)
    are present, and the warning uses the same +5 s margin as the
    recommendation (it fires when the recommended value is above max_duration).
    """
    lines: list[str] = []
    secs = float(info.get("seconds") or 0.0)
    q_s = info.get("q") or "(none)"
    tempo_note = "  [no readable Q:, assumed 120 bpm]" if info.get("tempo_assumed") else ""
    lines.append(
        f"ABC duration: {secs:.1f} s ({format_mmss(secs)})  "
        f"[{_bar_length_breakdown(info)}, "
        f"Q:{q_s}, M:{format_meter(info.get('meter') or (4, 4))}]{tempo_note}"
    )
    rec = recommended_max_duration(secs)
    if secs > 0:
        # v2.2.0 (item 26): the value to type into YuE2 Generate Music.
        lines.append(f"Recommended YuE2 max_duration: {rec} s (ABC duration + ~{MAX_DURATION_MARGIN_S} s).")
    try:
        md = float(max_duration) if max_duration is not None else 0.0
    except (TypeError, ValueError):
        md = 0.0
    if md > 0:
        if secs > 0 and rec > md:
            lines.append(
                f"WARNING: ABC duration {secs:.1f} s "
                + ("exceeds" if secs > md else f"plus the ~{MAX_DURATION_MARGIN_S} s margin exceeds")
                + f" max_duration {md:g} s. "
                f"Set YuE2 Generate Music max_duration to at least {rec} s "
                f"(ABC length + ~{MAX_DURATION_MARGIN_S} s), or YuE2 may cut the song short or rush it."
            )
        else:
            lines.append(f"Duration check: OK (within max_duration {md:g} s).")
    else:
        lines.append("Duration check: skipped (max_duration = 0).")
    return lines


# --- section map ----------------------------------------------------------

def _bar_notes(bar: Optional[Bar], tied_in: bool = False) -> list[tuple[Fraction, Fraction, str, bool]]:
    """(onset, duration, pitch, new_syllable) for each sounding note.

    A note reached by a tie from the previous note is not a new syllable.
    Positions are in the bar's L units.
    """
    out: list[tuple[Fraction, Fraction, str, bool]] = []
    if bar is None:
        return out
    pos = Fraction(0)
    tied = bool(tied_in)
    for t in bar.tokens:
        if t.kind == "tie" or (t.kind == "other" and t.raw.strip() == "-"):
            if out:
                tied = True
            continue
        if t.kind not in ("note", "rest") or t.duration <= 0:
            continue
        if t.kind == "note":
            pitch = (t.pitch or t.raw).rstrip("-")
            out.append((pos, t.duration, pitch, not tied))
            tied = t.raw.rstrip().endswith("-")
        else:
            tied = False
        pos += t.duration
    return out


def _bar_ends_tied(bar: Optional[Bar]) -> bool:
    """True if the bar's last note is tied onward."""
    if bar is None:
        return False
    for t in reversed(bar.tokens):
        if t.kind in ("ws", "barline"):
            continue
        if t.kind == "tie" or t.raw.rstrip().endswith("-"):
            return True
        if t.kind in ("note", "rest"):
            return False
    return False


def _notes_lcs_ratio(a: list[str], b: list[str]) -> float:
    """Longest-common-subsequence ratio (0-1) of the notes of two bars."""
    if not a or not b:
        return 0.0
    # Bound the work on very long sections.
    a = a[:400]
    b = b[:400]
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return 2.0 * prev[-1] / float(len(a) + len(b))


SECTION_REPEAT_SIM = 0.75   # v2.2.0: 4-bar window similarity that marks a later repeat


def analyze_sections(
    abc_text: str,
    min_instrumental_bars: int = 4,
    min_break_bars: int = 2,
    hook_similarity: float = 0.9,
    same_section_similarity: float = 0.55,
) -> dict:
    """Heuristic song-section map of a cleaned ABC score (report-only).

    Uses the Vocal voice, or Ins (first voice with notes) when Vocal is all
    rests. Steps:

    1. Rest runs: >= ``min_instrumental_bars`` whole-rest bars are an
       instrumental row (intro/outro at the edges); 2-3 bar runs are a short
       ``break`` row; a single rest bar is folded into its neighbour.
    2. Sung material is split into phrase groups at silences of >= 1 bar.
    3. Hook bars are the most-repeated sung bars (similar to many others).
       Dense runs of hook bars that recur are tentatively labelled
       ``chorus?``. Leftovers shorter than 3 bars join the adjacent chorus.
    4. Remaining sung sections get letters (A, B, C...). Two sections share
       a letter when their note sequences are similar. Roles such as
       ``verse?``, ``pre-chorus?``, ``post-chorus?``, ``bridge?`` and
       ``outro?`` are guesses from position and repetition.

    Each section dict has: start, end (1-based bars), bars, kind
    ('instrumental' | 'break' | 'sung'), label, role, start_s, end_s,
    lines (phrases split by rests >= half a bar), notes (syllable estimate).
    Never raises; on failure returns {'sections': [], 'error': ...}.
    """
    result: dict = {"sections": [], "voice": None, "error": None, "uncertain": False, "notes": []}
    try:
        tune = _analysis_tune(abc_text)
        if tune is None:
            result["error"] = "no parseable ABC"
            return result
        names, voices = _tune_voice_lists(tune)
        n = max((len(voices[v]) for v in names), default=0)
        if n == 0:
            result["error"] = "no bars"
            return result

        def has_notes(bars: list[Bar]) -> bool:
            """True if any bar in the list has notes."""
            return any(_bar_notes(b) for b in bars)

        voice = None
        primary = "Vocal" if "Vocal" in voices else names[0]
        if has_notes(voices[primary]):
            voice = primary
        else:
            for v in names:
                if has_notes(voices[v]):
                    voice = v
                    break
        if voice is None:
            voice = primary
        result["voice"] = voice
        if voice != primary:
            result["notes"].append(f"{primary} has no notes; section map uses {voice}.")
        elif "Ins" in voices and voice == "Vocal":
            vb = [b.render(compact=True) for b in voices["Vocal"]]
            ib = [b.render(compact=True) for b in voices["Ins"]]
            if vb and vb == ib:
                result["notes"].append("Vocal is a copy of Ins (no singing detected); map follows the instrument line.")
                result["uncertain"] = True

        bars = list(voices[voice])
        while len(bars) < n:
            bars.append(None)  # type: ignore[arg-type]
        dur = abc_duration_info(abc_text)
        starts = list(dur.get("bar_starts") or [])
        secs = list(dur.get("bar_secs") or [])
        if len(starts) < n:
            spb = float(dur.get("sec_per_bar") or 0.0)
            while len(starts) < n:
                starts.append((starts[-1] + (secs[-1] if secs else spb)) if starts else 0.0)
                secs.append(spb)
        meter = tune.meter() or (4, 4)
        length = tune.length() or (1, 8)
        bar_units = expected_bar_units(meter, length) or Fraction(8)

        notes_per_bar = []
        carry = False
        for b in bars:
            nb = _bar_notes(b, tied_in=carry)
            notes_per_bar.append(nb)
            carry = bool(nb) and _bar_ends_tied(b)
        sung = [bool(x) for x in notes_per_bar]

        # Absolute timeline of note onsets/ends in L units for gap measurement.
        bar_off: list[Fraction] = []
        acc = Fraction(0)
        for i, b in enumerate(bars):
            bar_off.append(acc)
            d = b.duration() if b is not None else Fraction(0)
            acc += d if d > 0 else bar_units

        # Phrase groups split at silences >= one bar.
        groups: list[list[int]] = []
        cur: list[int] = []
        last_end: Optional[Fraction] = None
        for i in range(n):
            if not sung[i]:
                continue
            first_on = bar_off[i] + notes_per_bar[i][0][0]
            if cur and last_end is not None and first_on - last_end >= bar_units:
                groups.append(cur)
                cur = []
            cur.append(i)
            on, d, _, _ = notes_per_bar[i][-1]
            last_end = bar_off[i] + on + d
        if cur:
            groups.append(cur)

        # Hook bars: the most-repeated sung bars.
        keys = [b.render(compact=True) if b is not None else "" for b in bars]
        sung_idx = [i for i in range(n) if sung[i]]
        rep = [0] * n
        sim_cache: dict[tuple[str, str], float] = {}
        if len(sung_idx) <= 800:
            for x in range(len(sung_idx)):
                i = sung_idx[x]
                for y in range(x + 1, len(sung_idx)):
                    j = sung_idx[y]
                    ka, kb = keys[i], keys[j]
                    if ka == kb:
                        s = 1.0
                    else:
                        ck = (ka, kb) if ka < kb else (kb, ka)
                        s = sim_cache.get(ck)
                        if s is None:
                            s = bar_similarity(bars[i], bars[j])
                            sim_cache[ck] = s
                    if s >= hook_similarity:
                        rep[i] += 1
                        rep[j] += 1
        max_rep = max(rep) if rep else 0
        hook_thr = max(3, int(math.ceil(0.4 * max_rep)))
        hook = [sung[i] and rep[i] >= hook_thr and max_rep >= 3 for i in range(n)]

        # Partition each group into chorus spans and leftovers.
        raw_secs: list[dict] = []  # {start, end, chorus}
        chorus_spans = 0
        for g in groups:
            g_start, g_end = g[0], g[-1]
            span_list: list[list[int]] = []
            hooks_in = [i for i in range(g_start, g_end + 1) if hook[i]]
            if hooks_in:
                s0 = hooks_in[0]
                prev = hooks_in[0]
                count = 1
                for i in hooks_in[1:]:
                    if i - prev <= 3:
                        prev = i
                        count += 1
                    else:
                        span_list.append([s0, prev, count])
                        s0, prev, count = i, i, 1
                span_list.append([s0, prev, count])
            spans = [s for s in span_list if (s[1] - s[0] + 1) >= 4 and s[2] >= 3]
            pieces: list[dict] = []
            pos = g_start
            for s in spans:
                if s[0] > pos:
                    pieces.append({"start": pos, "end": s[0] - 1, "chorus": False})
                pieces.append({"start": s[0], "end": s[1], "chorus": True})
                pos = s[1] + 1
            if pos <= g_end:
                pieces.append({"start": pos, "end": g_end, "chorus": False})
            # Short leftovers (< 3 bars) join a neighbouring chorus.
            merged: list[dict] = []
            for idx, p in enumerate(pieces):
                if not p["chorus"] and (p["end"] - p["start"] + 1) < 3:
                    nxt = pieces[idx + 1] if idx + 1 < len(pieces) else None
                    if nxt is not None and nxt["chorus"]:
                        nxt["start"] = p["start"]
                        continue
                    if merged and merged[-1]["chorus"]:
                        merged[-1]["end"] = p["end"]
                        continue
                if merged and merged[-1]["chorus"] and p["chorus"]:
                    merged[-1]["end"] = p["end"]
                    continue
                merged.append(p)
            for p in merged:
                if p["chorus"]:
                    chorus_spans += 1
            raw_secs.extend(merged)

        # v2.2.0 (item 10): a long sung section is split where a later repeat
        # begins (a 4-bar window that matches an earlier window, while the bar
        # before it does not continue that match). Pieces stay >= 4 bars.
        def _bsim(a: int, b: int) -> float:
            """Bar similarity (0-1) used by the repeat detector."""
            if a < 0 or b < 0 or bars[a] is None or bars[b] is None or not sung[a] or not sung[b]:
                return 0.0
            ka, kb = keys[a], keys[b]
            if ka == kb:
                return 1.0
            ck = (ka, kb) if ka < kb else (kb, ka)
            s = sim_cache.get(ck)
            if s is None:
                s = bar_similarity(bars[a], bars[b])
                sim_cache[ck] = s
            return s

        def _repeat_start(st: int, en: int, anchors: list[int]) -> Optional[int]:
            # A repeat of how this section (or an earlier one) began.
            """Start bar of the repeat that begins around st..en, snapped to anchors; None if none."""
            for p in range(st + 4, en - 3 + 1):
                for q in anchors:
                    if q + 4 > p:
                        continue
                    if sum(_bsim(p + d, q + d) for d in range(4)) / 4.0 >= SECTION_REPEAT_SIM \
                            and _bsim(p - 1, q - 1) < SECTION_REPEAT_SIM:
                        return p
            return None

        if n <= 400:
            split_secs: list[dict] = []
            for p in raw_secs:
                todo = [p]
                anchors = sorted({s["start"] for s in raw_secs if s["start"] < p["start"]} | {p["start"]})
                while todo:
                    cur = todo.pop(0)
                    if cur["chorus"] or cur["end"] - cur["start"] + 1 < 8:
                        split_secs.append(cur)
                        continue
                    r = _repeat_start(cur["start"], cur["end"], sorted(set(anchors) | {cur["start"]}))
                    if r is None or cur["end"] - r + 1 < 4:
                        split_secs.append(cur)
                        continue
                    split_secs.append({"start": cur["start"], "end": r - 1, "chorus": False})
                    todo.insert(0, {"start": r, "end": cur["end"], "chorus": False})
            raw_secs = split_secs

        if chorus_spans < 2:
            # A hook block that never recurs is not a chorus; keep it as sung.
            for p in raw_secs:
                p["chorus"] = False
            if raw_secs:
                result["uncertain"] = True

        # Lay sung sections and rest runs on the bar line.
        owner = [-1] * n
        for k, p in enumerate(raw_secs):
            for i in range(p["start"], p["end"] + 1):
                owner[i] = k
        sections: list[dict] = []
        sec_of_bar = [None] * n
        i = 0
        while i < n:
            k = owner[i]
            if k >= 0:
                p = raw_secs[k]
                sec = {"start": p["start"], "end": p["end"], "kind": "sung", "chorus": p["chorus"]}
                sections.append(sec)
                i = p["end"] + 1
                continue
            j = i
            while j < n and owner[j] < 0 and not sung[j]:
                j += 1
            if j == i:  # sung bar without an owner (should not happen)
                sections.append({"start": i, "end": i, "kind": "sung", "chorus": False})
                i += 1
                continue
            run = j - i
            if run >= min_instrumental_bars or (i == 0 and run >= min_break_bars) or (j >= n and run >= min_break_bars):
                sections.append({"start": i, "end": j - 1, "kind": "instrumental", "chorus": False})
            elif run >= min_break_bars:
                sections.append({"start": i, "end": j - 1, "kind": "break", "chorus": False})
            else:
                # Fold a lone rest bar (or a gap inside a group) into its neighbour.
                if sections:
                    sections[-1]["end"] = j - 1
                else:
                    sections.append({"start": i, "end": j - 1, "kind": "instrumental", "chorus": False})
            i = j
        # Merge rest runs that ended up inside a sung section's range.
        tidy: list[dict] = []
        for s in sections:
            if tidy and s["start"] <= tidy[-1]["end"]:
                tidy[-1]["end"] = max(tidy[-1]["end"], s["end"])
                continue
            tidy.append(s)
        sections = tidy
        # Fold tiny sung fragments (< 3 bars, not a chorus) into an adjacent
        # sung section so the map stays readable.
        changed = True
        while changed:
            changed = False
            for k, s in enumerate(sections):
                if s["kind"] != "sung" or s["chorus"] or (s["end"] - s["start"] + 1) >= 3:
                    continue
                prev_s = sections[k - 1] if k > 0 else None
                next_s = sections[k + 1] if k + 1 < len(sections) else None
                if prev_s is not None and prev_s["kind"] == "sung" and not prev_s["chorus"]:
                    prev_s["end"] = s["end"]
                elif next_s is not None and next_s["kind"] == "sung" and not next_s["chorus"]:
                    next_s["start"] = s["start"]
                else:
                    continue
                del sections[k]
                changed = True
                break

        # Letters for sung sections.
        def sec_pitches(s: dict) -> list[str]:
            """Pitch strings of a section (used to compare sections)."""
            out: list[str] = []
            for b in range(s["start"], s["end"] + 1):
                out.extend(p for _, _, p, new in notes_per_bar[b] if new)
            return out

        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        groups_lab: list[tuple[str, list[str]]] = []  # (letter, pitches of first)
        letter_count: dict[str, int] = {}
        chorus_letter: Optional[str] = None
        next_letter = 0
        for s in sections:
            if s["kind"] != "sung":
                continue
            pit = sec_pitches(s)
            if s["chorus"]:
                if chorus_letter is None:
                    chorus_letter = letters[next_letter % 26]
                    next_letter += 1
                s["label"] = chorus_letter
            else:
                best, best_sim = None, 0.0
                for lab, ref in groups_lab:
                    if lab == chorus_letter:
                        continue
                    sim = _notes_lcs_ratio(pit, ref)
                    if sim > best_sim:
                        best, best_sim = lab, sim
                if best is not None and best_sim >= same_section_similarity:
                    s["label"] = best
                else:
                    lab = letters[next_letter % 26]
                    next_letter += 1
                    s["label"] = lab
                    groups_lab.append((lab, pit))
            letter_count[s["label"]] = letter_count.get(s["label"], 0) + 1

        # Roles (tentative).
        sung_secs = [s for s in sections if s["kind"] == "sung"]
        chorus_positions = [k for k, s in enumerate(sections) if s.get("chorus")]
        first_ch = chorus_positions[0] if chorus_positions else None
        last_ch = chorus_positions[-1] if chorus_positions else None

        def neighbour(k: int, step: int) -> Optional[dict]:
            """Neighbouring section in direction step, or None."""
            j = k + step
            while 0 <= j < len(sections):
                s = sections[j]
                if s["kind"] == "sung":
                    return s
                if s["kind"] == "instrumental":
                    return None
                j += step
            return None

        def gapless(a: dict, b: dict) -> bool:
            """True if two sections touch with no gap between them."""
            return b["start"] == a["end"] + 1

        for k, s in enumerate(sections):
            if s["kind"] == "instrumental":
                if k == 0:
                    s["role"] = "intro"
                elif k == len(sections) - 1:
                    s["role"] = "outro"
                else:
                    s["role"] = "instrumental"
                s["label"] = "-"
                continue
            if s["kind"] == "break":
                s["role"] = "break"
                s["label"] = "-"
                continue
            if s.get("chorus"):
                s["role"] = "chorus?"
                continue
            prev_s = neighbour(k, -1)
            next_s = neighbour(k, +1)
            role = ""
            if next_s is not None and next_s.get("chorus") and prev_s is not None and not prev_s.get("chorus"):
                role = "pre-chorus?"
            elif (
                prev_s is not None and prev_s.get("chorus") and gapless(prev_s, s)
                and next_s is not None and (s["end"] - s["start"] + 1) <= 8
            ):
                role = "post-chorus?"
            elif last_ch is not None and k > last_ch and next_s is None:
                role = "outro?"
            elif letter_count.get(s["label"], 0) >= 2:
                role = "verse?"
            elif first_ch is not None and last_ch is not None and first_ch < k < last_ch:
                role = "bridge?"
            elif first_ch is not None and k < first_ch:
                role = "verse?"
            s["role"] = role

        # Timing, line and syllable estimates.
        half_bar = bar_units / 2
        for s in sections:
            a, b = s["start"], s["end"]
            s["bars"] = b - a + 1
            s["start_s"] = starts[a] if a < len(starts) else 0.0
            s["end_s"] = (starts[b] + secs[b]) if b < len(starts) else s["start_s"]
            s["notes"] = 0
            s["lines"] = 0
            if s["kind"] != "sung":
                continue
            phrases: list[int] = []
            last_end = None
            count = 0
            for bi in range(a, b + 1):
                for on, d, _, new in notes_per_bar[bi]:
                    t_on = bar_off[bi] + on
                    if last_end is not None and t_on - last_end >= half_bar and count:
                        phrases.append(count)
                        count = 0
                    if new:
                        count += 1
                    last_end = t_on + d
            if count:
                phrases.append(count)
            # Fold tiny fragments (1-2 notes, e.g. "loose") into the previous line.
            lines_n: list[int] = []
            for c in phrases:
                if lines_n and c <= 2:
                    lines_n[-1] += c
                else:
                    lines_n.append(c)
            s["notes"] = sum(phrases)
            # A long breathless phrase is usually several lyric lines
            # (~10 syllables each).
            s["lines"] = sum(1 if c <= 12 else int(math.ceil(c / 10.0)) for c in lines_n)
            s["phrase_notes"] = lines_n
        for s in sections:
            s.pop("chorus", None)
            s["start"] += 1
            s["end"] += 1
        result["sections"] = sections
        if not chorus_positions and sung_secs:
            result["uncertain"] = True
    except Exception as exc:  # noqa: BLE001 - never crash the node over a report
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["sections"] = []
    return result


def _section_tag_list(analysis: dict) -> list[dict]:
    """[{start (1-based bar), label, name}] from :func:`analyze_sections` (v2.2.1, for lyric tags)."""
    out = []
    for s in (analysis or {}).get("sections") or []:
        name = s.get("role") or ("instrumental" if s.get("kind") != "sung" else "")
        out.append({"start": int(s["start"]), "end": int(s["end"]), "label": s.get("label", "-"), "name": name,
                    "kind": s.get("kind")})
    return out


def timed_tag_lines(sections: list[dict], abc_text: str, removed_bars: Optional[list[int]] = None) -> list[str]:
    """Timed section tags, one per line (``[0:25.9] B verse?``), for the lyric_tags output (v2.2.1).

    Times come from ``abc_text`` (the final ABC: locked tempo, inline short
    bars). ``removed_bars`` (0-based bar indices of the ABC the sections were
    built from) shifts later sections back when bars were removed afterwards.
    """
    if not sections:
        return []
    starts = list(abc_duration_info(abc_text).get("bar_starts") or [])
    removed = sorted(set(int(x) for x in (removed_bars or [])))
    out = []
    for s in sections:
        i = int(s["start"]) - 1
        if removed:
            if i in removed and all(j in removed for j in range(i, int(s.get("end", s["start"])))):
                continue  # the whole section was removed
            i -= sum(1 for j in removed if j < i)
        if i < 0 or (starts and i >= len(starts)):
            continue
        t = starts[i] if starts else 0.0
        out.append(f"[{format_mmss_t(t)}] {s.get('label', '-')} {s.get('name', '')}".rstrip())
    return out


def section_map_lines(analysis: dict, tempo_q: Optional[str] = None,
                      tempo_note: Optional[str] = None) -> list[str]:
    """Human-readable section map for the report.

    v2.0.0: with ``tempo_q`` the map says which tempo its times use (in split
    mode the locked shared tempo) and ends with a one-line list of timed
    section tags (``[0:00.0] A verse?``) for lining up timed lyrics.
    """
    lines = ["Section map (heuristic; for lining up lyric section tags):"]
    if tempo_q:
        lines.append(f"  Times use Q:{tempo_q}" + (f" ({tempo_note})" if tempo_note else "")
                     + "; m:ss from the start of the ABC.")
    if analysis.get("error") and not analysis.get("sections"):
        lines.append(f"  (could not build a section map: {analysis['error']})")
        return lines
    secs = analysis.get("sections") or []
    if not secs:
        lines.append("  (no sections found)")
        return lines
    v = analysis.get("voice")
    if v:
        lines.append(f"  Voice analysed: {v}")
    for note in analysis.get("notes") or []:
        lines.append(f"  Note: {note}")
    if analysis.get("uncertain"):
        lines.append("  Repetition was unclear; sections below are mostly sung vs instrumental regions.")
    lines.append(f"  {'bars':<9} {'time':<11} {'#bars':>5}  {'label':<5} {'role':<13} {'lines':>5} {'notes':>5}")
    for s in secs:
        bars_s = f"{s['start']}-{s['end']}" if s["end"] != s["start"] else f"{s['start']}"
        time_s = f"{format_mmss(s['start_s'])}-{format_mmss(s['end_s'])}"
        if s["kind"] == "sung":
            lines_s, notes_s = str(s.get("lines", 0)), str(s.get("notes", 0))
        else:
            lines_s, notes_s = "-", "-"
        role = s.get("role") or ""
        lines.append(
            f"  {bars_s:<9} {time_s:<11} {s['bars']:>5}  {s.get('label', '-'):<5} {role:<13} {lines_s:>5} {notes_s:>5}"
        )
    lines.append(
        "  Hint: Match your lyric section tags to these sections; give each section roughly "
        "this many lines. 'notes' is an approximate syllable count (tied notes count once)."
    )
    lines.append(
        "  Same letter = similar melody. chorus?/verse?/pre-chorus? etc. are guesses; "
        "breaks and instrumentals need no lyrics."
    )
    if tempo_q:
        tags = []
        for s in secs:
            name = s.get("role") or ("instrumental" if s.get("kind") != "sung" else "")
            lab = s.get("label", "-")
            tags.append(f"[{format_mmss_t(s['start_s'])}] {lab} {name}".rstrip())
        lines.append("  Timed tags: " + " | ".join(tags))
    return lines


def trim_trailing_rest_slots(voices: dict[str, list[Bar]], voice_order: list[str], keep: int = 1) -> int:
    """Strip trailing slots where every voice is a whole-rest bar, down to ``keep``.

    Used after end-of-audio silence padding. Returns how many slots were removed.
    """
    if keep < 0 or not voice_order:
        return 0
    n = max((len(voices.get(v, [])) for v in voice_order), default=0)
    run = 0
    for i in range(n - 1, -1, -1):
        all_rest = True
        for v in voice_order:
            bars = voices.get(v, [])
            b = bars[i] if i < len(bars) else None
            if b is not None and not b.is_collapsible_rest():
                all_rest = False
                break
        if not all_rest:
            break
        run += 1
    remove = max(0, run - keep)
    if remove:
        for v in voice_order:
            bars = voices.get(v, [])
            voices[v] = bars[: max(0, n - remove)] if len(bars) > n - remove else bars
    return remove


# ---------------------------------------------------------------------------
# Split mode: stitch two cleaned halves into one ABC (v1.6.0)
# ---------------------------------------------------------------------------

DEFAULT_SPLIT_OVERLAP_S = 12.0
MIN_SPLIT_OVERLAP_S = 4.0
MAX_SPLIT_OVERLAP_S = 60.0
DEFAULT_SPLIT_MIN_SCORE = 0.6
OVERLAP_MISMATCH_CHOICES = ("best_guess", "error", "fallback_normal")
DEFAULT_OVERLAP_MISMATCH = "best_guess"
# Bars at the cut edge of each half (pickup / end-of-audio bars) are not scored.
STITCH_EDGE_BARS = 1
# Fewest scored bars needed before an alignment is trusted.
STITCH_MIN_COMPARE = 3
# A both-rest bar pair says little about alignment; it counts this much.
STITCH_REST_WEIGHT = 0.15
# Tie-break toward the expected position (per bar of distance).
STITCH_PRIOR_PENALTY = 0.02
# A beat-shifted (re-barred) half 2 must beat the unshifted score by this much.
STITCH_BEAT_SHIFT_MARGIN = 0.10


# v2.0.0: every OverlapMismatchError message ends with this advice.
MISMATCH_ADVICE = "Try a different configuration, like on_overlap_mismatch = best_guess or fallback_normal."


def fallback_line(exc: "OverlapMismatchError") -> list[str]:
    """Report line(s) for an automatic fall back to normal mode (v2.2.2).

    No settings advice (the fall back is already happening); a meter mismatch
    says plainly that the halves came back in different meters.
    """
    det = getattr(exc, "details", {}) or {}
    if det.get("reason") == "meter" and det.get("meter1") and det.get("meter2"):
        m1, m2 = format_meter(det["meter1"]), format_meter(det["meter2"])
        return [f"FALLBACK: the two halves came back in different meters (half 1 M:{m1}, half 2 M:{m2}), so they "
                "cannot be stitched; the whole song was run in one piece (normal mode) instead. This was automatic: "
                "no setting needs changing."]
    msg = strip_mismatch_advice(str(exc))
    return [f"FALLBACK: {msg}; the whole song was run in one piece (normal mode) instead.",
            "on_overlap_mismatch=fallback_normal: re-ran the whole clip in normal (non-split) mode."]


def strip_mismatch_advice(message: str) -> str:
    """The message without the trailing MISMATCH_ADVICE (to add more text before it)."""
    msg = str(message).rstrip()
    if msg.endswith(MISMATCH_ADVICE):
        msg = msg[: -len(MISMATCH_ADVICE)].rstrip()
    return msg


class OverlapMismatchError(RuntimeError):
    """Raised when the two halves of a split run do not agree in the overlap.

    The message always ends with :data:`MISMATCH_ADVICE`. ``details`` carries
    the score, threshold, bars compared and (v2.0.0) ``report`` (the stitch
    report written so far) and ``report_path`` when the report was saved.
    """

    def __init__(self, message: str, details: Optional[dict] = None):
        """Create an OverlapMismatchError with a message and a details dict (including the partial report)."""
        msg = strip_mismatch_advice(message)
        super().__init__(f"{msg} {MISMATCH_ADVICE}" if msg else MISMATCH_ADVICE)
        self.details = dict(details or {})


def plan_split(total_s: float, overlap_s: float = DEFAULT_SPLIT_OVERLAP_S,
               mid_s: Optional[float] = None) -> dict:
    """Times (seconds) for a two-way split with ``overlap_s`` shared around ``mid_s``.

    Half 1 is [0, mid + overlap/2], half 2 is [mid - overlap/2, total].
    ``mid_s`` defaults to the middle of the clip (v2.0.0 passes a quiet,
    bar-snapped split point; see :func:`plan_split_bpm`).
    """
    total = max(0.0, float(total_s))
    ov = max(0.0, min(float(overlap_s), total))
    mid = total / 2.0 if mid_s is None else max(0.0, min(total, float(mid_s)))
    h1_end = min(total, mid + ov / 2.0)
    h2_start = max(0.0, mid - ov / 2.0)
    return {
        "total_s": total,
        "overlap_s": h1_end - h2_start,
        "mid_s": mid,
        "h1_start": 0.0,
        "h1_end": h1_end,
        "h2_start": h2_start,
        "h2_end": total,
    }


def normalize_overlap_mismatch(value, default: str = DEFAULT_OVERLAP_MISMATCH) -> str:
    """Validate an on_overlap_mismatch value; falls back to default for anything unknown."""
    v = str(value).strip().lower() if value is not None else ""
    return v if v in OVERLAP_MISMATCH_CHOICES else default


# --- key signatures (only needed when half 2 has to be re-barred by beats) ---

_SHARP_ORDER = "FCGDAEB"
_FLAT_ORDER = "BEADGCF"
_MAJOR_FIFTHS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
                 "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7,
                 "G#": 8, "D#": 9, "A#": 10, "E#": 11, "B#": 12, "Fb": -8}
_MODE_SHIFT = {"maj": 0, "ion": 0, "": 0, "mix": -1, "dor": -2, "m": -3, "min": -3,
               "aeo": -3, "phr": -4, "loc": -5, "lyd": 1}


def key_signature(k: Optional[str]) -> Optional[dict[str, str]]:
    """Letter -> default accidental ('^', '_' or '=') for a K: value, or None.

    Handles tonic + optional #/b + common modes (``A``, ``F#m``, ``Bbmix``,
    ``Ddor``). ``none``/empty is C. Explicit-accidental keys return None.
    """
    s = (k or "").strip()
    if not s or s.lower() in ("none", "c"):
        return {L: "=" for L in "CDEFGAB"}
    m = re.match(r"^([A-Ga-g])([#b]?)\s*([A-Za-z]*)\s*(.*)$", s)
    if not m:
        return None
    tonic = m.group(1).upper() + m.group(2)
    mode = m.group(3).lower()[:3]
    rest = m.group(4).strip()
    if rest and not rest.startswith(("clef", "middle", "transpose", "octave", "stafflines")):
        return None
    if mode.startswith("m") and mode not in ("mix", "maj"):
        mode = "m"
    if mode not in _MODE_SHIFT or tonic not in _MAJOR_FIFTHS:
        return None
    fifths = _MAJOR_FIFTHS[tonic] + _MODE_SHIFT[mode]
    if abs(fifths) > 7:
        return None
    sig = {L: "=" for L in "CDEFGAB"}
    if fifths > 0:
        for L in _SHARP_ORDER[:fifths]:
            sig[L] = "^"
    elif fifths < 0:
        for L in _FLAT_ORDER[: -fifths]:
            sig[L] = "_"
    return sig


def _split_pitch(pitch: str) -> tuple[str, str, str]:
    """'^^c,' -> ('^^', 'c', ',')"""
    i = 0
    while i < len(pitch) and pitch[i] in "^_=":
        i += 1
    acc = pitch[:i]
    letter = pitch[i : i + 1]
    octv = pitch[i + 1 :]
    return acc, letter, octv


def _flatten_voice(bars: list[Bar], sig: dict[str, str]) -> Optional[list[dict]]:
    """Voice -> list of events with absolute (resolved) accidentals.

    Each event: kind ('note'/'rest'), dur, letter, octv, acc (resolved),
    tie (tied into the next event), quotes (chord symbols placed before it).
    Returns None if the voice has material we will not re-bar (chords,
    tuplets, grace notes, inline fields).
    """
    out: list[dict] = []
    for bar in bars:
        bsig = sig
        bkey = _norm_key(getattr(bar, "key", None))
        if bkey is not None:
            ks = key_signature(bkey)
            if ks is None:
                return None
            bsig = ks
        state = dict(bsig)
        quotes: list[str] = []
        for t in bar.tokens:
            if t.kind in ("ws", "barline", "decoration", "multibar_rest"):
                continue
            if t.kind in ("inline_field", "field"):
                if t.field_name in ("M", "L", "V"):
                    continue
                return None
            if t.kind == "quote":
                quotes.append(t.raw)
                continue
            if t.kind == "tie" or (t.kind == "other" and t.raw.strip() == "-"):
                if out and out[-1]["kind"] == "note":
                    out[-1]["tie"] = True
                continue
            if t.kind in ("grace", "broken") or t.tuplet:
                return None
            if t.kind == "rest":
                if t.duration > 0:
                    out.append({"kind": "rest", "dur": t.duration, "quotes": quotes, "tie": False, "key": bkey})
                    quotes = []
                continue
            if t.kind == "note":
                pitch = (t.pitch or "").rstrip("-")
                if not pitch or pitch.startswith("["):
                    return None
                acc, letter, octv = _split_pitch(pitch)
                if not letter:
                    return None
                up = letter.upper()
                if acc:
                    state[up] = acc
                out.append({
                    "kind": "note", "dur": t.duration, "letter": letter, "octv": octv,
                    "acc": state.get(up, "="), "tie": t.raw.rstrip().endswith("-"),
                    "quotes": quotes, "key": bkey,
                })
                quotes = []
                continue
            if t.kind == "other" and not t.raw.strip():
                continue
            return None
        if quotes:
            # Chord symbol with no following event in the bar: hang on a 0-length rest.
            out.append({"kind": "rest", "dur": Fraction(0), "quotes": quotes, "tie": False, "key": bkey})
    return out


def _rebar_events(
    events: list[dict],
    expected: Fraction,
    sig: dict[str, str],
    meter,
    length,
    voice: Optional[str],
    key: Optional[str],
) -> list[Bar]:
    """Cut a flat event list into full bars of ``expected`` units.

    Notes crossing a barline are split and tied; accidentals are written
    explicitly whenever they differ from what either the per-letter or the
    per-octave accidental rule would give at that point in the new bar, so
    the result reads the same under both rules.
    """
    bars: list[Bar] = []
    cur: list[Token] = []
    pos = Fraction(0)
    state = dict(sig)
    # v2.1.0: each new bar takes the key of the first event placed in it.
    bar_key = key
    bar_sig = sig
    last_key = key

    def close_bar() -> None:
        """Local helper: close the bar being built while splitting a stitched half."""
        nonlocal cur, pos, state, bar_key, bar_sig
        if pos < expected:
            cur.append(Token("rest", "z" + format_duration(expected - pos), pitch="z",
                             duration=expected - pos, written_duration=format_duration(expected - pos)))
        nb = Bar(tokens=cur, meter=meter, length=length, pass_index=-1, voice=voice, key=bar_key)
        merge_consecutive_rests(nb)
        bars.append(nb)
        cur = []
        pos = Fraction(0)
        bar_key = last_key
        bar_sig = key_signature(bar_key) or sig if bar_key else sig
        state = dict(bar_sig)

    for ev in events:
        ek = ev.get("key")
        if ek:
            last_key = ek
            if pos == 0 and not cur and ek != bar_key:
                bar_key = ek
                bar_sig = key_signature(ek) or sig
                state = dict(bar_sig)
        for q in ev.get("quotes") or []:
            cur.append(Token("quote", q))
        remaining = ev["dur"]
        while remaining > 0:
            room = expected - pos
            piece = min(room, remaining)
            remaining -= piece
            dur_s = format_duration(piece)
            if ev["kind"] == "rest":
                cur.append(Token("rest", "z" + dur_s, pitch="z", duration=piece, written_duration=dur_s))
            else:
                up = ev["letter"].upper()
                acc = ev["acc"]
                okey = (ev["letter"], ev["octv"])
                write_acc = ""
                if acc != state.get(up, "=") or acc != state.get(okey, bar_sig.get(up, "=")):
                    write_acc = acc
                state[up] = acc
                state[okey] = acc  # type: ignore[index]
                pitch = write_acc + ev["letter"] + ev["octv"]
                tied = remaining > 0 or ev.get("tie", False)
                cur.append(Token("note", pitch + dur_s + ("-" if tied else ""), pitch=pitch,
                                 duration=piece, written_duration=dur_s))
            pos += piece
            if pos >= expected:
                close_bar()
    if cur:
        if pos > 0 or any(t.kind == "quote" for t in cur):
            close_bar()
    return bars


def shift_voices_by_units(
    voices: dict[str, list[Bar]],
    names: list[str],
    shift_units: Fraction,
    expected: Fraction,
    k_value: Optional[str],
    meter,
    length,
) -> Optional[dict[str, list[Bar]]]:
    """Re-bar every voice after prepending ``shift_units`` of rest.

    This moves half 2's bar lines by part of a bar (e.g. one beat) so they
    line up with half 1's when SheetSage2 picked a different downbeat.
    Returns None if the key or the material cannot be re-barred safely.
    """
    sig = key_signature(k_value)
    if sig is None or shift_units <= 0 or expected <= 0:
        return None
    # Trailing all-rest bars present before the shift (kept the same after it).
    n_in = max((len(voices.get(v, [])) for v in names), default=0)
    trailing_in = 0
    for i in range(n_in - 1, -1, -1):
        if all(
            i >= len(voices.get(v, [])) or voices[v][i].is_collapsible_rest() for v in names
        ):
            trailing_in += 1
        else:
            break
    out: dict[str, list[Bar]] = {}
    for v in names:
        ev = _flatten_voice(voices.get(v, []), sig)
        if ev is None:
            return None
        merged: list[dict] = []
        for e in ev:
            prev = merged[-1] if merged else None
            if (
                prev is not None and prev["kind"] == "note" and e["kind"] == "note" and prev["tie"]
                and not e.get("quotes")
                and (prev["letter"], prev["octv"], prev["acc"]) == (e["letter"], e["octv"], e["acc"])
            ):
                prev["dur"] = prev["dur"] + e["dur"]
                prev["tie"] = e["tie"]
                continue
            merged.append(dict(e))
        ev = [{"kind": "rest", "dur": Fraction(shift_units), "quotes": [], "tie": False}] + merged
        out[v] = _rebar_events(ev, expected, sig, meter, length, v, k_value)
    n = max((len(b) for b in out.values()), default=0)
    for v in names:
        while len(out[v]) < n:
            out[v].append(_make_full_rest_bar(expected, meter, length, -1, len(out[v]), v, k_value))
    trim_trailing_rest_slots(out, names, keep=trailing_in)
    return out


# --- scoring ---

def _norm_bar_for_stitch(bar: Optional[Bar]) -> Optional[Bar]:
    """Copy of a bar with accidentals stripped from pitches.

    Two transcriptions of the same audio can spell a note differently
    (``=g`` vs ``g`` depending on what came earlier in the bar), so the
    overlap score compares letters + octave + duration.
    """
    if bar is None:
        return None
    b = copy_bar(bar)
    for t in b.tokens:
        if t.kind == "note" and t.pitch:
            t.pitch = "".join(ch for ch in t.pitch if ch not in "^_=").rstrip("-")
    return b


def _slot_stitch_score(
    a: dict[str, Optional[Bar]], b: dict[str, Optional[Bar]], names: list[str]
) -> tuple[float, float, int]:
    """(weighted similarity sum, weight sum, informative voice-bars) for one slot."""
    s = 0.0
    w = 0.0
    info = 0
    for v in names:
        ba, bb = a.get(v), b.get(v)
        ra = ba is None or ba.is_rest_only() or ba.is_empty()
        rb = bb is None or bb.is_rest_only() or bb.is_empty()
        if ra and rb:
            s += STITCH_REST_WEIGHT * 1.0
            w += STITCH_REST_WEIGHT
            continue
        info += 1
        s += bar_similarity(ba, bb)
        w += 1.0
    return s, w, info


def _score_offset(
    A: list[dict], B: list[dict], names: list[str], k: int, edge: int
) -> Optional[dict]:
    """Score half-2 slot j against half-1 slot k + j over their overlap."""
    n1, n2 = len(A), len(B)
    m = min(n1 - k, n2)
    if k < 0 or m <= 0:
        return None
    j_lo = edge
    j_hi = m - edge if (k + m) >= n1 else m  # drop half 1's last (cut) bar
    j_hi = min(j_hi, n1 - k - edge)
    if j_hi - j_lo < STITCH_MIN_COMPARE:
        return None
    tot_s = tot_w = 0.0
    info = 0
    per_bar: list[float] = []
    for j in range(j_lo, j_hi):
        s, w, inf = _slot_stitch_score(A[k + j], B[j], names)
        tot_s += s
        tot_w += w
        info += inf
        per_bar.append(s / w if w else 1.0)
    score = tot_s / tot_w if tot_w else 0.0
    return {
        "k": k, "score": score, "compared": j_hi - j_lo, "informative": info,
        "j_lo": j_lo, "j_hi": j_hi, "overlap": m, "per_bar": per_bar,
    }


def _slots(voices: dict[str, list[Bar]], names: list[str]) -> list[dict]:
    """Aligned slots of the voices (one dict per bar position)."""
    n = max((len(voices.get(v, [])) for v in names), default=0)
    out = []
    for i in range(n):
        out.append({v: _norm_bar_for_stitch(voices[v][i]) if i < len(voices.get(v, [])) else None
                    for v in names})
    return out


def find_overlap_alignment(
    A: list[dict],
    B: list[dict],
    names: list[str],
    expected_k: float,
    radius: int,
    edge: int = STITCH_EDGE_BARS,
) -> Optional[dict]:
    """Best bar offset k (half-2 bar 1 == half-1 bar k+1) near ``expected_k``."""
    n1 = len(A)
    lo = max(0, int(math.floor(expected_k)) - radius)
    hi = min(n1 - 1, int(math.ceil(expected_k)) + radius)
    best = None
    for k in range(lo, hi + 1):
        r = _score_offset(A, B, names, k, edge)
        if r is None:
            continue
        r["adjusted"] = r["score"] - STITCH_PRIOR_PENALTY * abs(k - expected_k)
        if best is None or r["adjusted"] > best["adjusted"] + 1e-12:
            best = r
    return best


# ---------------------------------------------------------------------------
# v2.0.0 (v10): shared tempo, BPM-scaled split geometry, intro anchor,
# overlap voting, noisy-tail trim, report banner, saved error report, toast
# ---------------------------------------------------------------------------

# Seconds trimmed off each crop edge before the overlap is matched (rounded up
# to whole bars): the first/last moments of a crop are the least reliable.
EDGE_TRIM_S = 2.0
# Bars that must remain comparable after both edge trims.
MIN_MATCH_BARS = 6
# The overlap may use at most this share of the song; above it the song is
# too short to split and normal mode runs instead.
MAX_OVERLAP_FRACTION = 0.25
# Songs shorter than this are never split.
MIN_SPLIT_TOTAL_S = 40.0
# v2.3.0: split mode on but the music is shorter than this -> normal mode (short songs stitch poorly).
SPLIT_AUTO_SKIP_S: Optional[float] = 300.0  # v0.13.10 (item 1): auto-skip split under 5:00; tests set None
ODD_METER_JUNK_CLEANLINESS = 0.05  # v2.3.0: a pass this messy is junk and is left out of the odd-meter vote


def _mmss_floor(seconds: float) -> str:
    """Format seconds as m:ss, rounding down."""
    s = max(0, int(float(seconds) + 1e-6))
    return f"{s // 60}:{s % 60:02d}"


def split_auto_skip_line(music_len_s: float, clip_s: Optional[float] = None) -> str:
    """'Split mode skipped: clip is 3:48, under 5:00; ...' (v0.13.10)."""
    clip = ""
    if clip_s is not None and abs(float(clip_s) - float(music_len_s)) >= 1.0:
        clip = f" (clip {format_mmss(clip_s)} including leading/trailing silence)"
    return (f"Split mode skipped: clip is {_mmss_floor(music_len_s)}{clip}, under "
            f"{_mmss_floor(SPLIT_AUTO_SKIP_S)}; ran in normal mode (short songs stitch poorly). "
            "This was automatic: no setting needs changing.")


def _frame_lines(texts: list[str], width: int = 60) -> list[str]:
    """A '#' frame around centered lines (plain text 'bold'); every line gets the same width."""
    w = max([width] + [len(t) + 8 for t in texts])
    out = ["#" * w]
    for t in texts:
        inner = w - 6
        left = (inner - len(t)) // 2
        out.append("###" + " " * left + t + " " * (inner - len(t) - left) + "###")
    out.append("#" * w)
    return out


def split_auto_skip_banner(music_len_s: float) -> list[str]:
    """Framed banner for the top of the report when split mode was auto-skipped (v2.3.1)."""
    limit = SPLIT_AUTO_SKIP_S or 300.0
    return _frame_lines([
        f"SPLIT MODE SKIPPED - SHORT CLIP ({_mmss_floor(music_len_s)}, UNDER {_mmss_floor(limit)})",
        'Ran in normal mode. See "Split mode skipped" below.',
    ])


def split_shift_ignored_lines(split_shift_s, why: str) -> list[str]:
    """Note when split_shift_s is set but split mode is off or was auto-skipped (v2.3.0)."""
    try:
        v = float(split_shift_s or 0.0)
    except (TypeError, ValueError):
        return []
    if not v or v != v:
        return []
    return [f"Note: split_shift_s = {v:+g} s was ignored because {why} (it only moves the split point in split mode)."]
# Two tempo readings within 4 % are "the same"; 2x / 0.5x within 4 % are a
# double- / half-tempo reading of the same tempo.
TEMPO_TOLERANCE = 0.04
DEFAULT_VOTE_OVERLAP = True   # v2.3.2: on by default
DEFAULT_TRIM_NOISY_TAIL = False
# Bars after the leading rests that count as the intro (intro anchor / octave check).
INTRO_ANCHOR_BARS = 8
# Lines in the weakest-bars summary.
WEAKEST_BARS_SHOWN = 5
# ComfyUI server event for the frontend toast (web/js/abc_cleaner_toast.js).
WARNING_EVENT = "abc_cleaner.warning"
# Optional override for where error reports are saved outside ComfyUI.
REPORT_DIR_ENV = "ABC_CLEANER_OUTPUT_DIR"
# Banner text at the very top of a report that has warnings or errors.
BANNER_TITLE = "!!! WARNINGS / ERRORS - read these first !!!"
_WARNING_LINE_RE = re.compile(r"^\s*(?:-\s*)?(WARNING|FALLBACK|ERROR)\b")
# v2.2.1: hints (an off switch that would have changed something, a setting to
# try) get their own clearly marked block at the top, right under the warnings.
HINTS_TITLE = ">>> HINTS - optional switches/settings that may help (nothing was changed) <<<"
_HINT_LINE_RE = re.compile(r"^\s*(?:-\s*)?HINT\b")
SPLIT_SHIFT_HINT_SCORE = 0.80   # v2.2.1: stitch score under this suggests split_shift_s


# --- split geometry --------------------------------------------------------

def _valid_bpm(bpm) -> Optional[float]:
    """BPM as a float if it is a sane tempo, else None."""
    try:
        v = float(bpm)
    except (TypeError, ValueError):
        return None
    if v != v or v <= 0 or v == float("inf"):
        return None
    return v


def split_geometry(
    bpm: Optional[float],
    beats_per_bar: int = 4,
    split_overlap_s: float = DEFAULT_SPLIT_OVERLAP_S,
) -> dict:
    """BPM-scaled edge trim, overlap and stitch search window for split mode.

    ``bar_s = 60 / bpm * beats_per_bar``; ``trim_bars = ceil(2.0 / bar_s)``
    bars are ignored at each crop edge; ``overlap_bars = 2 * trim_bars + 6``
    (6 match bars minimum); overlap seconds = ``max(split_overlap_s,
    overlap_bars * bar_s)``. The search window is half the overlap (in bars),
    never less than ``trim_bars + 1``. A missing/invalid BPM uses 120.
    """
    b = _valid_bpm(bpm) or DEFAULT_BPM
    try:
        bpb = float(beats_per_bar)
    except (TypeError, ValueError):
        bpb = 4.0
    if bpb != bpb or bpb <= 0:
        bpb = 4.0
    # v2.1.0: beats_per_bar may be fractional (bar length in Q: beats, e.g.
    # 6/8 with Q:1/4 = 3 beats); whole numbers stay ints for the report.
    bpb = int(bpb) if float(bpb).is_integer() else bpb
    bpb = max(1, bpb) if isinstance(bpb, int) else max(0.25, bpb)
    try:
        req = float(split_overlap_s)
    except (TypeError, ValueError):
        req = DEFAULT_SPLIT_OVERLAP_S
    if req != req or req <= 0:
        req = DEFAULT_SPLIT_OVERLAP_S
    bar_s = (60.0 / b) * bpb
    trim_bars = max(1, int(math.ceil(EDGE_TRIM_S / bar_s - 1e-9)))
    overlap_bars = 2 * trim_bars + MIN_MATCH_BARS
    required_s = overlap_bars * bar_s
    overlap_s = max(req, required_s)
    ov_bars = overlap_s / bar_s
    radius = max(trim_bars + 1, int(math.ceil(ov_bars / 2.0 - 1e-9)))
    return {
        "bpm": b,
        "beats_per_bar": bpb,
        "bar_s": bar_s,
        "trim_bars": trim_bars,
        "overlap_bars": overlap_bars,
        "required_overlap_s": required_s,
        "split_overlap_s": req,
        "overlap_s": overlap_s,
        "overlap_bars_actual": ov_bars,
        "search_radius": radius,
        "min_split_total_s": max(MIN_SPLIT_TOTAL_S, required_s / MAX_OVERLAP_FRACTION),
    }


def meters_compatible(a: Optional[tuple[int, int]], b: Optional[tuple[int, int]]) -> bool:
    """True when two meters have the same bar length (v2.1.0: 6/8 ~ 3/4, 2/2 ~ 4/4)."""
    a = a or (4, 4)
    b = b or (4, 4)
    if a == b:
        return True
    if a[1] <= 0 or b[1] <= 0:
        return False
    return Fraction(a[0], a[1]) == Fraction(b[0], b[1])


def beats_per_bar_in_q(meter: Optional[tuple[int, int]], q: Optional[str]) -> float:
    """Bar length counted in the Q: beat note (v2.1.0 compound-meter fix).

    ``M:6/8`` with ``Q:1/4=93`` is 3 quarter beats (1.935 s), not 6. Whole
    numbers come back as int so 4/4 at Q:1/4 is still 4.
    """
    m = meter or (4, 4)
    if m[1] <= 0:
        m = (4, 4)
    beat, _, _ = parse_tempo(q)
    if beat <= 0:
        beat = Fraction(1, 4)
    v = Fraction(m[0], m[1]) / beat
    return int(v) if v.denominator == 1 else float(v)


def snap_to_bar(t: float, bar_s: float, origin: float = 0.0) -> float:
    """Nearest whole-bar boundary (bars counted from ``origin``)."""
    if bar_s <= 0:
        return float(t)
    return origin + round((float(t) - origin) / bar_s) * bar_s


def plan_split_bpm(
    total_s: float,
    bpm: Optional[float],
    beats_per_bar: int = 4,
    split_overlap_s: float = DEFAULT_SPLIT_OVERLAP_S,
    mid_s: Optional[float] = None,
) -> dict:
    """Full v2.0.0 split plan: geometry + guards + times.

    Returns ``split=False`` with a ``reason`` when the song is shorter than
    40 s or the required overlap (``overlap_bars * bar_s``) would be more than
    25 % of the song. A larger ``split_overlap_s`` is capped at 25 % of the
    song (``capped=True``). ``mid_s`` (e.g. a quiet spot) is snapped to a
    whole bar and kept inside the middle 40-60 % of the song; by default the
    middle of the song is used, snapped to a whole bar.
    """
    total = max(0.0, float(total_s or 0.0))
    geo = split_geometry(bpm, beats_per_bar, split_overlap_s)
    out = dict(geo)
    out["total_s"] = total
    cap = MAX_OVERLAP_FRACTION * total
    if total < MIN_SPLIT_TOTAL_S:
        out.update(split=False, reason=(
            f"clip is {total:.1f} s, shorter than {MIN_SPLIT_TOTAL_S:.0f} s; too short to split"))
        return out
    if geo["required_overlap_s"] > cap + 1e-9:
        out.update(split=False, reason=(
            f"at {geo['bpm']:g} BPM the overlap needs {geo['overlap_bars']} bars = "
            f"{geo['required_overlap_s']:.1f} s ({geo['trim_bars']} edge-trim bar(s) per side + "
            f"{MIN_MATCH_BARS} match bars), more than {int(MAX_OVERLAP_FRACTION * 100)}% of the "
            f"{total:.1f} s clip (needs at least {geo['min_split_total_s']:.1f} s); too short to split"))
        return out
    overlap = geo["overlap_s"]
    capped = overlap > cap + 1e-9
    if capped:
        overlap = cap
    bar_s = geo["bar_s"]
    if mid_s is None:
        mid = snap_to_bar(total / 2.0, bar_s)
    else:
        mid = snap_to_bar(float(mid_s), bar_s)
    lo = max(overlap / 2.0, 0.4 * total)
    hi = min(total - overlap / 2.0, 0.6 * total)
    if mid < lo or mid > hi:
        mid = min(max(mid, lo), hi)
    plan = plan_split(total, overlap, mid_s=mid)
    out.update(plan)
    out.update(split=True, capped=capped, reason="",
               overlap_bars_actual=plan["overlap_s"] / bar_s if bar_s > 0 else 0.0)
    return out


# --- v2.2.1: split_shift_s (item 6) -------------------------------------------

DEFAULT_SPLIT_SHIFT_S = 0.0
MAX_SPLIT_SHIFT_S = 120.0


def shift_split_point(mid_s: float, shift_s: float, bar_s: float, total_s: float,
                      overlap_s: float = 0.0) -> tuple[float, dict]:
    """Move the split point by ``shift_s`` seconds (signed) and snap it to a bar line (v2.2.1).

    Bar lines are counted from ``mid_s`` (the quiet-spot / middle split is
    already on one). The result is kept inside the 40-60 % window that
    :func:`plan_split_bpm` allows (moved inward a whole bar at a time).
    Returns (new split seconds, info).
    """
    try:
        shift = float(shift_s or 0.0)
    except (TypeError, ValueError):
        shift = 0.0
    if shift != shift:
        shift = 0.0
    shift = max(-MAX_SPLIT_SHIFT_S, min(MAX_SPLIT_SHIFT_S, shift))
    info = {"requested_s": shift, "applied_s": 0.0, "bars": 0, "clamped": False, "from_s": float(mid_s)}
    if shift == 0.0 or bar_s <= 0:
        info["to_s"] = float(mid_s)
        return float(mid_s), info
    nb = int(round(shift / bar_s))
    total = max(0.0, float(total_s or 0.0))
    lo = max(float(overlap_s) / 2.0, 0.4 * total)
    hi = min(total - float(overlap_s) / 2.0, 0.6 * total)
    new = float(mid_s) + nb * bar_s
    while new > hi + 1e-9 and nb > 0:
        nb -= 1
        new = float(mid_s) + nb * bar_s
        info["clamped"] = True
    while new < lo - 1e-9 and nb < 0:
        nb += 1
        new = float(mid_s) + nb * bar_s
        info["clamped"] = True
    info.update(applied_s=nb * bar_s, bars=nb, to_s=new)
    return new, info


def split_shift_lines(info: dict) -> list[str]:
    """Report lines describing a split_shift_s move (from, to, bars)."""
    if not info or not info.get("requested_s"):
        return []
    s = (f"split_shift_s {info['requested_s']:+g} s: split point moved {info['bars']:+d} bar(s) "
         f"({info['applied_s']:+.2f} s, snapped to a bar line) from {info['from_s']:.2f} s to {info['to_s']:.2f} s")
    if info.get("clamped"):
        s += " (limited so the split stays within the middle 40-60% of the song)"
    if info["bars"] == 0:
        s += "; the shift is smaller than half a bar, so nothing moved"
    return [s + "."]


def split_shift_hint_lines(score: Optional[float], overlap_bars: float, bar_s: float,
                           current_shift_s: float = 0.0, section_note: Optional[str] = None,
                           threshold: float = SPLIT_SHIFT_HINT_SCORE) -> list[str]:
    """HINT suggesting split_shift_s when the stitch score is under ``threshold`` (v2.2.1).

    The suggested value is per song: half the overlap plus one bar, either
    direction (``+X`` or ``-X`` seconds).
    """
    try:
        sc = float(score)
    except (TypeError, ValueError):
        return []
    if sc >= threshold or bar_s <= 0:
        return []
    bars = max(1.0, float(overlap_bars or 0.0)) / 2.0 + 1.0
    sug = bars * bar_s
    cur = ""
    try:
        if float(current_shift_s or 0.0):
            cur = f" (split_shift_s is {float(current_shift_s):+g} now; try the other direction too)"
    except (TypeError, ValueError):
        pass
    sec = f" {section_note}" if section_note else ""
    return [
        f"HINT: the stitch score {sc:.2f} is under {threshold:.2f}; the halves may have been cut at an awkward "
        f"spot. Try split_shift_s = +{sug:.1f} or -{sug:.1f} (half the overlap plus one bar = {bars:.1f} bars at "
        f"{bar_s:.3f} s/bar) to move the split point, then keep the run with the higher stitch score only if "
        f"its tempo check is also OK (no tempo WARNING): a higher stitch score with a large tempo-check gap "
        f"means bars were lost or added{cur}.{sec}"
    ]


def split_section_note(abc_text: str, split_s: float, quiet: bool = False, near_bars: int = 1) -> Optional[str]:
    """Say when the split point landed on a section change in the section map (v2.2.1)."""
    try:
        an = analyze_sections(abc_text)
        dur = abc_duration_info(abc_text)
    except Exception:  # noqa: BLE001
        return None
    starts = list(dur.get("bar_starts") or [])
    if not starts:
        return None
    # bar line at (or just before) the split time
    split_bar = min(range(len(starts)), key=lambda i: abs(starts[i] - float(split_s)))
    for s in an.get("sections") or []:
        b = int(s["start"]) - 1
        if b <= 0:
            continue
        if abs(b - split_bar) <= near_bars:
            lab = f"{s.get('label', '-')} {s.get('role') or ('instrumental' if s.get('kind') != 'sung' else '')}".strip()
            return (f"The {'quiet-spot ' if quiet else ''}split at {float(split_s):.2f} s (bar line before bar "
                    f"{split_bar + 1}) landed on a section change (bar {b + 1} starts section '{lab}' in the "
                    "section map), so the overlap straddles two different sections, which is harder to match.")
    return None


GOOD_JOIN_SCORE = 0.80  # same line as the split_shift_s hint: a join this good is a solid stitch


def tag_section_note(note: str, join_score) -> str:
    """Tag the 'split landed on a section change' note when the join was good anyway (v0.13.4, item 7)."""
    try:
        good = join_score is not None and float(join_score) >= GOOD_JOIN_SCORE
    except (TypeError, ValueError):
        good = False
    if not good or not note:
        return note
    return (note + f" This could be a false positive: the halves still joined well (score {float(join_score):.2f}), "
            "so it is okay to ignore.")


# --- shared tempo ----------------------------------------------------------

def tempo_relation(bpm, ref, tol: float = TEMPO_TOLERANCE) -> Optional[float]:
    """1.0 if ``bpm`` ~ ``ref``, 2.0 if it is a double-tempo reading, 0.5 if half-tempo, else None."""
    a, b = _valid_bpm(bpm), _valid_bpm(ref)
    if a is None or b is None:
        return None
    r = a / b
    for f in (1.0, 2.0, 0.5):
        if abs(r / f - 1.0) <= tol:
            return f
    return None


def resolve_shared_tempo(
    full_bpm: Optional[float] = None,
    half_bpms: Iterable[Optional[float]] = (),
    tol: float = TEMPO_TOLERANCE,
) -> dict:
    """Pick one tempo for a split run and classify every reading against it.

    Readings: the full-song pass (if any) and each half. The tempo that the
    most readings agree with (within ``tol``) wins; ties go to the reading
    that the most readings relate to by 1x/2x/0.5x, then to the full-song
    pass, then to the earliest reading. The locked BPM is the full-song
    pass's value when it agrees, otherwise the first agreeing reading
    (never an average). For each reading, ``factors[label]`` is the note
    length factor that converts it to the locked tempo (2.0 for a
    half-tempo reading, 0.5 for a double-tempo one, 1.0 if it agrees, None
    if it is unrelated).
    """
    readings: list[tuple[str, float]] = []
    fb = _valid_bpm(full_bpm)
    if fb is not None:
        readings.append(("full-song pass", fb))
    for i, b in enumerate(half_bpms):
        hb = _valid_bpm(b)
        if hb is not None:
            readings.append((f"half {i + 1}", hb))
    res = {"bpm": DEFAULT_BPM, "source": "default 120 BPM (no tempo readings)", "assumed": True,
           "factors": {}, "relations": {}, "notes": [], "warnings": [], "readings": readings}
    if not readings:
        return res
    best = None
    for idx, (lab, c) in enumerate(readings):
        agree = [r for r in readings if tempo_relation(r[1], c, tol) == 1.0]
        related = [r for r in readings if tempo_relation(r[1], c, tol) is not None]
        key = (len(agree), len(related), 1 if lab.startswith("full") else 0, -idx)
        if best is None or key > best[0]:
            best = (key, agree)
    agree = best[1]
    full_in = [r for r in agree if r[0].startswith("full")]
    chosen = full_in[0] if full_in else agree[0]
    bpm = chosen[1]
    res.update(bpm=bpm, assumed=False, source=chosen[0])
    if len(agree) > 1:
        res["source"] = chosen[0] + " (agrees with " + ", ".join(r[0] for r in agree if r is not chosen) + ")"
    for lab, r in readings:
        rel = tempo_relation(r, bpm, tol)
        res["relations"][lab] = rel
        if rel == 1.0:
            res["factors"][lab] = 1.0
        elif rel in (2.0, 0.5):
            res["factors"][lab] = 1.0 / rel
            kind = "double-tempo" if rel == 2.0 else "half-tempo"
            res["notes"].append(
                f"{lab} read {r:g} BPM: a {kind} reading of the shared {bpm:g} BPM; "
                f"normalized (note lengths x{1.0 / rel:g})."
            )
        else:
            res["factors"][lab] = None
            res["warnings"].append(
                f"WARNING: {lab} read {r:g} BPM, {abs(r / bpm - 1.0) * 100:.0f}% away from the shared "
                f"{bpm:g} BPM and not a half/double reading; its tempo was locked to {bpm:g} BPM anyway."
            )
    return res


TEMPO_CHANGE_MIN = 0.08  # v0.13.5 (item 3): each half at least ~8% away from the shared tempo, on opposite sides


def tempo_change_info(shared_bpm, bpm1, bpm2, min_off: float = TEMPO_CHANGE_MIN) -> Optional[dict]:
    """Split mode: do the two halves look like a song that changes tempo partway through? (v0.13.5, item 3)

    True when half 1 and half 2 read tempos on opposite sides of the shared tempo, each at least
    min_off away from it, and neither is a half/double reading (of the shared tempo or of each other).
    Small drift (both halves within a few percent) returns None.
    """
    s, a, b = _valid_bpm(shared_bpm), _valid_bpm(bpm1), _valid_bpm(bpm2)
    if s is None or a is None or b is None:
        return None
    d1, d2 = a / s - 1.0, b / s - 1.0
    if d1 * d2 >= 0 or abs(d1) < min_off or abs(d2) < min_off:
        return None
    for x, y in ((a, s), (b, s), (a, b)):
        if tempo_relation(x, y) in (2.0, 0.5):
            return None
    return {"shared": s, "half1": a, "half2": b, "off1": d1, "off2": d2}


TEMPO_CHANGE_FIX = ("cut the audio where the tempo changes (for example in Audacity) and run each part through "
                    "the cleaner as its own song")


def tempo_change_warning_lines(info: Optional[dict]) -> list:
    """The plain-English tempo change WARNING (v0.13.5, item 3)."""
    if not info:
        return []
    first = "too fast" if info["off1"] < 0 else "too slow"
    second = "too fast" if info["off2"] < 0 else "too slow"
    return [f"WARNING: the song probably changes tempo partway through. Half 1 read {info['half1']:g} BPM and "
            f"half 2 read {info['half2']:g} BPM, on opposite sides of the shared {info['shared']:g} BPM. The cleaner "
            "can only use one tempo for the whole song, so both parts will be off: the first part will play "
            f"{first} and the second part {second}. The overall length check can still pass, because the two "
            f"errors cancel out. Fix: {TEMPO_CHANGE_FIX}."]


def point_tempo_warnings_to_change(warnings: list) -> list:
    """Per-half 'locked anyway' warnings point to the tempo change warning instead (v0.13.5, item 3)."""
    out = []
    for w in warnings:
        if "away from the shared" in w and "locked" in w:
            w = w.rstrip() + " This is part of the tempo change described in the warning above; see it for the fix."
        out.append(w)
    return out


def _set_header_q(abc_text: str, q_value: str) -> str:
    """Replace the header ``Q:`` (or insert one before ``K:``), body untouched."""
    lines = abc_text.split("\n")
    k_idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("Q:"):
            lines[i] = f"Q:{q_value}"
            return "\n".join(lines)
        if ln.startswith("K:"):
            k_idx = i
            break
    if k_idx is None:
        return abc_text
    lines.insert(k_idx, f"Q:{q_value}")
    return "\n".join(lines)


def rescale_abc_durations(abc_text: str, factor: float) -> Optional[str]:
    """Multiply every note/rest length by ``factor`` (2 or 0.5) and re-bar.

    Used when a pass was read at half or double the shared tempo: a
    half-tempo transcription writes each real beat as half a beat, so its
    note lengths are doubled (``factor=2``) and re-barred into full bars;
    ``L:`` gets finer when halving would need fractional lengths. Returns
    None if the material cannot be re-barred (chords, tuplets, grace notes,
    unknown key).
    """
    try:
        t = _tune_for_stitch(abc_text)
    except Exception:  # noqa: BLE001
        return None
    meter = t.meter() or (4, 4)
    length = t.length() or (1, 8)
    orig_length = length
    key = t.header_value("K") or "C"
    sig = key_signature(key)
    if sig is None:
        return None
    f = Fraction(factor).limit_denominator(16)
    if f <= 0:
        return None
    names = list(t.voice_order or list(t.voices))
    multi = len(names) > 1 or any(v in OFFICIAL_VOICES for v in names)
    n_in = max((len(t.voices.get(v, [])) for v in names), default=0)
    trailing_in = 0
    for i in range(n_in - 1, -1, -1):
        if all(i >= len(t.voices.get(v, [])) or t.voices[v][i].is_collapsible_rest() for v in names):
            trailing_in += 1
        else:
            break
    flat: dict[str, list[dict]] = {}
    for v in names:
        ev = _flatten_voice(t.voices.get(v, []), sig)
        if ev is None:
            return None
        merged: list[dict] = []
        for e in ev:
            prev = merged[-1] if merged else None
            if (prev is not None and prev["kind"] == "note" and e["kind"] == "note" and prev["tie"]
                    and not e.get("quotes")
                    and (prev["letter"], prev["octv"], prev["acc"]) == (e["letter"], e["octv"], e["acc"])):
                prev["dur"] = prev["dur"] + e["dur"]
                prev["tie"] = e["tie"]
                continue
            merged.append(dict(e))
        for e in merged:
            e["dur"] = Fraction(e["dur"]) * f
        flat[v] = merged
    den = 1
    for evs in flat.values():
        for e in evs:
            d = Fraction(e["dur"]).denominator
            den = den * d // math.gcd(den, d)
    if den > 1:
        length = (length[0], length[1] * den)
        for evs in flat.values():
            for e in evs:
                e["dur"] = e["dur"] * den
    else:
        # Coarsen L: back toward the source's own L: when every length allows
        # (never coarser than the source), so a x2 re-bar does not leave L:1/64.
        while (length[1] % 2 == 0 and Fraction(length[0], length[1] // 2) <= Fraction(orig_length[0], orig_length[1])
               and all(Fraction(e["dur"]) % 2 == 0 for evs in flat.values() for e in evs)
               and (expected_bar_units(meter, (length[0], length[1] // 2)) or Fraction(0)).denominator == 1):
            length = (length[0], length[1] // 2)
            for evs in flat.values():
                for e in evs:
                    e["dur"] = Fraction(e["dur"]) / 2
    expected = expected_bar_units(meter, length) or Fraction(8)
    out = {v: _rebar_events(flat[v], expected, sig, meter, length, v, key) for v in names}
    n = max((len(b) for b in out.values()), default=0)
    for v in names:
        while len(out[v]) < n:
            out[v].append(_make_full_rest_bar(expected, meter, length, -1, len(out[v]), v, key))
    # Padding that only filled out the last re-barred bar is not music: keep
    # as many trailing all-rest bars as the source had.
    trim_trailing_rest_slots(out, names, keep=trailing_in)
    header = render_header(t, meter, length, voice_names=names if multi else None)
    if multi:
        body = render_two_voice_body(out, names)
    else:
        body = render_body(out[names[0]])
    return header + "\n" + body + ("\n" if body else "")


def lock_abc_tempo(abc_text: str, target_bpm: Optional[float], label: str = "ABC",
                   tol: float = TEMPO_TOLERANCE) -> tuple[str, list[str]]:
    """Force ``abc_text`` onto the shared tempo.

    A half-/double-tempo reading is re-barred with :func:`rescale_abc_durations`;
    then the header ``Q:`` is set to the locked BPM (keeping its beat note).
    Returns (abc, report lines). With no target the text is returned unchanged.
    """
    target = _valid_bpm(target_bpm)
    if target is None or not (abc_text or "").strip():
        return abc_text, []
    notes: list[str] = []
    try:
        t = parse_tune(abc_text)
        q = t.header_value("Q")
    except Exception:  # noqa: BLE001
        return abc_text, []
    beat, bpm, assumed = parse_tempo(q)
    text = abc_text
    rel = None if assumed else tempo_relation(bpm, target, tol)
    if rel in (2.0, 0.5):
        factor = 1.0 / rel
        kind = "double-tempo" if rel == 2.0 else "half-tempo"
        scaled = rescale_abc_durations(text, factor)
        if scaled is None:
            notes.append(
                f"WARNING: {label} looks like a {kind} reading (Q:{q} vs shared {target:g} BPM) but could "
                "not be re-barred (chords/tuplets/grace notes); only its Q: was locked."
            )
        else:
            text = scaled
            notes.append(
                f"{label}: {kind} reading (Q:{q}) re-barred to the shared {target:g} BPM "
                f"(note lengths x{factor:g})."
            )
    elif rel is None and not assumed:
        notes.append(
            f"WARNING: {label} tempo Q:{q} is {abs(bpm / target - 1.0) * 100:.0f}% away from the shared "
            f"{target:g} BPM (not a half/double reading); Q: locked to the shared tempo anyway."
        )
    newq = _format_q(beat, target)
    if q != newq:
        text = _set_header_q(text, newq)
    return text, notes


# --- octave helpers / intro anchor ----------------------------------------

_PITCH_RE = re.compile(r"([_^=]*)([A-Ga-g])([,']*)")


def shift_pitch_octave(pitch: str, octaves: int) -> str:
    """Move every pitch in ``pitch`` (single note or ``[chord]``) by whole octaves."""
    def rep(m: "re.Match") -> str:
        """Local helper: regex callback that shifts one note's octave by the enclosing function's octaves argument."""
        acc, letter, marks = m.groups()
        h = (0 if letter.isupper() else 1) + marks.count("'") - marks.count(",") + int(octaves)
        if h >= 1:
            return acc + letter.lower() + "'" * (h - 1)
        return acc + letter.upper() + "," * (-h)

    return _PITCH_RE.sub(rep, pitch or "")


def transpose_bar_octave(bar: Bar, octaves: int) -> Bar:
    """Copy of ``bar`` with every note moved by ``octaves`` (rests/chord symbols kept)."""
    b = copy_bar(bar)
    for t in b.tokens:
        if t.kind != "note" or not t.pitch:
            continue
        old = t.pitch
        new = shift_pitch_octave(old, octaves)
        if t.raw.startswith(old):
            t.raw = new + t.raw[len(old):]
        else:
            t.raw = t.raw.replace(old, new, 1)
        t.pitch = new
    b.raw = b.render()
    return b


def _bar_pitch_heights(bar: Optional[Bar]) -> list[int]:
    """Pitch heights (semitones) of the notes in a bar."""
    if bar is None:
        return []
    out: list[int] = []
    for t in bar.tokens:
        for p in _note_pitches(t):
            out.append(_pitch_height(p))
    return out


def _median(values: list[float]) -> float:
    """Median of a list of numbers (0.0 for an empty list)."""
    v = sorted(values)
    n = len(v)
    if n == 0:
        return 0.0
    return float(v[n // 2]) if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def _slot_silent(voices: dict[str, list[Bar]], names: list[str], i: int) -> bool:
    """True if slot i is silent in all the named voices."""
    for v in names:
        bars = voices.get(v, [])
        if i < len(bars) and not (bars[i].is_rest_only() or bars[i].is_empty()):
            return False
    return True


def _leading_silent_slots(voices: dict[str, list[Bar]], names: list[str]) -> int:
    """Number of leading slots that are silent in all voices."""
    n = max((len(voices.get(v, [])) for v in names), default=0)
    i = 0
    while i < n and _slot_silent(voices, names, i):
        i += 1
    return i if i < n else 0


def _window_score(A: list[dict], B: list[dict], names: list[str], a0: int, b0: int, width: int) -> Optional[float]:
    """Agreement score of window width bars starting at a0 in A and b0 in B; None if too few informative bars."""
    tot_s = tot_w = 0.0
    used = 0
    for j in range(width):
        if a0 + j >= len(A) or b0 + j >= len(B) or a0 + j < 0 or b0 + j < 0:
            break
        s, w, _ = _slot_stitch_score(A[a0 + j], B[b0 + j], names)
        tot_s += s
        tot_w += w
        used += 1
    if used == 0 or tot_w <= 0:
        return None
    return tot_s / tot_w


def _render_like(tune: Tune, voices: dict[str, list[Bar]], names: list[str], meter, length,
                 bars_per_line: int = 4) -> str:
    """Render a tune like another one (same meter/length/bars_per_line) from voice bar lists."""
    multi = len(names) > 1 or any(v in OFFICIAL_VOICES for v in names)
    header = render_header(tune, meter, length, voice_names=names if multi else None)
    # v2.2.0: keep inline odd-meter bars (written by inline_odd_meters) on a re-render.
    for v in names:
        for b in voices.get(v, []):
            if b is not None and b.meter and meter and b.meter != meter and not b.inline_meter \
                    and b.duration() == expected_bar_units(b.meter, b.length or length):
                b.inline_meter = b.meter
    if multi:
        body = render_two_voice_body(voices, names, bars_per_line=bars_per_line)
    else:
        body = render_body(voices[names[0]], bars_per_line=bars_per_line)
    return header + "\n" + body + ("\n" if body else "")


def anchor_intro(
    abc1: str,
    reference_abc: Optional[str],
    max_intro_bars: int = INTRO_ANCHOR_BARS,
    bars_per_line: int = 4,
) -> tuple[str, list[str], dict]:
    """Anchor half 1's intro to the full-song reference pass.

    1. **Leading rests.** If half 1 has 1-2 more (or fewer) leading silent
       bars than the reference, and the first music bars line up better once
       that difference is removed, the extra rest bars are dropped (or the
       missing ones added) so the music starts where the full-song pass says.
       Only chord-free rest bars are ever dropped.
    2. **Intro octave check.** Within the first ``max_intro_bars`` bars after
       the leading rests, a run of bars that sits exactly an octave away from
       the reference (median pitch ~12 semitones off, and the bar matches the
       reference once moved by an octave) starting at the intro is moved back
       onto the reference's octave.

    Both halves must already be on the same tempo (see :func:`lock_abc_tempo`).
    Returns (abc, report lines, details). Without a reference, or when the
    two do not share a meter, ``abc1`` is returned unchanged.
    """
    details = {"rest_shift": 0, "octave_bars": [], "octave_voice_bars": {}}
    if not (reference_abc or "").strip() or not (abc1 or "").strip():
        return abc1, [], details
    try:
        t1 = _tune_for_stitch(abc1)
        tr = _tune_for_stitch(reference_abc)
    except Exception as exc:  # noqa: BLE001
        return abc1, [f"Intro anchor: skipped (could not parse: {exc})."], details
    m1, mr = t1.meter() or (4, 4), tr.meter() or (4, 4)
    if m1 != mr and meters_compatible(m1, mr):
        # v2.1.0: 6/8 vs 3/4 (same bar length) are compared bar for bar.
        for b in tr.all_bars():
            b.meter = m1
        mr = m1
    if m1 != mr:
        return abc1, [f"Intro anchor: skipped (half 1 M:{format_meter(m1)} vs reference M:{format_meter(mr)})."], details
    length = finest_length([t1, tr])
    scale_tune_to_length(t1, length)
    scale_tune_to_length(tr, length)
    expected = expected_bar_units(m1, length) or Fraction(8)
    names = [v for v in (t1.voice_order or list(t1.voices))]
    if any(v in OFFICIAL_VOICES for v in names):
        names = [v for v in OFFICIAL_VOICES if v in names] + [v for v in names if v not in OFFICIAL_VOICES]
    v1 = {v: [copy_bar(b) for b in t1.voices.get(v, [])] for v in names}
    vr = {v: [copy_bar(b) for b in tr.voices.get(v, [])] for v in names}
    equalize_voice_lengths(v1, names, m1, length, expected)
    equalize_voice_lengths(vr, names, m1, length, expected)
    notes: list[str] = []
    changed = False

    # 1) leading rest bars
    L1 = _leading_silent_slots(v1, names)
    Lr = _leading_silent_slots(vr, names)
    A = _slots(v1, names)
    R = _slots(vr, names)
    width = 6
    if L1 != Lr and abs(L1 - Lr) <= 2:
        s_shift = _window_score(A, R, names, L1, Lr, width)
        s_same = _window_score(A, R, names, L1, L1, width)
        if s_shift is not None and s_shift >= 0.5 and (s_same is None or s_shift >= s_same + 0.1):
            if L1 > Lr:
                drop = L1 - Lr
                if all(v1[v][i].is_collapsible_rest() for v in names for i in range(drop)):
                    for v in names:
                        v1[v] = v1[v][drop:]
                    details["rest_shift"] = -drop
                    changed = True
                    notes.append(
                        f"Intro anchor: half 1 had {drop} extra leading rest bar(s) compared with the full-song "
                        f"pass ({L1} vs {Lr}); removed so the music starts at bar {Lr + 1} like the reference "
                        f"(intro match {s_same if s_same is not None else 0:.2f} -> {s_shift:.2f})."
                    )
                else:
                    notes.append("Intro anchor: half 1 has extra leading rest bars, but they carry chord "
                                 "symbols; left unchanged.")
            else:
                add = Lr - L1
                for v in names:
                    v1[v] = [_make_full_rest_bar(expected, m1, length, -1, i, v, None) for i in range(add)] + v1[v]
                details["rest_shift"] = add
                changed = True
                notes.append(
                    f"Intro anchor: half 1 had {add} leading rest bar(s) fewer than the full-song pass "
                    f"({L1} vs {Lr}); added so the music starts at bar {Lr + 1} like the reference "
                    f"(intro match {s_same if s_same is not None else 0:.2f} -> {s_shift:.2f})."
                )
            A = _slots(v1, names)
    if not notes:
        notes.append(f"Intro anchor: leading rests agree with the full-song pass ({L1} bar(s))."
                     if L1 == Lr else
                     f"Intro anchor: leading rests differ ({L1} vs {Lr} bar(s)) but the music lines up "
                     "better as is; left unchanged.")

    # 2) intro octave check (per voice, contiguous run from the intro start)
    start = _leading_silent_slots(v1, names)
    n1 = max((len(v1[v]) for v in names), default=0)
    stop = min(n1, len(R), start + max(1, int(max_intro_bars)))
    for v in names:
        run: list[tuple[int, int]] = []
        for i in range(start, stop):
            b1 = v1[v][i] if i < len(v1[v]) else None
            br = vr[v][i] if i < len(vr[v]) else None
            h1, hr = _bar_pitch_heights(b1), _bar_pitch_heights(br)
            if not h1 or not hr:
                if run:
                    continue  # rests inside the intro do not break the run
                if h1 and not hr:
                    break
                continue
            diff = _median(h1) - _median(hr)
            octs = int(round(diff / 12.0))
            if octs == 0 or abs(diff - 12 * octs) > 2.0 or abs(octs) > 2:
                break
            moved = transpose_bar_octave(b1, -octs)
            s_moved = bar_similarity(_norm_bar_for_stitch(moved), _norm_bar_for_stitch(br))
            s_orig = bar_similarity(_norm_bar_for_stitch(b1), _norm_bar_for_stitch(br))
            if s_moved < 0.6 or s_moved < s_orig + 0.2:
                break
            run.append((i, octs))
        if run:
            for i, octs in run:
                v1[v][i] = transpose_bar_octave(v1[v][i], -octs)
            changed = True
            bars = [i + 1 for i, _ in run]
            details["octave_bars"].extend(bars)
            details["octave_voice_bars"][v] = bars
            octs = run[0][1]
            notes.append(
                f"Intro octave check: {v} bar(s) {bars[0]}-{bars[-1]} were {abs(octs)} octave(s) "
                f"{'above' if octs > 0 else 'below'} the full-song pass; moved "
                f"{'down' if octs > 0 else 'up'} to match it."
            )
    if not details["octave_bars"]:
        notes.append("Intro octave check: intro register matches the full-song pass.")
    if not changed:
        return abc1, notes, details
    for v in names:
        for b in v1[v]:
            b.meter = m1
            b.length = length
    repair_invalid_ties(v1, names)
    return _render_like(t1, v1, names, m1, length, bars_per_line), notes, details


def intro_octave_warnings(voices: dict[str, list[Bar]], names: list[str],
                          max_intro_bars: int = INTRO_ANCHOR_BARS,
                          has_reference: bool = False) -> list[str]:
    """Report-only intro octave check against the song's main melody register.

    Used when there is no full-song reference pass (normal mode, CLI). An
    intro bar is suspicious when, moved by one octave, it matches a later bar
    of the same voice (similarity >= 0.8) while as written it matches none.
    A run of at least two such bars from the start of the intro is reported.
    Nothing is changed (an intro can legitimately sit in another octave).
    """
    out: list[str] = []
    for v in names:
        bars = voices.get(v, [])
        n = len(bars)
        start = 0
        while start < n and not _bar_pitch_heights(bars[start]):
            start += 1
        stop = min(n, start + max(1, int(max_intro_bars)))
        if n - stop < 8:
            continue
        later = [_norm_bar_for_stitch(b) for b in bars[stop:] if _bar_pitch_heights(b)]
        if not later:
            continue
        run: list[int] = []
        run_k = 0
        for i in range(start, stop):
            if not _bar_pitch_heights(bars[i]):
                if run:
                    continue
                break
            here = _norm_bar_for_stitch(bars[i])
            if any(bar_similarity(here, lb) >= 0.8 for lb in later):
                break
            found = 0
            for k in (1, -1):
                moved = _norm_bar_for_stitch(transpose_bar_octave(bars[i], -k))
                if any(bar_similarity(moved, lb) >= 0.8 for lb in later):
                    found = k
                    break
            if not found or (run and found != run_k):
                break
            run_k = found
            run.append(i + 1)
        if len(run) >= 2:
            out.append(
                f"Intro octave check: possible octave jump: {v} bars {run[0]}-{run[-1]} sit {'above' if run_k > 0 else 'below'} "
                "later material by exactly one octave (they match later bars only when moved an octave). "
                + ("Not changed here (split half: the intro anchor against the full-song reference pass "
                   "decides after the stitch)." if has_reference else
                   "Not changed (no full-song reference pass).")
            )
    return out


# --- overlap voting --------------------------------------------------------

def _align_reference(out_slots: list[dict], ref_slots: list[dict], names: list[str],
                     radius: int = 2, width: int = 16) -> tuple[int, float]:
    """Shift s so that output bar i == reference bar i + s, searched in [-radius, radius]."""
    best = (0, -1.0)
    for s in range(-radius, radius + 1):
        a0 = max(0, -s)
        sc = _window_score(out_slots, ref_slots, names, a0, a0 + s, width)
        if sc is None:
            continue
        sc_adj = sc - 0.01 * abs(s)
        if sc_adj > best[1] + 1e-12:
            best = (s, sc_adj)
    return best


def _vote_overlap_bars(
    out: dict[str, list[Bar]],
    v1: dict[str, list[Bar]],
    v2: dict[str, list[Bar]],
    names: list[str],
    k: int,
    c: int,
    lo: int,
    hi: int,
    reference_voices: Optional[dict[str, list[Bar]]],
    agree_threshold: float = 0.92,
    margin: float = 0.05,
    votes1: Optional[list] = None,
    votes2: Optional[list] = None,
    drift: float = 0.0,
    local_min: float = 0.8,
) -> tuple[list[str], list[int]]:
    """Per-bar vote inside the overlap: half 1, half 2 and the full-song pass.

    v2.2.0 (items 8, 12, 19): the reference is aligned locally around each
    disagreeing bar (offset searched near the global one, moved along the
    song by ``drift`` = reference BPM / locked BPM - 1 after a tempo
    re-lock). It decides only where it lines up with the neighbouring bars
    (local match >= ``local_min``, 0.8); elsewhere the half whose bar had
    more votes wins, and a tie keeps the cut-based choice.

    Output bars ``lo``..``hi-1`` (inside the trimmed overlap) are compared.
    Where the halves already agree (score >= 0.92) nothing happens. Where
    they differ, the half whose bar is closer to the reference pass (by more
    than ``margin``) wins the whole slot (all voices together). Without a
    reference there is no tie-breaker and the cut-based choice stays.

    v2.1.0: with per-bar vote counts (``votes1`` / ``votes2``, one dict of
    voice -> votes per half bar), a half whose bar had only 1 vote in a voice
    with notes never wins the switch, however well it matches the reference
    (a 1/5 junk bar once won with a 0.92 reference match).
    """
    def _one_vote(votes: Optional[list], idx: int, bars: dict[str, Bar]) -> bool:
        """Local helper: True if exactly one source voted for bar idx."""
        if votes is None or idx < 0 or idx >= len(votes) or not isinstance(votes[idx], dict):
            return False
        for v in names:
            b = bars.get(v)
            if b is None or not _bar_has_notes(b):
                continue
            n_v = votes[idx].get(v)
            if n_v is not None and int(n_v) <= 1:
                return True
        return False

    def _half_votes(votes: Optional[list], idx: int, bars: dict[str, Bar]) -> Optional[tuple[int, int]]:
        """(lowest, total) votes over the voices with notes; None when unknown."""
        if votes is None or idx < 0 or idx >= len(votes) or not isinstance(votes[idx], dict):
            return None
        vals = []
        for v in names:
            b = bars.get(v)
            if b is None or not _bar_has_notes(b):
                continue
            n_v = votes[idx].get(v)
            if n_v is None:
                return None
            vals.append(int(n_v))
        if not vals:
            return None
        return (min(vals), sum(vals))

    notes: list[str] = []
    changed: list[int] = []
    if reference_voices is None and (votes1 is None or votes2 is None):
        notes.append("vote_overlap: no full-song reference pass available; kept the cut-based choice "
                     "(half 1 before the cut, half 2 after).")
        return notes, changed
    O = _slots(out, names)
    R = _slots(reference_voices, names) if reference_voices is not None else []
    shift, rscore = _align_reference(O, R, names) if R else (0, -1.0)
    if R and hi > lo:
        # v2.2.0: the global shift is taken from the overlap itself, not the song start.
        best_g = None
        c0 = shift + int(round(lo * drift))
        for s in range(c0 - 3, c0 + 4):
            sc = _window_score(O, R, names, lo, lo + s, hi - lo)
            if sc is not None and (best_g is None or sc - 0.01 * abs(s - c0) > best_g[1]):
                best_g = (s, sc - 0.01 * abs(s - c0))
        if best_g is not None:
            shift = best_g[0] - int(round(lo * drift))
            rscore = best_g[1]
    disagree = 0
    by_votes = 0
    weak_ref = 0
    for i in range(lo, hi):
        j = i - k
        if i >= len(v1[names[0]]) or j < 0 or j >= len(v2[names[0]]):
            continue
        a = {v: _norm_bar_for_stitch(v1[v][i]) for v in names}
        b = {v: _norm_bar_for_stitch(v2[v][j]) for v in names}
        s, w, _ = _slot_stitch_score(a, b, names)
        if w and s / w >= agree_threshold:
            continue
        disagree += 1
        current_h1 = i < c
        use_h1 = None
        why = ""
        sa = sb = 0.0
        local = None
        if R:
            centre = i + shift + int(round(i * drift))
            for ri0 in range(centre - 2, centre + 3):
                parts = []
                for d in (-3, -2, -1, 1, 2, 3):
                    oi, rr = i + d, ri0 + d
                    if 0 <= oi < len(O) and 0 <= rr < len(R):
                        s_, w_, _ = _slot_stitch_score(O[oi], R[rr], names)
                        if w_:
                            parts.append((s_, w_))
                if parts:
                    lm = sum(p[0] for p in parts) / sum(p[1] for p in parts)
                    if local is None or lm > local[1]:
                        local = (ri0, lm)
        if local is not None and local[1] >= local_min and 0 <= local[0] < len(R):
            ri = local[0]
            sa, wa, _ = _slot_stitch_score(a, R[ri], names)
            sb, wb, _ = _slot_stitch_score(b, R[ri], names)
            sa = sa / wa if wa else 0.0
            sb = sb / wb if wb else 0.0
            if abs(sa - sb) > margin:
                use_h1 = sa > sb
                why = f"reference match {sa:.2f} vs {sb:.2f}, local reference fit {local[1]:.2f}"
        elif R:
            weak_ref += 1
        if use_h1 is None:
            va = _half_votes(votes1, i, {v: v1[v][i] for v in names})
            vb = _half_votes(votes2, j, {v: v2[v][j] for v in names})
            if va is not None and vb is not None and va != vb:
                use_h1 = va > vb
                by_votes += 1
                why = (f"more votes: half 1 {va[0]} vs half 2 {vb[0]} (lowest voice); the reference "
                       + ("did not line up here" if R else "is not available"))
        if use_h1 is None or use_h1 == current_h1:
            continue
        if _one_vote(votes1 if use_h1 else votes2, i if use_h1 else j,
                     {v: (v1[v][i] if use_h1 else v2[v][j]) for v in names}):
            notes.append(
                f"vote_overlap: output bar {i + 1} kept (half {1 if use_h1 else 2}'s bar matched the reference "
                f"{max(sa, sb):.2f} but had only 1 vote)."
            )
            continue
        for v in names:
            src = v1[v][i] if use_h1 else v2[v][j]
            out[v][i] = copy_bar(src)
        changed.append(i + 1)
        notes.append(
            f"vote_overlap: output bar {i + 1} taken from half {1 if use_h1 else 2} ({why})."
        )
    if hi > lo:
        notes.insert(0, (
            f"vote_overlap: {hi - lo} overlap bar(s) voted (output bars {lo + 1}-{hi}); halves disagreed on "
            f"{disagree}; {len(changed)} bar(s) switched"
            + (f" to the half the full-song pass supports (reference aligned with shift {shift:+d}, match "
               f"{max(rscore, 0.0):.2f}; it decides only "
               f"where it fits the neighbouring bars >= {local_min:.2f}"
               + (f", drift {drift * 100:+.1f}% per bar" if drift else "")
               + (f"; {weak_ref} bar(s) fell back to the vote counts" if weak_ref else "") + ")"
               if R else " (no full-song reference pass: the half with more votes wins, a tie keeps the cut)")
            + "."
        ))
    else:
        notes.insert(0, "vote_overlap: no overlap bars to vote on.")
    return notes, changed


# --- noisy tail ------------------------------------------------------------

def _bar_intervals(bar: Optional[Bar]) -> list[int]:
    """Melodic intervals (semitones) between successive notes of a bar."""
    hs: list[int] = []
    if bar is None:
        return []
    for t in bar.tokens:
        ps = _note_pitches(t)
        if ps:
            hs.append(max(_pitch_height(p) for p in ps))
    return [abs(hs[i + 1] - hs[i]) for i in range(len(hs) - 1)]


def _bar_note_count(bar: Optional[Bar]) -> int:
    """Number of notes in a bar."""
    if bar is None:
        return 0
    return sum(1 for t in bar.tokens if t.kind == "note" and t.duration > 0)


def find_noisy_tail(
    voices: dict[str, list[Bar]],
    names: list[str],
    agreements: Optional[list[Optional[float]]] = None,
    max_trim_bars: int = 8,
    max_trim_fraction: float = 0.10,
    agree_threshold: float = 0.5,
) -> dict:
    """Find a run of chaotic / low-agreement bars at the very end of the song.

    Scanning back from the last sounding bar (trailing all-rest bars are
    skipped and kept), a bar is *noisy* when, in a voice with notes, it is
    chaotic (at least 4 notes and twice the song's median note count, with
    a mean leap of at least 7 semitones and twice the median leap, or a span
    over two octaves) or its vote agreement is below ``agree_threshold``
    while it is at least as busy as a typical bar. A held final note or a
    sparse ending is never noisy. The run is only trimmed if it is no longer
    than ``max_trim_bars`` and 10 % of the sounding bars; a longer run is
    reported and left alone. Returns a dict with start/end (0-based, end
    exclusive), reasons and a skip reason.
    """
    n = max((len(voices.get(v, [])) for v in names), default=0)
    res = {"start": n, "end": n, "count": 0, "reasons": [], "skipped": ""}
    end = n
    while end > 0 and _slot_silent(voices, names, end - 1):
        end -= 1
    res["start"] = res["end"] = end
    sounding = [i for i in range(end) if not _slot_silent(voices, names, i)]
    if len(sounding) < 8:
        res["skipped"] = "song too short to judge its tail"
        return res
    counts = {v: [_bar_note_count(voices[v][i]) for i in sounding if i < len(voices[v])
                  and _bar_note_count(voices[v][i]) > 0] for v in names}
    leaps = {v: [x for i in sounding if i < len(voices[v]) for x in _bar_intervals(voices[v][i])] for v in names}
    med_n = {v: _median(counts[v]) if counts[v] else 0.0 for v in names}
    med_leap = {v: _median(leaps[v]) if leaps[v] else 0.0 for v in names}

    def noisy(i: int) -> Optional[str]:
        """Local helper: describe why bar i looks noisy, or None."""
        agr = agreements[i] if agreements is not None and i < len(agreements) else None
        why = []
        busy_any = False
        for v in names:
            b = voices[v][i] if i < len(voices[v]) else None
            cnt = _bar_note_count(b)
            if cnt == 0:
                continue
            iv = _bar_intervals(b)
            mean_leap = sum(iv) / len(iv) if iv else 0.0
            hs = _bar_pitch_heights(b)
            span = (max(hs) - min(hs)) if hs else 0
            if cnt >= max(4, 2 * med_n[v]) and mean_leap >= max(7.0, 2 * med_leap[v]):
                why.append(f"{v} chaotic ({cnt} notes, mean leap {mean_leap:.1f} st)")
            elif span > 24 and cnt >= 3:
                why.append(f"{v} spans {span} semitones")
            if cnt >= max(2, med_n[v]):
                busy_any = True
        if not why and agr is not None and agr < agree_threshold and busy_any:
            why.append(f"agreement {agr:.2f}")
        return "; ".join(why) if why else None

    run: list[tuple[int, str]] = []
    i = end - 1
    while i >= 0:
        if _slot_silent(voices, names, i):
            break
        why = noisy(i)
        if not why:
            break
        run.append((i, why))
        i -= 1
    if not run:
        res["skipped"] = "ending looks clean"
        return res
    cap = max(1, min(int(max_trim_bars), int(math.floor(max_trim_fraction * len(sounding)))))
    start = run[-1][0]
    res.update(start=start, end=end, count=len(run), reasons=[(j + 1, w) for j, w in reversed(run)])
    if len(run) > cap:
        res["skipped"] = (f"{len(run)} noisy bars at the end is more than the {cap}-bar safety cap; "
                          "this looks like part of the song, so the ending was left untouched")
        res["count"] = 0
        res["start"] = res["end"] = end
    return res


def trim_noisy_tail_slots(
    voices: dict[str, list[Bar]],
    names: list[str],
    agreements: Optional[list[Optional[float]]] = None,
    bar_starts: Optional[list[float]] = None,
) -> tuple[int, list[str], dict]:
    """Apply :func:`find_noisy_tail` in place. Returns (bars removed, report lines, info)."""
    info = find_noisy_tail(voices, names, agreements)
    lines: list[str] = []
    k = int(info.get("count") or 0)
    if k <= 0:
        lines.append(f"trim_noisy_tail: nothing trimmed ({info.get('skipped') or 'ending looks clean'}).")
        return 0, lines, info
    s, e = info["start"], info["end"]
    for v in names:
        voices[v] = voices[v][:s] + voices[v][e:]
    when = ""
    if bar_starts and s < len(bar_starts):
        when = f", from {format_mmss_t(bar_starts[s])}"
    lines.append(f"trim_noisy_tail: removed {k} noisy trailing bar(s) {s + 1}-{e}{when}:")
    for bar_no, why in info["reasons"]:
        lines.append(f"    bar {bar_no}: {why}")
    return k, lines, info


# --- report: banner, weakest bars, timestamps -------------------------------

def format_mmss_t(seconds: float) -> str:
    """m:ss.s (tenths), for lining up timed lyrics/tags."""
    s = max(0.0, float(seconds))
    m = int(s // 60)
    rem = s - 60 * m
    if round(rem, 1) >= 60.0:
        m += 1
        rem = 0.0
    return f"{m}:{rem:04.1f}"


DISCARDED_MARK = " (from a discarded split half)"
# Report sections whose text was not used for the result (v2.2.2): "=== Half 1 report (discarded) ===".
_DISCARDED_HEADER_RE = re.compile(r"^===\s.*\(discarded\)\s*===\s*$")
_SECTION_HEADER_RE = re.compile(r"^===\s.*===\s*$")
# A warning about the song itself (not the half it was found in) stays even from a discarded half.
SONG_LEVEL_WARNING_KEYS = ("possible odd meter",)


def mark_discarded_text(text: str) -> str:
    """Tag WARNING / FALLBACK / ERROR / HINT lines of a discarded half's report (v2.2.2).

    They stay in the body (so nothing is lost) but end with
    ``(from a discarded split half)`` and are neither promoted to the top
    block nor counted in the verdict. Warnings about the song itself (odd
    meter) are left alone.
    """
    out = []
    for ln in (text or "").split("\n"):
        if ((_WARNING_LINE_RE.match(ln) or _HINT_LINE_RE.match(ln)) and not ln.rstrip().endswith(DISCARDED_MARK.strip())
                and not any(k in ln for k in SONG_LEVEL_WARNING_KEYS)):
            ln = ln.rstrip() + DISCARDED_MARK
        out.append(ln)
    return "\n".join(out)


def _live_report_lines(text: str):
    """Report lines outside any '(discarded)' section and not tagged as from a discarded half."""
    skipping = False
    for ln in (text or "").splitlines():
        if _DISCARDED_HEADER_RE.match(ln):
            skipping = True
            continue
        if _SECTION_HEADER_RE.match(ln):
            skipping = False
            continue
        if skipping and not any(k in ln for k in SONG_LEVEL_WARNING_KEYS):
            continue
        if ln.rstrip().endswith(DISCARDED_MARK.strip()):
            continue
        yield ln


def collect_report_warnings(text: str) -> list[str]:
    """WARNING / FALLBACK / ERROR lines of a report, de-duplicated, in order.

    v2.2.2: lines from a discarded split half are skipped (they are tagged
    ``(from a discarded split half)`` in the body).
    """
    seen: set[str] = set()
    out: list[str] = []
    for ln in _live_report_lines(text):
        if _WARNING_LINE_RE.match(ln):
            item = ln.strip()
            if item.startswith("- "):
                item = item[2:]
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


def weakest_bars_lines(
    agreements: list[Optional[float]],
    bar_starts: Optional[list[float]] = None,
    labels: Optional[list[str]] = None,
    count: int = WEAKEST_BARS_SHOWN,
    tempo_q: Optional[str] = None,
) -> list[str]:
    """'Weakest bars' summary: the lowest-agreement bars with bar numbers and times."""
    head = "Weakest bars (lowest agreement first"
    head += f"; times at Q:{tempo_q}" if tempo_q else ""
    head += "):"
    items = [(a, i) for i, a in enumerate(agreements) if a is not None]
    if not items:
        return [head, "  (no per-bar agreement available)"]
    items.sort(key=lambda x: (x[0], x[1]))
    if items[0][0] >= 0.999:
        return [head, f"  all {len(items)} scored bars agree fully (1.00)"]
    lines = [head]
    for a, i in items[: max(1, int(count))]:
        t = ""
        if bar_starts and i < len(bar_starts):
            t = f" @ {format_mmss_t(bar_starts[i])}"
        lab = f"  [{labels[i]}]" if labels and i < len(labels) and labels[i] else ""
        lines.append(f"  bar {i + 1:>3}{t}  agreement {a:.2f}{lab}")
    return lines


def collect_report_hints(text: str) -> list[str]:
    """HINT lines of a report, de-duplicated, in order (v2.2.1)."""
    seen: set[str] = set()
    out: list[str] = []
    for ln in _live_report_lines(text):
        if _HINT_LINE_RE.match(ln):
            item = ln.strip()
            if item.startswith("- "):
                item = item[2:]
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


_STITCH_SCORE_RE = re.compile(r"^Best alignment: .*?score (\d+(?:\.\d+)?)", re.M)
VERDICT_PREFIXES = ("OK:", "CHECK:")


def verdict_line(abc_text: Optional[str], body: str = "", stitch_score: Optional[float] = None,
                 n_warnings: Optional[int] = None, n_hints: Optional[int] = None,
                 parse_stitch: bool = True) -> str:
    """One-line verdict for the very top of the report (v2.2.1).

    ``OK: 88 BPM, stitch 0.88, 92 bars, ABC 4:11, set max_duration 256 s`` or
    ``CHECK: 2 warning(s) below; 88 BPM, ...``. Hints are counted at the end
    (``; 1 hint below``). The stitch score is read from the report body
    (the first "Best alignment" line) unless given.
    """
    if n_warnings is None:
        n_warnings = len(collect_report_warnings(body))
    if n_hints is None:
        n_hints = len(collect_report_hints(body))
    if not (abc_text or "").strip():
        return f"CHECK: no ABC was produced" + (f"; {n_warnings} warning(s) below" if n_warnings else "") + "."
    info = abc_duration_info(abc_text)
    parts = []
    if info.get("tempo_assumed"):
        parts.append("no Q: (120 BPM assumed)")
    else:
        parts.append(f"{float(info.get('bpm') or 0):g} BPM")
    if stitch_score is None and parse_stitch:
        m = _STITCH_SCORE_RE.search(body or "")
        if m:
            try:
                stitch_score = float(m.group(1))
            except ValueError:
                stitch_score = None
    if stitch_score is not None:
        parts.append(f"stitch {stitch_score:.2f}")
    secs = float(info.get("seconds") or 0.0)
    parts.append(f"{int(info.get('bars') or 0)} bars")
    parts.append(f"ABC {format_mmss(secs)}")
    if secs > 0:
        parts.append(f"set max_duration {recommended_max_duration(secs)} s")
    core = ", ".join(parts)
    hint_s = f"; {n_hints} hint(s) below" if n_hints else ""
    if n_warnings:
        return f"CHECK: {n_warnings} warning(s) below; {core}{hint_s}"
    return f"OK: {core}{hint_s}"


def finalize_report(body: str, weakest: Optional[list[str]] = None, abc: Optional[str] = None,
                    stitch_score: Optional[float] = None, extra_top: Optional[list[str]] = None,
                    parse_stitch: bool = True) -> str:
    """Put a warning/error banner, a hints block, then the weakest-bars summary, at the top.

    v2.2.1: with ``abc`` the very first line is the one-line verdict
    (:func:`verdict_line`); HINT lines get their own block under the warnings.
    """
    warns = collect_report_warnings(body)
    hints = collect_report_hints(body)
    top: list[str] = []
    if abc is not None:
        top.append(verdict_line(abc, body, stitch_score, len(warns), len(hints), parse_stitch=parse_stitch))
        top.extend(extra_top or [])
        top.append("")
    if warns:
        top.append(BANNER_TITLE)
        for w in warns:
            top.append(f"  ! {w}")
        top.append("=" * len(BANNER_TITLE))
        top.append("")
    if hints:
        top.append(HINTS_TITLE)
        for h in hints:
            top.append(f"  > {h}")
        top.append("=" * len(HINTS_TITLE))
        top.append("")
    if weakest:
        top.extend(weakest)
        top.append("")
    if not top:
        return body
    return "\n".join(top) + "\n" + body


def slot_agreements_from_meta(kept_meta: list[dict], voices: dict[str, list[Bar]],
                              names: list[str]) -> list[Optional[float]]:
    """Per-slot agreement = lowest agreement among the voices that have notes."""
    out: list[Optional[float]] = []
    n = max((len(voices.get(v, [])) for v in names), default=0)
    for i in range(n):
        meta = kept_meta[i] if i < len(kept_meta) else {}
        vm = (meta or {}).get("voices") or {}
        vals = []
        for v in names:
            b = voices[v][i] if i < len(voices[v]) else None
            if b is None or b.is_rest_only() or b.is_empty():
                continue
            m = vm.get(v)
            if m and "agreement" in m:
                vals.append(float(m["agreement"]))
        out.append(min(vals) if vals else None)
    return out


# --- v2.1.0: silence edges and the tempo sanity check -----------------------

DEFAULT_SILENCE_RESTS = True     # rest out bars inside leading/trailing silence
DEFAULT_TRIM_SILENCE = False     # cut the silence from the audio instead (off)
DEFAULT_REJECT_OUTLIERS = True
SILENCE_HOP_S = 0.05             # RMS slice length
SILENCE_FLOOR_DB = -60.0         # "silent" = at most this far below the music's loud level ...
SILENCE_FLOOR_MARGIN_DB = 6.0    # ... or within this of the measured noise floor, whichever is higher
SILENCE_MAX_FLOOR_DB = -45.0     # a "floor" louder than this is quiet music, not a noise floor
SILENCE_MIN_RUN_S = 0.10         # music must stay above the threshold this long to count
SILENCE_TAIL_MARGIN_S = 0.5      # trailing bars must start this long after the music stops
TEMPO_CHECK_TOL = 0.015          # ABC vs audio length mismatch that triggers the tempo check
TEMPO_HALF_AGREE = 0.015
TEMPO_WARN_FRAC = 0.02       # warn only beyond 2 % ...
TEMPO_WARN_BARS = 2          # ... and beyond 2 bars
TEMPO_CHECK_MAX_RATIO = 0.25  # beyond 25 % the ABC and audio simply do not line up         # halves "agree with each other" within this


SILENCE_LEAD_FAINT_DB = 40.0        # leading stretch this far below the typical music level = silence (v2.2.0)
SILENCE_LEAD_FAINT_MIN_S = 1.0      # ... only if it lasts at least this long
SILENCE_LEAD_FAINT_MAX_FRACTION = 0.25
SILENCE_RING_DB = 25.0              # tail below this (vs typical music level) after the last strong sound = ring-out
SILENCE_RING_MAX_S = 12.0           # ... only a ring-out up to this long counts


def silence_bounds(rms, hop_s: float = SILENCE_HOP_S) -> dict:
    """Where the music starts and stops in an RMS envelope (v2.1.0).

    ``rms`` is a sequence of RMS values in ``hop_s`` slices. The loud level is
    the 99th percentile; the noise floor is the 5th percentile. A slice is
    silent when it is below ``max(loud - 60 dB, floor + 6 dB)``. The floor
    only counts if it is at least 45 dB below the loud level, otherwise the
    quietest slices are quiet *music* and only the -60 dB rule applies, so a
    long fade-out is never cut (it is quiet, not silent). Music starts at the
    first run of >= 100 ms above the threshold and stops at the end of the
    last such run. Returns start_s, end_s, total_s, thr/floor/loud in dB and
    ``detected`` (False if there is no sound at all).
    """
    vals = [float(x) for x in rms]
    n = len(vals)
    total = n * hop_s
    res = {"start_s": 0.0, "end_s": total, "total_s": total, "detected": False,
           "thr_db": None, "floor_db": None, "loud_db": None, "floor_used": False}
    if n == 0:
        return res
    srt = sorted(vals)
    loud = srt[min(n - 1, int(round(0.99 * (n - 1))))]
    floor = srt[int(round(0.05 * (n - 1)))]
    if loud <= 0:
        return res

    def db(x: float) -> float:
        """Convert a linear amplitude/RMS value x to decibels."""
        return 20.0 * math.log10(max(x, 1e-12))

    thr = loud * 10 ** (SILENCE_FLOOR_DB / 20.0)
    floor_used = False
    if floor > 0 and db(floor) - db(loud) <= SILENCE_MAX_FLOOR_DB:
        thr_floor = floor * 10 ** (SILENCE_FLOOR_MARGIN_DB / 20.0)
        if thr_floor > thr:
            thr = min(thr_floor, loud * 10 ** (SILENCE_MAX_FLOOR_DB / 20.0))
            floor_used = True
    run = max(1, int(round(SILENCE_MIN_RUN_S / hop_s)))
    loud_mask = [v > thr for v in vals]
    start_i = end_i = None
    i = 0
    while i < n:
        if loud_mask[i]:
            j = i
            while j < n and loud_mask[j]:
                j += 1
            if j - i >= run:
                if start_i is None:
                    start_i = i
                end_i = j
            i = j
        else:
            i += 1
    res.update(thr_db=db(thr), floor_db=db(floor) if floor > 0 else None, loud_db=db(loud),
               floor_used=floor_used)
    if start_i is None:
        return res
    res.update(start_s=start_i * hop_s, end_s=end_i * hop_s, detected=True)
    # v2.2.0 (items 16-17): typical music level = median of the slices above
    # the threshold. Leading side: a sustained stretch about 40 dB or more
    # below it (a podcast left playing quietly, room noise) counts as silence.
    # The trailing side stays strict (a fade is music), but the end of the
    # last strong sound is noted as ``ring_start_s`` for the tempo check.
    res.update(raw_start_s=res["start_s"], lead_faint=False, ring_start_s=None, music_db=None)
    above = sorted(v for v in vals if v > thr)
    if above:
        med = above[len(above) // 2]
        res["music_db"] = db(med)
        faint = med * 10 ** (-SILENCE_LEAD_FAINT_DB / 20.0)
        if faint > thr:
            fmask = [v > faint for v in vals]
            fstart = None
            i = start_i
            while i < n:
                if fmask[i]:
                    j = i
                    while j < n and fmask[j]:
                        j += 1
                    if j - i >= run:
                        fstart = i
                        break
                    i = j
                else:
                    i += 1
            if fstart is not None and fstart > start_i \
                    and (fstart - start_i) * hop_s >= SILENCE_LEAD_FAINT_MIN_S \
                    and fstart * hop_s <= SILENCE_LEAD_FAINT_MAX_FRACTION * total:
                res.update(start_s=fstart * hop_s, lead_faint=True)
        ring = med * 10 ** (-SILENCE_RING_DB / 20.0)
        last_strong = None
        for i in range(end_i - 1, -1, -1):
            if vals[i] > ring:
                last_strong = i + 1
                break
        if last_strong is not None and 0 < (end_i - last_strong) * hop_s <= SILENCE_RING_MAX_S:
            res["ring_start_s"] = last_strong * hop_s
    return res


def _rewrite_abc(abc_text: str, fn, bars_per_line: int = 4) -> tuple[str, list[str]]:
    """Parse ``abc_text``, let ``fn(voices, names, info)`` edit the bars, re-render (keys kept)."""
    t = _tune_for_stitch(abc_text)
    names = [v for v in (t.voice_order or list(t.voices))]
    if any(v in OFFICIAL_VOICES for v in names):
        names = [v for v in OFFICIAL_VOICES if v in names] + [v for v in names if v not in OFFICIAL_VOICES]
    meter = t.meter() or (4, 4)
    length = t.length() or (1, 8)
    expected = expected_bar_units(meter, length) or Fraction(8)
    voices = {v: [copy_bar(b) for b in t.voices.get(v, [])] for v in names}
    equalize_voice_lengths(voices, names, meter, length, expected)
    info = {"meter": meter, "length": length, "expected": expected}
    notes = fn(voices, names, info) or []
    if not info.get("changed"):
        return abc_text, notes
    return _render_like(t, voices, names, meter, length, bars_per_line), notes


PREONSET_SLACK_S = 0.5   # v2.2.0: SheetSage2 timing slack for notes just before the music starts


def rest_out_silent_edges(
    abc_text: str,
    music_start_s: Optional[float],
    music_end_s: Optional[float],
    bars_per_line: int = 4,
    tail_margin_s: float = SILENCE_TAIL_MARGIN_S,
    cap_trailing: Optional[int] = 1,
) -> tuple[str, list[str], dict]:
    """Rest out bars that lie entirely in leading/trailing silence (v2.1.0).

    Bar times come from the ABC's own Q: (the locked tempo). A leading bar is
    rested when it ends at or before ``music_start_s``; a trailing bar when
    it starts at least ``tail_margin_s`` after ``music_end_s``. Then the
    trailing run of all-rest bars is capped at ``cap_trailing``. The audio
    is untouched, so the ABC still lines up with the original file.
    """
    det = {"lead": [], "tail": [], "capped": 0}
    dur = abc_duration_info(abc_text)
    starts = list(dur.get("bar_starts") or [])
    secs = list(dur.get("bar_secs") or [])
    if not starts:
        return abc_text, [], det

    def fn(voices, names, info):
        """Local helper: per-slot callback used by the tempo-length bar removal."""
        n = max((len(voices.get(v, [])) for v in names), default=0)
        lead, tail = [], []
        first_music = None
        for i in range(min(n, len(starts))):
            end_t = starts[i] + (secs[i] if i < len(secs) else 0.0)
            if music_start_s is not None and end_t <= music_start_s + 1e-6:
                if _slot_has_notes(voices, names, i):
                    lead.append(i)
                continue
            first_music = i
            break
        # v2.2.0 (item 9): in the bar where the music starts, notes that start
        # well before it (more than PREONSET_SLACK_S, SheetSage2's timing can be
        # a little early) and end by then + the slack are junk from the silence.
        partial: list[tuple[str, int]] = []
        if music_start_s is not None and first_music is not None and first_music < len(secs) \
                and starts[first_music] < music_start_s - PREONSET_SLACK_S:
            i = first_music
            for v in names:
                bars = voices.get(v, [])
                if i >= len(bars) or bars[i] is None:
                    continue
                bar = bars[i]
                units = bar.duration()
                if not units or any(t.tuplet for t in bar.tokens):
                    continue
                spu = secs[i] / float(units)
                pos = Fraction(0)
                new_toks = []
                n_rest = 0
                toks = list(bar.tokens)
                for k_, t in enumerate(toks):
                    if t.kind in ("note", "rest") and t.duration > 0:
                        on = starts[i] + float(pos) * spu
                        off = on + float(t.duration) * spu
                        nxt = toks[k_ + 1] if k_ + 1 < len(toks) else None
                        tied = t.raw.endswith("-") or (nxt is not None and nxt.raw.strip() == "-")
                        if t.kind == "note" and not tied and on < music_start_s - PREONSET_SLACK_S \
                                and off <= music_start_s + PREONSET_SLACK_S:
                            new_toks.append(_make_rest_token(t.duration))
                            n_rest += 1
                        else:
                            new_toks.append(t)
                        pos += t.duration
                    else:
                        new_toks.append(t)
                if n_rest:
                    nb = copy_bar(bar)
                    nb.tokens = new_toks
                    merge_consecutive_rests(nb)
                    nb.raw = nb.render()
                    bars[i] = nb
                    partial.append((v, n_rest))
        det["partial"] = partial
        if music_end_s is not None:
            for i in range(min(n, len(starts)) - 1, -1, -1):
                if starts[i] >= music_end_s + tail_margin_s - 1e-6:
                    if _slot_has_notes(voices, names, i):
                        tail.append(i)
                    continue
                break
        # Never rest out the whole song.
        if len(set(lead + tail)) >= sum(1 for i in range(n) if _slot_has_notes(voices, names, i)):
            return [f"Silence: leading/trailing silence would cover every bar with notes; nothing rested out."]
        for i in lead + tail:
            rest_out_slot(voices, names, i, info["expected"], info["meter"], info["length"])
        capped = 0
        if cap_trailing is not None:
            _eff_sc, _ = _effective_trailing_rest_keep(
                voices, names, max(0, int(cap_trailing)),
                music_end_s=music_end_s, sec_per_bar=dur.get("sec_per_bar"),
            )
            capped = cap_trailing_rest_slots(voices, names, keep=_eff_sc)
        det.update(lead=sorted(lead), tail=sorted(tail), capped=capped)
        info["changed"] = bool(lead or tail or capped or partial)
        out = []
        if partial:
            out.append(f"Silence: bar {first_music + 1} (where the music starts at {format_mmss_t(music_start_s or 0.0)}): "
                       "rested out " + ", ".join(f"{c} {v} note(s)" for v, c in partial)
                       + f" that start more than {PREONSET_SLACK_S:g} s before the music.")
        if lead:
            out.append(f"Silence: rested out leading bar(s) {_bar_ranges(lead)} (they end before the music "
                       f"starts at {format_mmss_t(music_start_s or 0.0)}).")
        if tail:
            out.append(f"Silence: rested out trailing bar(s) {_bar_ranges(tail)} (they start after the music "
                       f"stops at {format_mmss_t(music_end_s or 0.0)}).")
        if capped:
            out.append(f"Silence: trailing rest cap removed {capped} all-rest bar(s) (kept {int(cap_trailing)}).")
        return out

    try:
        new, notes = _rewrite_abc(abc_text, fn, bars_per_line)
    except Exception as exc:  # noqa: BLE001 - never lose the run over silence handling
        return abc_text, [f"Silence: rest-out skipped ({type(exc).__name__}: {exc})."], det
    return new, notes, det


def tempo_duration_check(
    abc_text: str,
    music_end_s: Optional[float],
    readings: list[tuple[str, Optional[float]]],
    halves: bool = False,
    tol: float = TEMPO_CHECK_TOL,
    ring_start_s: Optional[float] = None,
    lead_dropped_bars: int = 0,
    raw_ends: Optional[list[Optional[float]]] = None,
    lead_detail: Optional[str] = None,
    padded_bars: float = 0.0,
    padded_count: int = 0,
) -> dict:
    """Tempo sanity check: does the locked Q: make the ABC as long as the music? (v2.1.0)

    v0.13.6 (item 5): padded_bars / padded_count = rest padding of short bars (odd_padding_info).
    When that padding explains an ABC that runs long, the line says so (res["padded_explains"],
    res["residual_s"] = what is left of the gap without the padding), with a HINT to try
    inline_odd_meters, instead of blaming inserted repeats or re-locking the tempo.

    v2.2.1: ``lead_dropped_bars`` should count every removed leading rest bar
    (the in-half collapse plus the intro anchor; ``lead_detail`` says where
    they came from); a final held note (it runs to the end of its bar) counts
    as sounding until the ring-out start; the wording follows the direction
    of the gap, and an ABC more than ~2 bars too LONG (with no tempo re-lock)
    gets a WARNING (could be a false positive) about extra bars, likely
    inserted repeats (``res["long_abc"]``, ``res["excess_bars"]``,
    ``res["repeat_candidates"]`` from :func:`find_inserted_repeats`).

    v2.2.0 (item 16): an ending that rings out (``ring_start_s``: the last
    strong sound, from :func:`silence_bounds`) is accepted anywhere from the
    ring start to the music end; leading bars the cleaner collapsed
    (``lead_dropped_bars``) are added back; when every reading agrees
    (within 1.5 %) and the raw passes' own lengths (``raw_ends``, seconds at
    their own Q:) fit the audio, there is no warning; any remaining warning
    with agreeing readings says it could be a false positive.

    The ABC's music runs from bar 1 to the end of its last bar with notes; at
    the locked tempo that should end about where the audio's music ends
    (``music_end_s``; leading silence is part of both). If it is off by more
    than ``tol`` (1.5 %) and more than one bar, the BPM the bar count implies
    is worked out. In split mode (``halves``) the halves' readings are
    trusted when they agree with each other (within 1.5 %) and sit closer
    to the implied BPM than the locked one; otherwise (or in normal mode
    when the passes do not support it) only a WARNING is reported.
    Returns {"bpm": suggested or None, "lines": [...], "implied": float, ...}.
    """
    res = {"bpm": None, "lines": [], "implied": None, "abc_end_s": None, "ok": True, "mismatch": False}
    if not music_end_s or music_end_s <= 0:
        return res
    info = abc_duration_info(abc_text)
    starts = list(info.get("bar_starts") or [])
    secs = list(info.get("bar_secs") or [])
    if not starts or info.get("tempo_assumed"):
        return res
    tune = _analysis_tune(abc_text)
    if tune is None:
        return res
    names, voices = _tune_voice_lists(tune)
    last_note = None
    for i in range(len(starts) - 1, -1, -1):
        if _slot_has_notes(voices, names, i):
            last_note = i
            break
    if last_note is None:
        return res
    locked = float(info.get("bpm") or 0.0)
    bar_s = float(info.get("sec_per_bar") or secs[last_note] or 0.0)
    try:
        lead_dropped = max(0, int(lead_dropped_bars or 0))
    except (TypeError, ValueError):
        lead_dropped = 0
    # v0.13.9 (item 2): include preserved trailing chord-only outro bars inside detected music_end_s
    # so ringing chord endings (Penny Lane, Sound of Silence, Live and Let Die) don't get false Poor/Questionable grades.
    last = last_note
    for j in range(last_note + 1, len(starts)):
        has_chord = any(j < len(voices[v]) and voices[v][j].has_chords() for v in names)
        if not has_chord:
            break
        cand_end = starts[j] + secs[j] + lead_dropped * bar_s
        if cand_end <= music_end_s + bar_s + 1e-6:
            last = j
        else:
            break
    outro_chord_bars = last - last_note
    abc_end = starts[last] + secs[last] + lead_dropped * bar_s
    # v2.2.1: a final held note keeps sounding until the ring-out starts.
    held_s = 0.0
    if ring_start_s and abc_end < ring_start_s - 1e-6 and _final_note_held(voices, names, last):
        new_end = min(float(ring_start_s), abc_end + HELD_NOTE_MAX_S)
        held_s = new_end - abc_end
        abc_end = new_end
    res["held_note_s"] = held_s
    res["abc_end_s"] = abc_end
    res["bar_s"] = bar_s
    diff = abc_end - music_end_s
    res["diff_s"] = diff
    implied = locked * abc_end / music_end_s if locked > 0 else None
    res["implied"] = implied
    lead_s = ""
    if lead_dropped:
        lead_s = (f" [{lead_dropped} removed leading rest bar(s) counted back in"
                  + (f": {lead_detail}" if lead_detail else "") + "]")
    outro_s = f" [including {outro_chord_bars} trailing chord outro bar(s)]" if outro_chord_bars > 0 else ""
    res["outro_chord_bars"] = outro_chord_bars
    line = (f"Tempo check: {last + 1 + lead_dropped} bars to the last note at Q {locked:g} BPM = {abc_end:.1f} s; the music "
            f"ends at {music_end_s:.1f} s ({diff:+.1f} s, {diff / music_end_s * 100:+.1f}%)"
            + lead_s
            + outro_s
            + (f" [final held note counted as sounding {held_s:.1f} s longer, until the ring-out at "
               f"{float(ring_start_s):.1f} s]" if held_s > 0 else ""))
    long_abc = diff > TEMPO_WARN_BARS * bar_s + 1e-6

    def _long_warning() -> None:
        # v2.2.1 (item 7): the ABC is too LONG; extra bars, not dropped ones.
        """Local helper: record that the ABC is too LONG (excess seconds/bars) and look up inserted-repeat candidates."""
        res["long_abc"] = True
        res["excess_s"] = diff
        res["excess_bars"] = diff / bar_s if bar_s > 0 else 0.0
        try:
            cands = find_inserted_repeats(abc_text)
        except Exception:  # noqa: BLE001 - report only
            cands = []
        res["repeat_candidates"] = cands
        where = ""
        if cands:
            where = (" Likely spots: " + "; ".join(
                f"bars {c['start'] + 1}-{c['start'] + c['count']} ({c['voice']}, similarity {c['sim']:.2f})"
                for c in cands[:4]) + ".")
        res["lines"].append(
            f"WARNING: tempo check: the ABC runs {diff:.1f} s (~{res['excess_bars']:.1f} bars) LONGER than the "
            f"music at the locked {locked:g} BPM, so it probably has extra bars, likely inserted repeats "
            "(a phrase SheetSage2 wrote twice). Check the bars flagged 'duplicated phrase ... possible insertion' "
            f"in the Aberrations.{where} drop_inserted_repeats (off by default) can remove them. This could be a "
            "false positive (a long ring-out written as notes).")
    if abs(diff) <= max(tol * music_end_s, bar_s):
        res["lines"].append(line + "; OK.")
        return res
    if ring_start_s and ring_start_s - bar_s - 1e-6 <= abc_end <= music_end_s + bar_s + 1e-6:
        res["lines"].append(line + f"; OK (the ending rings out from {ring_start_s:.1f} s; the last note "
                            "falls inside the ring-out).")
        res["ring_ok"] = True
        return res
    # v0.13.6 (item 5): short bars padded with rest make the ABC longer than the song (Blackbird).
    try:
        pad_bars = max(0.0, float(padded_bars or 0.0))
    except (TypeError, ValueError):
        pad_bars = 0.0
    pad_s = pad_bars * bar_s
    if pad_s > 0 and diff > 0:
        resid = diff - pad_s
        if (pad_s >= 0.5 * diff - 1e-6
                and abs(resid) <= max(TEMPO_WARN_FRAC * music_end_s, TEMPO_WARN_BARS * bar_s) + 1e-6):
            n_pad = int(padded_count or 0)
            res["padded_explains"] = True
            res["padded_s"] = pad_s
            res["padded_bars"] = pad_bars
            res["residual_s"] = resid
            res["lines"].append(
                line + f"; the extra length comes from {n_pad} short bar(s) that were padded with rests to full bars "
                f"(about {pad_bars:.1f} bars, {pad_s:.1f} s). That is expected: it is not a tempo error and not "
                f"repeated bars. Without the padding the ABC is {resid:+.1f} s off the song.")
            res["lines"].append(
                f"HINT: padded short bars make the ABC about {pad_s:.1f} s longer than the song ({n_pad} short bar(s) "
                "padded with rest); inline_odd_meters = true writes them as short bars so the length matches the song.")
            return res
    res["ok"] = False
    if implied is None or abs(implied / locked - 1.0) > TEMPO_CHECK_MAX_RATIO:
        # Far too big for a tempo misread (a half/double-time read also
        # halves/doubles the bars, so lengths still match): the ABC and the
        # audio do not line up, so bar times cannot be trusted at all.
        res["mismatch"] = True
        res["lines"].append(line + "; too far apart to be a tempo error, so tempo and silence rests were left alone.")
        return res
    good = [(lab, float(b)) for lab, b in readings if _valid_bpm(b)]
    choice = None
    if halves:
        hv = [(lab, b) for lab, b in good if lab.startswith("half")]
        if len(hv) >= 2 and abs(hv[0][1] / hv[1][1] - 1.0) <= TEMPO_HALF_AGREE:
            best = min(hv, key=lambda x: abs(x[1] - implied))
            if abs(best[1] - implied) < abs(locked - implied) and abs(best[1] / implied - 1.0) <= 2 * tol:
                choice = best
    else:
        near = [(lab, b) for lab, b in good if abs(b / implied - 1.0) <= tol]
        if good and len(near) * 2 > len(good):
            choice = min(near, key=lambda x: abs(x[1] - implied))
    if choice is not None and round(choice[1]) != round(locked):
        res["bpm"] = choice[1]
        res["lines"].append(line + f"; the bar count implies ~{implied:.1f} BPM.")
        res["lines"].append(
            f"Tempo check: re-locked to {choice[1]:g} BPM ({choice[0]}"
            + (", the halves agree with each other" if halves else ", most passes agree") + ")."
        )
    elif abs(diff) <= max(TEMPO_WARN_FRAC * music_end_s, TEMPO_WARN_BARS * bar_s):
        res["lines"].append(line + f" (implies ~{implied:.1f} BPM; within the normal spread, left as is).")
        if long_abc:
            _long_warning()
    else:
        vals = [b for _, b in good]
        agree = len(vals) >= 2 and max(vals) / min(vals) - 1.0 <= TEMPO_HALF_AGREE \
            and abs(sum(vals) / len(vals) / locked - 1.0) <= TEMPO_HALF_AGREE
        fits = []
        for e in raw_ends or []:
            if e:
                fits.append(abs(e - music_end_s) <= max(tol * music_end_s, bar_s)
                            or bool(ring_start_s and ring_start_s - bar_s <= e <= music_end_s + bar_s))
        raw_fit = bool(fits) and sum(fits) * 2 > len(fits)
        res["readings_agree"] = agree
        res["raw_fit"] = raw_fit
        if agree and raw_fit:
            if diff > 0:
                res["lines"].append(
                    line + f"; left at {locked:g} BPM: every reading agrees on the tempo and the raw passes' own "
                    "bar counts fit the audio, so the cleaned ABC is too long because it has extra bars "
                    "(likely inserted repeats), not because of a tempo error.")
                if long_abc:
                    _long_warning()
            else:
                res["lines"].append(
                    line + f"; left as is: every reading agrees on ~{locked:g} BPM and the raw passes' own bar "
                    "counts fit the audio, so the cleaned ABC is shorter because of bars the cleaner "
                    "dropped or a ringing ending, not because of a tempo error.")
            return res
        res["lines"].append(line + ".")
        why = ("likely a ringing ending or empty bars the cleaner dropped" if diff < 0 else
               "the ABC may simply have extra bars, likely inserted repeats; check the bars flagged "
               "'duplicated phrase ... possible insertion' in the Aberrations")
        res["lines"].append(
            f"WARNING: tempo check: the bar count implies ~{implied:.1f} BPM, not the locked {locked:g}; "
            "no reading agrees well enough to re-lock, so the cover may drift against the original audio."
            + f" This could be a false positive ({why}"
            + ("; every reading agrees on the tempo" if agree else "") + ")."
        )
        if long_abc:
            res["long_abc"] = True
            res["excess_s"] = diff
            res["excess_bars"] = diff / bar_s if bar_s > 0 else 0.0
            try:
                res["repeat_candidates"] = find_inserted_repeats(abc_text)
            except Exception:  # noqa: BLE001
                res["repeat_candidates"] = []
    return res


HELD_NOTE_MAX_S = 8.0   # v2.2.1: a final held note may ring at most this much past its bar


def _final_note_held(voices: dict[str, list[Bar]], names: list[str], i: int) -> bool:
    """True when bar ``i``'s last note runs to the end of the bar and lasts at least a quarter of it."""
    for v in names:
        bars = voices.get(v, [])
        if i >= len(bars) or bars[i] is None or not _bar_has_notes(bars[i]):
            continue
        b = bars[i]
        if _trailing_rest_units(b) > 0:
            continue
        last_note = _last_note(b)
        dur = b.duration()
        if last_note is not None and dur > 0 and last_note.duration * 4 >= dur:
            return True
    return False


# --- v2.2.1: inserted repeats (item 7) -----------------------------------------

def find_inserted_repeats(abc_text: str, phrase_near: float = 0.9, width: int = 4) -> list[dict]:
    """Bars that look like an inserted repeat: a 4-bar phrase that restarts after 2 or 3 bars.

    Same rule as the "duplicated phrase ... possible insertion" aberration
    (2-bar and 3-bar riffs that keep going are periodic music, not
    insertions). The bars to drop are the ``count`` bars before the restart
    (``start`` is 0-based). Sorted most confident (highest similarity) first.
    """
    tune = _analysis_tune(abc_text)
    if tune is None:
        return []
    names, voices = _tune_voice_lists(tune)
    found: dict[int, dict] = {}
    for v in names:
        bars = voices.get(v, [])
        if len(bars) < width * 2:
            continue
        i = 0
        while i <= len(bars) - width - 2:
            if not any(_bar_has_notes(b) for b in bars[i: i + width]):
                i += 1
                continue
            hit = False
            for restart in (2, 3):
                j = i + restart
                if j + width > len(bars):
                    continue
                sim = _phrase_similarity(bars[i: i + width], bars[j: j + width])
                if sim < phrase_near:
                    continue
                if restart == 2 and _phrase_similarity(bars[i: i + 2], bars[i + 2: i + 4]) >= phrase_near:
                    continue
                if restart == 3 and i + 9 <= len(bars) and _phrase_similarity(
                        bars[i: i + 3], bars[i + 3: i + 6]) >= phrase_near and _phrase_similarity(
                        bars[i + 3: i + 6], bars[i + 6: i + 9]) >= phrase_near:
                    continue
                if _phrase_similarity(bars[i: i + width - 1], bars[i + 1: i + width]) >= phrase_near:
                    continue
                cand = {"start": i, "count": restart, "sim": sim, "voice": v,
                        "phrase": (i + 1, i + width), "repeat": (j + 1, j + width)}
                if i not in found or found[i]["sim"] < sim:
                    found[i] = cand
                i = j
                hit = True
                break
            if not hit:
                i += 1
    return sorted(found.values(), key=lambda c: (-c["sim"], c["start"]))


def drop_inserted_repeat_bars(abc_text: str, excess_bars: float, bars_per_line: int = 4,
                              candidates: Optional[list[dict]] = None) -> tuple[str, list[int], list[str]]:
    """Remove flagged inserted repeats, most confident first, until the ABC fits (v2.2.1, opt-in).

    Stops once the remaining excess is within ~1 bar; never removes more bars
    in total than ``excess_bars`` (a whole candidate that would overshoot is
    skipped). Returns (abc, removed 0-based bar indices, report lines).
    """
    try:
        excess = float(excess_bars)
    except (TypeError, ValueError):
        return abc_text, [], []
    if excess <= 1.0:
        return abc_text, [], []
    cands = list(candidates) if candidates is not None else find_inserted_repeats(abc_text)
    chosen: list[dict] = []
    taken: set[int] = set()
    removed = 0
    for c in cands:
        if excess - removed <= 1.0:
            break
        idx = set(range(c["start"], c["start"] + c["count"]))
        if idx & taken:
            continue
        if removed + c["count"] > excess + 0.1:
            continue
        chosen.append(c)
        taken |= idx
        removed += c["count"]
    if not chosen:
        return abc_text, [], []
    drop = sorted(taken)

    def fn(voices, names, info):
        """Local helper: per-slot callback used by the inserted-repeat removal."""
        for v in names:
            voices[v] = [b for k, b in enumerate(voices.get(v, [])) if k not in taken]
        info["changed"] = True
        return []

    try:
        new, _ = _rewrite_abc(abc_text, fn, bars_per_line)
    except Exception as exc:  # noqa: BLE001
        return abc_text, [], [f"drop_inserted_repeats: skipped ({type(exc).__name__}: {exc})."]
    lines = [
        f"drop_inserted_repeats: removed bar(s) {_bar_ranges(drop)} ({len(drop)} bar(s); the ABC was "
        f"~{excess:.1f} bars longer than the music):"
    ]
    for c in sorted(chosen, key=lambda x: x["start"]):
        lines.append(
            f"  - bars {c['start'] + 1}-{c['start'] + c['count']}: {c['voice']} phrase at bars "
            f"{c['phrase'][0]}-{c['phrase'][1]} restarted at bar {c['repeat'][0]} (similarity {c['sim']:.2f})")
    lines.append("  Bar numbers and times above this point in the report refer to the ABC before this removal.")
    return new, drop, lines


def apply_tempo_length_check(
    abc_text: str,
    music_end_s: Optional[float],
    readings: list[tuple[str, Optional[float]]],
    halves: bool = False,
    drop_inserted_repeats: bool = False,
    bars_per_line: int = 4,
    **tc_kw,
) -> tuple[str, list[str], dict]:
    """Tempo check plus the opt-in inserted-repeat removal (v2.2.1).

    Runs :func:`tempo_duration_check`; when the ABC is too long (no re-lock)
    and ``drop_inserted_repeats`` is on, removes flagged repeats and checks
    again. When the switch is off but would have removed bars, adds a HINT.
    Returns (abc, lines, info); ``info["removed_bars"]`` lists 0-based bars removed.
    """
    tc = tempo_duration_check(abc_text, music_end_s, readings, halves=halves, **tc_kw)
    info = {k: v for k, v in tc.items() if k != "lines"}
    lines = list(tc["lines"])
    info["removed_bars"] = []
    if not tc.get("long_abc") or tc.get("bpm") or tc.get("mismatch"):
        return abc_text, lines, info
    excess = float(tc.get("excess_bars") or 0.0)
    new, removed, d_lines = drop_inserted_repeat_bars(abc_text, excess, bars_per_line,
                                                      candidates=tc.get("repeat_candidates"))
    if not removed:
        if tc.get("repeat_candidates"):
            lines.append(f"drop_inserted_repeats: no flagged repeat fits inside the ~{excess:.1f}-bar excess; "
                         "nothing would be removed.")
        return abc_text, lines, info
    if not drop_inserted_repeats:
        lines.append(
            f"HINT: drop_inserted_repeats is off; turning it on would remove bar(s) {_bar_ranges(removed)} "
            f"({len(removed)} bar(s) of flagged duplicated phrases) to bring the ABC within ~1 bar of the "
            f"audio (it is ~{excess:.1f} bars too long). This could be a false positive; listen to those bars first.")
        info["would_remove"] = removed
        return abc_text, lines, info
    # The too-long WARNING is resolved by the removal; keep it as a plain note.
    lines = [("Tempo check (before drop_inserted_repeats): " + ln[len("WARNING: tempo check: "):])
             if ln.startswith("WARNING: tempo check: ") else ln for ln in lines]
    lines.extend(d_lines)
    tc2 = tempo_duration_check(new, music_end_s, readings, halves=halves, **tc_kw)
    lines.append("After drop_inserted_repeats: " + (tc2["lines"][0] if tc2["lines"] else "tempo check skipped."))
    lines.extend(ln for ln in tc2["lines"][1:] if ln.startswith("WARNING"))
    info2 = {k: v for k, v in tc2.items() if k != "lines"}
    info2["removed_bars"] = removed
    info2["before"] = info
    return new, lines, info2


# --- saved error report and ComfyUI toast ------------------------------------

def report_output_dir() -> str:
    """ComfyUI's output folder, else $ABC_CLEANER_OUTPUT_DIR, else <tmp>/abc_cleaner_reports."""
    try:
        import folder_paths  # type: ignore  # ComfyUI only

        d = folder_paths.get_output_directory()
        if d:
            return str(d)
    except Exception:  # noqa: BLE001 - outside ComfyUI
        pass
    env = os.environ.get(REPORT_DIR_ENV)
    if env:
        return env
    return os.path.join(tempfile.gettempdir(), "abc_cleaner_reports")


def save_report_file(report: str, prefix: str = "abc_cleaner_overlap_error") -> Optional[str]:
    """Write ``report`` to a timestamped .txt in :func:`report_output_dir`. Returns the path or None."""
    try:
        d = report_output_dir()
        os.makedirs(d, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(d, f"{prefix}_{stamp}.txt")
        n = 2
        while os.path.exists(path):
            path = os.path.join(d, f"{prefix}_{stamp}_{n}.txt")
            n += 1
        with open(path, "w", encoding="utf-8") as f:
            f.write(report if report.endswith("\n") else report + "\n")
        return path
    except OSError:
        return None


AUTOSAVE_SUBDIR = "abc_cleaner"   # v2.2.1: auto-saved ABC + report go in <output>/abc_cleaner/
DEFAULT_SAVE_FILES = True


def song_file_stem(*candidates: Optional[str], default: str = "song") -> str:
    """A safe file-name stem from the first usable candidate (audio file name, song_name) (v2.2.1)."""
    for c in candidates:
        if not c or not str(c).strip():
            continue
        s = os.path.basename(str(c).strip().replace("\\", "/"))
        stem, ext = os.path.splitext(s)
        if ext.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".abc", ".txt", ".wma", ".aiff"):
            s = stem
        s = re.sub(r"[^A-Za-z0-9 _.()&'+-]+", "_", s).strip(" ._")
        s = re.sub(r"\s+", " ", s)[:80].strip(" ._")
        if s:
            return s
    return default


def autosave_dir(base_hint: Optional[str] = None) -> str:
    """ComfyUI's output folder (or $ABC_CLEANER_OUTPUT_DIR, else ``base_hint``, else <tmp>) + /abc_cleaner."""
    base = None
    try:
        import folder_paths  # type: ignore  # ComfyUI only

        base = folder_paths.get_output_directory()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        base = None
    if not base:
        base = os.environ.get(REPORT_DIR_ENV) or base_hint or os.path.join(tempfile.gettempdir(), "abc_cleaner_output")
    return os.path.join(str(base), AUTOSAVE_SUBDIR)


def save_output_files(abc_texts: list[str], report: str, song: str, out_dir: Optional[str] = None,
                      stamp: Optional[str] = None) -> tuple[list[str], Optional[str], Optional[str]]:
    """Write each cleaned ABC and the report to ``<out_dir>/<song>_<YYYYmmdd_HHMMSS>[ _2].abc / _report.txt``.

    v2.2.1 auto-save. Returns (abc paths, report path, error or None). The
    report written to disk should already list the paths (see
    :func:`insert_saved_paths`); call this with the final text.
    """
    d = out_dir or autosave_dir()
    stamp = stamp or _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{song_file_stem(song)}_{stamp}"
    try:
        os.makedirs(d, exist_ok=True)
        n = 2
        while os.path.exists(os.path.join(d, base + ".abc")) or os.path.exists(os.path.join(d, base + "_report.txt")):
            base = f"{song_file_stem(song)}_{stamp}_{n}"
            n += 1
        paths = []
        texts = [t for t in abc_texts if (t or "").strip()]
        for i, t in enumerate(texts):
            p = os.path.join(d, base + (f"_{i + 1}" if len(texts) > 1 else "") + ".abc")
            with open(p, "w", encoding="utf-8") as f:
                f.write(t if t.endswith("\n") else t + "\n")
            paths.append(p)
        rp = os.path.join(d, base + "_report.txt")
        with open(rp, "w", encoding="utf-8") as f:
            f.write(report if report.endswith("\n") else report + "\n")
        return paths, rp, None
    except OSError as exc:
        return [], None, str(exc)


def planned_save_paths(abc_texts: list[str], song: str, out_dir: Optional[str] = None,
                       stamp: Optional[str] = None) -> tuple[str, list[str], str]:
    """(stamp, abc paths, report path) that :func:`save_output_files` will use (so the report can list them)."""
    d = out_dir or autosave_dir()
    stamp = stamp or _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{song_file_stem(song)}_{stamp}"
    n = 2
    while os.path.exists(os.path.join(d, base + ".abc")) or os.path.exists(os.path.join(d, base + "_report.txt")):
        base = f"{song_file_stem(song)}_{stamp}_{n}"
        n += 1
    texts = [t for t in abc_texts if (t or "").strip()]
    abc_p = [os.path.join(d, base + (f"_{i + 1}" if len(texts) > 1 else "") + ".abc") for i in range(len(texts))]
    return stamp, abc_p, os.path.join(d, base + "_report.txt")


def insert_saved_paths(report: str, abc_paths: list[str], report_path: Optional[str],
                       error: Optional[str] = None) -> str:
    """Put a 'Saved files' line right after the verdict line (or at the top)."""
    if error:
        line = f"Saved files: could not save ({error})."
    elif not report_path:
        return report
    else:
        line = ("Saved files: " + ("ABC " + ", ".join(abc_paths) + "; " if abc_paths else "")
                + f"report {report_path}")
    lines = (report or "").split("\n")
    # v0.13.4 (item 1): in the plain-English report the grade block comes first, so the line goes just
    # above the "Agreement =" line, in the node's output AND in the saved _report.txt.
    if any(l.startswith("Grade: ") for l in lines[:8]):
        agr = next((k for k, l in enumerate(lines) if l.startswith("Agreement = ")), None)
        if agr is not None:
            return "\n".join(lines[:agr] + [line] + lines[agr:])
    i = _leading_banner_len(lines)  # v2.3.1: keep a split-skip banner on top
    if len(lines) > i and lines[i].startswith(VERDICT_PREFIXES):
        return "\n".join(lines[:i + 1] + [line] + lines[i + 1:])
    if i:
        return "\n".join(lines[:i] + [line] + lines[i:])
    return line + "\n" + (report or "")


SKIP_BANNER_FIRST_RE = re.compile(r"^###\s+SPLIT MODE SKIPPED - SHORT CLIP \(.*\)\s+###$")


def _leading_banner_len(lines: list[str]) -> int:
    """Number of lines of a split-skip banner at the very top of a report (0 if none)."""
    if len(lines) >= 4 and set(lines[0]) == {"#"} and SKIP_BANNER_FIRST_RE.match(lines[1]) and set(lines[3]) == {"#"}:
        return 4
    return 0


def _yue2_sidecar_paths(abc_paths: list[str]) -> list[str]:
    """<name>_<stamp>.abc -> <name>_<stamp>_yue2.abc (v2.3.2)."""
    return [p[:-4] + "_yue2.abc" if p.endswith(".abc") else p + "_yue2.abc" for p in abc_paths]


def autosave_outputs(abc_texts: list[str], report: str, song: str, out_dir: Optional[str] = None,
                     yue2_texts: Optional[list[str]] = None) -> tuple[str, dict]:
    """List the paths in the report, then save the ABC(s) and that report. Returns (report, info).

    v2.3.2: ``yue2_texts`` (same order as the non-empty ``abc_texts``) are also saved as
    ``<song>_<stamp>_yue2.abc`` next to the normal ``<song>_<stamp>.abc``.
    """
    stamp, abc_p, rep_p = planned_save_paths(abc_texts, song, out_dir)
    y_texts = [t for t in (yue2_texts or [])]
    y_plan = _yue2_sidecar_paths(abc_p) if y_texts else []
    final = insert_saved_paths(report, abc_p + y_plan, rep_p)
    paths, rp, err = save_output_files(abc_texts, final, song, out_dir, stamp=stamp)
    if err:
        return insert_saved_paths(report, [], None, err), {"error": err}
    if rp != rep_p:  # a file appeared in between; rewrite the report with the real names
        final = insert_saved_paths(report, paths + (_yue2_sidecar_paths(paths) if y_texts else []), rp)
        with open(rp, "w", encoding="utf-8") as f:
            f.write(final if final.endswith("\n") else final + "\n")
    info: dict = {"abc_paths": paths, "report_path": rp}
    if y_texts:
        y_paths = []
        try:
            for pth, t in zip(_yue2_sidecar_paths(paths), y_texts):
                with open(pth, "w", encoding="utf-8") as f:
                    f.write(t if t.endswith("\n") else t + "\n")
                y_paths.append(pth)
        except OSError as exc:
            info["yue2_error"] = str(exc)
        info["yue2_paths"] = y_paths
    return final, info


def send_frontend_warning(title: str, message: str, kind: str = "warning") -> bool:
    """Send a toast to the ComfyUI frontend (no-op outside ComfyUI).

    Emits ``PromptServer.instance.send_sync("abc_cleaner.warning", {...})``;
    ``web/js/abc_cleaner_toast.js`` shows it. Returns True if it was sent.
    """
    try:
        from server import PromptServer  # type: ignore  # ComfyUI only
    except Exception:  # noqa: BLE001
        return False
    inst = getattr(PromptServer, "instance", None)
    if inst is None or not hasattr(inst, "send_sync"):
        return False
    payload = {
        "title": str(title),
        "message": str(message),
        "kind": str(kind),
        "source": "abc_cleaner",
        "version": __version__,
    }
    try:
        inst.send_sync(WARNING_EVENT, payload)
        return True
    except Exception:  # noqa: BLE001
        return False

RESET_EVENT = "abc_cleaner.run_done"


def send_run_done_event(unique_id) -> bool:
    """Tell the frontend this node finished OK (v2.2.2, reset_to_defaults_after_run).

    ``web/js/abc_cleaner_reset.js`` resets the node's widgets once the whole
    prompt has finished successfully. No-op outside ComfyUI.
    """
    try:
        from server import PromptServer  # type: ignore  # ComfyUI only
    except Exception:  # noqa: BLE001
        return False
    inst = getattr(PromptServer, "instance", None)
    if inst is None or not hasattr(inst, "send_sync") or unique_id is None:
        return False
    try:
        inst.send_sync(RESET_EVENT, {"node": str(unique_id), "source": "abc_cleaner", "version": __version__})
        return True
    except Exception:  # noqa: BLE001
        return False


# --- main entry ---

def _tune_for_stitch(text: str) -> Tune:
    """Parse stitch input text into a Tune (rejects ABC with no bars)."""
    tune = parse_tune(text)
    if not tune.voices:
        tune.voices = {DEFAULT_VOICE: list(tune.bars)}
        tune.voice_order = [DEFAULT_VOICE]
    return tune


def _format_q(beat: Fraction, bpm: float) -> str:
    """Format a Q: field value from a beat note and BPM."""
    b = int(round(bpm))
    return f"{beat.numerator}/{beat.denominator}={b}"


def _regrid_per_bar(lst: Optional[list], rel: float) -> Optional[list]:
    """Map per-bar values onto a re-barred half (v2.2.0).

    ``rel`` 2.0: the half was read at double tempo, so two of its bars make one
    locked bar (the weaker value is kept: lower agreement / fewer votes per
    voice). ``rel`` 0.5: one bar becomes two.
    """
    if not lst:
        return lst

    def weaker(a, b):
        """Local helper: pick the weaker of two candidates."""
        if a is None or b is None:
            return a if b is None else b
        if isinstance(a, dict) and isinstance(b, dict):
            out = {}
            for key in set(a) | set(b):
                x, y = a.get(key), b.get(key)
                if key.startswith("_"):
                    continue
                if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                    out[key] = min(x, y)
                else:
                    out[key] = x if y is None else y
            return out
        try:
            return min(float(a), float(b))
        except (TypeError, ValueError):
            return a

    if rel == 2.0:
        return [weaker(lst[i], lst[i + 1] if i + 1 < len(lst) else None) for i in range(0, len(lst), 2)]
    if rel == 0.5:
        out: list = []
        for x in lst:
            out.extend([x, x])
        return out
    return lst


def stitch_abc(
    abc1: str,
    abc2: str,
    overlap_s: float = DEFAULT_SPLIT_OVERLAP_S,
    min_score: float = DEFAULT_SPLIT_MIN_SCORE,
    on_mismatch: str = DEFAULT_OVERLAP_MISMATCH,
    bars_per_line: int = 4,
    max_duration: Optional[float] = DEFAULT_MAX_DURATION_S,
    vocal_to_ins: bool = False,
    expected_k: Optional[float] = None,
    search_radius: Optional[int] = None,
    shared_bpm: Optional[float] = None,
    shared_tempo_source: Optional[str] = None,
    edge_bars: Optional[int] = None,
    vote_overlap: bool = DEFAULT_VOTE_OVERLAP,
    reference_abc: Optional[str] = None,
    agreements1: Optional[list] = None,
    agreements2: Optional[list] = None,
    trim_noisy_tail: bool = DEFAULT_TRIM_NOISY_TAIL,
    save_report_on_error: Optional[bool] = None,
    report_banner: bool = True,
    notify: bool = True,
    votes1: Optional[list] = None,
    votes2: Optional[list] = None,
    cap_trailing_rests: Optional[int] = None,
    stitch_n_passes: Optional[int] = None,
    inline_odd_meters: bool = False,
    drop_echo_licks: bool = False,
    rebar_odd_meter: bool = False,
    half2_double_respells: int = 0,
    half_read_bpm: Optional[tuple] = None,
    music_end_s: Optional[float] = None,
) -> tuple[str, str]:
    """Join two cleaned halves of one song into a single ABC.

    v2.2.2: ``half_read_bpm`` = (half 1, half 2) tempos as read *before* any
    locking; the "Half 1/2" and "Tempo:" report lines show these (the caller
    may have locked half 1 already for the intro anchor). Default: the Q: of
    the texts given.

    v2.2.1: before half 2's different key is accepted, :func:`half_key_decision`
    checks that half 2's notes really move to it (``half2_double_respells``:
    double sharps/flats half 2 needed, a red flag). If not, half 2 is
    re-spelled into half 1's key (same sound) and the report says why.

    v2.2.0: ``inline_odd_meters`` / ``drop_echo_licks`` / ``rebar_odd_meter``
    work as in :func:`clean_abc` on the stitched song (all off by default;
    a WARNING hint names the bars they would change).

    ``abc1`` covers the start of the song up to a bit past the split point,
    ``abc2`` starts a bit before it; they share about ``overlap_s`` seconds.

    v2.0.0 (v10):

    * **Locked shared tempo.** Both halves are put on one tempo before
      anything is compared: ``shared_bpm`` (the full-song pass, from the
      multi-pass node) or, without it, the tempo the halves agree on
      (half 1 wins a disagreement). A half read at half or double that tempo
      is re-barred (:func:`lock_abc_tempo`). The output ``Q:`` is the locked
      tempo; half tempos are never averaged.
    * **BPM-scaled edge trim and search window.** ``edge_bars`` (default
      ``ceil(2 s / bar)``) bars at each crop edge are ignored; the search
      window is half the overlap in bars (at least ``edge_bars + 1``).
    * **Optional overlap voting** (``vote_overlap``) with ``reference_abc``
      (the full-song pass) as the tie-breaker; see :func:`_vote_overlap_bars`.
    * **trim_noisy_tail** (off by default) trims a chaotic/low-agreement tail.
    * The report starts with a warning banner and the weakest-bars summary
      (``report_banner``). A ``best_guess`` join of a mismatched overlap also
      sends a ComfyUI toast (``notify``).
    * ``error`` mode saves the stitch report to a timestamped .txt
      (``save_report_on_error``, default on for ``error``) before raising.

    Half 2's bars are slid along half 1's tail to find the bar offset where
    the two transcriptions agree best. If the best score is at least
    ``min_score`` the halves are joined at a group-aligned bar near the
    middle of the overlap. Otherwise ``on_mismatch`` decides: ``best_guess``
    (default) joins anyway with a WARNING; ``error`` / ``fallback_normal``
    raise :class:`OverlapMismatchError` (the multi-pass node turns
    ``fallback_normal`` into a normal run). A meter mismatch always raises.
    ``vocal_to_ins`` is applied after the join. Returns (abc, report).
    """
    on_mismatch = normalize_overlap_mismatch(on_mismatch)
    if save_report_on_error is None:
        save_report_on_error = on_mismatch == "error"
    try:
        min_score = float(min_score)
    except (TypeError, ValueError):
        min_score = DEFAULT_SPLIT_MIN_SCORE
    min_score = max(0.0, min(1.0, min_score))
    try:
        overlap_s = float(overlap_s)
    except (TypeError, ValueError):
        overlap_s = DEFAULT_SPLIT_OVERLAP_S
    lines: list[str] = []

    def _raise(message: str, details: dict) -> None:
        """Local helper: raise OverlapMismatchError with details."""
        rep = "\n".join(lines)
        details = dict(details)
        details["report"] = rep
        if save_report_on_error:
            path = save_report_file(
                "SheetSage2 ABC Cleaner - overlap mismatch report\n"
                f"abc_cleaner {__version__}\n\nERROR: {strip_mismatch_advice(message)}\n\n" + rep
            )
            if path:
                details["report_path"] = path
                message = f"{strip_mismatch_advice(message)} Full report saved to: {path}."
        raise OverlapMismatchError(message, details)

    if not (abc1 or "").strip() or not (abc2 or "").strip():
        _raise("Overlap not matching: one of the halves produced no ABC, nothing to stitch.",
               {"reason": "empty_half"})

    # --- locked shared tempo (v2.0.0) ---
    def _q_bpm(text: str) -> tuple[Optional[str], Optional[float]]:
        """Read a Q: header from ABC text: (raw text, BPM)."""
        try:
            q = parse_tune(text).header_value("Q")
        except Exception:  # noqa: BLE001
            return None, None
        _, b, assumed = parse_tempo(q)
        return q, (None if assumed else b)

    q1_raw, bpm1_raw = _q_bpm(abc1)
    q2_raw, bpm2_raw = _q_bpm(abc2)
    q1_show, q2_show = q1_raw, q2_raw
    if half_read_bpm:
        _hb = list(half_read_bpm) + [None, None]
        if _valid_bpm(_hb[0]) is not None:
            q1_show = f"1/4={float(_hb[0]):g}"
        if _valid_bpm(_hb[1]) is not None:
            q2_show = f"1/4={float(_hb[1]):g}"
    tempo_lines: list[str] = []
    target = _valid_bpm(shared_bpm)
    if target is not None:
        source = shared_tempo_source or "shared tempo (full-song pass)"
    else:
        res = resolve_shared_tempo(None, [bpm1_raw, bpm2_raw])
        target = None if res["assumed"] else res["bpm"]
        source = (res["source"] + " (no full-song tempo given)") if target else ""
    if target is not None:
        abc1, n1notes = lock_abc_tempo(abc1, target, "half 1")
        abc2, n2notes = lock_abc_tempo(abc2, target, "half 2")
        tempo_lines.extend(n1notes + n2notes)
        # v2.2.0 (item 22): a half re-barred from double/half tempo has a new bar
        # grid; its per-bar agreements and votes are mapped onto it too.
        for _h, _bpm, _nn in ((1, bpm1_raw, n1notes), (2, bpm2_raw, n2notes)):
            _rel = tempo_relation(_bpm, target)
            if _rel in (2.0, 0.5) and any("re-barred to the shared" in x for x in _nn):
                if _h == 1:
                    agreements1 = _regrid_per_bar(agreements1, _rel)
                    votes1 = _regrid_per_bar(votes1, _rel)
                else:
                    agreements2 = _regrid_per_bar(agreements2, _rel)
                    votes2 = _regrid_per_bar(votes2, _rel)

    t1 = _tune_for_stitch(abc1)
    t2 = _tune_for_stitch(abc2)
    m1 = t1.meter() or (4, 4)
    m2 = t2.meter() or (4, 4)
    meter_note = ""
    if m1 != m2 and meters_compatible(m1, m2):
        meter_note = (f"Meter: half 1 M:{format_meter(m1)}, half 2 M:{format_meter(m2)}: same bar length, "
                      f"treated as compatible; output uses M:{format_meter(m1)}.")
        for b in t2.all_bars():
            b.meter = m1
        m2 = m1
    if m1 != m2:
        _raise(
            f"Overlap not matching: half 1 is M:{format_meter(m1)} but half 2 is "
            f"M:{format_meter(m2)}; halves with different meters cannot be stitched.",
            {"reason": "meter", "meter1": m1, "meter2": m2},
        )
    meter = m1
    length = finest_length([t1, t2])
    scale_tune_to_length(t1, length)
    scale_tune_to_length(t2, length)
    expected = expected_bar_units(meter, length) or Fraction(8)

    names: list[str] = []
    for t in (t1, t2):
        for v in t.voice_order or list(t.voices):
            if v not in names:
                names.append(v)
    if any(v in OFFICIAL_VOICES for v in names):
        names = [v for v in OFFICIAL_VOICES if v in names] + [v for v in names if v not in OFFICIAL_VOICES]
    multi = len(names) > 1 or any(v in OFFICIAL_VOICES for v in names)

    k1 = t1.header_value("K") or "C"
    k2 = t2.header_value("K") or "C"
    v1 = {v: [copy_bar(b) for b in t1.voices.get(v, [])] for v in names}
    v2 = {v: [copy_bar(b) for b in t2.voices.get(v, [])] for v in names}
    equalize_voice_lengths(v1, names, meter, length, expected)
    equalize_voice_lengths(v2, names, meter, length, expected)
    # v2.2.1 (item 8): sanity-check a half-2 key change before accepting it.
    key_lines: list[str] = []
    key_decision: dict = {}
    k2_read = k2
    if _norm_key(k1) != _norm_key(k2):
        try:
            _dbl = int(half2_double_respells or 0) + sum(
                1 for v in names for b in v2.get(v, []) if _bar_has_double_acc(b))
            key_decision = half_key_decision(v1, v2, names, k1, k2, _dbl)
        except Exception as exc:  # noqa: BLE001 - keep the old behaviour
            key_decision = {"keep_change": True, "weak": False, "reason": f"check skipped ({exc})"}
        if not key_decision.get("keep_change", True):
            n_rs = respell_voices_to_key(v2, names, k2, k1)
            key_lines.append(
                f"Key check: half 2 read K:{k2} but kept half 1's K:{k1}: {key_decision['reason']} "
                f"({key_decision.get('fit_text', '')}); re-spelled {n_rs} half-2 voice-bar(s) into K:{k1} "
                "(same sound).")
            k2 = k1
        else:
            key_lines.append(
                f"Key check: half 2's K:{k2} kept: {key_decision.get('reason', '')}"
                + (f" ({key_decision['fit_text']})" if key_decision.get("fit_text") else "") + ".")
    details_key = dict(key_decision)
    n1 = max((len(v1[v]) for v in names), default=0)
    n2 = max((len(v2[v]) for v in names), default=0)

    q1, q2 = t1.header_value("Q"), t2.header_value("Q")
    beat1, _, _ = parse_tempo(q1)
    locked_q = _format_q(beat1, target) if target is not None else (q1 or q2)
    sec_bar = seconds_per_bar(meter, locked_q, length) or 2.0
    ov_bars = overlap_s / sec_bar if sec_bar > 0 else 4.0
    if edge_bars is None:
        edge = max(STITCH_EDGE_BARS, int(math.ceil(EDGE_TRIM_S / sec_bar - 1e-9))) if sec_bar > 0 else STITCH_EDGE_BARS
    else:
        try:
            edge = max(0, int(edge_bars))
        except (TypeError, ValueError):
            edge = STITCH_EDGE_BARS
    # Half 1 ends in end-of-audio padding: its trailing all-rest bars are not
    # part of the overlap, so they are left out of the position estimate and
    # the score (they are still kept in the output if the cut falls after them).
    n1_eff = n1
    while n1_eff > 1 and all(v1[v][n1_eff - 1].is_collapsible_rest() for v in names):
        n1_eff -= 1
    if expected_k is None:
        expected_k = max(0.0, n1_eff - ov_bars)
    if search_radius is None:
        search_radius = max(edge + 1, int(math.ceil(ov_bars / 2.0 - 1e-9)))

    lines.append("Split stitch")
    lines.append("------------")
    lines.append(
        f"Half 1: {n1} bars (Q:{q1_show or '?'}, K:{k1}); half 2: {n2} bars (Q:{q2_show or '?'}, K:{k2_read}); "
        f"M:{format_meter(meter)}, L:{format_length(length)}"
    )
    lines.extend(key_lines)
    if meter_note:
        lines.append(meter_note)
    if target is not None:
        lines.append(f"Tempo: locked shared tempo Q:{locked_q} from {source}; half 1 read "
                     f"Q:{q1_show or '?'}, half 2 read Q:{q2_show or '?'}. Both halves and the output use Q:{locked_q}.")
    else:
        lines.append("Tempo: no Q: in either half and no shared tempo given; 120 BPM assumed for timing.")
    lines.extend(tempo_lines)
    lines.append(
        f"Overlap: {overlap_s:.1f} s ~ {ov_bars:.1f} bars at {sec_bar:.3f} s/bar; expected half-2 bar 1 "
        f"near half-1 bar {expected_k + 1:.1f}; search +/-{search_radius} bars (scaled to the overlap); "
        f"edge bars ignored: {edge} per side (>= {EDGE_TRIM_S:g} s); threshold {min_score:.2f}; "
        f"on mismatch: {on_mismatch}"
    )

    A = _slots({v: v1[v][:n1_eff] for v in names}, names)
    B = _slots(v2, names)
    best = find_overlap_alignment(A, B, names, expected_k, search_radius, edge=edge)
    beat_shift = Fraction(0)
    # Try re-barring half 2 by whole beats in case SheetSage2 chose a different downbeat.
    beats_per_bar = meter[0] if meter[0] > 0 else 4
    beat_units = expected / beats_per_bar
    shift_note = ""
    if beats_per_bar > 1:
        base = best["score"] if best else -1.0
        for b in range(1, beats_per_bar):
            sv = shift_voices_by_units(v2, names, beat_units * b, expected, k2, meter, length)
            if sv is None:
                shift_note = "beat-shift check skipped (key or material cannot be re-barred)"
                break
            r = find_overlap_alignment(A, _slots(sv, names), names, expected_k + 1, search_radius, edge=edge)
            if r is not None and r["score"] >= base + STITCH_BEAT_SHIFT_MARGIN and (
                best is None or r["score"] > best["score"]
            ):
                best = r
                base = r["score"] - STITCH_BEAT_SHIFT_MARGIN
                beat_shift = beat_units * b
                shifted_voices = sv
        if beat_shift:
            v2 = shifted_voices
            n2 = max((len(v2[v]) for v in names), default=0)
            B = _slots(v2, names)

    h2_lead_silent = bool(B) and all(
        (B[0].get(v) is None) or B[0][v].is_rest_only() or B[0][v].is_empty() for v in names
    )
    edge_silence = n1_eff < n1 and h2_lead_silent
    concat = False
    if best is None and edge_silence:
        # The split fell in a silent stretch: half 1's music ends before the
        # overlap and half 2 opens with rest. Nothing to compare; join end to start.
        best = {"k": n1_eff, "score": 1.0, "compared": 0, "informative": 0, "j_lo": 0, "j_hi": 0, "per_bar": []}
        concat = True
    if best is None:
        _raise(
            f"Overlap not matching: the overlap is too short to compare (need at least "
            f"{STITCH_MIN_COMPARE} bars after ignoring {edge} edge bar(s) per side; "
            f"half 1 has {n1} bars, half 2 has {n2}). Increase split_overlap_s.",
            {"reason": "too_short", "n1": n1, "n2": n2, "threshold": min_score},
        )

    k = best["k"]
    score = best["score"]
    compared = best["compared"]
    a_lo, a_hi = k + best["j_lo"] + 1, k + best["j_hi"]
    b_lo, b_hi = best["j_lo"] + 1, best["j_hi"]
    silent = best["informative"] < 2
    details = {
        "score": score, "threshold": min_score, "compared": compared, "k": k,
        "half1_bars": (a_lo, a_hi), "half2_bars": (b_lo, b_hi), "beat_shift": beat_shift,
        "informative": best["informative"], "edge_bars": edge, "search_radius": search_radius,
        "locked_q": locked_q, "shared_bpm": target,
        "key_check": details_key,
    }
    if silent and (concat or edge_silence):
        k = n1_eff
        concat = True
        matched = True
        lines.append(
            "Overlap falls in silence (half 1's music ends before it, half 2 opens with rest); "
            "halves joined end to start."
        )
        details["k"] = k
    elif edge_silence and score < min_score:
        # Half 2 starts inside the silence after half 1's music: the true
        # offset lies past half 1's last note, where there is nothing to score.
        k = n1_eff
        concat = True
        matched = True
        silent = True
        lines.append(
            f"Overlap falls in silence (half 1's music ends at its bar {n1_eff}, half 2 opens with "
            f"rest; best note alignment only scored {score:.3f}); halves joined end to start."
        )
        details["k"] = k
    elif silent:
        k = int(round(expected_k))
        k = max(0, min(n1_eff - 1, k))
        matched = True
        lines.append(
            "Overlap is silent in both halves (no notes to compare); joined at the expected position."
        )
        details["k"] = k
    else:
        matched = score >= min_score
    lines.append(
        f"Best alignment: half-2 bar 1 = half-1 bar {k + 1}"
        + (f" after re-barring half 2 by {beat_shift} L-units ({int(beat_shift / beat_units)} beat(s))"
           if beat_shift else "")
        + f"; score {score:.3f} over {compared} bars compared "
        f"(half 1 bars {a_lo}-{a_hi} vs half 2 bars {b_lo}-{b_hi}); threshold {min_score:.2f}"
    )
    if shift_note:
        lines.append(f"Note: {shift_note}")

    if not matched:
        msg = (
            f"Overlap not matching: best score {score:.3f} is below the threshold {min_score:.2f} "
            f"({compared} bars compared: half 1 bars {a_lo}-{a_hi} vs half 2 bars {b_lo}-{b_hi}, "
            f"best offset half-2 bar 1 = half-1 bar {k + 1}). If the halves really do match, lower "
            "split_min_score or change split_overlap_s."
        )
        if on_mismatch in ("error", "fallback_normal"):
            lines.append(f"ERROR: {msg}")
            _raise(msg, details)

    # Choose the cut: output bars [0, c) from half 1, then half 2 from bar c - k.
    m = min(n1_eff - k, n2)
    if concat:
        c = k
    elif matched:
        lo = k + edge
        hi = max(lo, min(n1_eff - edge, k + m))
        mid = (lo + hi) / 2.0
        bpl = max(1, int(bars_per_line))
        best_c, best_rank = lo, None
        for c in range(lo, hi + 1):
            j = c - k
            if j < 0 or j > n2:
                continue
            loc = []
            for jj in (j - 1, j):
                if 0 <= jj < n2 and 0 <= k + jj < len(A):
                    s, w, _ = _slot_stitch_score(A[k + jj], B[jj], names)
                    loc.append(s / w if w else 1.0)
            local = sum(loc) / len(loc) if loc else 0.0
            rank = local + (0.1 if c % bpl == 0 else 0.0) - 0.05 * abs(c - mid) / bpl
            if best_rank is None or rank > best_rank:
                best_c, best_rank = c, rank
        c = best_c
    else:
        c = k

    out: dict[str, list[Bar]] = {}
    for v in names:
        out[v] = [copy_bar(b) for b in v1[v][:c]] + [copy_bar(b) for b in v2[v][c - k:]]
    for v in names:
        for b in out[v]:
            b.meter = meter
            b.length = length

    # Optional per-bar vote across the overlap (v2.0.0).
    vote_lines: list[str] = []
    voted: list[int] = []
    if vote_overlap:
        if matched and not concat and not silent:
            ref_voices = None
            ref_drift = 0.0
            if (reference_abc or "").strip():
                try:
                    _rq, ref_bpm_raw = _q_bpm(reference_abc)
                    ref_text, _ = lock_abc_tempo(reference_abc, target, "reference") if target else (reference_abc, [])
                    if target and ref_bpm_raw and tempo_relation(ref_bpm_raw, target) == 1.0:
                        # v2.2.0 (item 19): after a re-lock (156 -> 160) the reference's bars
                        # drift against the output's; the vote follows that drift.
                        ref_drift = float(ref_bpm_raw) / float(target) - 1.0
                    tr = _tune_for_stitch(ref_text)
                    if meters_compatible(tr.meter(), meter):
                        # v2.2.0 (item 3): a finer reference L: is rescaled, not skipped.
                        scale_tune_to_length(tr, length)
                        ref_voices = {v: [copy_bar(b) for b in tr.voices.get(v, [])] for v in names}
                        equalize_voice_lengths(ref_voices, names, meter, length, expected)
                    else:
                        vote_lines.append("vote_overlap: reference pass has a different meter; not used.")
                except Exception as exc:  # noqa: BLE001
                    vote_lines.append(f"vote_overlap: reference pass unreadable ({exc}); not used.")
            lo_v = k + edge
            hi_v = max(lo_v, min(n1_eff - edge, k + m))
            vn, voted = _vote_overlap_bars(out, v1, v2, names, k, c, lo_v, hi_v, ref_voices,
                                           votes1=votes1, votes2=None if beat_shift else votes2,
                                           drift=ref_drift)
            vote_lines.extend(vn)
        else:
            vote_lines.append("vote_overlap: skipped (overlap not matched / silent; nothing reliable to vote on).")
    details["voted_bars"] = voted

    tie_notes = repair_invalid_ties(out, names)
    n_out = max((len(out[v]) for v in names), default=0)

    if matched:
        lines.append(
            f"Stitched at output bar {c + 1}: bars 1-{c} from half 1, bars {c + 1}-{n_out} from "
            f"half 2 (half-2 bar {c - k + 1} onward). Total {n_out} bars."
        )
    else:
        lines.append(
            f"WARNING: overlap NOT matching (score {score:.3f} < threshold {min_score:.2f}, "
            f"{compared} bars compared). best_guess join: bars 1-{c} from half 1, then half 2 from "
            f"its bar 1 at output bar {c + 1} (half 2 used for the whole overlap). Total {n_out} bars. "
            "Listen around this bar; if it sounds wrong, use on_overlap_mismatch=fallback_normal "
            "or turn split_mode off."
        )
    lines.extend(vote_lines)
    for tn in tie_notes:
        lines.append(f"  - joint repair: {tn}")

    # Per-output-bar agreement: each half's vote agreement, and inside the
    # compared overlap the half-to-half match score (whichever is lower).
    agreements: list[Optional[float]] = [None] * n_out
    labels: list[str] = [""] * n_out

    def _ag(lst, idx):
        """Local helper: agreement value of list lst at index idx (None if out of range)."""
        if lst is None or idx < 0 or idx >= len(lst):
            return None
        try:
            return None if lst[idx] is None else float(lst[idx])
        except (TypeError, ValueError):
            return None

    _voted_set0 = set(voted or [])
    for i in range(n_out):
        # v2.2.0 (item 2): a bar the overlap vote switched shows its own half's agreement.
        from_h1 = (i < c) != ((i + 1) in _voted_set0)
        if from_h1:
            a = _ag(agreements1, i)
            labels[i] = "half 1 vote" if a is not None else ""
        else:
            a = None if beat_shift else _ag(agreements2, i - k)
            labels[i] = "half 2 vote" if a is not None else ""
        if not _slot_silent(out, names, i):
            agreements[i] = a
    per_bar = best.get("per_bar") or []
    for jj, sc in enumerate(per_bar):
        i = k + best["j_lo"] + jj
        if 0 <= i < n_out and not concat:
            cur = agreements[i]
            if cur is None or sc < cur:
                agreements[i] = sc
                labels[i] = "overlap match"
    details["agreements"] = agreements

    if trim_noisy_tail:
        try:
            starts = abc_duration_info(_render_like(t1, out, names, meter, length, bars_per_line)).get("bar_starts")
        except Exception:  # noqa: BLE001
            starts = None
        n_trim, tlines, _info = trim_noisy_tail_slots(out, names, agreements, starts)
        lines.extend(tlines)
        if n_trim:
            s0 = _info["start"]
            agreements = agreements[:s0] + agreements[_info["end"]:]
            labels = labels[:s0] + labels[_info["end"]:]
            details["agreements"] = agreements
        details["trimmed_tail"] = n_trim
        n_out = max((len(out[v]) for v in names), default=0)

    # v2.1.0: per-output-bar votes (which half each bar came from).
    def _vt(lst, idx):
        """Local helper: vote count of list lst at index idx (None if out of range)."""
        if lst is None or idx < 0 or idx >= len(lst):
            return None
        return lst[idx] if isinstance(lst[idx], dict) else None

    voted_set = set(voted or [])
    out_votes: list[Optional[dict]] = []
    vote_halves: list[int] = []  # v0.13.4 (item 14): 1 or 2 per output bar, for the weak-bar count
    for i in range(n_out):
        from_h1 = i < c
        if (i + 1) in voted_set:
            from_h1 = not from_h1
        vote_halves.append(1 if from_h1 else 2)
        out_votes.append(_vt(votes1, i) if from_h1 else (None if beat_shift else _vt(votes2, i - k)))
    if cap_trailing_rests is not None:
        _spb_st = seconds_per_bar(meter, t1.header_value("Q"), length)
        _eff_st, _pres_st = _effective_trailing_rest_keep(
            out, names, max(0, int(cap_trailing_rests)),
            music_end_s=music_end_s, sec_per_bar=_spb_st,
        )
        n_cap = cap_trailing_rest_slots(out, names, keep=_eff_st)
        if _pres_st:
            lines.append(
                f"Trailing rest cap: preserved {_pres_st} trailing outro chord/rest bar(s) inside detected "
                f"music end ({format_mmss_t(music_end_s or 0.0)})"
                + (f"; removed {n_cap} excess bar(s) beyond music end." if n_cap else ".")
            )
        elif n_cap:
            lines.append(f"Trailing rest cap: removed {n_cap} trailing all-rest bar(s); kept {int(cap_trailing_rests)}.")
            n_out = max((len(out[v]) for v in names), default=0)
            agreements = agreements[:n_out]
            labels = labels[:n_out]
            out_votes = out_votes[:n_out]
            details["agreements"] = agreements
    details["votes"] = out_votes
    details["vote_halves"] = vote_halves[:len(out_votes)]
    # v2.2.0 (item 7): Ins echo of the previous bar's Vocal lick.
    try:
        echo_idx = find_echo_licks(out, names) if multi else []
        if echo_idx and drop_echo_licks:
            drop_echo_lick_bars(out, names, echo_idx)
        lines.extend(echo_lick_lines(echo_idx, bool(drop_echo_licks)))
    except Exception as exc:  # noqa: BLE001
        lines.append(f"echo-lick check: skipped ({type(exc).__name__}: {exc})")
    pre_merge = {v: [copy_bar(b) for b in out[v]] for v in names} if vocal_to_ins else None
    if vocal_to_ins:
        for n in move_vocal_notes_to_ins(
            out,
            names,
            expected=expected,
            dominant_meter=meter,
            dominant_length=length,
            ins_votes=[(vv or {}).get("Ins") for vv in out_votes],
            n_passes=int(stitch_n_passes or 0),
        ):
            lines.append(f"vocal_to_ins: {n}")
        for tn in repair_invalid_ties(out, names):
            lines.append(f"  - vocal_to_ins tie repair: {tn}")
        n_out = max((len(out[v]) for v in names), default=0)

    # Header: half 1's, with the locked shared tempo.
    hdr = list(t1.header)
    if target is not None:
        if any(n == "Q" for n, _ in hdr):
            hdr = [("Q", locked_q) if n == "Q" else (n, v) for n, v in hdr]
        else:
            hdr.append(("Q", locked_q))
    elif not q1 and q2:
        hdr.append(("Q", q2))
    t1.header = hdr

    # v2.1.0: every bar carries its own key (half 2's header key on its bars
    # without a change), so mid-tune key changes inside either half and a
    # half-1/half-2 header difference are both written as inline [K:].
    if k1 != k2:
        lines.append(f"Key: half 1 K:{k1}, half 2 K:{k2}; half 2's key is used from output bar {c + 1}.")
    if voted and matched and not concat:
        # v2.2.0 (item 21): one key change across the voted overlap, no ping-pong.
        try:
            lines.extend(unify_overlap_keys(out, names, k + edge, max(k + edge, min(n1_eff - edge, k + m)),
                                            c, bars_per_line))
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Key: overlap key check skipped ({type(exc).__name__}: {exc})")
    # v0.13.10 (item 4): in split mode, prefer % section markers aligned from the full-song
    # reference pass (avoiding Half 1 clip-edge false % outro and Half 2 seam % intro), then
    # run the belt-and-suspenders rogue % intro / % outro scrubber.
    _ref_sec_ok, _ref_sec_notes = align_reference_section_markers(out, names, reference_abc, meter, length)
    lines.extend(_ref_sec_notes)
    lines.extend(
        scrub_rogue_section_markers(
            out,
            names,
            half1_end=None if _ref_sec_ok else c,
        )
    )

    slot_keys = compute_slot_keys(out, names, _norm_key(k1))
    apply_slot_keys(out, names, slot_keys)
    kc = key_change_list(slot_keys, _norm_key(k1))
    _resp = respell_double_accidentals(out, names, _norm_key(k1))
    if _resp:
        lines.append(f"Respelled double sharps/flats as plain notes (same sound) in {len(_resp)} voice-bar(s).")
    # v2.2.0 (item 6): real odd bars (from the halves' votes) written inline, opt-in.
    _odd_slots = []
    for i, vv in enumerate(out_votes[:n_out]):
        if isinstance(vv, dict) and vv.get("_odd"):
            _odd_slots.append((i, tuple(vv["_odd"])))
            for v in names:
                if i < len(out[v]) and out[v][i] is not None:
                    out[v][i].odd_meter = tuple(vv["_odd"])
    try:
        _odd_ok = set(i for i, _ in odd_meter_slots(out, names, meter, length))
    except Exception:  # noqa: BLE001
        _odd_ok = set()
    _odd_slots = [(i, m_) for i, m_ in _odd_slots if i in _odd_ok]
    _odd_kept: list = []
    if _odd_slots:
        _agree = {}
        if stitch_n_passes:
            for i, _m in _odd_slots:
                vv = out_votes[i] if i < len(out_votes) and isinstance(out_votes[i], dict) else {}
                a = odd_slot_agree(i, lambda v, vv=vv: vv.get(v), names,
                                   lambda v, i=i: out[v][i] if i < len(out[v]) else None)
                if a is not None:
                    _agree[i] = (a, int(stitch_n_passes))
        # v0.13.7 (item 4c): real short bars all passes agree on are kept as short bars by default.
        _odd_kept = [] if inline_odd_meters else odd_slots_all_agree(_odd_slots, _agree)
        _inl = _odd_slots if inline_odd_meters else _odd_kept
        if _inl:
            apply_inline_odd_meters(out, names, _inl, meter, length)
            if pre_merge is not None:
                # v2.2.1: section map times shift after the inline short bars too.
                apply_inline_odd_meters(pre_merge, names, _inl, meter, length)
        _ks = {i for i, _m in _odd_kept}
        lines.extend(odd_padded_warning_lines([(i, m) for i, m in _odd_slots if i not in _ks], _agree, n_out,
                                              bool(inline_odd_meters), meter))
        lines.extend(odd_meter_lines(_odd_slots, bool(inline_odd_meters), agree=_agree, kept=_odd_kept))
    # v0.13.6 (item 5): rest padding of short bars, for the tempo check.
    details["odd_padding"] = odd_padding_info([(i, m) for i, m in _odd_slots if (i, m) not in _odd_kept],
                                              meter, length, bool(inline_odd_meters))
    if kc:
        lines.append("Key changes in the stitched output: " + "; ".join(f"bar {i + 1} K:{k}" for i, k in kc)
                     + f" (start K:{k1}); written as a K: line before the bar in both voices.")
    if details_key.get("keep_change") and details_key.get("weak") and _norm_key(k1) != _norm_key(k2):
        _at = next((i + 1 for i, kk in kc if _norm_key(kk) == _norm_key(k2)), c + 1)
        lines.append(
            f"HINT: the key change to K:{k2} at bar {_at} was kept on weak evidence "
            f"({details_key.get('fit_text', '')}); this could be a false positive. The notes sound the same "
            "either way; only the K: label YuE2 sees differs.")
    header_s = render_header(t1, meter, length, voice_names=names if multi else None)
    if multi:
        body_s = render_two_voice_body(out, names, bars_per_line=bars_per_line, slot_keys=slot_keys,
                                       header_key=_norm_key(k1))
    else:
        v = names[0]
        body_s = render_body(out[v], bars_per_line=bars_per_line, slot_keys=slot_keys, header_key=_norm_key(k1))
    abc_out = header_s + "\n" + body_s + ("\n" if body_s else "")
    if n_out >= 16:
        abc_out, _oc_lines, _oc_info = apply_odd_cycle(abc_out, bool(rebar_odd_meter))
        lines.extend(_oc_lines)
        details["odd_cycle"] = _oc_info

    info = {}
    try:
        info = abc_duration_info(abc_out)
        lines.extend(duration_report_lines(info, max_duration))
    except Exception as exc:  # noqa: BLE001
        lines.append(f"ABC duration: (could not compute: {exc})")
    try:
        lines.append("")
        map_src = abc_out
        if pre_merge is not None and multi:
            apply_slot_keys(pre_merge, names, slot_keys)
            map_src = header_s + "\n" + render_two_voice_body(
                pre_merge, names, bars_per_line=bars_per_line, slot_keys=slot_keys,
                header_key=_norm_key(k1)) + "\n"
        _sec_an = analyze_sections(map_src)
        details["sections"] = _section_tag_list(_sec_an)
        details["lyric_tags"] = timed_tag_lines(details["sections"], abc_out)
        sm = section_map_lines(_sec_an, tempo_q=locked_q,
                               tempo_note="locked shared tempo" if target is not None else None)
        if map_src is not abc_out:
            sm.insert(1, "  (built from the Vocal line before vocal_to_ins moved it into Ins)")
        lines.extend(sm)
    except Exception as exc:  # noqa: BLE001
        lines.append(f"Section map: (could not build: {exc})")
    lines.append("")
    weakest = weakest_bars_lines(agreements, info.get("bar_starts"), labels, tempo_q=locked_q)
    details.update({"cut": c, "matched": matched, "bars_out": n_out, "weakest_lines": weakest})
    stitch_abc.last_details = details  # type: ignore[attr-defined]
    body = "\n".join(lines)
    if not matched:
        starts = info.get("bar_starts") or []
        at = f" (~{format_mmss_t(starts[c])})" if c < len(starts) else ""
        warn_msg = (
            f"Split mode: the two halves did not match in the overlap (score {score:.2f} < "
            f"{min_score:.2f}). best_guess joined them anyway at output bar {c + 1}{at}. "
            "Check the report and listen around that bar."
        )
        details["toast_sent"] = send_frontend_warning("ABC Cleaner: overlap mismatch", warn_msg) if notify else False
    return abc_out, (finalize_report(body, weakest, abc=abc_out) if report_banner else body)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser (all switches, with their defaults)."""
    p = argparse.ArgumentParser(
        prog="abc_cleaner",
        description=(
            "Clean SheetSage2 ABC by aligning N passes, taking a majority vote "
            "per bar, and stripping meter switches, Z rests, and long rest runs."
        ),
    )
    p.add_argument(
        "inputs",
        nargs="*",
        metavar="PASS.abc",
        help="One or more ABC files from SheetSage2 (any number of passes). Not used with --stitch.",
    )
    p.add_argument("-o", "--output", required=True, help="Path for the cleaned ABC.")
    p.add_argument("--report", default=None, help="Optional path for the text report.")
    p.add_argument(
        "--max-rest-bars",
        type=int,
        default=1,
        help="Maximum consecutive full-bar rests to keep (default: 1; 0 drops all).",
    )
    p.add_argument(
        "--max-internal-rest",
        type=float,
        default=-1.0,
        help="Max rest length inside a bar, in L units. Default: half of a dominant bar.",
    )
    p.add_argument(
        "--bars-per-line",
        type=int,
        default=4,
        help="Bars per line in the cleaned ABC body (default: 4).",
    )
    p.add_argument(
        "--near-threshold",
        type=float,
        default=0.92,
        help="Similarity at which two bars count as a vote for the same version (default: 0.92).",
    )
    p.add_argument(
        "--drop-minority-insertions",
        dest="drop_minority_insertions",
        action="store_true",
        default=True,
        help="Drop aligned slots present in fewer than a majority of passes, even if they contain notes (default: on).",
    )
    p.add_argument(
        "--keep-minority-insertions",
        dest="drop_minority_insertions",
        action="store_false",
        help="Keep noted slots even when only a minority of passes have them (rest-only minority slots are still dropped).",
    )
    p.add_argument(
        "--drop-minority-min",
        type=int,
        default=0,
        metavar="N",
        help="Keep a slot only if at least N passes have it. 0 (default) uses ceil(passes/2).",
    )
    p.add_argument(
        "--structure-aware",
        dest="structure_aware",
        action="store_true",
        default=True,
        help="Prefer a 4/8-bar phrase grid and treat shuffled/near-duplicate insertions as gaps (default: on).",
    )
    p.add_argument(
        "--no-structure-aware",
        dest="structure_aware",
        action="store_false",
        help="Disable structure-aware alignment (plain Needleman-Wunsch).",
    )
    p.add_argument(
        "--phrase-vote",
        dest="phrase_vote",
        action="store_true",
        default=True,
        help="Lock mixed/low-confidence 4-bar windows to a single pass (default: on).",
    )
    p.add_argument(
        "--no-phrase-vote",
        dest="phrase_vote",
        action="store_false",
        help="Keep the per-bar majority even when adjacent bars come from different passes.",
    )
    p.add_argument(
        "--phrase-len",
        type=int,
        default=4,
        metavar="N",
        help="Phrase window length for --phrase-vote (default: 4).",
    )
    p.add_argument(
        "--refill-sparse",
        dest="refill_sparse",
        action="store_true",
        default=True,
        help="Refill low-vote bars that have a long rest gap from a denser pass (default: on).",
    )
    p.add_argument(
        "--no-refill-sparse",
        dest="refill_sparse",
        action="store_false",
        help="Do not refill gappy low-vote bars.",
    )
    p.add_argument(
        "--copy-ins-to-vocal",
        dest="copy_ins_to_vocal",
        action="store_true",
        default=False,
        help="Copy the Ins melody onto Vocal only when Vocal is entirely rest-only (default: off).",
    )
    p.add_argument(
        "--no-copy-ins-to-vocal",
        dest="copy_ins_to_vocal",
        action="store_false",
        help="Leave Vocal as transcribed (often all rests in instrumental melody mode).",
    )
    p.add_argument(
        "--vocal-to-ins",
        dest="vocal_to_ins",
        action="store_true",
        default=False,
        help=(
            "After cleaning (or after --stitch), move Vocal pitched notes into Ins "
            "and leave rests in Vocal. For instrumental covers. Default: off."
        ),
    )
    p.add_argument(
        "--max-duration",
        type=float,
        default=DEFAULT_MAX_DURATION_S,
        metavar="SECONDS",
        help="Warn in the report if the ABC runs longer than this (YuE2 max_duration). 0 skips (default: 420).",
    )
    g = p.add_argument_group("split mode (v1.6.0)")
    g.add_argument(
        "--stitch",
        nargs=2,
        metavar=("HALF1.abc", "HALF2.abc"),
        default=None,
        help=(
            "Stitch two already-cleaned halves of one song (half 1 = start to a bit past the "
            "middle, half 2 = a bit before the middle to the end) into one ABC instead of cleaning passes."
        ),
    )
    g.add_argument(
        "--split-overlap",
        type=float,
        default=DEFAULT_SPLIT_OVERLAP_S,
        metavar="SECONDS",
        help=f"Seconds the two halves share (default: {DEFAULT_SPLIT_OVERLAP_S:g}).",
    )
    g.add_argument(
        "--split-min-score",
        type=float,
        default=DEFAULT_SPLIT_MIN_SCORE,
        metavar="SCORE",
        help=f"Overlap agreement 0-1 needed to call the halves matching (default: {DEFAULT_SPLIT_MIN_SCORE:g}).",
    )
    g.add_argument(
        "--on-overlap-mismatch",
        choices=list(OVERLAP_MISMATCH_CHOICES),
        default=DEFAULT_OVERLAP_MISMATCH,
        help=(
            "best_guess (default): join anyway with a WARNING; error: exit with 'Overlap not "
            "matching'; fallback_normal: same as error here (the CLI has no audio to re-run)."
        ),
    )
    g.add_argument(
        "--shared-bpm",
        type=float,
        default=None,
        metavar="BPM",
        help=(
            "0.10.0: lock both halves and the output to this tempo (e.g. the full-song pass's Q:). "
            "Default: the tempo the halves agree on (half 1 wins a disagreement); a half read at "
            "half/double tempo is re-barred."
        ),
    )
    g.add_argument(
        "--reference",
        default=None,
        metavar="FULL.abc",
        help=(
            "0.10.0: a full-song SheetSage2 pass. Anchors half 1's intro (extra leading rest bar, "
            "intro octave jump) and breaks ties for --vote-overlap."
        ),
    )
    g.add_argument(
        "--vote-overlap",
        dest="vote_overlap",
        action="store_true",
        default=DEFAULT_VOTE_OVERLAP,
        help="0.10.0: per-bar vote across the overlap (half 1, half 2, --reference as tie-breaker). Default off.",
    )
    p.add_argument(
        "--trim-noisy-tail",
        dest="trim_noisy_tail",
        action="store_true",
        default=DEFAULT_TRIM_NOISY_TAIL,
        help=(
            "0.10.0: trim a short run of chaotic / low-agreement bars at the very end of the song "
            "(conservative; never more than 8 bars or 10%% of the song). Default off: ending untouched."
        ),
    )
    p.add_argument(
        "--no-reject-outliers",
        dest="reject_outliers",
        action="store_false",
        default=DEFAULT_REJECT_OUTLIERS,
        help="0.11.0: keep every pass in the vote (default: drop a pass far messier than the others; never a majority).",
    )
    p.add_argument(
        "--inline-odd-meters",
        action="store_true",
        default=False,
        help=("0.12.0: write real odd bars (a 2/4 bar inside 4/4) as inline [M:2/4] ... [M:4/4] in both voices "
              "instead of padding them with rest. Default off (a HINT names the bars)."),
    )
    p.add_argument(
        "--drop-echo-licks",
        action="store_true",
        default=False,
        help=("0.12.0: rest out an Ins bar that only echoes the previous bar's Vocal lick (it would play twice "
              "after vocal_to_ins). Default off (a HINT names the bars)."),
    )
    p.add_argument(
        "--rebar-odd-meter",
        action="store_true",
        default=False,
        help=("0.12.0: re-bar a song whose melody repeats in an odd cycle that the bar line does not fit "
              "(Take Five's 5 beats read as 4/4). Default off (a HINT gives the cycle)."),
    )
    # v2.2.1
    p.add_argument(
        "--music-end-s",
        type=float,
        default=None,
        help=("v2.2.1: where the music ends in the audio, in seconds. Enables the tempo / length check "
              "(the multi-pass node measures this from the audio) and --drop-inserted-repeats."),
    )
    p.add_argument(
        "--drop-inserted-repeats",
        action="store_true",
        default=False,
        help=("v2.2.1: with --music-end-s, when the ABC runs more than ~2 bars longer than the music, remove "
              "bars flagged 'duplicated phrase ... possible insertion' until it fits within ~1 bar (never more "
              "than the excess). Default off (a HINT says when it would help)."),
    )
    p.add_argument(
        "--split-shift-s",
        type=float,
        default=0.0,
        help=("v2.2.1, --stitch only: the split_shift_s the halves were made with (seconds, signed). The CLI "
              "has no audio, so this only feeds the split_shift_s HINT given on a weak stitch."),
    )
    p.add_argument("--yue2-export", action="store_true", default=False,
                   help=("No-op since v2.3.2 (kept so old scripts still run): the YuE2-format copy "
                         "(<song>_<date>_yue2.abc) is now always saved next to the normal ABC."))
    p.add_argument("--lyric-tags", default=None, metavar="FILE",
                   help="v2.2.1: also write the timed section tags (one per line) to FILE.")
    p.add_argument("--no-save-files", dest="save_files", action="store_false", default=True,
                   help=("v2.2.1: do not auto-save a time-stamped copy of the ABC and report "
                         "(default: saved to --save-dir)."))
    p.add_argument("--save-dir", default=None,
                   help=("v2.2.1: folder for the auto-saved copies. Default: $ABC_CLEANER_OUTPUT_DIR/abc_cleaner "
                         "if set, else an abc_cleaner folder next to -o."))
    p.add_argument("--song-name", default=None,
                   help="v2.2.1: name for the auto-saved files (default: the first input file's name).")
    p.add_argument("--version", action="version", version=f"abc_cleaner {__version__}")
    return p


def _cli_save_dir(args) -> str:
    """Folder where the CLI auto-saves its files."""
    if getattr(args, "save_dir", None):
        return args.save_dir
    env = os.environ.get(REPORT_DIR_ENV)
    if env:
        return os.path.join(env, AUTOSAVE_SUBDIR)
    return os.path.join(os.path.dirname(os.path.abspath(args.output)), AUTOSAVE_SUBDIR)


def _cli_extras(args, abc: str, report: str, tags: list[str], first_input: Optional[str],
                yue2_texts: Optional[list[str]] = None) -> tuple[str, int]:
    """v2.2.1: lyric tags file and auto-save for the CLI. Returns (report, exit code)."""
    if getattr(args, "lyric_tags", None):
        try:
            with open(args.lyric_tags, "w", encoding="utf-8") as f:
                f.write("\n".join(tags) + ("\n" if tags else ""))
        except OSError as exc:
            print(f"error: cannot write {args.lyric_tags}: {exc}", file=sys.stderr)
            return report, 2
    if getattr(args, "save_files", False) and abc:
        song = song_file_stem(getattr(args, "song_name", None), first_input, default="song")
        if yue2_texts is not None:
            report, _info = autosave_outputs([abc], report, song, _cli_save_dir(args), yue2_texts=yue2_texts)
        else:
            report, _info = autosave_outputs([abc], report, song, _cli_save_dir(args))
    return report, 0


def _write_outputs(args, abc: str, report: str) -> int:
    """Write the CLI's ABC and report to -o / stdout and return the exit code."""
    try:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(abc)
    except OSError as exc:
        print(f"error: cannot write {args.output}: {exc}", file=sys.stderr)
        return 2
    if args.report:
        try:
            with open(args.report, "w", encoding="utf-8") as f:
                f.write(report)
                if not report.endswith("\n"):
                    f.write("\n")
        except OSError as exc:
            print(f"error: cannot write {args.report}: {exc}", file=sys.stderr)
            return 2
    else:
        sys.stdout.write(report if report.endswith("\n") else report + "\n")
    return 0


def _q_of(text: str) -> Optional[float]:
    """BPM from a text's Q: header, or None."""
    t = _analysis_tune(text)
    if t is None:
        return None
    _, b, assumed = parse_tempo(t.header_value("Q"))
    return None if assumed else b


def _main_stitch(args) -> int:
    """CLI --stitch: stitch two half ABC files and write the result; returns the exit code."""
    texts = []
    for path in args.stitch:
        try:
            with open(path, "r", encoding="utf-8") as f:
                texts.append(f.read())
        except OSError as exc:
            print(f"error: cannot read {path}: {exc}", file=sys.stderr)
            return 2
    ref_text = None
    pre: list[str] = []
    if args.reference:
        try:
            with open(args.reference, "r", encoding="utf-8") as f:
                ref_text = f.read()
        except OSError as exc:
            print(f"error: cannot read {args.reference}: {exc}", file=sys.stderr)
            return 2
    shared = _valid_bpm(args.shared_bpm)
    if ref_text and shared is None:
        _, rb, assumed = parse_tempo(_analysis_tune(ref_text).header_value("Q") if _analysis_tune(ref_text) else None)
        if not assumed:
            res = resolve_shared_tempo(rb, [_q_of(texts[0]), _q_of(texts[1])])
            shared = res["bpm"]
            pre.extend(res["notes"] + res["warnings"])
    if ref_text:
        h1 = texts[0]
        if shared is not None:
            h1, n1 = lock_abc_tempo(h1, shared, "half 1")
            ref_locked, nr = lock_abc_tempo(ref_text, shared, "reference")
            pre.extend(n1 + nr)
        else:
            ref_locked = ref_text
        texts[0], anotes, _ = anchor_intro(h1, ref_locked, bars_per_line=args.bars_per_line)
        pre.extend(anotes)
    try:
        abc, report = stitch_abc(
            texts[0],
            texts[1],
            overlap_s=args.split_overlap,
            min_score=args.split_min_score,
            on_mismatch=args.on_overlap_mismatch,
            bars_per_line=args.bars_per_line,
            max_duration=args.max_duration,
            vocal_to_ins=args.vocal_to_ins,
            shared_bpm=shared,
            shared_tempo_source="--shared-bpm / --reference" if shared is not None else None,
            vote_overlap=args.vote_overlap,
            reference_abc=ref_text,
            trim_noisy_tail=args.trim_noisy_tail,
            report_banner=False,
            inline_odd_meters=args.inline_odd_meters,
            drop_echo_licks=args.drop_echo_licks,
            rebar_odd_meter=args.rebar_odd_meter,
        )
        details = getattr(stitch_abc, "last_details", {})
        post: list[str] = []
        removed: list[int] = []
        if args.music_end_s:
            abc, t_lines, t_info = apply_tempo_length_check(
                abc, args.music_end_s, [("stitched ABC", _q_of(abc))], halves=True,
                drop_inserted_repeats=args.drop_inserted_repeats, bars_per_line=args.bars_per_line)
            post.extend(t_lines)
            removed = list(t_info.get("removed_bars") or [])
        ov_bars = None
        try:
            bs = abc_duration_info(abc).get("sec_per_bar")
            if bs:
                ov_bars = float(args.split_overlap) / float(bs)
            post.extend(split_shift_hint_lines(details.get("score"), ov_bars or 0.0, float(bs or 0.0),
                                               args.split_shift_s) if bs else [])
        except Exception:  # noqa: BLE001 - hint only
            pass
        body = ("\n".join(pre) + "\n\n" if pre else "") + ("\n".join(post) + "\n\n" if post else "") + report
        report = finalize_report(body, details.get("weakest_lines"), abc=abc, stitch_score=details.get("score"))
        tags = timed_tag_lines(details.get("sections") or [], abc, removed)
    except OverlapMismatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    out_abc = abc
    y_list = None
    if getattr(args, "yue2_export", False):
        print("note: --yue2-export is no longer needed (v2.3.2): the YuE2 version is always written.", file=sys.stderr)
    if (abc or "").strip():
        # v2.3.2: YuE2 export is automatic; -o keeps the normal cleaned ABC, auto-save adds _yue2.abc.
        _n, _y, report = apply_yue2_export([abc], report)
        y_list = _y
        out_abc = _n[0] if _n else abc  # v0.13.7 (item 3): own-line meter/key changes
    report = _cli_present(args, abc, report, _y if (abc or "").strip() else None)
    report, rc = _cli_extras(args, abc, report, tags, args.stitch[0], yue2_texts=y_list)
    if rc:
        return rc
    return _write_outputs(args, out_abc, report)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point: clean pass files (or stitch two halves); returns the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.stitch:
        if args.inputs:
            parser.error("--stitch takes exactly two files; do not also list PASS.abc inputs")
        return _main_stitch(args)
    if not args.inputs:
        parser.error("give one or more PASS.abc files, or --stitch HALF1.abc HALF2.abc")
    texts: list[str] = []
    for path in args.inputs:
        try:
            with open(path, "r", encoding="utf-8") as f:
                texts.append(f.read())
        except OSError as exc:
            print(f"error: cannot read {path}: {exc}", file=sys.stderr)
            return 2
    max_internal = None if args.max_internal_rest < 0 else args.max_internal_rest
    abc, report = clean_abc(
        texts,
        max_rest_bars=args.max_rest_bars,
        max_internal_rest=max_internal,
        bars_per_line=args.bars_per_line,
        near_threshold=args.near_threshold,
        drop_minority_insertions=args.drop_minority_insertions,
        drop_minority_min=args.drop_minority_min,
        structure_aware=args.structure_aware,
        phrase_vote=args.phrase_vote,
        phrase_len=args.phrase_len,
        refill_sparse=args.refill_sparse,
        copy_ins_to_vocal=args.copy_ins_to_vocal,
        vocal_to_ins=args.vocal_to_ins,
        max_duration=args.max_duration,
        trim_noisy_tail=args.trim_noisy_tail,
        reject_outliers=args.reject_outliers,
        inline_odd_meters=args.inline_odd_meters,
        drop_echo_licks=args.drop_echo_licks,
        rebar_odd_meter=args.rebar_odd_meter,
        report_banner=not args.music_end_s,
    )
    det = dict(getattr(clean_abc, "last_details", {}) or {})
    tags = list(det.get("lyric_tags") or [])
    if args.music_end_s:
        abc, t_lines, t_info = apply_tempo_length_check(
            abc, args.music_end_s, [("ABC", _q_of(abc))], halves=False,
            drop_inserted_repeats=args.drop_inserted_repeats, bars_per_line=args.bars_per_line,
            lead_dropped_bars=int(det.get("lead_collapsed") or 0))
        body = "\n".join(t_lines) + "\n\n" + report
        report = finalize_report(body, det.get("weakest_lines"), abc=abc)
        tags = timed_tag_lines(det.get("sections") or [], abc, t_info.get("removed_bars"))
    out_abc = abc
    y_list = None
    if getattr(args, "yue2_export", False):
        print("note: --yue2-export is no longer needed (v2.3.2): the YuE2 version is always written.", file=sys.stderr)
    if (abc or "").strip():
        # v2.3.2: YuE2 export is automatic; -o keeps the normal cleaned ABC, auto-save adds _yue2.abc.
        _n, _y, report = apply_yue2_export([abc], report)
        y_list = _y
        out_abc = _n[0] if _n else abc  # v0.13.7 (item 3): own-line meter/key changes
    report = _cli_present(args, abc, report, _y if (abc or "").strip() else None)
    report, rc = _cli_extras(args, abc, report, tags, args.inputs[0], yue2_texts=y_list)
    if rc:
        return rc
    return _write_outputs(args, out_abc, report)


# ---------------------------------------------------------------------------
# v2.3.2: opt-in YuE2 export (yue2_export, off by default)
# ---------------------------------------------------------------------------

YUE2_EXPORT_L = (1, 16)          # YuE2's native unit length
YUE2_BLOCK_BARS = 4             # blocks of up to 4 bars inside each section
YUE2_VOCAL_GAP_BRIDGE = 2       # a no-vocal gap of up to 2 bars inside a vocal run stays in the verse
YUE2_MIDDLE_NOVOCAL_LABEL = "solo"   # middle no-vocal run label (the user's Pride and Joy example uses "solo")

_Y2_PREFIX_RE = re.compile(r'((?:"[^"]*"|\[[A-Za-z]:[^\]]*\]|\s)*)')
_Y2_NOTE_RE = re.compile(r"(\[[^\]]*\]|[_^=]*[A-Ga-gzx])([,']*)(\d+)?(?:/(\d*))?")
_Y2_TIE_RE = re.compile(r"\s*-\s*")


class YuE2ExportError(ValueError):
    """Raised when the YuE2 export cannot convert an ABC."""
    pass


def _y2_parse_duration(num: Optional[str], den: Optional[str]) -> Fraction:
    """Parse a duration numerator/denominator pair into a Fraction of the L:1/32 unit."""
    if num is None and den is None:
        return Fraction(1)
    if den is None:
        return Fraction(int(num))
    n = int(num) if num else 1
    d = 2 ** len(den) if den and set(den) == {"/"} else (int(den) if den else 2)
    return Fraction(n, d)


def _y2_format_duration(u: Fraction) -> str:
    """Format a duration in L:1/16 units as ABC text (half-units like C/ or C3/2 are written exactly)."""
    if u == 1:
        return ""
    if u.denominator == 1:
        return str(u.numerator)
    if u.numerator == 1:
        return "/" if u.denominator == 2 else f"/{u.denominator}"
    return f"{u.numerator}/{u.denominator}"


def _y2_bar_events(bar: str, unit: Fraction) -> list:
    """Parse one bar into events: ('pre', text) quoted chords / inline fields, ('ev', prefix, dur, tie)."""
    out: list = []
    s = bar
    pos = 0
    n = len(s)
    while pos < n:
        m = _Y2_PREFIX_RE.match(s, pos)
        prefix = m.group(1)
        pos = m.end()
        if pos >= n:
            if prefix.strip():
                out.append(("pre", prefix.strip()))
            break
        nm = _Y2_NOTE_RE.match(s, pos)
        if not nm:
            raise YuE2ExportError(f"cannot read bar {bar!r} at {s[pos:pos + 12]!r}")
        dur = _y2_parse_duration(nm.group(3), nm.group(4)) * unit
        pos = nm.end()
        tie = ""
        tm = _Y2_TIE_RE.match(s, pos)
        if tm:
            tie = "-"
            pos = tm.end()
        out.append(("ev", prefix.strip() + nm.group(1) + nm.group(2), dur, tie))
    return out


def _y2_is_voice_def(line: str) -> bool:
    """True if the line is a V: voice definition."""
    return bool(re.search(r"\b(clef|name|snm|subname)=", line))


def _y2_split_document(abc_text: str) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """(header lines, [(voice, [bars...])...]).

    The header is everything up to and including the first K: line. ``V:`` lines after K: are
    standalone block lines (``V: Vocal``). Inline ``[V:...]`` tags at the start of a line also start a block.
    """
    header: list[str] = []
    blocks: list[tuple[str, list[str]]] = []
    in_header = True
    for raw in (abc_text or "").replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()
        if in_header:
            m = re.match(r"^\[V:\s*([^\]]+)\]\s*(.*)$", line)
            if not m:
                header.append(line)
                if re.match(r"^K:", line):
                    in_header = False
                continue
            in_header = False
            line = line  # fall through to body handling
        m = re.match(r"^\[V:\s*([^\]]+)\]\s*(.*)$", line)
        if m:
            blocks.append((parse_voice_id(m.group(1)), []))
            line = m.group(2)
            if not line.strip():
                continue
        elif re.match(r"^V:", line):
            if _y2_is_voice_def(line) and not re.match(r"^V:\s*\S+\s*$", line):
                header.append(line)  # stray V: definition with attributes
                continue
            blocks.append((parse_voice_id(line.split(":", 1)[1]), []))
            continue
        if not blocks:
            if not line.strip() or line.startswith("%"):
                continue
            blocks.append((DEFAULT_VOICE, []))
        if not line.strip() or line.startswith("%"):
            continue
        body = re.sub(r"\s*%.*$", "", line)
        bars = [b.strip() for b in body.split("|")]
        bars = [b for b in bars if b and not re.fullmatch(r"[\]\[:\s]*", b)]
        blocks[-1][1].extend(bars)
    return header, blocks


def _y2_extract_sections(abc_text: str) -> dict[int, str]:
    """Extract SheetSage2 % section markers keyed by 0-based bar index of the primary voice (v0.13.9, item 8)."""
    sec_map: dict[int, str] = {}
    in_header = True
    primary_voice: Optional[str] = None
    cur_voice: Optional[str] = None
    bar_idx = 0
    pending: Optional[str] = None
    for raw in (abc_text or "").replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()
        st = line.strip()
        if in_header:
            m = re.match(r"^\[V:\s*([^\]]+)\]\s*(.*)$", line)
            if not m:
                if re.match(r"^K:", line):
                    in_header = False
                continue
            in_header = False
        if st.startswith("%"):
            lab = _parse_section_comment(st[1:])
            if lab:
                pending = lab
            continue
        if not st:
            continue
        m = re.match(r"^\[V:\s*([^\]]+)\]\s*(.*)$", line)
        if m:
            cur_voice = parse_voice_id(m.group(1))
            if primary_voice is None:
                primary_voice = cur_voice
            line = m.group(2)
            if not line.strip():
                continue
        elif re.match(r"^V:", line):
            if _y2_is_voice_def(line) and not re.match(r"^V:\s*\S+\s*$", line):
                continue
            cur_voice = parse_voice_id(line.split(":", 1)[1])
            if primary_voice is None:
                primary_voice = cur_voice
            continue
        elif re.match(r"^[KM]:", st):
            continue
        if cur_voice is None:
            cur_voice = DEFAULT_VOICE
            if primary_voice is None:
                primary_voice = cur_voice
        if cur_voice != primary_voice:
            continue
        body = re.sub(r"\s*%.*$", "", line)
        bars = [b.strip() for b in body.split("|")]
        bars = [b for b in bars if b and not re.fullmatch(r"[\]\[:\s]*", b)]
        for b in bars:
            if pending is not None:
                sec_map[bar_idx] = pending
                pending = None
            zm = re.fullmatch(r"Z(\d*)", b)
            bar_idx += int(zm.group(1) or 1) if zm else 1
    return sec_map


def _y2_header(header: list[str], target_l: tuple[int, int] = (1, 16)) -> tuple[list[str], tuple[int, int]]:
    """Header with L: changed to target_l (L:1/16 normally, L:1/32 for M:6/8; other header lines kept)."""
    unit = (1, 8)
    l_str = f"L:{target_l[0]}/{target_l[1]}"
    out = []
    have_l = False
    for line in header:
        if line.startswith("L:"):
            pl = parse_length(line[2:].strip())
            if pl:
                unit = pl
            out.append(l_str)
            have_l = True
        else:
            out.append(line)
    if not have_l:
        # ABC default unit is 1/8; write the new unit before K:
        idx = next((i for i, l in enumerate(out) if l.startswith("K:")), len(out))
        out.insert(idx, l_str)
    return out, unit


def _y2_sections(vocal_active: list[bool]) -> list[tuple[str, int, int]]:
    """Sections (label, start, end) from where the vocal sings (0-based, end exclusive)."""
    n = len(vocal_active)
    if n == 0:
        return []
    segs: list[list] = []
    i = 0
    while i < n:
        a = vocal_active[i]
        j = i
        while j < n and (vocal_active[j] == a or (a and any(vocal_active[j:j + YUE2_VOCAL_GAP_BRIDGE + 1]))):
            j += 1
        segs.append([a, i, j])
        i = j
    out: list[tuple[str, int, int]] = []
    for k, (a, s, e) in enumerate(segs):
        length = e - s
        if a:
            step = 12 if length % 12 == 0 else length  # 12-bar splits only (Pride and Joy); 8-bar splits would cut 16-bar verses in half
            for p in range(s, e, step):
                out.append(("verse", p, min(e, p + step)))
        elif k == 0:
            out.append(("intro", s, e))
        elif k == len(segs) - 1:
            out.append(("outro", s, e))
        else:
            out.append((YUE2_MIDDLE_NOVOCAL_LABEL, s, e))
    return out


def _y2_fmt_line(bars: list[str]) -> str:
    """Format a list of bars as one YuE2-style line (up to four bars)."""
    out: list[str] = []
    i = 0
    while i < len(bars):
        if bars[i] == "Z":
            j = i
            while j < len(bars) and bars[j] == "Z":
                j += 1
            out.append("Z" if j - i == 1 else f"Z{j - i}")
            i = j
        else:
            out.append(bars[i])
            i += 1
    return "|".join(out) + "|"


def yue2_export_abc(
    abc_text: str,
    *,
    instrumental_output: str = "sing",
    pre_instrumental_abc: Optional[str] = None,
) -> tuple[str, dict]:
    """Rewrite a cleaned ABC in YuE2's native dialect (v2.3.2, opt-in).

    * L: becomes L:1/16; every duration is rescaled exactly (odd 1/32 lengths become
      half-units such as ``C/`` or ``C3/2``; nothing is rounded).
    * A bar that is one full-bar rest becomes ``Z``; consecutive Z bars on one line merge (Z2, Z3...).
    * No spaces between notes or around bar lines; blocks of up to 4 bars per voice inside a section.
    * Header lines and the V: definitions with name attributes are kept; block lines are standalone
      ``V: Vocal`` / ``V: Ins``.
    * Section comments ``% intro`` / ``% verse`` / ``% solo`` / ``% outro`` from where the vocal sings.
    Returns (text, info) with info: bars, bpm, sections, half_units (list of spots), changed_l (bool),
    roundtrip_ok (bool), notes.
    """
    info: dict = {"half_units": [], "notes": [], "sections": [], "bars": 0, "bpm": None, "roundtrip_ok": False}
    header, blocks = _y2_split_document(abc_text)
    if not blocks:
        info["notes"].append("no music found")
        return abc_text, info
    meter = None
    for line in header:
        if line.startswith("M:"):
            meter = parse_meter(line[2:].strip())
            break
    meter = meter or (4, 4)
    # v0.13.9 (item 8): preserve native L:1/32 for M:6/8 (24 L-units/bar) to match SheetSage2/YuE2 training format.
    target_l = (1, 32) if meter == (6, 8) else (1, 16)
    new_header, unit_t = _y2_header(header, target_l=target_l)
    unit = Fraction(unit_t[0], unit_t[1])
    scale_to_target = Fraction(target_l[1], target_l[0]) * unit  # source L units -> target L units
    info["target_l"] = f"L:{target_l[0]}/{target_l[1]}" 

    # voices in order of first appearance; merge blocks of the same voice in sequence
    order: list[str] = []
    per_voice: dict[str, list[str]] = {}
    for v, bars in blocks:
        if v not in per_voice:
            per_voice[v] = []
            order.append(v)
        per_voice[v].extend(bars)
    counts = {v: len(per_voice[v]) for v in order}
    n_bars = max(counts.values()) if counts else 0
    info["bars"] = n_bars
    if len(set(counts.values())) > 1:
        info["notes"].append("voices have different bar counts: " + ", ".join(f"{v} {c}" for v, c in counts.items()))

    full_bar_units = Fraction(meter[0], meter[1]) / unit  # bar length in source L units (L counts whole notes)
    conv: dict[str, list[str]] = {}
    orig_events: dict[str, list[list]] = {}
    for v in order:
        conv[v] = []
        orig_events[v] = []
        for bi, bar in enumerate(per_voice[v]):
            zm = re.fullmatch(r"Z(\d*)", bar.strip())
            if zm:
                # already a YuE2 multi-bar rest: expand to single full-bar rests
                for _k in range(int(zm.group(1) or 1)):
                    orig_events[v].append([("ev", "z", full_bar_units, "")])
                    conv[v].append("Z")
                continue
            evs = _y2_bar_events(bar, Fraction(1))
            orig_events[v].append(evs)
            snd = [e for e in evs if e[0] == "ev"]
            total = sum((e[2] for e in snd), Fraction(0))
            if snd and all(e[1] in ("z", "x") for e in snd) and len(snd) == 1 and not any(
                    e[0] == "pre" for e in evs) and total == full_bar_units and not snd[0][3]:
                conv[v].append("Z")
                continue
            # v0.13.10 (item 8): collapse doubled identical chords separated only by rests on rest-only bars
            # (e.g. "G"z8"G"z8 -> "G"z16 after 2/4 -> 4/4 re-barring), keeping distinct chords beat-spaced.
            if _y2_rest_only_bar(evs) and len(snd) >= 2:
                _merged_evs: list = []
                _last_q: Optional[str] = None
                _did_merge = False
                for _e in evs:
                    if _e[0] != "ev":
                        _merged_evs.append(_e)
                        continue
                    _m2 = re.match(r'^((?:"[^"]*")+)?(z|x)$', _e[1])
                    if _m2:
                        _qs = _m2.group(1) or ""
                        if _qs and _qs == _last_q and _merged_evs and _merged_evs[-1][0] == "ev":
                            _prev = _merged_evs[-1]
                            _merged_evs[-1] = ("ev", _prev[1], _prev[2] + _e[2], _prev[3])
                            _did_merge = True
                            continue
                        if _qs:
                            _last_q = _qs
                    _merged_evs.append(_e)
                if _did_merge:
                    evs = _merged_evs
                    snd = [e for e in evs if e[0] == "ev"]
            # v0.13.9 (item 8): space stacked chords on rest-only bars (e.g. "F""Bb"z12 -> "F"z6"Bb"z6)
            if _y2_rest_only_bar(evs) and len(snd) == 1:
                m_q = re.match(r'^((?:"[^"]*")+)(z|x)$', snd[0][1])
                if m_q:
                    q_list = re.findall(r'"[^"]*"', m_q.group(1))
                    dedup_q: list[str] = []
                    for _q in q_list:
                        if not dedup_q or dedup_q[-1] != _q:
                            dedup_q.append(_q)
                    if len(dedup_q) >= 2:
                        tot_u = snd[0][2] * scale_to_target
                        split_us = _split_rest_units(tot_u, len(dedup_q))
                        pre_s = "".join(e[1] for e in evs if e[0] == "pre")
                        r_ch = m_q.group(2)
                        spaced = "".join(_q + r_ch + _y2_format_duration(_u) for _q, _u in zip(dedup_q, split_us))
                        conv[v].append(pre_s + spaced)
                        continue
            parts: list[str] = []
            for e in evs:
                if e[0] == "pre":
                    parts.append(e[1])
                    continue
                u = e[2] * scale_to_target
                if u.denominator != 1:
                    info["half_units"].append((v, bi + 1, e[1] + _y2_format_duration(u)))
                parts.append(e[1] + _y2_format_duration(u) + e[3])
            conv[v].append("".join(parts))

    counts = {v: len(conv[v]) for v in order}  # after expanding Z / Zn
    n_bars = max(counts.values()) if counts else 0
    info["bars"] = n_bars
    vocal = "Vocal" if "Vocal" in per_voice else None
    if vocal is None and len(order) == 1 and order[0] == DEFAULT_VOICE:
        vocal = DEFAULT_VOICE
    # v0.13.9 (items 7 & 8): prefer carried real SheetSage2 % section markers; fall back to
    # pre_instrumental_abc vocal activity (when V: Vocal was blanked) or current V: Vocal activity.
    carried_secs = _y2_extract_sections(abc_text)
    if not carried_secs and pre_instrumental_abc:
        carried_secs = _y2_extract_sections(pre_instrumental_abc)
    if carried_secs and n_bars:
        cuts = sorted({0, n_bars} | {k for k in carried_secs.keys() if 0 <= k < n_bars})
        sections = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b <= a:
                continue
            lab = carried_secs.get(a) or ("intro" if a == 0 else "interlude")
            sections.append((lab, a, b))
        info["sections_source"] = "sheetsage2"
    else:
        if pre_instrumental_abc and vocal is not None:
            try:
                _pt = parse_tune(pre_instrumental_abc)
                _pv = _pt.voices.get(vocal) or []
                if len(_pv) == n_bars:
                    active = [not b.is_rest_only() for b in _pv]
                else:
                    active = [conv[vocal][i] != "Z" and not _y2_rest_only_bar(orig_events[vocal][i])
                              if i < len(conv[vocal]) else False for i in range(len(conv[vocal]))]
            except Exception:
                active = [conv[vocal][i] != "Z" and not _y2_rest_only_bar(orig_events[vocal][i])
                          if i < len(conv[vocal]) else False for i in range(len(conv[vocal]))]
        elif vocal is not None:
            active = [conv[vocal][i] != "Z" and not _y2_rest_only_bar(orig_events[vocal][i])
                      if i < len(conv[vocal]) else False for i in range(len(conv[vocal]))]
        else:
            active = [False] * n_bars
        sections = _y2_sections(active) if n_bars else []
        info["sections_source"] = "heuristic"

    inst_choice = str(instrumental_output or "sing").strip().lower()
    if inst_choice in ("melody as instrument", "band only", "blend melody and instrument"):
        sections = _instrumental_safe_sections(sections)
    info["sections"] = [(nm, s + 1, e) for nm, s, e in sections]

    lines = list(new_header)
    for nm, s, e in sections:
        lines.append("% " + nm)
        for k in range(s, e, YUE2_BLOCK_BARS):
            z = min(e, k + YUE2_BLOCK_BARS)
            for v in order:
                if v != DEFAULT_VOICE or len(order) > 1:
                    lines.append(f"V: {v}")
                lines.append(_y2_fmt_line(conv[v][k:z]))
    text = "\n".join(lines) + "\n"

    # tempo for the report line
    for line in header:
        if line.startswith("Q:"):
            m = re.search(r"=\s*(\d+(?:\.\d+)?)", line)
            if m:
                info["bpm"] = float(m.group(1))
            break
    info["source_l"] = f"L:{unit_t[0]}/{unit_t[1]}"
    info["roundtrip_ok"] = yue2_roundtrip_matches(abc_text, text)
    return text, info


def _y2_rest_only_bar(evs: list) -> bool:
    """True if the events of a bar are rests only."""
    snd = [e for e in evs if e[0] == "ev"]
    # v0.13.4 (item 6): a chord name over a rest ('"F#m"z16') is still a rest bar for the section
    # comments; ignore quoted chord symbols and decorations before deciding.
    return bool(snd) and all(_y2_strip_symbols(e[1]) in ("z", "x", "Z", "X") for e in snd)


def _y2_strip_symbols(tok: str) -> str:
    """Token text without quoted chord symbols / annotations and decorations (v0.13.4)."""
    t = re.sub(r'"[^"]*"', "", str(tok or ""))
    t = re.sub(r"![^!]*!|\+[^+\s]*\+", "", t)
    return t.lstrip(".~HLMOPSTuv").strip()


def _y2_events_quarters(abc_text: str) -> dict:
    """voice -> list per bar of (prefix+pitch, duration in quarter notes, tie) for comparison."""
    header, blocks = _y2_split_document(abc_text)
    unit_t = (1, 8)
    for line in header:
        if line.startswith("L:"):
            unit_t = parse_length(line[2:].strip()) or unit_t
    unit = Fraction(unit_t[0], unit_t[1])
    meter = (4, 4)
    for line in header:
        if line.startswith("M:"):
            meter = parse_meter(line[2:].strip()) or meter
    bar_q = Fraction(meter[0], meter[1]) * 4
    res: dict[str, list] = {}
    for v, bars in blocks:
        lst = res.setdefault(v, [])
        for bar in bars:
            m = re.fullmatch(r"Z(\d*)", bar.strip())
            if m:
                lst.extend([[("z", bar_q, "")]] * int(m.group(1) or 1))
                continue
            evs = []
            for e in _y2_bar_events(bar, unit * 4):
                if e[0] == "pre":
                    evs.append((e[1], Fraction(0), ""))
                else:
                    evs.append((e[1], e[2], e[3]))
            lst.append(evs)
    return res


def yue2_roundtrip_matches(original: str, exported: str) -> bool:
    """True if expanding the YuE2 export (Z rests, L:1/16 durations) gives exactly the original bars."""
    try:
        a = _y2_events_quarters(original)
        b = _y2_events_quarters(exported)
    except YuE2ExportError:
        return False
    if set(a) != set(b):
        return False
    for v in a:
        if len(a[v]) != len(b[v]):
            return False
        for x, y in zip(a[v], b[v]):
            if _y2_norm(x) != _y2_norm(y):
                return False
    return True


def _y2_norm(evs: list) -> list:
    """Normalise events for the YuE2 round-trip comparison."""
    out = []
    for p, d, t in evs:
        p2 = re.sub(r"\s+", "", p)
        if out and out[-1][0] == p2 and p2 in ("z", "x") and not out[-1][2]:
            out[-1] = (p2, out[-1][1] + d, t)
        else:
            out.append((p2, d, t))
    # v0.13.9 (item 8): if a bar is rest-only with chords, beat-spacing stacked chords ("F""Bb"z24 -> "F"z12"Bb"z12)
    # preserves total duration and chord sequence; compare those canonically.
    snd = [(p, d, t) for p, d, t in out if d > 0]
    if snd and all(_y2_strip_symbols(p) in ("z", "x") for p, _, _ in snd):
        pre = [(p, d, t) for p, d, t in out if d == 0]
        chords: list[str] = []
        tot_d = Fraction(0)
        for p, d, _ in snd:
            tot_d += d
            for q in re.findall(r'"[^"]*"', p):
                if not chords or chords[-1] != q:
                    chords.append(q)
        return pre + [("".join(chords) + "z", tot_d, "")]
    return out


def yue2_export_report_line(info: dict) -> str:
    """'YuE2 export: ABC written in YuE2 format (L:1/16, Z rests, section comments), 117 bars at 128 BPM.'"""
    bits = [f"{int(info.get('bars') or 0)} bars"]
    if info.get("bpm"):
        bits.append(f"at {float(info['bpm']):g} BPM")
    tgt_l = info.get("target_l") or "L:1/16"
    line = (f"YuE2 export: ABC written in YuE2 format ({tgt_l}, Z rests, section comments), " + " ".join(bits) + ".")
    hu = info.get("half_units") or []
    if hu:
        spots = ", ".join(f"{v} bar {b} {t}" for v, b, t in hu[:6])
        more = f" and {len(hu) - 6} more" if len(hu) > 6 else ""
        line += (f" {len(hu)} odd 1/32 length(s) written exactly as half-units (e.g. C/, C3/2), nothing rounded: "
                 f"{spots}{more}.")
    src_l = info.get("source_l")
    if src_l and src_l not in ("L:1/32", "L:1/16"):
        line += f" Source unit was {src_l}; durations rescaled to L:1/16."
    if info.get("roundtrip_ok") is False:
        line += " WARNING: expanding it back did not reproduce the original bars exactly; check the ABC."
    for n in info.get("notes") or []:
        line += f" Note: {n}."
    return line




def yue2_mode_hint(abc_text: str, mode: Optional[str] = None) -> str:
    """Plain sentence telling the user which mode to pick on YuE2 Generate Music (v0.13.4, item 12).

    Uses the cleaner's own mode when known; otherwise full when the ABC has chord names, else melody.
    """
    m = str(mode or "").strip().lower()
    if m not in ("full", "melody"):
        m = "full" if re.search(r'"[A-G][^"]*"', abc_text or "") else "melody"
    why = "it has chord names" if m == "full" else "it has the tune only, no chord names"
    return f'Set mode to "{m}" on YuE2 Generate Music: this ABC was made in {m} mode ({why}).'


# ---------------------------------------------------------------------------
# v0.13.7 (item 3): mid-song key and meter changes on their own lines
# ---------------------------------------------------------------------------

_OWN_LINE_LEAD_RE = re.compile(r"^\s*((?:\[[KM]:[^\]\n]*\]\s*)+)")
_OWN_LINE_FIELD_RE = re.compile(r"\[([KM]):([^\]\n]*)\]")
_OWN_LINE_Z_RE = re.compile(r"^\s*Z(\d*)\s*$")


def _own_line_bars(music: str) -> tuple[list, str, bool]:
    """Split a music line into bars: ([(text, n_bars)], text after the last bar line, spaced style)."""
    parts = music.split("|")
    tail = parts.pop() if parts else ""
    if tail.strip() and not tail.strip().startswith("%"):
        parts.append(tail)  # a last bar without a closing bar line
        tail = ""
    bars = []
    for p in parts:
        m = _OWN_LINE_Z_RE.match(p)
        bars.append((p, int(m.group(1) or 1) if m else 1))
    return bars, tail, " | " in music


def fields_to_own_lines(abc_text: str) -> str:
    """Move inline [M:..] / [K:..] at the start of a bar onto their own lines (v0.13.7, item 3).

    Plain SheetSage writes a mid-song meter or key change as an 'M:2/4' / 'K:Gm' line before the bar, in
    every voice. YuE2 stumbled a few bars after inline [M:2/4] switches (Rosanna), went sour after an inline
    key change (Livin' on a Prayer) and got odd notes around many inline [M:] switches (Blackbird), so the
    finished ABC (standard and YuE2 export) is written the plain-SheetSage way: the line (and each voice's
    block) is broken where the change happens and the field lines come first (M: then K:), in every voice.
    Only fields at the very start of a bar move; anything else is left exactly as it was. Lines without a
    change are not touched.
    """
    if not abc_text or ("[M:" not in abc_text and "[K:" not in abc_text):
        return abc_text
    text = abc_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    k_at = next((i for i, ln in enumerate(lines) if ln.strip().startswith("K:")), None)
    if k_at is None:
        return abc_text
    head, body = lines[:k_at + 1], lines[k_at + 1:]
    out: list[str] = []
    group: list[dict] = []
    cur_name = None
    cur_vline = None
    pending: list[str] = []

    def is_field(ln: str) -> bool:
        st = ln.strip()
        return len(st) >= 2 and st[0].isalpha() and st[1] == ":" and "|" not in st

    def flush() -> None:
        if group:
            out.extend(_own_line_group(group))
        group.clear()

    for ln in body:
        st = ln.strip()
        if not st or st.startswith("%"):
            flush()
            if cur_vline is not None:
                out.append(cur_vline)
                cur_vline = None
            out.extend(pending)
            pending = []
            out.append(ln)
            continue
        if is_field(ln):
            if st[0] == "V":
                if cur_vline is not None:  # a V: line with no music after it
                    flush()
                    out.append(cur_vline)
                    out.extend(pending)
                    pending = []
                cur_vline = ln
                cur_name = st[2:].strip().split()[0] if st[2:].strip() else ""
            else:
                pending.append(ln)
            continue
        if any(g["name"] == cur_name for g in group):
            flush()
        group.append({"name": cur_name, "vline": cur_vline, "pre": pending, "music": ln})
        cur_vline = None
        pending = []
    flush()
    if cur_vline is not None:
        out.append(cur_vline)
    out.extend(pending)
    return "\n".join(head + out)


def _own_line_group(group: list[dict]) -> list[str]:
    """Render one block group (one music line per voice) with own-line fields (fields_to_own_lines)."""
    infos = []
    splits: set[int] = set()
    for g in group:
        bars, tail, spaced = _own_line_bars(g["music"])
        slot = 0
        entries = []
        for text, cnt in bars:
            m = _OWN_LINE_LEAD_RE.match(text)
            fields = []
            if m:
                fields = _OWN_LINE_FIELD_RE.findall(m.group(1))
                text = text[m.end():]
                splits.add(slot)
            entries.append({"slot": slot, "n": cnt, "text": text, "fields": fields})
            slot += cnt
        infos.append({"g": g, "entries": entries, "tail": tail, "spaced": spaced})
    if not splits:
        res = []
        for g in group:
            if g["vline"] is not None:
                res.append(g["vline"])
            res.extend(g["pre"])
            res.append(g["music"])
        return res
    total = max((sum(e["n"] for e in inf["entries"]) for inf in infos), default=0)
    cuts = sorted({0, total} | {s for s in splits if 0 < s < total})
    segs = list(zip(cuts[:-1], cuts[1:]))
    res: list[str] = []
    multi = len(group) > 1
    for si, (a, b) in enumerate(segs):
        for inf in infos:
            g = inf["g"]
            pieces = []
            fields = []
            for e in inf["entries"]:
                lo, hi = e["slot"], e["slot"] + e["n"]
                if hi <= a or lo >= b:
                    continue
                if lo == a and e["fields"]:
                    fields = e["fields"]
                if e["n"] > 1 and _OWN_LINE_Z_RE.match(e["text"]) and (lo < a or hi > b):
                    k = min(hi, b) - max(lo, a)  # a multi-bar rest cut by a change
                    pieces.append("Z" + (str(k) if k > 1 else ""))
                else:
                    pieces.append(e["text"])
            if not pieces and not fields:
                continue
            if g["vline"] is not None:
                res.append(g["vline"])
            elif multi and g["name"]:
                res.append(f"V: {g['name']}")
            if si == 0:
                res.extend(g["pre"])
            order = [f for f in fields if f[0] == "M"] + [f for f in fields if f[0] == "K"]
            res.extend(f"{n}:{v.strip()}" for n, v in order)
            if pieces:
                if inf["spaced"]:
                    line = " | ".join(p.strip() for p in pieces) + " |"
                else:
                    line = "".join(p.lstrip() + "|" for p in pieces)
                if si == len(segs) - 1 and inf["tail"].strip():
                    line += inf["tail"]
                res.append(line)
    return res


def own_line_texts(abc_texts: list) -> list:
    """fields_to_own_lines on every ABC of a list (never fails a run: an ABC that cannot be rewritten
    is returned unchanged)."""
    out = []
    for t in abc_texts or []:
        try:
            out.append(fields_to_own_lines(t) if isinstance(t, str) else t)
        except Exception:  # noqa: BLE001
            out.append(t)
    return out


def apply_yue2_export(
    abc_texts: list[str],
    report: str,
    mode: Optional[str] = None,
    *,
    instrumental_output: str = "sing",
    pre_instrumental_abcs: Optional[list[str]] = None,
) -> tuple[list[str], list[str], str]:
    """v2.3.2 opt-in YuE2 export (v0.13.4: the mode argument adds which YuE2 mode to use to the line).

    Returns (normal cleaned ABCs, YuE2-dialect ABCs, report with one 'YuE2 export:' line per ABC
    placed under the verdict / Saved files lines near the top). The caller returns the YuE2 ABCs
    as the ABC output and passes the normal ABCs to auto-save (plus the YuE2 ones as sidecars).
    """
    normal = list(abc_texts or [])
    exported: list[str] = []
    lines: list[str] = []
    nonempty = [t for t in normal if (t or "").strip()]
    for i, t in enumerate(normal):
        if not (t or "").strip():
            exported.append(t)
            continue
        _pre_t = pre_instrumental_abcs[i] if (pre_instrumental_abcs and i < len(pre_instrumental_abcs)) else None
        try:
            y, info = yue2_export_abc(t, instrumental_output=instrumental_output, pre_instrumental_abc=_pre_t)
        except Exception as exc:  # noqa: BLE001 - never fail a run over the export
            exported.append(t)
            lines.append(f"WARNING: YuE2 export: could not convert the ABC ({exc}); abc_yue2 is the normal cleaned ABC instead.")
            continue
        if info.get("roundtrip_ok") is False:
            # v2.3.2: never hand YuE2 an ABC that does not expand back to the cleaned bars.
            exported.append(t)
            lines.append("WARNING: YuE2 export: the YuE2-format ABC did not expand back to the same bars, so "
                         "abc_yue2 is the normal cleaned ABC instead.")
            continue
        exported.append(y)
        ln = yue2_export_report_line(info)
        ln += " " + yue2_mode_hint(t, mode)
        if len(nonempty) > 1:
            ln = ln.replace("YuE2 export:", f"YuE2 export (ABC {i + 1}):", 1)
        lines.append(ln)
    # v0.13.7 (item 3): both finished ABCs carry mid-song meter/key changes on their own lines.
    normal = own_line_texts(normal)
    exported = own_line_texts(exported)
    return normal, exported, insert_top_lines(report, lines)


def insert_top_lines(report: str, new_lines: list[str]) -> str:
    """Insert lines after the leading split-skip banner, the verdict line and a 'Saved files:' line."""
    if not new_lines:
        return report
    lines = (report or "").split("\n")
    i = _leading_banner_len(lines)
    if len(lines) > i and lines[i].startswith(VERDICT_PREFIXES):
        i += 1
    if len(lines) > i and lines[i].startswith("Saved files:"):
        i += 1
    return "\n".join(lines[:i] + list(new_lines) + lines[i:])


def _cli_present(args, abc: str, report: str, yue2_list=None) -> str:
    """v2.3.2: add the plain-English top section (grade, max_duration line, settings) to a CLI report.

    Inputs: parsed args, the cleaned ABC and the library report. The CLI has no audio or pass details,
    so the grade uses only the report text (warnings) and the ABC. Never raises.
    """
    try:
        try:
            from . import report_view as _rv  # type: ignore
        except ImportError:
            import report_view as _rv  # type: ignore
        settings = "Settings: abc_cleaner v" + __version__ + " (command line)."
        return _rv.build_user_report(report, abc, None, settings_line=settings, elapsed_s=None)
    except Exception:  # noqa: BLE001 - presentation only
        return report


# ---------------------------------------------------------------------------
# v0.13.6 (items 2, 3, 4): output options applied to the finished ABC
# (rest_vocal_duplicates, collapse_stacked_chords, instrumental_output)
# ---------------------------------------------------------------------------
INSTRUMENTAL_OUTPUT_CHOICES = ("sing", "band only", "melody as instrument", "blend melody and instrument")
DEFAULT_INSTRUMENTAL_OUTPUT = "sing"
VOCAL_DUP_MIN_SIM = 0.9   # a Vocal bar this similar to the Ins bar (notes only) counts as a copy
LYRICS_EMPTY_NOTE = "Leave the lyrics box on YuE2 Generate Music empty."


def _notes_only_copy(bar: Bar) -> Bar:
    """Copy of a bar without its quoted chord names (for note-for-note comparison)."""
    nb = copy_bar(bar)
    nb.tokens = [t for t in nb.tokens if not _is_quote_token(t)]
    nb.raw = nb.render()
    return nb


def _rest_bar_keep_chords(bar: Bar) -> Bar:
    """The same bar with every note turned into rest; chord names stay where they were (same timing)."""
    if any(t.kind == "multibar_rest" for t in bar.tokens):
        return copy_bar(bar)
    nb = copy_bar(bar)
    toks: list = []
    acc = Fraction(0)
    for t in bar.tokens:
        if _is_quote_token(t):
            if acc > 0:
                toks.append(_make_rest_token(acc))
                acc = Fraction(0)
            toks.append(_copy_token(t))
        elif t.kind in ("note", "rest"):
            acc += t.duration if t.duration > 0 else Fraction(0)
        elif t.kind in ("inline_field", "field") and t.field_name == "K":
            toks.append(_copy_token(t))
    if acc > 0:
        toks.append(_make_rest_token(acc))
    nb.tokens = toks
    nb.raw = nb.render()
    return _space_stacked_chords_on_rest_bar(nb)


def _oo_strip_trailing_tie(bar: Optional[Bar]) -> Optional[Bar]:
    """Copy of a bar without a tie at its very end (the note after it is gone or different)."""
    if bar is None:
        return bar
    nb = copy_bar(bar)
    toks = list(nb.tokens)
    changed = False
    for k in range(len(toks) - 1, -1, -1):
        t = toks[k]
        if t.kind in ("ws", "barline"):
            continue
        if t.kind == "tie" or (t.kind == "other" and t.raw.strip() == "-"):
            toks[k] = None
            changed = True
            continue
        if t.kind == "note" and t.raw.rstrip().endswith("-"):
            c = _copy_token(t)
            c.raw = c.raw.rstrip()[:-1]
            toks[k] = c
            changed = True
        break
    if not changed:
        return bar
    nb.tokens = [t for t in toks if t is not None]
    nb.raw = nb.render()
    return nb


def _oo_ends_tied(bar: Optional[Bar]) -> bool:
    """True when the bar's last note is tied into the next bar."""
    if bar is None:
        return False
    for t in reversed(bar.tokens):
        if t.kind in ("ws", "barline"):
            continue
        if t.kind == "tie" or (t.kind == "other" and t.raw.strip() == "-"):
            return True
        return t.kind == "note" and t.raw.rstrip().endswith("-")
    return False


def _vocal_ins(voices: dict, names: list) -> tuple:
    """(Vocal name, Ins name) when the ABC has both official parts, else (None, None)."""
    if "Vocal" in names and "Ins" in names:
        return "Vocal", "Ins"
    return None, None


def rest_vocal_duplicate_bars(abc_text: str, bars_per_line: int = 4,
                              min_sim: float = VOCAL_DUP_MIN_SIM) -> tuple:
    """Turn Vocal bars that copy the Ins bar note for note into rests (chord names kept). (v0.13.6, item 2)

    Returns (abc, number of Vocal bars rested, Vocal still has notes).
    """
    res = {"n": 0, "vocal_left": True}

    def fn(voices, names, info):
        """Local helper: rest out the Vocal bars that duplicate the Ins bar."""
        vn, inn = _vocal_ins(voices, names)
        if vn is None:
            return []
        vb, ib = voices[vn], voices[inn]
        for i in range(min(len(vb), len(ib))):
            a, b = vb[i], ib[i]
            if not (_bar_has_notes(a) and _bar_has_notes(b)):
                continue
            if bar_similarity(_notes_only_copy(a), _notes_only_copy(b)) >= min_sim - 1e-9:
                vb[i] = _rest_bar_keep_chords(a)
                if i > 0 and _oo_ends_tied(vb[i - 1]):
                    vb[i - 1] = _oo_strip_trailing_tie(vb[i - 1])
                res["n"] += 1
                info["changed"] = True
        res["vocal_left"] = any(_bar_has_notes(x) for x in vb)
        return []

    new, _ = _rewrite_abc(abc_text, fn, bars_per_line)
    return new, res["n"], res["vocal_left"]


def _stack_positions(bar: Bar) -> bool:
    """True when the bar has two or more chord names right next to each other (no note or rest between)."""
    prev_quote = False
    for t in bar.tokens:
        if t.kind in ("ws", "barline"):
            continue
        if _is_quote_token(t):
            if prev_quote:
                return True
            prev_quote = True
        elif t.kind in ("note", "rest", "multibar_rest"):
            prev_quote = False
    return False


def collapse_stacked_chord_labels(abc_text: str, bars_per_line: int = 4) -> tuple:
    """Bars with stacked chord names ("D#m""A#m7""D#m") keep one chord name. (v0.13.6, item 3)

    Only bars that have a stack are changed. The name kept is the one used most often in that bar
    (on a tie, the first one); it goes where the bar's first chord name was. Returns (abc, bars changed).
    """
    res = {"n": 0}

    def fn(voices, names, info):
        """Local helper: collapse the chord names of every bar that has a stack."""
        for v in names:
            bars = voices.get(v, [])
            for i, b in enumerate(bars):
                if b is None or not _stack_positions(b):
                    continue
                quotes = [t for t in b.tokens if _is_quote_token(t)]
                counts: dict = {}
                for t in quotes:
                    counts[t.raw] = counts.get(t.raw, 0) + 1
                keep = max(counts, key=lambda r: (counts[r], -[q.raw for q in quotes].index(r)))
                nb = copy_bar(b)
                toks = []
                placed = False
                for t in b.tokens:
                    if _is_quote_token(t):
                        if not placed:
                            c = _copy_token(next(q for q in quotes if q.raw == keep))
                            toks.append(c)
                            placed = True
                        continue
                    toks.append(t)
                nb.tokens = toks
                nb.raw = nb.render()
                bars[i] = nb
                res["n"] += 1
                info["changed"] = True
        return []

    new, _ = _rewrite_abc(abc_text, fn, bars_per_line)
    return new, res["n"]


def apply_instrumental_output(abc_text: str, choice: str, bars_per_line: int = 4) -> tuple:
    """instrumental_output (v0.13.6, item 4). Returns (abc, info).

    "sing": unchanged. "band only": every Vocal bar becomes rests (chord names kept).
    "melody as instrument": wherever a Vocal bar has notes, those notes replace the Ins bar (same octave,
    no chord names) and the Vocal bar becomes rests (chord names kept). Ties that no longer lead
    into the same note are removed.
    """
    choice = (choice or DEFAULT_INSTRUMENTAL_OUTPUT).strip().lower()
    info_out = {"choice": choice, "moved": 0, "rested": 0, "ok": True}
    if choice not in INSTRUMENTAL_OUTPUT_CHOICES or choice == "sing":
        return abc_text, info_out

    def fn(voices, names, info):
        """Local helper: rest the Vocal part (and move its notes into Ins for 'melody as instrument')."""
        vn, inn = _vocal_ins(voices, names)
        if vn is None:
            info_out["ok"] = False
            return []
        vb, ib = voices[vn], voices[inn]
        n = max(len(vb), len(ib))
        if choice == "blend melody and instrument":
            before_v = sum(1 for b in vb if _bar_has_notes(b))
            move_vocal_notes_to_ins(
                voices, names,
                expected=info.get("expected"),
                dominant_meter=info.get("meter"),
                dominant_length=info.get("length"),
            )
            repair_invalid_ties(voices, names)
            info_out["moved"] = before_v
            info_out["rested"] = before_v
            info["changed"] = True
            return []
        moved = set()
        for i in range(n):
            a = vb[i] if i < len(vb) else None
            if a is None or not _bar_has_notes(a):
                continue
            if choice == "melody as instrument" and i < len(ib):
                nb = _notes_only_copy(a)
                nb.voice = inn
                ib[i] = nb
                moved.add(i)
            vb[i] = _rest_bar_keep_chords(a)
            info_out["rested"] += 1
            info["changed"] = True
        if moved:
            for i in range(len(ib)):
                nxt_moved = (i + 1) in moved
                if (i in moved) != nxt_moved and _oo_ends_tied(ib[i]):
                    ib[i] = _oo_strip_trailing_tie(ib[i])
        info_out["moved"] = len(moved)
        return []

    new, _ = _rewrite_abc(abc_text, fn, bars_per_line)
    return new, info_out


def apply_output_options(abc_texts: list, rest_vocal_duplicates: bool = False,
                         collapse_stacked_chords: bool = False,
                         instrumental_output: str = "sing",
                         bars_per_line: int = 4,
                         copied_ins_to_vocal: bool = False) -> tuple:
    """Apply the v0.13.6 output options to every cleaned ABC; returns (ABCs, 'Output option:' report lines).

    Order: rest_vocal_duplicates, collapse_stacked_chords, then instrumental_output. Never raises: an
    option that fails leaves that ABC as it was and says so.
    """
    out = list(abc_texts or [])
    lines: list = []
    choice = str(instrumental_output or "sing").strip().lower()
    if choice not in INSTRUMENTAL_OUTPUT_CHOICES:
        choice = DEFAULT_INSTRUMENTAL_OUTPUT
    if not (rest_vocal_duplicates or collapse_stacked_chords or choice != "sing"):
        return out, lines
    multi = len([t for t in out if (t or "").strip()]) > 1
    for k, t in enumerate(out):
        if not (t or "").strip():
            continue
        tag = f" (ABC {k + 1})" if multi else ""
        if rest_vocal_duplicates and copied_ins_to_vocal:
            lines.append(
                f"Output option{tag}: rest_vocal_duplicates was skipped because copy_ins_to_vocal just "
                "copied the instrument melody onto an empty/nearly-empty Vocal line (resting duplicates would undo it)."
            )
        elif rest_vocal_duplicates:
            try:
                t2, n, left = rest_vocal_duplicate_bars(t, bars_per_line)
                t = t2
                if n:
                    s = (f"Output option{tag}: rest_vocal_duplicates is on: {n} Vocal bar(s) that only copied the "
                         "instrument line were turned into rests (chord names kept).")
                    if not left and choice == "sing":
                        s += " The Vocal part is now all rests. " + LYRICS_EMPTY_NOTE
                else:
                    s = (f"Output option{tag}: rest_vocal_duplicates is on, but no Vocal bar copied the instrument "
                         "line, so nothing changed.")
                lines.append(s)
            except Exception as exc:  # noqa: BLE001 - never fail a run over an output option
                lines.append(f"Output option{tag}: rest_vocal_duplicates was skipped ({type(exc).__name__}: {exc}).")
        if collapse_stacked_chords:
            try:
                t2, n = collapse_stacked_chord_labels(t, bars_per_line)
                t = t2
                if n:
                    lines.append(f"Output option{tag}: collapse_stacked_chords is on: {n} bar(s) had several chord "
                                 "names stacked together; each now keeps one chord name (the one used most in "
                                 "that bar).")
                else:
                    lines.append(f"Output option{tag}: collapse_stacked_chords is on, but no bar had stacked chord "
                                 "names, so nothing changed.")
            except Exception as exc:  # noqa: BLE001
                lines.append(f"Output option{tag}: collapse_stacked_chords was skipped ({type(exc).__name__}: {exc}).")
        if choice != "sing":
            try:
                t2, inf = apply_instrumental_output(t, choice, bars_per_line)
                if not inf.get("ok"):
                    lines.append(f'Output option{tag}: instrumental_output "{choice}" needs the Vocal and Ins '
                                 "parts, and this ABC does not have both, so nothing changed.")
                else:
                    t = t2
                    if choice == "band only":
                        lines.append(f'Output option{tag}: instrumental_output is "band only": the Vocal part is '
                                     "all rests (chord names kept), for a backing track with no singing. "
                                     + LYRICS_EMPTY_NOTE)
                    elif choice == "blend melody and instrument":
                        lines.append(f'Output option{tag}: instrumental_output is "blend melody and instrument": '
                                     f"the sung melody was blended into the instrument part ({inf.get('moved', 0)} bar(s)) "
                                     "while keeping Ins turnaround riffs/fills in vocal gaps, and the Vocal part is "
                                     "all rests (chord names kept). " + LYRICS_EMPTY_NOTE)
                    else:
                        lines.append(f'Output option{tag}: instrumental_output is "melody as instrument": the sung '
                                     f"melody was moved into the instrument part in {inf.get('moved', 0)} bar(s) "
                                     "(same octave) with clean rests in vocal gaps, and the Vocal part is all rests "
                                     "(chord names kept), so an instrument plays the tune instead of a voice. "
                                     + LYRICS_EMPTY_NOTE)
            except Exception as exc:  # noqa: BLE001
                lines.append(f"Output option{tag}: instrumental_output was skipped ({type(exc).__name__}: {exc}).")
        out[k] = t
    return out, lines


if __name__ == "__main__":
    sys.exit(main())
