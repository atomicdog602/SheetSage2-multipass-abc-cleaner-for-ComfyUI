"""Plain-English presentation layer for the cleaner report (v0.13.4; v0.13.5, v0.13.6 and v0.13.7 additions).

The library (abc_cleaner.clean_abc / multipass.run_sheetsage2_multipass) builds a detailed,
technical report. build_user_report() turns it into the report the user reads in ComfyUI and
in the saved _report.txt:

    Grade line + one-line plain summary
    "Set YuE2 max_duration to at least X seconds"   (X = ceil(ABC seconds + 5))
    Join of the two halves score (split mode only), run time, settings line
    Quick facts, warnings (each with what to do or "Okay to ignore"), plain-word tips,
    "Bars worth a listen", the main body,
    "Technical details" (developer notes moved out of the way),
    "Details" (split mode: the two halves' full reports).

Nothing here changes the ABC. Every function is defensive: presentation must never fail a run.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

try:
    from . import abc_cleaner as _ac  # type: ignore
except ImportError:  # run as a plain module (tests / CLI)
    import abc_cleaner as _ac  # type: ignore

GRADES = ("Excellent", "Very good", "Good", "Acceptable", "Questionable", "Poor")
WEAK_VOTE_FRACTION = 0.4   # a bar is "weak" with 2/5 votes or fewer (scaled for other pass counts)
YUE2_MARGIN_S = 5.0

# Where the user should send a bug report if the plain-English report cannot be built.
# v0.13.5: empty on purpose (no contact for now). Set it to a link (for example a hub or issues page) and the
# failure note shows "Please report this bug to <link> ..."; while it is empty that line is left out.
BUG_REPORT_CONTACT = ""
DISPLAY_VERSION = "0.13.10"

# v0.13.6 (item 9): the length check is judged in bars OR percent of the song, whichever is kinder, so songs
# with short bars (6/8) are not punished. 2% / 2 bars is the tempo check's own "normal spread"; anything the
# tempo check calls OK (1.5% or 1 bar) is inside it, so an OK length can never pull the grade below Good.
LENGTH_LEVELS = ((1.0, 1.0, 0), (2.0, 2.0, 2), (4.0, 4.0, 4))   # (bars, percent, level); beyond -> Poor
# v0.13.6 (item 10): a song shorter than this does not need split mode; with a poor join the report says so first.
SHORT_SONG_S = 300.0
POOR_JOIN = 0.70

GRADE_WORDS = {
    "Excellent": "the passes agreed almost everywhere and the timing checks out; this should make a clean cover.",
    "Very good": "the passes agreed very well and the timing checks out; only a few spots may sound a little off.",
    "Good": "a solid result; a handful of spots may be shaky, so give the cover a listen.",
    "Acceptable": "usable, but some parts may sound wrong; listen to the spots listed below.",
    "Questionable": "parts of the song may be wrong or out of time; check the warnings before making a cover.",
    "Poor": "the ABC is probably not usable as it is; read the warnings and try the suggested fixes.",
}

# Lines that are developer notes; moved to "Technical details" (main part of the report only).
TECH_PREFIXES = (
    "SheetSage2 multi-pass (", "Offset policy:", "SheetSage2 generate_abc is greedy", "generate_abc accepted a seed",
    "End padding:", "Silence detection (50 ms RMS)", "Geometry at", "Overlap used:", "Layout:",
    "Alignment reference:", "Minority insertions:", "Cleanliness:", "Overlap:", "Best alignment:",
    "Half 1 end padding", "Recommended YuE2 max_duration", "Duration check:", "Overlap capped",
    "Half 1:", "Tempo:",
)
_DETAILS_START_RE = re.compile(r"^===\s.*(Half 1 report|\(discarded\)).*===\s*$")
_WARN_RE = re.compile(r"^\s*(?:-\s*)?(?:!\s*)?(?:WARNING|FALLBACK|ERROR)\b")
_HINT_RE = re.compile(r"^\s*(?:-\s*)?HINT\b")


def weak_vote_limit(n_passes: int) -> int:
    """Highest vote count that still counts as a weak bar: 2 of 5, 1 of 3, 1 of 4, 3 of 9.

    v0.13.4 (item 14): n_passes is the number of passes that really voted; the limit is at least 1.
    """
    n = max(1, int(n_passes or 5))
    return max(1, int(math.floor(n * WEAK_VOTE_FRACTION + 1e-9)))


def _voters_phrase(groups: list) -> str:
    """'2 or fewer of 5 voting passes agree' (one group) or a per-half version (v0.13.4)."""
    groups = [g for g in groups if g]
    if not groups:
        return "too few voting passes agree"
    uniq = list(dict.fromkeys(groups))
    if len(uniq) == 1:
        n = uniq[0]
        return f"{weak_vote_limit(n)} or fewer of {n} voting passes agree"
    parts = [f"{weak_vote_limit(n)} or fewer of {n} voting passes in half {h}" for h, n in enumerate(groups, 1)]
    return " and ".join(parts) + " agree"


def _pick_details(details: Any) -> dict:
    """Normalise the node's details (list of per-item dicts or a dict) to one dict for batch item 1."""
    if isinstance(details, list):
        details = details[0] if details else {}
    return details if isinstance(details, dict) else {}


def dedupe_tempo_warnings(warns: list) -> list:
    """Keep ONE tempo-check warning, preferring the one that states the tempo in BPM."""
    tempo = [w for w in warns if "tempo check" in w.lower() and w.startswith("WARNING")]
    if len(tempo) <= 1:
        return list(warns)
    keep = next((w for w in tempo if "BPM" in w), tempo[0])
    return [w for w in warns if w not in tempo or w == keep]


def grade_inputs(report: str, abc: str, details: Any = None, n_passes: Optional[int] = None) -> dict:
    """Collect what the grade needs: warnings, join score, tempo gap (bars), weak-bar share.

    Split runs read stitch.score / stitch.votes; normal runs (and split runs that fell back to
    normal mode, stored under "normal") read slot_votes. Missing data leaves that check out.
    """
    det = _pick_details(details)
    inner = det.get("normal") if isinstance(det.get("normal"), dict) else det
    split = bool(det.get("split"))
    join = None
    if split:
        st = det.get("stitch") or {}
        join = st.get("score")
        votes = st.get("votes")
    else:
        votes = inner.get("slot_votes")
    if split and join is None:
        # Details without a stitch score: fall back to the "stitch 0.74" in the report's first line.
        m = re.search(r"\bstitch (\d\.\d\d)\b", (report or "")[:600])
        join = float(m.group(1)) if m else None
    # v0.13.4 (item 14): weak bars are judged against the passes that really voted (after outlier
    # rejection), per half in split mode; the requested pass count is only a fallback.
    n = int(inner.get("n_passes") or n_passes or 5)
    hv = det.get("half_voters") if split else None
    halves = (det.get("stitch") or {}).get("vote_halves") if split else None
    hv = [int(x) if isinstance(x, (int, float)) and x else None for x in (hv or [])]
    tc = det.get("tempo_check") or inner.get("tempo_check") or {}
    gap = gap_s = gap_pct = song_s = None
    mismatch = bool(tc.get("mismatch"))
    padded = bool(tc.get("padded_explains"))
    if tc and tc.get("bar_s") and tc.get("diff_s") is not None:
        try:
            d = float(tc["diff_s"])
            if tc.get("abc_end_s") is not None:
                song_s = float(tc["abc_end_s"]) - d
            if padded and tc.get("residual_s") is not None:
                d = float(tc["residual_s"])  # v0.13.6 (item 5): the short bars' padding is not a length error
            gap_s = abs(d)
            gap = gap_s / float(tc["bar_s"])
            if song_s and song_s > 0:
                gap_pct = 100.0 * gap_s / song_s
        except (TypeError, ValueError, ZeroDivisionError):
            gap = gap_s = gap_pct = None
    weak = total = 0
    used_groups = {}
    for bi, v in enumerate(votes or []):
        if not isinstance(v, dict) or not v:
            continue
        # v0.13.3 fix: slot_votes can also hold an "_odd" key (a meter tuple such as (2, 4)); count only the
        # voice vote counts (whole numbers), never the extra keys.
        vals = [int(x) for k, x in v.items()
                if not str(k).startswith("_") and isinstance(x, (int, float)) and not isinstance(x, bool)]
        if not vals:
            continue
        nv = n
        h = None
        if hv and halves and bi < len(halves) and halves[bi] in (1, 2) and len(hv) >= halves[bi]:
            h = halves[bi]
            nv = hv[h - 1] or n
        if nv <= 1:
            continue  # one voting pass: there is no vote to be weak in
        used_groups[h or 0] = nv
        total += 1
        if min(vals) <= weak_vote_limit(nv):
            weak += 1
    warns = dedupe_tempo_warnings(list(_ac.collect_report_warnings(report or "")))
    if song_s is None:
        try:
            song_s = float(_ac.abc_duration_info(abc).get("seconds") or 0.0) or None
        except Exception:  # noqa: BLE001
            song_s = None
    return {"has_abc": bool((abc or "").strip()), "split": split, "join": join, "tempo_gap_bars": gap,
            "tempo_gap_s": gap_s, "tempo_gap_pct": gap_pct, "tempo_ok": bool(tc) and bool(tc.get("ok", False))
            and not mismatch and tc.get("diff_s") is not None, "padded_length": padded, "song_s": song_s,
            "tempo_mismatch": mismatch, "weak": weak, "bars": total,
            "weak_pct": (100.0 * weak / total) if total else None, "warnings": warns, "n_passes": n,
            "voters_phrase": _voters_phrase([used_groups[k] for k in sorted(used_groups)] or [n]),
            "tempo_disagree": _passes_disagree_on_tempo(report or "", det)}


def _passes_disagree_on_tempo(report: str, det: dict) -> bool:
    """True when the passes (or halves) read different tempos (v0.13.4, item 10)."""
    if "tempo/q disagreement across passes" in (report or "").lower():
        return True
    tc = det.get("tempo_check") or {}
    vals = set()
    for r in tc.get("readings") or []:
        try:
            vals.add(round(float(r[1] if isinstance(r, (list, tuple)) else r)))
        except (TypeError, ValueError, IndexError):
            pass
    return len(vals) > 1


TEMPO_CHANGE_ADVICE = (
    "What to do: cut the audio where the tempo changes and run each part through the cleaner as its own song. "
    "In Audacity: select the first part, use File > Export Audio and export only the selected audio; do the same "
    "for the second part. Then run each file on its own, with its own lyrics.")


def _shift_text(shift: Optional[str]) -> str:
    """'split_shift_s = -14.5 or +14.5' when the HINT gave a number, else a plain 'a few seconds' version."""
    if shift:
        return f"split_shift_s = -{shift} or +{shift}"
    return "split_shift_s (a few seconds either way)"


def warning_advice(w: str, tempo_change: bool = False, short_split: bool = False,
                   shift: Optional[str] = None) -> tuple[bool, str]:
    """(okay_to_ignore, plain advice) for one warning line.

    v0.13.5: tempo_change = the report has the tempo change warning; other tempo warnings then point to it
    instead of suggesting split_shift_s.
    v0.13.6: short_split = a short song (under SHORT_SONG_S) with a poor join: turning split mode off comes
    first; shift = the split_shift_s number from the HINT (item 8).
    """
    lw = w.lower()
    if "changes tempo partway" in lw:
        return False, TEMPO_CHANGE_ADVICE
    if "part of the tempo change" in lw or (tempo_change and "tempo" in lw and "bpm" in lw):
        return False, ("What to do: follow the tempo change warning above (cut the audio where the tempo changes "
                       "and run each part as its own song).")
    if "short bar padded with rest" in lw:
        return False, ("What to do: turn on inline_odd_meters (advanced settings), run it again, and keep whichever "
                       "version sounds better in the cover. This could be a false positive.")
    if "left to vote" in lw:
        return False, ("What to do: the result rests on very few passes. Follow the tip in the warning and keep "
                       "the run with the better grade.")
    if "outlier pass" in lw:
        return True, "Okay to ignore: the messy pass was left out of the vote automatically."
    if "yue2 export" in lw:
        return False, "What to do: nothing breaks; abc_yue2 simply carries the normal ABC. Use either output."
    if "possible odd meter" in lw:
        return False, ("What to do: if the cover's rhythm sounds off, turn on rebar_odd_meter or inline_odd_meters "
                       "(advanced settings) and run again. This could be a false positive.")
    if "overlap not matching" in lw:
        if short_split:
            return False, ("What to do: this song is under 5 minutes, so it does not need split mode. First choice: "
                           "turn split_mode off and run it again. Second choice: keep split mode and try "
                           f"{_shift_text(shift)} (advanced settings). Keep whichever run gets the better grade.")
        return False, ("What to do: listen around the join point in the cover. If it stumbles, move the split with "
                       f"{_shift_text(shift)} (advanced settings) or turn split mode off, and keep the better grade.")
    if "tempo" in lw:
        return False, ("What to do: listen to the end of the cover against the original. If it drifts or a part is "
                       "missing, try split_shift_s (advanced settings) or turn split mode off, and keep the better grade.")
    if "median per-bar vote agreement" in lw or "every pass looks weak" in lw:
        return False, ("What to do: the transcription is shaky overall. Listen to the cover; a cleaner audio file "
                       "(less reverb or noise) usually helps most.")
    if "reference pass" in lw:
        return False, "What to do: run it again; if it keeps happening, turn split mode off."
    if "abc duration" in lw:
        return False, "What to do: set YuE2's max_duration to the value at the top of this report."
    return False, "What to do: listen to the spot it names in the cover."


def _w_level(warns: list) -> int:
    """0 = no warnings, 2 = only 'Okay to ignore' ones, 3 = at least one that needs attention."""
    if not warns:
        return 0
    return 2 if all(warning_advice(w)[0] for w in warns) else 3


def compute_grade(gi: dict) -> tuple[str, str]:
    """Grade from grade_inputs(). The lowest-scoring check decides; returns (grade, reason)."""
    if not gi.get("has_abc"):
        return "Poor", "no ABC was produced"
    checks: list[tuple[int, str]] = []
    nw = len(gi.get("warnings") or [])
    lvl = _w_level(gi.get("warnings") or [])
    checks.append((lvl, "no warnings" if not nw else (f"{nw} warning(s), all okay to ignore" if lvl == 2
                                                      else f"{nw} warning(s) that need a look")))
    j = gi.get("join")
    if gi.get("split") and j is not None:
        j = float(j)
        lv = 0 if j >= 0.90 else 1 if j >= 0.85 else 2 if j >= 0.80 else 3 if j >= 0.70 else 4 if j >= 0.60 else 5
        checks.append((lv, f"the two halves joined with a score of {j:.2f}"))
    if gi.get("tempo_mismatch"):
        checks.append((5, "the ABC's length does not match the song at all (tempo check)"))
    else:
        g = gi.get("tempo_gap_bars")
        if g is not None:
            checks.append(length_check(gi))
    p = gi.get("weak_pct")
    if p is not None:
        lv = 0 if p <= 2 else 1 if p <= 5 else 2 if p <= 10 else 3 if p <= 15 else 4
        phrase = gi.get("voters_phrase") or (f"{weak_vote_limit(gi.get('n_passes') or 5)} or fewer of "
                                             f"{gi.get('n_passes')} voting passes agree")
        checks.append((lv, f"{p:.1f}% of bars are weak ({gi.get('weak')} of {gi.get('bars')} bars had {phrase})"))
    worst = max(checks, key=lambda c: c[0])
    return GRADES[worst[0]], worst[1]


def length_level(bars: float, pct: Optional[float]) -> int:
    """Grade level of a length gap: within 1 bar or 1% = 0; 2 bars or 2% = 2 (Good); 4 bars or 4% = 4; else 5."""
    for lim_b, lim_p, lv in LENGTH_LEVELS:
        if bars <= lim_b + 1e-9 or (pct is not None and pct <= lim_p + 1e-9):
            return lv
    return 5


def length_check(gi: dict) -> tuple[int, str]:
    """(level, reason) for the ABC-length check (v0.13.6, item 9).

    Judged in bars or percent (whichever is kinder). A gap the tempo check calls OK is never worse than Good;
    when padded short bars explain the gap, it never goes below Acceptable (the padding is not an error).
    """
    g = float(gi.get("tempo_gap_bars") or 0.0)
    p = gi.get("tempo_gap_pct")
    s = gi.get("tempo_gap_s")
    lv = length_level(g, p)
    if gi.get("tempo_ok"):
        lv = min(lv, 2)
    if gi.get("padded_length"):
        lv = min(lv, 3)
    extra = []
    if s is not None:
        extra.append(f"{s:.1f} s")
    if p is not None:
        extra.append(f"{p:.1f}%")
    detail = f" ({', '.join(extra)})" if extra else ""
    why = f"the ABC's length is {g:.1f} bar(s){detail} off the song's length"
    if gi.get("padded_length"):
        why += ", not counting the rest padding of short bars"
    return lv, why


def plain_words(grade: str, reason: str) -> str:
    """The 'In plain words' sentence; Questionable names the deciding check, not 'check the warnings' (v0.13.4)."""
    if grade == "Questionable" and reason:
        r = reason
        if "weak" in r:
            why = "many bars are weak (the passes often disagreed on them)"
        elif "joined" in r:
            why = "the two halves did not join cleanly"
        elif "length" in r or "tempo" in r:
            why = ("the ABC's length (tempo) is further off from the song's length than normal (more than 2 bars "
                   "and more than 2% of the song)")
        elif "warning" in r:
            why = "of the warnings below"
        else:
            why = r
        return (f"Parts of the song may be wrong or out of time, mainly because {why}; listen to the spots "
                "below before making a cover.")
    w = GRADE_WORDS[grade]
    return w[0].upper() + w[1:]


def retry_tips(gi: dict, grade: str, requested_passes: Optional[int]) -> list:
    """Plain tips added after the grade (v0.13.4, item 10: more than 5 passes that disagreed on tempo)."""
    tips = []
    try:
        rp = int(requested_passes or 0)
    except (TypeError, ValueError):
        rp = 0
    if rp > 5 and grade in ("Questionable", "Poor") and gi.get("tempo_disagree"):
        tips.append(f"You used {rp} passes and they did not agree on the tempo. More passes can add more "
                    "disagreement; try again with the default 5 passes and keep the better grade.")
    return tips


def rescale_listen_times(block: list, det: Any) -> list:
    """Redo 'bar N @ m:ss.s' times at the tempo the tempo check re-locked to (v0.13.4, item 8)."""
    d = _pick_details(det)
    tc = d.get("tempo_check") or (d.get("normal") or {}).get("tempo_check") or {}
    try:
        new = float(tc.get("bpm") or 0)
    except (TypeError, ValueError):
        new = 0.0
    if not block or new <= 0:
        return block
    m = re.search(r"times at Q:1/4=(\d+(?:\.\d+)?)", block[0])
    if not m:
        return block
    old = float(m.group(1))
    if abs(old - new) < 1e-6:
        return block
    ratio = old / new

    def _fix(mt):
        """Local helper: one m:ss.s time scaled to the new tempo."""
        sec = (int(mt.group(1)) * 60 + float(mt.group(2))) * ratio
        mm, ss = divmod(sec, 60.0)
        return f"@ {int(mm)}:{ss:04.1f}"

    out = [block[0].replace(m.group(0), f"times at Q:1/4={new:g}, the re-locked tempo")]
    out += [re.sub(r"@ (\d+):(\d+(?:\.\d+)?)", _fix, ln) for ln in block[1:]]
    return out


HINT_PLAIN = (
    ("drop_inserted_repeats", "Some bars look like a phrase SheetSage2 repeated by mistake, so the ABC runs longer "
     "than the song. Turning on drop_inserted_repeats (advanced settings) removes them."),
    ("stitch score", "The two halves did not join very cleanly. Moving the split point a few seconds with "
     "split_shift_s (advanced settings) may help; keep whichever run gets the better grade."),
    ("padded short bars make", "Some short bars were padded with rests to full bars, which makes the ABC run longer "
     "than the song. inline_odd_meters (advanced settings) writes them as short bars, so the length matches. YuE2 "
     "may lose its place after a meter change, so keep whichever cover sounds better."),
    ("echo", "Some instrument bars only repeat the vocal line just before them, so they would play twice. "
     "drop_echo_licks (advanced settings) turns those bars into rests."),
    ("padded with rest", "Some bars look like short bars (fewer beats) padded out with rests. inline_odd_meters "
     "(advanced settings) writes them as short bars instead."),
    ("rebar_odd_meter", "The melody seems to repeat in an odd-length cycle (for example 5 beats). rebar_odd_meter "
     "(advanced settings) can re-bar the song to fit. This could be a false positive."),
    ("key change", "A key change was kept on weak evidence; listen to that spot in the cover."),
)


_SHIFT_RE = re.compile(r"split_shift_s = \+(\d+(?:\.\d+)?) or -(\d+(?:\.\d+)?)")
_PAD_S_RE = re.compile(r"about (\d+(?:\.\d+)?) s longer than the song")


def hint_shift_value(hints: list) -> Optional[str]:
    """The split_shift_s number in the technical HINT ('14.5'), or None (v0.13.6, item 8)."""
    for h in hints or []:
        m = _SHIFT_RE.search(h or "")
        if m:
            return m.group(1)
    return None


def plain_hint(h: str, short_split: bool = False) -> str:
    """Plain-words version of a HINT line (the original stays under Technical details).

    v0.13.6 (item 8): the split_shift_s tip keeps the number from the technical HINT; (item 10) on a short
    song with a poor join, turning split mode off comes first.
    """
    lh = h.lower()
    if "stitch score" in lh:
        x = hint_shift_value([h])
        try_s = (f"Try split_shift_s = -{x} or +{x} (see the HINT in Technical details below)" if x
                 else "Try moving the split point a few seconds with split_shift_s (advanced settings)")
        if short_split:
            return ("The two halves did not join very cleanly. This song is under 5 minutes, so it does not need "
                    "split mode: first try turning split_mode off. Second choice: keep split mode and "
                    + try_s[0].lower() + try_s[1:] + ". Keep whichever run gets the better grade.")
        return ("The two halves did not join very cleanly. " + try_s
                + " to move the split point, and keep whichever run gets the better grade.")
    if "padded short bars make" in lh:
        m = _PAD_S_RE.search(h)
        if m:
            return (f"Some short bars were padded with rests to full bars, which makes the ABC about {m.group(1)} s "
                    "longer than the song. inline_odd_meters (advanced settings) writes them as short bars, so the "
                    "length matches. YuE2 may lose its place after a meter change, so keep whichever cover sounds "
                    "better.")
    for key, text in HINT_PLAIN:
        if key in lh:
            return text
    return re.sub(r"^HINT:\s*", "", h.strip())


def fmt_join(score: float) -> str:
    """'.95/1.00' (no leading zero), '1.00/1.00' for a perfect join."""
    s = f"{float(score):.2f}"
    if s.startswith("0"):
        s = s[1:]
    return f"{s}/1.00"


def max_duration_seconds(abc: str) -> Optional[int]:
    """ceil(ABC duration + 5 s), or None without a playable ABC."""
    try:
        secs = float(_ac.abc_duration_info(abc).get("seconds") or 0.0)
    except Exception:  # noqa: BLE001
        return None
    return int(math.ceil(secs + YUE2_MARGIN_S - 1e-9)) if secs > 0 else None


def format_elapsed(sec: float) -> str:
    """'45 s' or '3 min 12 s'."""
    sec = max(0.0, float(sec))
    if sec < 60:
        return f"{sec:.0f} s" if sec >= 10 else f"{sec:.1f} s"
    m, s = divmod(int(round(sec)), 60)
    return f"{m} min {s} s"


def settings_line(values: dict, defaults: dict, version: str) -> str:
    """'Settings: v0.13.7. Mode: full. Switches on: ... Values: ... (* = changed from the default)'."""
    on = [k for k, v in values.items() if isinstance(v, bool) and v]
    off_changed = [k for k, v in values.items() if isinstance(v, bool) and not v and defaults.get(k) is True]
    vals = []
    for k, v in values.items():
        if isinstance(v, bool):
            continue
        d = defaults.get(k)
        changed = d is not None and v != d
        shown = f'"{v}"' if isinstance(v, str) else f"{v:g}" if isinstance(v, float) else str(v)
        vals.append(f"{k} {shown}" + (f"* (default {d})" if changed else ""))
    on_s = ", ".join(k + ("*" if defaults.get(k) is False else "") for k in on) or "none"
    # v0.13.7 (item 2): the mode leads (it is still listed under Values too).
    mode = values.get("mode")
    mode_s = f" Mode: {mode}." if isinstance(mode, str) and mode.strip() else ""
    line = f"Settings: v{version}.{mode_s} Switches on: {on_s}."
    if off_changed:
        line += " Turned off: " + ", ".join(k + "*" for k in off_changed) + "."
    if vals:
        line += " Values: " + ", ".join(vals) + "."
    return line + " (* = changed from the default)"


def _rewrite_quick_facts(line: str) -> str:
    """Old verdict 'OK: 120 BPM, stitch 1.00, 61 bars, ABC 2:02, set max_duration 127 s' -> 'Quick facts: ...'."""
    m = re.match(r"^(OK|CHECK):\s*(.*)$", line)
    if not m:
        return line
    body = re.sub(r",?\s*set max_duration \d+ s", "", m.group(2))
    body = re.sub(r"\bstitch (\d\.\d\d)", r"join \1", body)
    body = re.sub(r"^\d+ warning\(s\) below;\s*", "", body)
    body = re.sub(r";\s*\d+ hint\(s\) below", "", body)
    return "Quick facts: " + body.strip().rstrip(".") + "."


SECTION_HELP = ("  Section letters: bars with the same letter have a similar melody (A, B, C ... in order of first "
                "appearance). A name with '?' (chorus?, verse?) is only a guess.")
LYRIC_HELP = ("  lyric_tags output: the same sections with their start times. Match your lyric section tags "
              "([verse], [chorus], [bridge] ...) to these sections when you write the lyrics for YuE2.")
PERBAR_KEY = ("  Key: votes = how many passes had this bar; agreement = how closely those passes match "
              "(1.00 = identical); conf = the LOWER of the Vocal and Ins scores, so a 5/5 bar can still show low conf "
              "when the other part is shaky.")


def _decorate_body(lines: list) -> list:
    """Add the section-label / lyric_tags explanations (first section map) and the per-bar key; rename the
    aberrations heading to 'Bars worth a listen - other flags'."""
    out = []
    sec_done = False
    for ln in lines:
        if ln.startswith("Aberrations ("):
            ln = ln.replace("Aberrations (", "Bars worth a listen - other flags (", 1)
        elif ln.startswith("Aberrations:"):
            ln = ln.replace("Aberrations:", "Bars worth a listen - other flags:", 1)
        out.append(ln)
        if not sec_done and ln.strip().startswith("Same letter = similar melody"):
            out.extend([SECTION_HELP, LYRIC_HELP])
            sec_done = True
        if ln.strip() == "Per-bar:":
            out.append(PERBAR_KEY)
    return out


def failure_note(exc: BaseException, song: Optional[str] = None) -> str:
    """The short NOTE put at the very top of the report when the plain-English layout fails."""
    import traceback
    tb = traceback.extract_tb(exc.__traceback__)
    where = f" at report_view.py line {tb[-1].lineno}" if tb else ""
    msg = str(exc).replace("\n", " ")
    return ("NOTE: The plain-English report could not be built "
            f"({type(exc).__name__}: {msg}{where}).\n"
            "Your ABC is fine and was not affected; the older technical report is shown below.\n"
            + (f"Please report this bug to {BUG_REPORT_CONTACT} and attach this report.\n"
               if (BUG_REPORT_CONTACT or "").strip() else "")
            + f"Version {DISPLAY_VERSION}, song: {song or 'unknown'}.\n")


def build_user_report(report: str, abc: str, details: Any = None, settings_line: Optional[str] = None,
                      elapsed_s: Optional[float] = None, n_passes: Optional[int] = None,
                      song: Optional[str] = None) -> str:
    """Return the user-facing report (see the module docstring). Falls back to a NOTE plus the input report."""
    try:
        return _build(report or "", abc or "", details, settings_line, elapsed_s, n_passes)
    except Exception as exc:  # noqa: BLE001 - presentation must never fail a run
        # Show that the plain layout failed (and why) instead of silently handing back the old-style report.
        return failure_note(exc, song) + (report or "")


def _build(report, abc, details, settings, elapsed_s, n_passes):
    """Worker for build_user_report(): regroups the library report into the plain layout."""
    gi = grade_inputs(report, abc, details, n_passes)
    grade, reason = compute_grade(gi)
    lines = report.split("\n")
    banner_n = _ac._leading_banner_len(lines)
    banner, rest = lines[:banner_n], lines[banner_n:]
    quick = None
    if rest and rest[0].startswith(_ac.VERDICT_PREFIXES):
        quick = _rewrite_quick_facts(rest[0])
        rest = rest[1:]
    det_i = next((i for i, l in enumerate(rest) if _DETAILS_START_RE.match(l)), None)
    main = rest if det_i is None else rest[:det_i]
    detail_part = [] if det_i is None else _decorate_body(rest[det_i:])
    weakest_block: list[str] = []
    out_main, tech, hints_raw, out_opts = [], [], [], []
    mode = None  # None | "banner" | "weakest"
    for ln in main:
        if ln.startswith("Output option"):
            out_opts.append(ln)  # v0.13.6: listed near the top
            continue
        st = ln.strip()
        if st in (_ac.BANNER_TITLE, _ac.HINTS_TITLE):
            mode = "banner"
            continue
        if mode == "banner":
            if st and set(st) == {"="}:
                mode = None
            continue
        if ln.startswith("Weakest bars (") and not weakest_block:
            weakest_block.append(ln)
            mode = "weakest"
            continue
        if mode == "weakest":
            if st:
                weakest_block.append(ln)
                continue
            mode = None
        if _WARN_RE.match(ln):
            continue  # listed once, at the top
        if _HINT_RE.match(ln):
            hints_raw.append(st[2:].strip() if st.startswith("- ") else st)
            continue
        if ln.startswith(TECH_PREFIXES):
            tech.append(ln)
            continue
        out_main.append(ln)
    while out_main and not out_main[0].strip():
        out_main.pop(0)
    out_main = _decorate_body(out_main)
    top: list[str] = list(banner)
    top.append(f"Grade: {grade}")
    top.append(f"In plain words: {plain_words(grade, reason)} Deciding check: {reason}.")
    md = max_duration_seconds(abc)
    if md:
        top.append(f"Set YuE2 max_duration to at least {md} seconds.")
    if gi.get("split") and gi.get("join") is not None:
        top.append(f"Join of the two halves score: {fmt_join(gi['join'])}  (how well the two halves matched where "
                   "they overlap; 1.00 = a perfect match)")
    if elapsed_s is not None:
        top.append(f"Run time: this run took {format_elapsed(elapsed_s)}.")
    if settings:
        top.append(settings)
    if quick:
        top.append(quick)
    top.append("Agreement = how closely the passes that contain a bar match each other note for note "
               "(1.00 = identical).")
    top.append("")
    if out_opts:
        top.append("Output options you turned on:")
        top.extend("  > " + re.sub(r"^Output option(?: (\(ABC \d+\)))?:\s*", r"\1 ", o).strip() for o in out_opts)
        top.append("")
    # v0.13.6 (items 8 and 10): the split_shift_s number, and "turn split mode off" first for a short song.
    shift = hint_shift_value(hints_raw)
    _ss = gi.get("song_s")
    _j = gi.get("join")
    short_split = bool(gi.get("split") and _ss and float(_ss) < SHORT_SONG_S and (
        (_j is not None and float(_j) < POOR_JOIN)
        or any("overlap not matching" in w.lower() for w in gi["warnings"])))
    # v0.13.5 (item 3): the tempo change warning goes to the top of the list.
    warns = sorted(gi["warnings"], key=lambda w: 0 if "changes tempo partway" in w.lower() else 1)
    _tchg = any("changes tempo partway" in w.lower() for w in warns)
    if warns:
        top.append(f"!!! WARNINGS - read these first ({len(warns)}) !!!")
        for w in warns:
            _ign, adv = warning_advice(w, _tchg, short_split=short_split, shift=shift)
            top.append(f"  ! {w}")
            top.append(f"      {adv}")
        top.append("")
    rtips = retry_tips(gi, grade, n_passes)
    if rtips:
        top.append("Tip:")
        top.extend(f"  > {t}" for t in rtips)
        top.append("")
    if hints_raw:
        top.append("Tips (optional switches that might help):")
        seen = set()
        for h in hints_raw:
            p = plain_hint(h, short_split=short_split)
            if p not in seen:
                seen.add(p)
                top.append(f"  > {p}")
        top.append("")
    if weakest_block:
        weakest_block = rescale_listen_times(weakest_block, details)
        top.append(weakest_block[0].replace("Weakest bars (", "Bars worth a listen (listen to these spots in the cover; ", 1))
        top.extend(weakest_block[1:])
        top.append("")
    body = "\n".join(top + out_main).rstrip("\n")
    if tech or hints_raw:
        body += "\n\n==== Technical details (for troubleshooting; safe to skip) ====\n" + "\n".join(tech + hints_raw)
    if detail_part:
        body += ("\n\n==== Details: each half's full report (split mode; for troubleshooting) ====\n"
                 + "\n".join(detail_part))
    return body.rstrip("\n") + "\n"
