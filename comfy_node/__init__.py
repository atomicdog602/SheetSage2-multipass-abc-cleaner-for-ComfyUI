"""ComfyUI custom-node wrapper for the SheetSage2 ABC cleaner.

v0.13.5: 2/4 vs 4/4 meter fix, tempo change and odd-meter warnings (no widget changes); see README "New in 0.13.5".
v0.13.6: three widgets appended at the END (rest_vocal_duplicates, collapse_stacked_chords, instrumental_output),
so saved workflows keep their values; see README "New in 0.13.6".
v0.13.7: no widget changes; near-empty Vocal fix, mode first on the Settings line, mid-song meter/key changes on
their own lines, real short bars kept (see README "New in 0.13.7").
v0.13.4: mode now defaults to full; see README "New in 0.13.4".
v0.13.3 (previous release: v13.2 / abc_cleaner 2.3.2): basic widgets first + show_advanced (web/js/abc_cleaner_advanced.js hides
the rest), max_duration and yue2_export widgets removed, new last output abc_yue2, plain-English report
top from report_view.py, plain tooltips.

One node (v13.2 removed the old manual SheetSage2ABCCleaner test node):

* SheetSage2MultiPassABCCleaner — runs the official AUDIO_ENCODER
  generate_abc several times on duration-preserving offset crops, then
  cleans. The `abc` output is wire-compatible with YuE2 Generate Music.

v10 (abc_cleaner 2.0.0): debug_force_overlap_fault removed; vote_overlap and
trim_noisy_tail added last.
v11 (abc_cleaner 2.1.0): reject_outlier_passes appended to both nodes;
silence_rests (on) and trim_silence (off) appended to the multi-pass node.
v12 (abc_cleaner 2.2.0): inline_odd_meters, drop_echo_licks and rebar_odd_meter
(all off) appended at the end of both nodes.
v12.2 (abc_cleaner 2.2.2): reset_to_defaults_after_run (off) appended as the
last widget of both nodes. Python cannot change widget values, so the work is
done by web/js/abc_cleaner_reset.js: the node sends "abc_cleaner.run_done" when
it finishes, and the browser resets the node's widgets once the whole prompt has
finished successfully (never after a failed or interrupted run).
v12.1 (abc_cleaner 2.2.1): save_files (on) and song_name appended to both
nodes; drop_inserted_repeats (off) and split_shift_s (0 s) appended to the
multi-pass node. New last output ``lyric_tags`` (timed section tags, one per
line); existing outputs keep their order. The cleaned ABC and the report are
saved to <ComfyUI output>/abc_cleaner/<song>_<date_time>.abc / _report.txt.
The web extension clears the report / ABC boxes when Run is clicked. The frontend toast lives in ../web/js and is
loaded through WEB_DIRECTORY in the package __init__.py.
"""

from __future__ import annotations

import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

try:
    from ..abc_cleaner import clean_abc
    from ..abc_cleaner import DEFAULT_MAX_DURATION_S
    from ..multipass import (
        DEFAULT_OFFSET_MS,
        DEFAULT_PAD_END_MS,
        MAX_PAD_END_MS,
        MAX_PASSES,
        collect_abc_texts,
        run_sheetsage2_bypass,
        run_sheetsage2_multipass,
    )
    from ..abc_cleaner import (
        DEFAULT_OVERLAP_MISMATCH,
        DEFAULT_SPLIT_MIN_SCORE,
        DEFAULT_SPLIT_OVERLAP_S,
        MAX_SPLIT_OVERLAP_S,
        MIN_SPLIT_OVERLAP_S,
        OVERLAP_MISMATCH_CHOICES,
        OverlapMismatchError,
        DEFAULT_TRIM_NOISY_TAIL,
        DEFAULT_VOTE_OVERLAP,
        DEFAULT_SILENCE_RESTS,
        DEFAULT_TRIM_SILENCE,
        DEFAULT_REJECT_OUTLIERS,
    )
    from .. import abc_cleaner as _ac
    from .. import multipass as _mp
    from .. import report_view as _rv
except ImportError:
    from abc_cleaner import clean_abc
    try:
        from abc_cleaner import DEFAULT_MAX_DURATION_S
    except ImportError:  # pragma: no cover
        DEFAULT_MAX_DURATION_S = 420
    from multipass import (  # type: ignore
        DEFAULT_OFFSET_MS,
        DEFAULT_PAD_END_MS,
        MAX_PAD_END_MS,
        MAX_PASSES,
        collect_abc_texts,
        run_sheetsage2_bypass,
        run_sheetsage2_multipass,
    )
    from abc_cleaner import (  # type: ignore
        DEFAULT_OVERLAP_MISMATCH,
        DEFAULT_SPLIT_MIN_SCORE,
        DEFAULT_SPLIT_OVERLAP_S,
        MAX_SPLIT_OVERLAP_S,
        MIN_SPLIT_OVERLAP_S,
        OVERLAP_MISMATCH_CHOICES,
        OverlapMismatchError,
        DEFAULT_TRIM_NOISY_TAIL,
        DEFAULT_VOTE_OVERLAP,
        DEFAULT_SILENCE_RESTS,
        DEFAULT_TRIM_SILENCE,
        DEFAULT_REJECT_OUTLIERS,
    )
    import abc_cleaner as _ac  # type: ignore
    import multipass as _mp  # type: ignore
    import report_view as _rv  # type: ignore


_STRING = {"multiline": True, "default": "", "dynamicPrompts": False}


def _trim_noisy_tail_input():
    """Widget spec for trim_noisy_tail (BOOLEAN, default DEFAULT_TRIM_NOISY_TAIL)."""
    return (
        "BOOLEAN",
        {
            "default": DEFAULT_TRIM_NOISY_TAIL,
            "tooltip": (
                "0.10.0. Trim a short run of chaotic / muddled / low-agreement bars at the very end "
                "of the song (never more than 8 bars or 10% of the song, and never a held final "
                "note or sparse ending). What was trimmed is listed in the report. "
                "Default off: the ending is left completely untouched."
            ),
        },
    )


def _v12_inputs():
    """0.12.0 (2.2.0) opt-in switches, appended last on both nodes (all off)."""
    return {
        "inline_odd_meters": (
            "BOOLEAN",
            {
                "default": False,
                "tooltip": (
                    "0.12.0, off by default. Write real odd bars (a 2/4 bar inside 4/4) as inline "
                    "[M:2/4] ... [M:4/4] in both voices instead of padding them with rest. When off, "
                    "the report gives a HINT naming the bars."
                ),
            },
        ),
        "drop_echo_licks": (
            "BOOLEAN",
            {
                "default": False,
                "tooltip": (
                    "0.12.0, off by default. Rest out an Ins bar that only echoes the previous bar's Vocal "
                    "lick (it would play twice after vocal_to_ins). When off, the report gives a "
                    "HINT naming the bars."
                ),
            },
        ),
        "rebar_odd_meter": (
            "BOOLEAN",
            {
                "default": False,
                "tooltip": (
                    "0.12.0, off by default. Re-bar a song whose melody repeats in an odd cycle that the "
                    "4/4 bar line does not fit (Take Five's 5 beats). When off, the report gives a "
                    "HINT with the cycle it found (only when re-barring can actually help)."
                ),
            },
        ),
    }


def _save_inputs():
    """0.12.1 (2.2.1) auto-save inputs, appended last on both nodes."""
    return {
        "save_files": (
            "BOOLEAN",
            {
                "default": True,
                "tooltip": (
                    "0.12.1, on by default. Save the cleaned ABC and the report to ComfyUI's output "
                    "folder, subfolder abc_cleaner, named after the audio file (else song_name) plus "
                    "the date and time. The report lists the saved paths."
                ),
            },
        ),
        "song_name": (
            "STRING",
            {
                "default": "",
                "multiline": False,
                "tooltip": (
                    "0.12.1, optional. Name for the saved files when the audio file name cannot be "
                    "found (the manual node has no audio, so this is its name)."
                ),
            },
        ),
    }


def _reset_input():
    """0.12.2 (2.2.2): the LAST widget of both nodes."""
    return {
        "reset_to_defaults_after_run": (
            "BOOLEAN",
            {
                "default": True,
                "tooltip": (
                    "0.12.2 (on by default since 0.13.0). After a successful run, reset this node's widget settings to "
                    "their defaults (this switch stays on; linked inputs such as audio are not touched; "
                    "nothing resets after a failed run). Done by the browser, so it needs the page "
                    "loaded with the abc_cleaner JS (restart ComfyUI and hard-refresh the page after installing)."
                ),
            },
        ),
    }


def _notify_done(reset, unique_id):
    """Tell the browser to reset this node's widgets after the prompt finishes (0.12.2)."""
    if not _safe_bool(_first(reset, True), True):
        return
    uid = unique_id[0] if isinstance(unique_id, (list, tuple)) and unique_id else unique_id
    try:
        _ac.send_run_done_event(uid)
    except Exception:  # noqa: BLE001 - never fail a run over the reset
        pass


def _v121_multi_inputs():
    """0.12.1 (2.2.1) multi-pass-only inputs (appended before save_files/song_name)."""
    return {
        "drop_inserted_repeats": (
            "BOOLEAN",
            {
                "default": False,
                "tooltip": (
                    "0.12.1, off by default. When the ABC runs more than ~2 bars longer than the music, "
                    "remove the bars flagged 'duplicated phrase ... possible insertion' (most confident "
                    "first) until it fits within ~1 bar; never removes more than the excess. Every removed "
                    "bar is listed. When off, the report gives a HINT if it would help."
                ),
            },
        ),
        "split_shift_s": (
            "FLOAT",
            {
                "default": 0.0,
                "min": -60.0,
                "max": 60.0,
                "step": 0.5,
                "tooltip": (
                    "0.12.1, split mode only. Move the split point by this many seconds (+ later, - earlier), "
                    "snapped to a bar line. 0 = the quiet-spot split. The report suggests a value when the "
                    "stitch score is below 0.80."
                ),
            },
        ),
    }


def _audio_file_name(audio, prompt=None, unique_id=None):
    """Best effort: the reference audio's file name (audio dict, else traced to a LoadAudio widget)."""
    exts = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".aiff", ".webm", ".mp4")
    if isinstance(audio, dict):
        for k in ("filename", "file", "path", "name", "audio_path", "source"):
            v = audio.get(k)
            if isinstance(v, str) and v.strip():
                return v
    try:
        uid = unique_id[0] if isinstance(unique_id, list) else unique_id
        pr = prompt[0] if isinstance(prompt, list) else prompt
        if not isinstance(pr, dict) or uid is None:
            return None
        start = (pr.get(str(uid)) or {}).get("inputs", {}).get("audio")
        todo, seen = [start], set()
        while todo and len(seen) < 12:
            link = todo.pop(0)
            if not (isinstance(link, (list, tuple)) and link):
                continue
            nid = str(link[0])
            if nid in seen:
                continue
            seen.add(nid)
            inputs = (pr.get(nid) or {}).get("inputs", {}) or {}
            for v in inputs.values():
                if isinstance(v, str) and v.lower().rstrip().endswith(exts):
                    return v
            for v in inputs.values():
                if isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[1], int):
                    todo.append(v)
    except Exception:  # noqa: BLE001 - name only
        return None
    return None


def _autosave(abc_list, report, save_files, song, yue2_texts=None):
    """Save the ABC(s) and report when save_files is on; returns the report (with the saved paths).

    v2.3.2: ``yue2_texts`` (YuE2 export on) are saved as extra ``_yue2.abc`` files.
    """
    if not save_files:
        return report
    try:
        if yue2_texts is not None:
            rep, _info = _ac.autosave_outputs(list(abc_list or []), report or "", song, yue2_texts=list(yue2_texts))
        else:
            rep, _info = _ac.autosave_outputs(list(abc_list or []), report or "", song)
        return rep
    except Exception as exc:  # noqa: BLE001 - never fail the run over a save
        return _ac.insert_saved_paths(report or "", [], None, f"{exc}")



def _reject_outliers_input():
    """Widget spec for reject_outlier_passes (BOOLEAN, default DEFAULT_REJECT_OUTLIERS)."""
    return (
        "BOOLEAN",
        {
            "default": DEFAULT_REJECT_OUTLIERS,
            "tooltip": (
                "0.11.0. Before voting, drop a pass that is far messier than the others (much lower "
                "cleanliness) or agrees far less with them. Needs 3+ passes and never drops "
                "a majority; each drop is a WARNING in the report."
            ),
        },
    )


def _silence_rests_input():
    """Widget spec for silence_rests (BOOLEAN, default on): rest out bars in leading/trailing silence."""
    return (
        "BOOLEAN",
        {
            "default": DEFAULT_SILENCE_RESTS,
            "tooltip": (
                "0.11.0. Measure loudness in 50 ms slices, find where the music starts and stops, "
                "and turn bars that lie entirely in leading/trailing silence into rests (using the "
                "locked tempo). Only true silence near the noise floor counts, so long fade-outs "
                "keep their notes. The audio is not changed."
            ),
        },
    )


def _trim_silence_input():
    """Widget spec for trim_silence (BOOLEAN, default off): crop silence from the audio instead."""
    return (
        "BOOLEAN",
        {
            "default": DEFAULT_TRIM_SILENCE,
            "tooltip": (
                "0.11.0. Cut leading/trailing silence from the audio before transcription (keeps "
                "0.25 s before and 0.5 s after the music). Default off: the audio keeps its "
                "length and silent bars become rests instead (silence_rests)."
            ),
        },
    )


def _first(value, default):
    """Unwrap a 1-element list from INPUT_IS_LIST widget values."""
    if isinstance(value, (list, tuple)):
        if not value:
            return default
        return value[0]
    return value if value is not None else default


def _safe_float(value, default, lo=None, hi=None):
    """float() with a default for shifted/garbled widget values, then clamped."""
    if isinstance(value, bool):
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    if lo is not None and v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return v


def _safe_bool(value, default=False):
    """Only a real boolean (or 'true'/'false') counts; anything else -> default."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return default


def _safe_choice(value, choices, default):
    """Lower-cased value if it is one of choices, else default (guards shifted saved-workflow values)."""
    v = str(value).strip().lower() if value is not None else ""
    return v if v in choices else default


def _safe_int(value, default):
    """int() that falls back to default on a shifted/garbled widget value."""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default



# v13.2 (2.3.2): basic widgets shown on the node; everything else is "advanced" and hidden by
# web/js/abc_cleaner_advanced.js while show_advanced is off. Keep this list in sync with the JS.
# v0.13.8 (items 7, 8, 9): slim 12-widget main node face; deep-tuning controls live in
# the optional SheetSage2CleanerAdvanced subnode (advanced_settings input).
MAIN_WIDGETS = (
    "mode",
    "passes",
    "offset_ms",
    "bypass_cleaner",
    "split_mode",
    "split_shift_s",
    "reject_outlier_passes",
    "instrumental_output",
    "save_files",
    "song_name",
    "reset_to_defaults_after_run",
)
BASIC_WIDGETS = MAIN_WIDGETS  # backward-compatible alias

ADVANCED_WIDGETS = (
    "bars_per_line",
    "pad_end_ms",
    "max_rest_bars",
    "max_internal_rest",
    "split_overlap_s",
    "split_min_score",
    "on_overlap_mismatch",
    "vote_overlap",
    "trim_noisy_tail",
    "silence_rests",
    "trim_silence",
    "drop_minority_insertions",
    "drop_minority_min",
    "structure_aware",
    "phrase_vote",
    "phrase_len",
    "refill_sparse",
    "copy_ins_to_vocal",
    "inline_odd_meters",
    "drop_echo_licks",
    "rebar_odd_meter",
    "drop_inserted_repeats",
    "rest_vocal_duplicates",
    "collapse_stacked_chords",
)

ADVANCED_TYPE = "SHEETSAGE_CLEANER_ADVANCED"



def _show_advanced_input():
    """0.13.2 show/hide switch for the advanced widgets (browser-only; Python ignores its value)."""
    return ("BOOLEAN", {"default": False, "tooltip": (
        "Show the advanced settings. Off = only the basic settings are shown. Hidden settings still keep "
        "their values, are saved with the workflow and are used when the node runs. This switch is never "
        "changed by reset_to_defaults_after_run.")})


# Plain-English tooltips (v13.2), applied over the specs in _all_inputs().
TOOLTIPS = {
    "mode": ("Which parts SheetSage2 writes down. 'full' = melody plus chord names (best for most covers, and "
             "needed by the instrumental LoRA). 'melody' = tune only, no chords, so YuE2 makes up its own "
             "harmony. Use the same mode on YuE2 Generate Music. Default full (0.13.4)."),
    "passes": ("How many times SheetSage2 listens to the song (each time shifted a tiny bit). The cleaner "
               "keeps the notes most passes agree on. 5 is a good balance; 1 = just clean one pass."),
    "bypass_cleaner": ("Skip multi-pass voting, split mode and all cleaner transforms: run one plain SheetSage2 pass and still output both standard ABC and YuE2 ABC (plus a short report). Handy for A/B comparison or fallback without rewiring. Default off."),
    "split_mode": ("Long songs: cut the song into two overlapping halves, clean each, then join them where "
                   "they match. Songs under 5:00 automatically use normal mode. The report shows how well "
                   "the halves joined."),
    "save_files": ("Save the cleaned ABC, the YuE2-format ABC (_yue2.abc) and the report to ComfyUI's output "
                   "folder, in the abc_cleaner subfolder, named after the song plus date and time."),
    "song_name": "Name for the saved files if the audio file name can't be found. Leave empty normally.",
    "reset_to_defaults_after_run": (
        "After every successful run, put ALL of this node's settings back to their defaults (including any connected "
        "ABC Cleaner Advanced Settings subnode; this switch itself stays on). Turn it off to keep your changes between runs."),
    "offset_ms": ("How far (in milliseconds) each pass is shifted from the previous one. The small shifts are "
                  "what make the passes differ so they can be compared. 0 = no extra passes."),
    "max_rest_bars": "Longest run of fully silent bars to keep in a row; longer runs are shortened. Default 1.",
    "max_internal_rest": "Longest rest allowed inside one bar (in ABC note units). -1 = off for normal in-bar rests (full bar; only trims over-full-bar junk rests so beat-4 pickups stay in place).",
    "drop_minority_insertions": ("Drop bars that only a minority of passes contain (usually a pass "
                                 "inventing extra bars). Default on."),
    "drop_minority_min": "How many passes must contain a bar to keep it. 0 = more than half (automatic).",
    "structure_aware": "Line passes up using the song's 4- and 8-bar phrases. Default on.",
    "phrase_vote": ("Where the passes disagree, take a whole 4-bar phrase from one pass instead of mixing "
                    "bars from different passes (sounds more natural). Default on."),
    "phrase_len": "Phrase length (in bars) used by phrase_vote. Default 4.",
    "refill_sparse": "Fill a weak bar that has a long gap with the notes from a fuller pass. Default on.",
    "copy_ins_to_vocal": ("If the Vocal line came out completely empty, copy the instrument melody onto it so "
                          "YuE2 has a tune to sing. A song with real vocals is left alone. Default on."),
    "bars_per_line": "How many bars per line in the ABC text (layout only). Default 4.",
    "pad_end_ms": ("Silence added to the end of the audio before SheetSage2 runs (audio cut mid-note can crash "
                   "it). Extra silent bars are trimmed afterwards. 0 = off."),
    "split_overlap_s": ("Split mode: minimum seconds the two halves share. It is raised automatically for slow "
                        "songs. Default is fine for almost everything."),
    "split_min_score": ("Split mode: how well (0-1) the halves must match where they overlap to count as a good "
                        "join. Below it, on_overlap_mismatch decides what happens."),
    "on_overlap_mismatch": ("Split mode, when the halves don't match well: best_guess = join anyway and warn; "
                            "error = stop; fallback_normal = redo the whole song in normal mode."),
    "vocal_to_ins": ("For instrumental covers: move the sung melody into the instrument part (Vocal becomes "
                     "rests). Default off."),
    "vote_overlap": ("Split mode: where the two halves disagree inside the overlap, keep the bar the full-song "
                     "reference pass agrees with. Default on (0.13.2)."),
    "trim_noisy_tail": ("Trim a short run of messy bars at the very end of the song (never a held final note "
                        "or a fade-out). Default off."),
    "silence_rests": ("Turn bars that fall in the silence before or after the music into rests. Only true "
                      "silence counts, so fade-outs are kept. The audio is not changed. Default on."),
    "trim_silence": ("Cut the silence off the start and end of the audio before transcribing (instead of "
                     "silence_rests). Default off."),
    "reject_outlier_passes": ("Leave out a pass that is far messier than the others before voting (needs 3+ "
                              "passes). Default on."),
    "inline_odd_meters": ("Write genuinely short or long bars (like a 2-beat bar in a 4-beat song) as they "
                          "are, instead of padding them with rests. Default off; the report tips you when it "
                          "might help. Since 0.13.7, short bars that all passes agree on are kept as short "
                          "bars anyway; this switch also keeps the less certain ones."),
    "drop_echo_licks": ("Rest out an instrument bar that only repeats the vocal line just before it (it would "
                        "play twice). Default off; the report tips you when it might help."),
    "rebar_odd_meter": ("Experimental — can produce unexpected results. Section-aware odd-meter re-barring: "
                        "re-bars detected odd-meter spans (like 7/4 verses) while leaving 4/4 sections (like solos) "
                        "untouched, cleaning duplicate mid-bar chords and merging adjacent rests. Default off."),
    "drop_inserted_repeats": ("When the ABC runs longer than the song, remove phrases SheetSage2 repeated by "
                              "mistake until it fits. Default off; the report tips you when it might help."),
    "split_shift_s": ("Split mode: move the split point this many seconds (+ later, - earlier). Try a few "
                      "seconds when the join score is low. 0 = automatic quiet spot."),
    # v0.13.6
    "rest_vocal_duplicates": ("Turn Vocal bars into rests where they only copy the instrument line note for note "
                              "(chord names stay). Worth a try if YuE2 gets stuck looping a part; it may or may "
                              "not help. Default off."),
    "collapse_stacked_chords": ("Where several chord names are piled up in one bar (like \"D#m\"\"A#m7\"\"D#m\"), "
                                "keep just one chord name for that bar. Worth a try if YuE2 gets stuck looping a "
                                "part; it may or may not help. Default off."),
    "instrumental_output": ("sing = normal output with a sung melody (default). "
                            "band only = Vocal becomes rests (chord names kept) for a backing track with no singing. "
                            "melody as instrument = sung melody replaces Ins with clean rests in vocal gaps (chords kept on Vocal). "
                            "blend melody and instrument = merges sung melody into Ins while keeping Ins turnaround riffs/fills "
                            "in vocal gaps (chords kept on Vocal). Leave YuE2 lyrics empty for all three instrumental choices. "
                            "Changes both the abc and abc_yue2 outputs."),
}


def _widget_defaults() -> dict:
    """Default value of every widget across the main node and advanced subnode (for the report's settings line)."""
    out = {}
    for cls in (SheetSage2CleanerAdvanced, SheetSage2MultiPassABCCleaner):
        it = cls.INPUT_TYPES()
        for grp in ("required", "optional"):
            for k, spec in (it.get(grp) or {}).items():
                if isinstance(spec, tuple) and len(spec) > 1 and isinstance(spec[1], dict) and "default" in spec[1]:
                    out[k] = spec[1]["default"]
    return out


def _move_saved_line(report: str) -> str:
    """Move the auto-save 'Saved files:' line below the grade block (just above the 'Agreement =' line)."""
    lines = (report or "").split("\n")
    idx = next((i for i, l in enumerate(lines) if l.startswith("Saved files:")), None)
    tgt = next((i for i, l in enumerate(lines) if l.startswith("Agreement = ")), None)
    if idx is None or tgt is None or idx > tgt:
        return report
    ln = lines.pop(idx)
    lines.insert(tgt - 1 if tgt > idx else tgt, ln)
    return "\n".join(lines)


_SETTINGS_SKIP = {"t0", "self", "audio_encoder", "audio", "prompt", "unique_id", "_legacy", "show_advanced", "advanced_settings"}


def _move_saved_below_note(report: str) -> str:
    """If the plain-English layout failed, the report starts with its 4-line NOTE; keep 'Saved files:' below it."""
    lines = (report or "").split("\n")
    idx = next((i for i, l in enumerate(lines[:5]) if l.startswith("Saved files:")), None)
    if idx is None:
        return report
    note_at = next((i for i, l in enumerate(lines[:5]) if l.startswith("NOTE: The plain-English report could not be built")), None)
    if note_at is None or note_at == idx:
        return report
    saved = lines.pop(idx)
    note_at = lines.index(next(l for l in lines if l.startswith("NOTE: The plain-English report could not be built")))
    lines.insert(note_at + 4, saved)
    return "\n".join(lines)


def _settings_values(loc: dict) -> dict:
    """Widget values of one run (from generate()'s locals), for the report's settings line."""
    valid = set(MAIN_WIDGETS) | set(ADVANCED_WIDGETS)
    return {k: v for k, v in loc.items() if k in valid and k not in _SETTINGS_SKIP and not k.startswith("_")
            and isinstance(v, (bool, int, float, str))}


class SheetSage2MultiPassABCCleaner:
    """Run SheetSage2 generate_abc N times on offset audio, vote, clean, and return the ABC + report.

    v13.2 (2.3.2): the basic widgets come first, then show_advanced, then every advanced widget
    (hidden in the browser by web/js/abc_cleaner_advanced.js until show_advanced is on; hidden
    widgets still keep, save and send their values). Outputs: abc, report, raw_passes, lyric_tags,
    abc_yue2. Gotcha: saved workflows map widget values by POSITION, so the reorder means an old
    workflow's node must be deleted and re-added.
    """

    @classmethod
    def _specs_with_tooltips(cls):
        """All widget specs with plain-English tooltips applied (shared by main node and advanced subnode)."""
        raw = cls._all_inputs()
        allw = {**raw["required"], **raw["optional"]}
        allw["bypass_cleaner"] = ("BOOLEAN", {"default": False})
        for name, tip in TOOLTIPS.items():
            if name in allw:
                spec = allw[name]
                opts = dict(spec[1]) if len(spec) > 1 else {}
                opts["tooltip"] = tip
                allw[name] = (spec[0], opts)
        return allw, raw["hidden"]

    @classmethod
    def INPUT_TYPES(cls):
        """v0.13.8 (items 7-9): slim 12-widget main face + optional advanced_settings subnode input."""
        allw, hidden = cls._specs_with_tooltips()
        required = {"audio_encoder": allw["audio_encoder"], "audio": allw["audio"]}
        for name in MAIN_WIDGETS:
            required[name] = allw[name]
        optional = {
            "advanced_settings": (
                ADVANCED_TYPE,
                {
                    "tooltip": (
                        "Optional: connect 'SheetSage2 ABC Cleaner (Advanced Settings)' here to override "
                        "deep-tuning defaults. Leave disconnected to use standard defaults."
                    )
                },
            ),
        }
        return {"required": required, "optional": optional, "hidden": hidden}

    @classmethod
    def _all_inputs(cls):
        """Every input with its spec (unordered source list; INPUT_TYPES orders it)."""
        return {
            "required": {
                "audio_encoder": ("AUDIO_ENCODER",),
                "audio": ("AUDIO",),
                "mode": (
                    ["melody", "full"],
                    {
                        "default": "full",
                        "tooltip": (
                            "full: melody + chord symbols (recommended for vocal and instrumental "
                            "covers; required by the ar_lora_inst_v3abc LoRA with cot = full). "
                            "melody: melody only, no chords (YuE2 invents its own harmony; long "
                            "sparse stretches can loop). This is about chords, not singing: use "
                            "vocal_to_ins for instrumental covers. Use the same mode on YuE2 Generate Music."
                        ),
                    },
                ),
                "passes": (
                    "INT",
                    {
                        "default": 5,
                        "min": 1,
                        "max": MAX_PASSES,
                        "step": 1,
                        "tooltip": "How many offset transcriptions to majority-vote (1 = cleanup only).",
                    },
                ),
                "offset_ms": (
                    "INT",
                    {
                        "default": DEFAULT_OFFSET_MS,
                        "min": 0,
                        "max": 2000,
                        "step": 10,
                        "tooltip": (
                            "Milliseconds between passes. Pass i is a duration-preserving "
                            "start-shift of i * offset_ms (silence padded at the start, the "
                            "same length trimmed from the end). Official SheetSage2 is greedy "
                            "and has no seed, so offsets are what make the passes differ. "
                            "0 skips extra passes."
                        ),
                    },
                ),
                "max_rest_bars": (
                    "INT",
                    {"default": 1, "min": 0, "max": 64, "step": 1},
                ),
                "max_internal_rest": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 128.0,
                        "step": 0.5,
                        "tooltip": "Max rest length inside a bar, in L units. -1 = half a bar.",
                    },
                ),
                "drop_minority_insertions": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Drop aligned bars present in fewer than a majority of passes "
                            "(ceil(N/2)), even if they contain notes. Default on."
                        ),
                    },
                ),
                "drop_minority_min": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 9,
                        "step": 1,
                        "tooltip": "Minimum passes that must contain a bar to keep it. 0 = ceil(N/2).",
                    },
                ),
                "structure_aware": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Prefer a 4/8-bar phrase grid when aligning offset passes.",
                    },
                ),

                "phrase_vote": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Lock mixed/low-confidence 4-bar windows to a single pass "
                            "instead of stitching bars from different passes. Default on."
                        ),
                    },
                ),
                "phrase_len": (
                    "INT",
                    {
                        "default": 4,
                        "min": 2,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Phrase window length for phrase_vote. Default 4.",
                    },
                ),
                "refill_sparse": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Refill a low-vote bar that has a long rest gap from a denser "
                            "pass. Majority-agreed rests (e.g. a chorus d8z24) are kept. Default on."
                        ),
                    },
                ),
                "copy_ins_to_vocal": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "If Vocal is entirely rest-only, copy the Ins melody onto it "
                            "so YuE2 melody mode has a vocal line. If Vocal already has "
                            "any notes (a real sung song), Vocal is left unchanged. Default on."
                        ),
                    },
                ),
            },
            "optional": {
                "bars_per_line": (
                    "INT",
                    {"default": 4, "min": 1, "max": 16, "step": 1},
                ),
                # v1.5.0: new inputs go LAST so older saved workflows shift less.
                "pad_end_ms": (
                    "INT",
                    {
                        "default": DEFAULT_PAD_END_MS,
                        "min": 0,
                        "max": MAX_PAD_END_MS,
                        "step": 100,
                        "tooltip": (
                            "Milliseconds of silence appended to the end of the audio before "
                            "SheetSage2 runs (audio cut mid-note can crash SheetSage2 Audio to ABC). "
                            "Trailing all-rest bars are trimmed to at most 1 afterwards. 0 = off."
                        ),
                    },
                ),
                # v1.6.0 split mode: new inputs go LAST so older saved workflows shift less.
                "split_mode": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Cut the song into two halves that share split_overlap_s seconds, run "
                            "the full multi-pass vote on each half, then stitch them where the "
                            "overlap agrees. Costs 2x the passes. Off = normal mode, unchanged. "
                            "0.13.10: on by default; when the music is under 5:00 (300 s) the run "
                            "automatically uses normal mode (short songs stitch poorly)."
                        ),
                    },
                ),
                "split_overlap_s": (
                    "FLOAT",
                    {
                        "default": DEFAULT_SPLIT_OVERLAP_S,
                        "min": MIN_SPLIT_OVERLAP_S,
                        "max": MAX_SPLIT_OVERLAP_S,
                        "step": 0.5,
                        "tooltip": (
                            "Minimum seconds the two halves share (split mode). 0.10.0 raises it to "
                            "2 x ceil(2 s / bar) + 6 bars at the song's tempo when that is longer "
                            "(e.g. 16 s at 120 BPM, 48 s at 40 BPM) and caps it at 25% of the song."
                        ),
                    },
                ),
                "split_min_score": (
                    "FLOAT",
                    {
                        "default": DEFAULT_SPLIT_MIN_SCORE,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": (
                            "Overlap agreement (0-1) needed to call the halves matching. "
                            "Below it, on_overlap_mismatch decides what happens."
                        ),
                    },
                ),
                "on_overlap_mismatch": (
                    list(OVERLAP_MISMATCH_CHOICES),
                    {
                        "default": DEFAULT_OVERLAP_MISMATCH,
                        "tooltip": (
                            "best_guess: join at the best-scoring bar anyway (half 2 used for the "
                            "overlap) and put a WARNING in the report. error: stop with an "
                            "'Overlap not matching' message. fallback_normal: re-run the whole "
                            "song in normal (non-split) mode."
                        ),
                    },
                ),
                # v1.7.0: append so existing widgets do not shift.
                "vocal_to_ins": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "After cleaning (and after split-mode stitching), move pitched notes "
                            "from Vocal into Ins and replace them with rests of the same duration. "
                            "Where Ins already has notes at the same rhythm, they become an ABC "
                            "chord; if the rhythms do not line up, the Vocal melody is kept for "
                            "that span. Quoted chord symbols stay on Vocal. Default off (output "
                            "unchanged). For instrumental covers; the instrumental LoRA needs "
                            "mode/cot = full."
                        ),
                    },
                ),
                # v10 (2.0.0): appended; debug_force_overlap_fault was removed.
                "vote_overlap": (
                    "BOOLEAN",
                    {
                        "default": DEFAULT_VOTE_OVERLAP,
                        "tooltip": (
                            "Split mode only. Vote bar by bar across the overlap: where half 1 and "
                            "half 2 disagree, keep the bar the full-song reference pass agrees "
                            "with. Off = half 1 before the cut, half 2 after it (0.9.0 behaviour)."
                        ),
                    },
                ),
                "trim_noisy_tail": _trim_noisy_tail_input(),
                # v11 (2.1.0): appended so existing widgets do not shift.
                "silence_rests": _silence_rests_input(),
                "trim_silence": _trim_silence_input(),
                "reject_outlier_passes": _reject_outliers_input(),
                # v12 (2.2.0): appended.
                **_v12_inputs(),
                # v12.1 (2.2.1): appended last.
                **_v121_multi_inputs(),
                **_save_inputs(),
                # v12.2 (2.2.2)
                **_reset_input(),
                # v0.13.6: appended at the END so saved workflows keep their values (advanced widgets).
                "rest_vocal_duplicates": ("BOOLEAN", {"default": False}),
                "collapse_stacked_chords": ("BOOLEAN", {"default": False}),
                "instrumental_output": (list(_ac.INSTRUMENTAL_OUTPUT_CHOICES),
                                        {"default": _ac.DEFAULT_INSTRUMENTAL_OUTPUT}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("abc", "report", "raw_passes", "lyric_tags", "abc_yue2")
    # v12.1: lyric_tags appended last; v13.2: abc_yue2 (YuE2-format copy) appended after it.
    OUTPUT_IS_LIST = (True, False, False, False, True)
    FUNCTION = "generate"
    CATEGORY = "model/conditioning/yue2"
    DESCRIPTION = (
        "Transcribe reference audio with SheetSage2 several times on slight "
        "duration-preserving offsets, majority-vote the ABC, and emit a score "
        "that wires into YuE2 Generate Music."
    )

    def generate(
        self,
        audio_encoder,
        audio,
        mode="full",
        passes=5,
        offset_ms=DEFAULT_OFFSET_MS,
        bypass_cleaner=False,
        split_mode=True,
        split_shift_s=0.0,
        reject_outlier_passes=DEFAULT_REJECT_OUTLIERS,
        instrumental_output="sing",
        save_files=True,
        song_name="",
        reset_to_defaults_after_run=True,
        advanced_settings=None,
        prompt=None,
        unique_id=None,
        **_legacy,
    ):
        """ComfyUI entry point (v0.13.8).

        Main widgets arrive directly; deep-tuning parameters arrive via optional advanced_settings dict
        (from SheetSage2CleanerAdvanced) or via **_legacy kwargs for backward-compatible Python/test calls.
        """
        import time as _time
        t0 = _time.perf_counter()
        adv = dict(SheetSage2CleanerAdvanced.DEFAULTS)
        if isinstance(advanced_settings, dict):
            for _k, _v in advanced_settings.items():
                if _k in adv:
                    adv[_k] = _v
        for _k in list(adv):
            if _k in _legacy:
                adv[_k] = _legacy[_k]
        max_rest_bars = adv["max_rest_bars"]
        max_internal_rest = adv["max_internal_rest"]
        bars_per_line = adv["bars_per_line"]
        drop_minority_insertions = adv["drop_minority_insertions"]
        drop_minority_min = adv["drop_minority_min"]
        structure_aware = adv["structure_aware"]
        phrase_vote = adv["phrase_vote"]
        phrase_len = adv["phrase_len"]
        refill_sparse = adv["refill_sparse"]
        copy_ins_to_vocal = adv["copy_ins_to_vocal"]
        pad_end_ms = adv["pad_end_ms"]
        split_overlap_s = adv["split_overlap_s"]
        split_min_score = adv["split_min_score"]
        on_overlap_mismatch = adv["on_overlap_mismatch"]
        vote_overlap = adv["vote_overlap"]
        trim_noisy_tail = adv["trim_noisy_tail"]
        silence_rests = adv["silence_rests"]
        trim_silence = adv["trim_silence"]
        inline_odd_meters = adv["inline_odd_meters"]
        drop_echo_licks = adv["drop_echo_licks"]
        rebar_odd_meter = adv["rebar_odd_meter"]
        drop_inserted_repeats = adv["drop_inserted_repeats"]
        rest_vocal_duplicates = adv["rest_vocal_duplicates"]
        collapse_stacked_chords = adv["collapse_stacked_chords"]
        # Backward-compatible Python API: vocal_to_ins=True maps to the same code path.
        vocal_to_ins = _safe_bool(_legacy.get("vocal_to_ins", False), False)
        self._settings = _settings_values(locals())
        song = _ac.song_file_stem(_audio_file_name(audio, prompt, unique_id), song_name, default="song")
        if _safe_bool(bypass_cleaner, False):
            cleaned, report, raw = run_sheetsage2_bypass(
                audio_encoder, audio, mode=mode,
                pad_end_ms=max(0, min(MAX_PAD_END_MS, _safe_int(pad_end_ms, DEFAULT_PAD_END_MS))),
            )
            normal, yue2, report = _ac.apply_yue2_export(list(cleaned or []), report or "", mode=str(mode))
            elapsed = _time.perf_counter() - t0
            report = (report.rstrip() + f"\nRun time: {elapsed:.2f} s\n") if report else f"Run time: {elapsed:.2f} s\n"
            report = _autosave(normal, report, _safe_bool(save_files, True), song, yue2_texts=yue2)
            _notify_done(reset_to_defaults_after_run, unique_id)
            return (normal, report, raw, "", yue2)
        max_int = max_internal_rest
        if max_int is None or float(max_int) < 0:
            max_int = None
        else:
            max_int = float(max_int)
        split_kw = {}
        if _safe_bool(split_mode, True):
            split_kw = dict(
                split_mode=True,
                split_overlap_s=_safe_float(
                    split_overlap_s, DEFAULT_SPLIT_OVERLAP_S, MIN_SPLIT_OVERLAP_S, MAX_SPLIT_OVERLAP_S
                ),
                split_min_score=_safe_float(split_min_score, DEFAULT_SPLIT_MIN_SCORE, 0.0, 1.0),
                on_overlap_mismatch=_safe_choice(
                    on_overlap_mismatch, OVERLAP_MISMATCH_CHOICES, DEFAULT_OVERLAP_MISMATCH
                ),
                vote_overlap=_safe_bool(vote_overlap, DEFAULT_VOTE_OVERLAP),
            )
        # v13.2 (bug fix): always pass split_shift_s, so normal mode can print its "ignored" note.
        split_kw["split_shift_s"] = _safe_float(split_shift_s, 0.0, -_ac.MAX_SPLIT_SHIFT_S, _ac.MAX_SPLIT_SHIFT_S)
        try:
            out = self._run(
                audio_encoder, audio, mode, passes, offset_ms, max_rest_bars, max_int,
                bars_per_line, drop_minority_insertions, drop_minority_min,
                structure_aware, phrase_vote, phrase_len, refill_sparse, copy_ins_to_vocal,
                0, pad_end_ms, split_kw, vocal_to_ins,
                _safe_bool(trim_noisy_tail, DEFAULT_TRIM_NOISY_TAIL),
                silence_rests=_safe_bool(silence_rests, DEFAULT_SILENCE_RESTS),
                trim_silence=_safe_bool(trim_silence, DEFAULT_TRIM_SILENCE),
                reject_outliers=_safe_bool(reject_outlier_passes, DEFAULT_REJECT_OUTLIERS),
                inline_odd_meters=_safe_bool(inline_odd_meters, False),
                drop_echo_licks=_safe_bool(drop_echo_licks, False),
                rebar_odd_meter=_safe_bool(rebar_odd_meter, False),
                drop_inserted_repeats=_safe_bool(drop_inserted_repeats, False),
                save_files=_safe_bool(save_files, True),
                song=song,
                t0=t0,
                rest_vocal_duplicates=_safe_bool(rest_vocal_duplicates, False),
                collapse_stacked_chords=_safe_bool(collapse_stacked_chords, False),
                instrumental_output=_safe_choice(instrumental_output, _ac.INSTRUMENTAL_OUTPUT_CHOICES,
                                                 _ac.DEFAULT_INSTRUMENTAL_OUTPUT),
            )
            _notify_done(reset_to_defaults_after_run, unique_id)
            return out
        except OverlapMismatchError as exc:
            # Surface a single readable line in ComfyUI instead of a deep traceback.
            raise RuntimeError(f"SheetSage2 Multi-Pass split mode: {exc}") from None

    def _run(
        self, audio_encoder, audio, mode, passes, offset_ms, max_rest_bars, max_int,
        bars_per_line, drop_minority_insertions, drop_minority_min,
        structure_aware, phrase_vote, phrase_len, refill_sparse, copy_ins_to_vocal,
        max_duration, pad_end_ms, split_kw, vocal_to_ins=False, trim_noisy_tail=False,
        silence_rests=DEFAULT_SILENCE_RESTS, trim_silence=DEFAULT_TRIM_SILENCE,
        reject_outliers=DEFAULT_REJECT_OUTLIERS,
        inline_odd_meters=False, drop_echo_licks=False, rebar_odd_meter=False,
        drop_inserted_repeats=False, save_files=False, song="song", t0=None,
        rest_vocal_duplicates=False, collapse_stacked_chords=False, instrumental_output="sing",
    ):
        """Run the library, add the YuE2 copy and the plain-English report top, auto-save, return 5 outputs.

        max_duration is passed as 0 (the old duration check is replaced by the "Set YuE2 max_duration to at
        least X seconds" line). t0 is the perf_counter start time for the run-time line.
        """
        cleaned, report, raw = run_sheetsage2_multipass(
            audio_encoder,
            audio,
            mode=mode,
            passes=int(passes),
            offset_ms=int(offset_ms),
            max_rest_bars=int(max_rest_bars),
            max_internal_rest=max_int,
            bars_per_line=int(bars_per_line),
            drop_minority_insertions=bool(drop_minority_insertions),
            drop_minority_min=int(drop_minority_min or 0),
            structure_aware=bool(structure_aware),
            phrase_vote=bool(phrase_vote),
            phrase_len=int(phrase_len or 4),
            refill_sparse=bool(refill_sparse),
            copy_ins_to_vocal=bool(copy_ins_to_vocal),
            vocal_to_ins=_safe_bool(vocal_to_ins, False),
            max_duration=_safe_int(max_duration, DEFAULT_MAX_DURATION_S),
            pad_end_ms=max(0, min(MAX_PAD_END_MS, _safe_int(pad_end_ms, DEFAULT_PAD_END_MS))),
            trim_noisy_tail=bool(trim_noisy_tail),
            silence_rests=bool(silence_rests),
            trim_silence=bool(trim_silence),
            reject_outliers=bool(reject_outliers),
            inline_odd_meters=bool(inline_odd_meters),
            drop_echo_licks=bool(drop_echo_licks),
            rebar_odd_meter=bool(rebar_odd_meter),
            drop_inserted_repeats=bool(drop_inserted_repeats),
            **split_kw,
        )
        src = _mp.run_sheetsage2_split if split_kw.get("split_mode") else run_sheetsage2_multipass
        dets = getattr(src, "last_details", None) or []
        tag_blocks = ["\n".join(d.get("lyric_tags") or []) for d in dets if isinstance(d, dict)]
        tags = "\n\n".join(t for t in tag_blocks if t)
        # v0.13.6 (items 2-4): output options on the finished ABC, before the YuE2 copy is made (so both
        # the abc and abc_yue2 outputs get them).
        _copied_ins = any(
            bool(d.get("copied_ins_to_vocal") or (d.get("normal") or {}).get("copied_ins_to_vocal"))
            for d in dets if isinstance(d, dict)
        )
        _pre_opt_cleaned = list(cleaned or [])
        cleaned, _opt_lines = _ac.apply_output_options(
            _pre_opt_cleaned, rest_vocal_duplicates=bool(rest_vocal_duplicates),
            collapse_stacked_chords=bool(collapse_stacked_chords), instrumental_output=instrumental_output,
            bars_per_line=int(bars_per_line), copied_ins_to_vocal=_copied_ins)
        if _opt_lines:
            report = _ac.insert_top_lines(report or "", _opt_lines)
        normal, yue2, report = _ac.apply_yue2_export(
            list(cleaned or []), report or "", mode=str(mode),
            instrumental_output=str(instrumental_output or _ac.DEFAULT_INSTRUMENTAL_OUTPUT),
            pre_instrumental_abcs=_pre_opt_cleaned if str(instrumental_output or "sing").strip().lower() != "sing" else None,
        )
        import time as _time
        elapsed = (_time.perf_counter() - t0) if t0 is not None else None
        settings = getattr(self, "_settings", None)
        sline = _rv.settings_line(settings, _widget_defaults(), _ac.__version__) if settings else None
        report = _rv.build_user_report(report, normal[0] if normal else "", dets, settings_line=sline,
                                       elapsed_s=elapsed, n_passes=len(_mp.pass_offsets_ms(int(passes), int(offset_ms))),
                                       song=song)
        report = _autosave(normal, report, bool(save_files), song, yue2_texts=yue2)
        report = _move_saved_line(report)
        report = _move_saved_below_note(report)
        return (normal, report, raw, tags, yue2)


class SheetSage2CleanerAdvanced:
    """Optional advanced settings subnode for SheetSage2MultiPassABCCleaner (v0.13.8, item 9).

    Holds the ~23 rarely-touched deep-tuning parameters. Leave disconnected on the main node to use
    all standard defaults seamlessly, or wire advanced_settings into the main node to override.
    """

    DEFAULTS = {
        "bars_per_line": 4,
        "pad_end_ms": DEFAULT_PAD_END_MS,
        "max_rest_bars": 1,
        "max_internal_rest": -1.0,
        "split_overlap_s": DEFAULT_SPLIT_OVERLAP_S,
        "split_min_score": DEFAULT_SPLIT_MIN_SCORE,
        "on_overlap_mismatch": DEFAULT_OVERLAP_MISMATCH,
        "vote_overlap": DEFAULT_VOTE_OVERLAP,
        "trim_noisy_tail": DEFAULT_TRIM_NOISY_TAIL,
        "silence_rests": DEFAULT_SILENCE_RESTS,
        "trim_silence": DEFAULT_TRIM_SILENCE,
        "drop_minority_insertions": True,
        "drop_minority_min": 0,
        "structure_aware": True,
        "phrase_vote": True,
        "phrase_len": 4,
        "refill_sparse": True,
        "copy_ins_to_vocal": False,
        "inline_odd_meters": False,
        "drop_echo_licks": False,
        "rebar_odd_meter": False,
        "drop_inserted_repeats": False,
        "rest_vocal_duplicates": False,
        "collapse_stacked_chords": False,
    }

    @classmethod
    def INPUT_TYPES(cls):
        allw, _hidden = SheetSage2MultiPassABCCleaner._specs_with_tooltips()
        required = {}
        for name in ADVANCED_WIDGETS:
            required[name] = allw[name]
        return {"required": required}

    RETURN_TYPES = (ADVANCED_TYPE,)
    RETURN_NAMES = ("advanced_settings",)
    FUNCTION = "build"
    CATEGORY = "model/conditioning/yue2"
    DESCRIPTION = (
        "Optional deep-tuning settings for SheetSage2 Song to ABC (cleaned, multi-pass). "
        "Wire advanced_settings into the main node only when you need to override defaults."
    )

    def build(self, **kwargs):
        out = dict(self.DEFAULTS)
        for k in out:
            if k in kwargs:
                out[k] = kwargs[k]
        return (out,)


NODE_CLASS_MAPPINGS = {
    "SheetSage2MultiPassABCCleaner": SheetSage2MultiPassABCCleaner,
    "SheetSage2CleanerAdvanced": SheetSage2CleanerAdvanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SheetSage2MultiPassABCCleaner": "SheetSage2 Song to ABC (cleaned, multi-pass)",
    "SheetSage2CleanerAdvanced": "ABC Cleaner Advanced Settings",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "SheetSage2MultiPassABCCleaner",
    "SheetSage2CleanerAdvanced",
]
