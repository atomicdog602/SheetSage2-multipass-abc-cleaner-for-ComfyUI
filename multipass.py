"""Multi-pass SheetSage2 transcription helpers (no ComfyUI / torch required).

SheetSage2's official generate_abc is grammar-constrained greedy argmax: the
same waveform always yields the same ABC. Diversity comes from shifting the
audio slightly before each pass, then majority-voting with clean_abc.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Optional

try:  # inside the ComfyUI package (custom_nodes/abc_cleaner)
    from . import abc_cleaner as _ac  # type: ignore
except ImportError:  # run from the folder itself (tests, CLI)
    import abc_cleaner as _ac  # type: ignore

    if not hasattr(_ac, "split_geometry"):  # pragma: no cover - "abc_cleaner" is the package
        from abc_cleaner import abc_cleaner as _ac  # type: ignore

clean_abc = _ac.clean_abc
DEFAULT_MAX_DURATION_S = _ac.DEFAULT_MAX_DURATION_S
DEFAULT_OVERLAP_MISMATCH = _ac.DEFAULT_OVERLAP_MISMATCH
DEFAULT_SPLIT_MIN_SCORE = _ac.DEFAULT_SPLIT_MIN_SCORE
DEFAULT_SPLIT_OVERLAP_S = _ac.DEFAULT_SPLIT_OVERLAP_S
DEFAULT_TRIM_NOISY_TAIL = _ac.DEFAULT_TRIM_NOISY_TAIL
DEFAULT_VOTE_OVERLAP = _ac.DEFAULT_VOTE_OVERLAP
DEFAULT_SILENCE_RESTS = _ac.DEFAULT_SILENCE_RESTS
DEFAULT_TRIM_SILENCE = _ac.DEFAULT_TRIM_SILENCE
DEFAULT_REJECT_OUTLIERS = _ac.DEFAULT_REJECT_OUTLIERS
# Audio kept around the music when trim_silence is on (seconds).
TRIM_KEEP_LEAD_S = 0.25
TRIM_KEEP_TAIL_S = 0.5
MAX_SPLIT_OVERLAP_S = _ac.MAX_SPLIT_OVERLAP_S
MIN_SPLIT_OVERLAP_S = _ac.MIN_SPLIT_OVERLAP_S
MIN_SPLIT_TOTAL_S = _ac.MIN_SPLIT_TOTAL_S
OverlapMismatchError = _ac.OverlapMismatchError
format_mmss = _ac.format_mmss
normalize_overlap_mismatch = _ac.normalize_overlap_mismatch
plan_split = _ac.plan_split
plan_split_bpm = _ac.plan_split_bpm
stitch_abc = _ac.stitch_abc

# Quiet-spot search: look this share of the song either side of the middle.
QUIET_SEARCH_FRACTION = 0.10
# A boundary only counts as quiet if its energy is below this share of the
# median boundary energy in the search window; otherwise the middle is used.
QUIET_RATIO = 0.6

# Default gap between duration-preserving start-shifts, in milliseconds.
DEFAULT_OFFSET_MS = 120
MAX_PASSES = 9
# Silence appended to the end of the audio before transcription (v1.5.0).
DEFAULT_PAD_END_MS = 2000
MAX_PAD_END_MS = 10000


def pass_offsets_ms(n_passes: int, offset_ms: int) -> list[int]:
    """Offsets used for each unique pass: 0, step, 2*step, ...

    Duplicate offsets (e.g. offset_ms=0) are collapsed so a deterministic
    model is not invoked twice on identical audio.
    """
    n = max(1, int(n_passes))
    step = int(offset_ms)
    unique: list[int] = []
    seen: set[int] = set()
    for i in range(n):
        off = i * step
        if off not in seen:
            seen.add(off)
            unique.append(off)
    return unique


def _is_torch_tensor(obj: Any) -> bool:
    """True for a torch.Tensor (duck-typed; torch is never imported here)."""
    return type(obj).__module__.startswith("torch") and hasattr(obj, "new_zeros")


def shift_waveform(waveform: Any, sample_rate: int, offset_ms: int) -> Any:
    """Duration-preserving start-shift of a [..., T] waveform.

    Positive offset_ms prepends silence and trims the same number of samples
    from the end. Negative offset_ms trims the start and pads the end. The
    time axis length is unchanged so SheetSage2's duration-based ABC rebuild
    stays comparable across passes, and the cleaner can still align bars
    (leading/trailing rest artifacts are dropped as minority insertions).

    Passing offset_ms=0 returns the input object unchanged.
    """
    if waveform is None:
        raise ValueError("waveform is required")
    n = int(round(abs(int(offset_ms)) * float(sample_rate) / 1000.0))
    t = int(waveform.shape[-1])
    if n <= 0 or t <= 0:
        return waveform
    # Leave at least one sample of the original audio.
    n = min(n, t - 1)
    if n <= 0:
        return waveform

    if _is_torch_tensor(waveform):
        pad = waveform.new_zeros(*waveform.shape[:-1], n)
        if offset_ms > 0:
            return _torch_cat(pad, waveform[..., :-n])
        return _torch_cat(waveform[..., n:], pad)

    import numpy as np

    arr = np.asarray(waveform)
    zeros = np.zeros(arr.shape[:-1] + (n,), dtype=arr.dtype)
    if offset_ms > 0:
        out = np.concatenate([zeros, arr[..., :-n]], axis=-1)
    else:
        out = np.concatenate([arr[..., n:], zeros], axis=-1)
    # Preserve a torch-free array-like that still has .shape / slicing.
    return out


def pad_end_silence(waveform: Any, sample_rate: int, pad_ms: int) -> Any:
    """Append ``pad_ms`` of silence to the end of a [..., T] waveform.

    Audio that stops mid-note can crash SheetSage2AudioToABC, so the
    multi-pass node pads the tail before any pass. The pad matches the
    input's leading dims (batch, channels), dtype and device. pad_ms <= 0
    returns the input unchanged. Offset crops are applied afterwards and
    trim from the end, so they eat into this padding rather than the music.
    """
    if waveform is None:
        raise ValueError("waveform is required")
    n = int(round(max(0, int(pad_ms)) * float(sample_rate) / 1000.0))
    if n <= 0:
        return waveform
    if _is_torch_tensor(waveform):
        pad = waveform.new_zeros(*waveform.shape[:-1], n)
        return _torch_cat(waveform, pad)
    import numpy as np

    arr = np.asarray(waveform)
    zeros = np.zeros(arr.shape[:-1] + (n,), dtype=arr.dtype)
    return np.concatenate([arr, zeros], axis=-1)


def _torch_cat(a, b):
    """Concatenate two waveforms on the last (time) axis; torch.cat for tensors, numpy otherwise."""
    import torch

    return torch.cat([a, b], dim=-1)


def normalize_abc_list(result: Any) -> list[str]:
    """Coerce generate_abc's return value to a list of ABC strings.

    Official SheetSage2AudioEncoder.generate_abc returns list[str], one
    string per batch item. Some wrappers may return a bare string.
    """
    if result is None:
        return []
    if isinstance(result, str):
        return [result] if result.strip() else []
    if isinstance(result, (list, tuple)):
        out: list[str] = []
        for item in result:
            if item is None:
                continue
            if isinstance(item, str):
                if item.strip():
                    out.append(item)
            elif isinstance(item, (list, tuple)):
                out.extend(normalize_abc_list(item))
            else:
                text = str(item)
                if text.strip():
                    out.append(text)
        return out
    text = str(result)
    return [text] if text.strip() else []


def collect_abc_texts(*slots: Any) -> list[str]:
    """Flatten ComfyUI STRING / list-of-STRING inputs into ABC texts.

    Empty strings are skipped. A single slot may already be a list of
    complete ABC scores (e.g. a Create List or SheetSage2 list output).
    """
    return normalize_abc_list(list(slots) if len(slots) != 1 else slots[0])


REBUILD_RETRY_PAD_MS = 500  # v0.13.8 (item 2): extra end-pad nudge on AbcRebuildError


def _is_abc_rebuild_error(exc: BaseException) -> bool:
    """True if exc is SheetSage2's AbcRebuildError (matched by class name so mocks work too)."""
    return any(c.__name__ == "AbcRebuildError" for c in type(exc).__mro__)


def _call_generate_abc(
    encoder: Any,
    waveform: Any,
    sample_rate: int,
    melody_only: bool,
    seed: Optional[int] = None,
) -> Any:
    """Call audio_encoder.generate_abc on one [1, C, T] item; passes seed only if the encoder accepts it."""
    kwargs = {"melody_only": melody_only}
    try:
        params = inspect.signature(encoder.generate_abc).parameters
    except (TypeError, ValueError):
        params = {}
    # Official generate_abc has no seed/temperature/top_p (greedy argmax).
    # If a fork exposes them, vary the seed so sampled passes can differ.
    if seed is not None and "seed" in params:
        kwargs["seed"] = seed
    if "temperature" in params and "temperature" not in kwargs:
        # Leave the fork's default; seed is the intended source of diversity.
        pass
    return encoder.generate_abc(waveform, sample_rate, **kwargs)


def _batch_size(waveform: Any) -> int:
    """Number of batch items in a [B, C, T] (or [C, T]) waveform; 0 if it has no samples."""
    if waveform is None:
        return 0
    shape = getattr(waveform, "shape", None)
    if not shape:
        return 0
    # Official AUDIO is [B, C, T]. A 2-D array is treated as a single item.
    if len(shape) >= 3:
        return int(shape[0])
    return 1


def _batch_item(waveform: Any, index: int) -> Any:
    """Slice item index as a 3-D batch of size 1: [1, C, T]."""
    shape = getattr(waveform, "shape", ())
    if len(shape) >= 3:
        return waveform[index : index + 1]
    # [C, T] -> add a batch dim if we can.
    if _is_torch_tensor(waveform):
        return waveform.unsqueeze(0)
    import numpy as np

    arr = np.asarray(waveform)
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim == 1:
        return arr[None, None, ...]
    return arr


def leading_silence_ms(waveform: Any, sample_rate: int, tol: float = 1e-9) -> int:
    """Milliseconds of leading silence (all channels near zero). Used by tests."""
    import numpy as np

    arr = np.asarray(waveform, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 2:
        energy = np.max(np.abs(arr), axis=0)
    else:
        energy = np.abs(arr)
    nonzero = np.flatnonzero(energy > tol)
    if len(nonzero) == 0:
        return int(round(arr.shape[-1] / float(sample_rate) * 1000.0))
    return int(round(int(nonzero[0]) / float(sample_rate) * 1000.0))


def run_sheetsage2_multipass(
    audio_encoder: Any,
    audio: Any,
    mode: str = "full",
    passes: int = 5,
    offset_ms: int = DEFAULT_OFFSET_MS,
    max_rest_bars: int = 1,
    max_internal_rest: Optional[float] = None,
    bars_per_line: int = 4,
    seed: Optional[int] = None,
    drop_minority_insertions: bool = True,
    drop_minority_min: int = 0,
    structure_aware: bool = True,
    phrase_vote: bool = True,
    phrase_len: int = 4,
    refill_sparse: bool = True,
    copy_ins_to_vocal: bool = False,
    vocal_to_ins: bool = False,
    max_duration: Optional[float] = DEFAULT_MAX_DURATION_S,
    pad_end_ms: int = DEFAULT_PAD_END_MS,
    split_mode: bool = False,
    split_overlap_s: float = DEFAULT_SPLIT_OVERLAP_S,
    split_min_score: float = DEFAULT_SPLIT_MIN_SCORE,
    on_overlap_mismatch: str = DEFAULT_OVERLAP_MISMATCH,
    vote_overlap: bool = DEFAULT_VOTE_OVERLAP,
    trim_noisy_tail: bool = DEFAULT_TRIM_NOISY_TAIL,
    silence_rests: bool = DEFAULT_SILENCE_RESTS,
    trim_silence: bool = DEFAULT_TRIM_SILENCE,
    reject_outliers: bool = DEFAULT_REJECT_OUTLIERS,
    inline_odd_meters: bool = False,
    drop_echo_licks: bool = False,
    rebar_odd_meter: bool = False,
    drop_inserted_repeats: bool = False,
    split_shift_s: float = 0.0,
    _finalize_report: bool = True,
    _edge: Optional[str] = None,
    _reference_abc: Optional[str] = None,
    _reference_offset: Optional[int] = None,
    _silence: Optional[dict] = None,
    _music_end_s: Optional[float] = None,
) -> tuple[list[str], str, str]:
    """Run N offset SheetSage2 passes and clean them.

    v2.1.0: ``silence_rests`` (default on) measures loudness in 50 ms slices
    and rests out bars that lie entirely in leading/trailing silence (the
    audio is not changed); ``trim_silence`` (default off) cuts that silence
    from the audio before transcription instead. A tempo sanity check
    compares the ABC's length with the music's. ``reject_outliers`` drops a
    pass far worse than the others before voting. ``_edge`` / ``_reference_*``
    are internal (split-mode halves).

    v2.2.0: ``inline_odd_meters``, ``drop_echo_licks`` and ``rebar_odd_meter``
    are passed to the cleaner (split mode: to the stitched song); all off by
    default, with a hint when one would have changed something.

    v2.2.1: ``drop_inserted_repeats`` (off) removes flagged duplicated-phrase
    insertions when the ABC runs more than ~2 bars longer than the music;
    ``split_shift_s`` (0) moves the split point in split mode. The report
    starts with a one-line verdict; ``last_details[i]["lyric_tags"]`` holds the
    timed section tags.

    With ``split_mode`` the audio is cut into two halves that share
    ``split_overlap_s`` seconds in the middle; each half gets the full
    multi-pass vote + clean, and the halves are stitched by
    :func:`abc_cleaner.stitch_abc` (see run_sheetsage2_split).

    `audio` is a ComfyUI AUDIO dict: {"waveform": [B, C, T], "sample_rate": int}.

    Returns
    -------
    cleaned
        List of cleaned ABC strings, one per audio batch item. This matches
        SheetSage2AudioToABC (is_output_list=True): YuE2 Generate Music, which
        takes a plain STRING abc, will run once per list item.
    report
        Human-readable cleaner report (batch reports concatenated).
    raw_passes
        Debug dump of every raw pass, labeled with offset and batch index.
    """
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise TypeError("audio must be a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'")
    if audio_encoder is None or not hasattr(audio_encoder, "generate_abc"):
        raise TypeError("audio_encoder must provide generate_abc(waveform, sample_rate, melody_only=...)")

    if split_mode:
        return run_sheetsage2_split(
            audio_encoder,
            audio,
            split_overlap_s=split_overlap_s,
            split_min_score=split_min_score,
            on_overlap_mismatch=on_overlap_mismatch,
            vote_overlap=vote_overlap,
            trim_noisy_tail=trim_noisy_tail,
            silence_rests=silence_rests,
            trim_silence=trim_silence,
            reject_outliers=reject_outliers,
            mode=mode,
            passes=passes,
            offset_ms=offset_ms,
            max_rest_bars=max_rest_bars,
            max_internal_rest=max_internal_rest,
            bars_per_line=bars_per_line,
            seed=seed,
            drop_minority_insertions=drop_minority_insertions,
            drop_minority_min=drop_minority_min,
            structure_aware=structure_aware,
            phrase_vote=phrase_vote,
            phrase_len=phrase_len,
            refill_sparse=refill_sparse,
            copy_ins_to_vocal=copy_ins_to_vocal,
            vocal_to_ins=vocal_to_ins,
            max_duration=max_duration,
            pad_end_ms=pad_end_ms,
            inline_odd_meters=inline_odd_meters,
            drop_echo_licks=drop_echo_licks,
            rebar_odd_meter=rebar_odd_meter,
            drop_inserted_repeats=drop_inserted_repeats,
            split_shift_s=split_shift_s,
        )

    # v2.3.0: normal mode never splits, so a split_shift_s setting has no effect: say so (normal_run passes
    # split_shift_s only on the split path, where _split_mode_on is set).

    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    melody_only = str(mode).strip().lower() != "full"
    offsets = pass_offsets_ms(passes, offset_ms)
    n_batch = _batch_size(waveform)
    try:
        pad_ms = max(0, min(MAX_PAD_END_MS, int(pad_end_ms or 0)))
    except (TypeError, ValueError):
        pad_ms = 0
    if n_batch <= 0:
        return [], "No audio waveform to transcribe.\n", ""

    cleaned_list: list[str] = []
    reports: list[str] = []
    raw_parts: list[str] = []
    details_list: list[dict] = []
    run_sheetsage2_multipass.last_details = details_list  # type: ignore[attr-defined]

    sampling_note_done = False
    try:
        params = inspect.signature(audio_encoder.generate_abc).parameters
        can_seed = "seed" in params
    except (TypeError, ValueError):
        can_seed = False

    for b in range(n_batch):
        item = _batch_item(waveform, b)
        edge_head: list[str] = []
        sil = None
        if _edge is None and _silence is not None:
            sil = _silence  # measured (and maybe trimmed) by split mode already
        elif _edge is None:
            item, sil, edge_head = _silence_prepare(item, sample_rate, bool(silence_rests), bool(trim_silence))
        clip_s = int(item.shape[-1]) / float(sample_rate) if sample_rate > 0 else 0.0
        if pad_ms > 0:
            item = pad_end_silence(item, sample_rate, pad_ms)
        texts: list[str] = []
        rebuild_notes: list[str] = []
        last_rebuild_exc: Optional[BaseException] = None
        for p, off in enumerate(offsets):
            shifted = shift_waveform(item, sample_rate, off)
            pass_seed = None
            if can_seed:
                pass_seed = (0 if seed is None else int(seed)) + p
            label = f"batch {b}  pass {p + 1}/{len(offsets)}  offset={off}ms"
            if pass_seed is not None:
                label += f"  seed={pass_seed}"
            try:
                result = _call_generate_abc(
                    audio_encoder, shifted, sample_rate, melody_only, seed=pass_seed
                )
            except Exception as exc:
                if not _is_abc_rebuild_error(exc):
                    raise
                last_rebuild_exc = exc
                nudged = pad_end_silence(shifted, sample_rate, REBUILD_RETRY_PAD_MS)
                try:
                    result = _call_generate_abc(
                        audio_encoder, nudged, sample_rate, melody_only, seed=pass_seed
                    )
                    rebuild_notes.append(
                        f"Pass {p + 1} (offset {off} ms) hit AbcRebuildError; retried with "
                        f"+{REBUILD_RETRY_PAD_MS} ms end padding and succeeded."
                    )
                except Exception as exc2:
                    if not _is_abc_rebuild_error(exc2):
                        raise
                    last_rebuild_exc = exc2
                    rebuild_notes.append(
                        f"WARNING: pass {p + 1} (offset {off} ms) failed with AbcRebuildError even after "
                        f"+{REBUILD_RETRY_PAD_MS} ms end-pad retry ({exc2}); dropped this pass and continued "
                        "with remaining passes."
                    )
                    raw_parts.append(f"======= {label} (DROPPED: AbcRebuildError) =======")
                    raw_parts.append(f"(dropped after +{REBUILD_RETRY_PAD_MS} ms retry: {exc2})")
                    raw_parts.append("")
                    continue
            abc_list = normalize_abc_list(result)
            # We feed a single-item batch, so official code returns one string.
            # If a wrapper returns several, keep the first (one clip -> one score).
            text = abc_list[0] if abc_list else ""
            texts.append(text)
            raw_parts.append(f"======= {label} =======")
            raw_parts.append(text if text else "(empty)")
            raw_parts.append("")
        if not texts and last_rebuild_exc is not None:
            raise last_rebuild_exc

        header = [
            f"SheetSage2 multi-pass ({len(offsets)} unique offset(s) "
            f"from requested {int(passes)} pass(es), step={int(offset_ms)} ms, "
            f"mode={'melody' if melody_only else 'full'}, batch item {b + 1}/{n_batch})",
            "Offset policy: duration-preserving start-shift "
            "(positive = pad silence at the start and trim the end). "
            "The original musical length is kept so bar alignment stays comparable; "
            "leading/trailing rest artifacts are dropped by the cleaner.",
            (
                f"End padding: appended {pad_ms} ms of silence before transcription "
                "(audio cut mid-note can crash SheetSage2); trailing all-rest bars "
                "are trimmed to at most 1 afterwards."
                if pad_ms > 0 else
                "End padding: off (pad_end_ms = 0)."
            ),
        ]
        if not can_seed and not sampling_note_done:
            header.append(
                "SheetSage2 generate_abc is greedy/deterministic (argmax, no seed/"
                "temperature/top_p); diversity comes only from the audio offsets."
            )
            sampling_note_done = True
        elif can_seed:
            header.append("generate_abc accepted a seed; it was varied per pass.")
        if len(offsets) < int(passes):
            header.append(
                f"Note: {int(passes) - len(offsets)} requested pass(es) were skipped "
                "because they would have reused an identical offset."
            )
        if rebuild_notes:
            header.extend(rebuild_notes)
        _clean_music_end_s = _music_end_s
        if _clean_music_end_s is None and _edge is None and sil and sil.get("detected"):
            _clean_music_end_s = float(sil["end_s"])
        abc, report = clean_abc(
            texts,
            max_rest_bars=int(max_rest_bars),
            max_internal_rest=max_internal_rest,
            bars_per_line=int(bars_per_line),
            drop_minority_insertions=bool(drop_minority_insertions),
            drop_minority_min=int(drop_minority_min or 0),
            structure_aware=bool(structure_aware),
            phrase_vote=bool(phrase_vote),
            phrase_len=int(phrase_len or 4),
            refill_sparse=bool(refill_sparse),
            copy_ins_to_vocal=bool(copy_ins_to_vocal),
            vocal_to_ins=bool(vocal_to_ins),
            max_duration=max_duration,
            trim_trailing_rests=1 if pad_ms > 0 else None,
            trim_noisy_tail=bool(trim_noisy_tail),
            report_banner=False,
            reject_outliers=bool(reject_outliers),
            lead_rest_out=_edge != "half2",
            tail_rest_out=_edge != "half1",
            cap_trailing_rests=1 if (pad_ms > 0 and _edge != "half1") else None,
            reference_abc=_reference_abc,
            reference_offset=_reference_offset,
            inline_odd_meters=bool(inline_odd_meters),
            drop_echo_licks=bool(drop_echo_licks),
            rebar_odd_meter=bool(rebar_odd_meter),
            _split_half=_edge,
            music_end_s=_clean_music_end_s,
        )
        det = dict(getattr(clean_abc, "last_details", {}) or {})
        details_list.append(det)
        if _edge is None and abc.strip():
            readings = [(f"pass {i + 1}", _tempo_of(t)[0]) for i, t in enumerate(texts) if t.strip()]
            _lc = int(det.get("lead_collapsed") or 0)
            abc, e_lines, e_det = _tempo_and_silence(
                abc, sil, clip_s, readings, False, bool(silence_rests), int(bars_per_line), pad_ms > 0,
                lead_dropped=_lc, raw_texts=texts, drop_inserted_repeats=bool(drop_inserted_repeats),
                lead_detail=f"{_lc} collapsed" if _lc else None, padded=det.get("odd_padding"))
            edge_head.extend(e_lines)
            det["tempo_check"] = e_det
            # v2.2.1: lyric tags timed on the final ABC (after any removed repeats).
            det["lyric_tags"] = _ac.timed_tag_lines(det.get("sections") or [], abc, e_det.get("removed_bars"))
        cleaned_list.append(abc)
        header.extend(edge_head)
        _ign = _ac.split_shift_ignored_lines(split_shift_s, "split mode is off")
        if _ign:
            header = _ign + header
        body = "\n".join(header) + "\n\n" + report
        reports.append(_ac.finalize_report(body, det.get("weakest_lines"), abc=abc) if _finalize_report else body)

    report_out = "\n".join(reports) if reports else "No passes produced ABC.\n"
    raw_out = "\n".join(raw_parts).rstrip() + ("\n" if raw_parts else "")
    return cleaned_list, report_out, raw_out


def _crop_samples(waveform: Any, start: int, end: int) -> Any:
    """waveform[..., start:end] for torch tensors and numpy arrays."""
    return waveform[..., int(start) : int(end)]


def _to_numpy(waveform: Any):
    """Waveform as a float numpy array (detached / moved to CPU for torch tensors)."""
    import numpy as np

    if _is_torch_tensor(waveform):
        waveform = waveform.detach().cpu().float().numpy()
    return np.asarray(waveform, dtype=np.float64)


def audio_energy_envelope(waveform: Any, sample_rate: int, hop_s: float = 0.05):
    """(times, rms) of a [..., T] waveform in ``hop_s`` windows (channels averaged)."""
    import numpy as np

    arr = _to_numpy(waveform)
    if arr.ndim >= 2:
        arr = arr.reshape(-1, arr.shape[-1])
        mono = np.sqrt(np.mean(arr ** 2, axis=0))
    else:
        mono = np.abs(arr)
    sr = max(1, int(sample_rate))
    hop = max(1, int(round(hop_s * sr)))
    n = len(mono) // hop
    if n <= 0:
        return np.zeros(0), np.zeros(0)
    frames = mono[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    times = (np.arange(n) + 0.5) * hop / float(sr)
    return times, rms


def find_quiet_split_point(
    waveform: Any,
    sample_rate: int,
    total_s: float,
    bar_s: float,
    origin_s: float = 0.0,
) -> tuple[float, dict]:
    """Split point near the middle at a quiet, whole-bar boundary.

    Candidate points are the bar lines (``origin_s + n * bar_s``, bars from
    the shared tempo) within 10 % of the song either side of the middle. Each
    is scored by the RMS energy of the bar-long window around it. The
    quietest one wins if it is clearly quiet (below 60 % of the median
    candidate energy), with a small pull toward the middle; otherwise the
    bar line nearest the middle is used. Returns (seconds, info).
    """
    import numpy as np

    total = float(total_s)
    mid0 = _ac.snap_to_bar(total / 2.0, bar_s, origin_s)
    info = {"quiet": False, "ratio": None, "candidates": 0, "middle_s": mid0}
    if bar_s <= 0 or total <= 0:
        return mid0, info
    times, rms = audio_energy_envelope(waveform, sample_rate)
    if len(rms) == 0:
        return mid0, info
    search = max(2.0 * bar_s, QUIET_SEARCH_FRACTION * total)
    lo, hi = total / 2.0 - search, total / 2.0 + search
    n_lo = int(math.ceil((lo - origin_s) / bar_s))
    n_hi = int(math.floor((hi - origin_s) / bar_s))
    cands: list[tuple[float, float]] = []
    for nb in range(n_lo, n_hi + 1):
        t = origin_s + nb * bar_s
        if t <= 0 or t >= total:
            continue
        sel = (times >= t - bar_s / 2.0) & (times < t + bar_s / 2.0)
        if not np.any(sel):
            continue
        cands.append((t, float(np.mean(rms[sel]))))
    info["candidates"] = len(cands)
    if not cands:
        return mid0, info
    energies = sorted(e for _, e in cands)
    med = energies[len(energies) // 2]
    if med <= 0:
        return mid0, info
    best_t, best_e = min(cands, key=lambda x: (x[1] / med + 0.05 * abs(x[0] - total / 2.0) / search, x[0]))
    info["ratio"] = best_e / med
    if best_e < QUIET_RATIO * med:
        info["quiet"] = True
        return best_t, info
    return mid0, info


def _raw_abc_end(text: str) -> Optional[float]:
    """Seconds to the last note of a raw pass at its own Q: (None if unreadable)."""
    if not (text or "").strip():
        return None
    info = _ac.abc_duration_info(text)
    if info.get("tempo_assumed"):
        return None
    starts = list(info.get("bar_starts") or [])
    secs = list(info.get("bar_secs") or [])
    tune = _ac._analysis_tune(text)
    if tune is None or not starts:
        return None
    names, voices = _ac._tune_voice_lists(tune)
    for i in range(min(len(starts), len(secs)) - 1, -1, -1):
        if _ac._slot_has_notes(voices, names, i):
            return starts[i] + secs[i]
    return None


def _relock_q(abc_text: str, bpm: float) -> str:
    """Set the header Q: to ``bpm`` (same beat note); bars are unchanged."""
    t = _ac._analysis_tune(abc_text or "")
    beat, _, _ = _ac.parse_tempo(t.header_value("Q") if t else None)
    return _ac._set_header_q(abc_text, _ac._format_q(beat, bpm))


def _tempo_and_silence(abc: str, sil: Optional[dict], clip_s: float, readings: list, halves: bool,
                       silence_rests: bool, bars_per_line: int, cap: bool,
                       lead_dropped: int = 0, raw_texts: Optional[list] = None,
                       drop_inserted_repeats: bool = False, lead_detail: Optional[str] = None,
                       padded: Optional[dict] = None):
    """v2.1.0: tempo sanity check, then rest out bars in leading/trailing silence.

    The tempo check runs first (on the ABC as voted) and may re-lock Q:.
    Leading silent bars are always rested (bar times near the start do not
    depend much on the tempo). Trailing bars are rested only if the ABC's
    last note overshoots the music's end by at most 2 bars + 0.5 s at the
    final tempo; a bigger overshoot means the tempo is off, and resting by
    time would cut real final bars, so the tail is left alone (the tempo
    check WARNING says why). Returns (abc, lines, info).
    """
    detected = bool(sil and sil.get("detected"))
    music_end = sil["end_s"] if detected else clip_s
    # v2.2.0 (item 16): ring-out ending, collapsed leading bars, raw pass lengths.
    ring = sil.get("ring_start_s") if detected else None
    raw_ends = []
    for t in raw_texts or []:
        try:
            raw_ends.append(_raw_abc_end(t))
        except Exception:  # noqa: BLE001
            pass
    tc_kw = dict(ring_start_s=ring, lead_dropped_bars=lead_dropped, raw_ends=raw_ends, lead_detail=lead_detail)
    # v0.13.6 (item 5): rest padding of short bars (inline_odd_meters off) explains an ABC that runs long.
    if padded and float(padded.get("bars") or 0.0) > 0:
        tc_kw.update(padded_bars=float(padded.get("bars") or 0.0), padded_count=int(padded.get("count") or 0))
    # v2.2.1: the tempo check plus the opt-in inserted-repeat removal (hint when off).
    abc, lines, info = _ac.apply_tempo_length_check(
        abc, music_end, readings, halves=halves, drop_inserted_repeats=bool(drop_inserted_repeats),
        bars_per_line=bars_per_line, **tc_kw)
    removed = list(info.get("removed_bars") or [])
    tc = dict(info)
    tc["lines"] = lines
    if tc.get("mismatch"):
        # ABC and audio do not line up at all: bar times are meaningless.
        return abc, lines, info
    if tc["bpm"]:
        abc = _relock_q(abc, tc["bpm"])
        # v0.13.4 (item 8): the grade, ABC length and listen times must use the re-locked tempo, so
        # measure the length check again on the re-locked ABC (the lines keep the before/after story).
        try:
            post = _ac.tempo_duration_check(abc, music_end, readings, halves=halves, **tc_kw)
            new_info = {k: v for k, v in post.items() if k != "lines"}
            new_info["bpm"] = tc["bpm"]
            new_info["relocked_from_diff_s"] = info.get("diff_s")
            new_info["removed_bars"] = removed
            info = new_info
        except Exception:  # noqa: BLE001 - keep the first reading
            pass
    if not (silence_rests and detected):
        return abc, lines, info
    cur = tc if not tc["bpm"] else _ac.tempo_duration_check(abc, music_end, readings, halves=halves, **tc_kw)
    dur = _ac.abc_duration_info(abc)
    bar_s = float(dur.get("sec_per_bar") or 0.0)
    over = (cur.get("abc_end_s") or 0.0) - music_end
    allow_tail = cur.get("abc_end_s") is None or over <= 2 * bar_s + _ac.SILENCE_TAIL_MARGIN_S + 1e-6
    out, s_lines, sdet = _ac.rest_out_silent_edges(
        abc, sil["start_s"], sil["end_s"] if allow_tail else None, bars_per_line=bars_per_line,
        cap_trailing=1 if cap else None)
    if not allow_tail:
        if cur.get("padded_explains"):
            s_lines.append(
                f"Silence: trailing bars left alone: the ABC's last note runs {over:.1f} s past the end of the music "
                "because short bars were padded with rests (see the tempo check), so bar times near the end are "
                "shifted; resting by time could cut real bars."
            )
        else:
            s_lines.append(
                f"Silence: trailing bars left alone: the ABC's last note runs {over:.1f} s past the end of the music "
                "(more than 2 bars), so either the tempo is off or the ABC has extra bars (see the tempo check); "
                "resting by time could cut real bars."
            )
    if sdet.get("tail"):
        # Junk bars over the trailing silence are gone; report the length check on what is left.
        post = _ac.tempo_duration_check(out, music_end, readings, halves=halves, **tc_kw)
        keep = [ln for ln in lines if ln.startswith(("Tempo check: re-locked", "drop_inserted_repeats", "  ",
                                                     "Tempo check (before"))]
        lines = keep + post["lines"]
        info = {k: v for k, v in post.items() if k != "lines"}
        info["bpm"] = tc["bpm"]
    info["removed_bars"] = removed
    return out, s_lines + lines, info


def _silence_prepare(item: Any, sample_rate: int, silence_rests: bool, trim_silence: bool):
    """Measure leading/trailing silence; optionally cut it from the audio (v2.1.0).

    Returns (item, silence info or None, report lines). With trim_silence the
    item is cropped to the music (keeping 0.25 s before and 0.5 s after) and
    the returned times are relative to the cropped audio.
    """
    lines: list[str] = []
    try:
        _, rms = audio_energy_envelope(item, sample_rate, hop_s=_ac.SILENCE_HOP_S)
        sil = _ac.silence_bounds(rms, _ac.SILENCE_HOP_S)
    except Exception as exc:  # noqa: BLE001 - never lose the run over silence detection
        return item, None, [f"Silence detection skipped ({type(exc).__name__}: {exc})."]
    total = sil["total_s"]
    if not sil["detected"]:
        lines.append("Silence detection: no sound above the silence threshold; nothing changed.")
        return item, sil, lines
    lead = sil["start_s"]
    tail = max(0.0, total - sil["end_s"])
    thr = f"threshold {sil['thr_db'] - sil['loud_db']:.0f} dB below the loud level" + (
        f" (noise floor {sil['floor_db'] - sil['loud_db']:.0f} dB)" if sil.get("floor_used") else "")
    lines.append(
        f"Silence detection (50 ms RMS): music {lead:.2f}-{sil['end_s']:.2f} s of {total:.2f} s "
        f"(leading silence {lead:.2f} s, trailing {tail:.2f} s; {thr}). Quiet fades count as music."
    )
    if sil.get("lead_faint"):
        lines.append(
            f"Silence: {sil.get('raw_start_s', 0.0):.2f}-{lead:.2f} s before the music is only faint sound "
            f"(about {_ac.SILENCE_LEAD_FAINT_DB:.0f} dB or more below the music's typical level, e.g. something "
            "playing quietly in the room); treated as leading silence. This could be a false positive on a very soft intro."
        )
    if sil.get("ring_start_s"):
        lines.append(f"Silence: the ending rings out from {sil['ring_start_s']:.2f} s (used by the tempo check only; "
                     "the fade/ring is kept as music).")
    if trim_silence and (lead > TRIM_KEEP_LEAD_S or tail > TRIM_KEEP_TAIL_S):
        s0 = max(0.0, lead - TRIM_KEEP_LEAD_S)
        s1 = min(total, sil["end_s"] + TRIM_KEEP_TAIL_S)
        n = int(item.shape[-1])
        a = int(round(s0 * sample_rate))
        z = max(a + 1, min(n, int(round(s1 * sample_rate))))
        item = _crop_samples(item, a, z)
        sil = dict(sil)
        sil["start_s"] -= s0
        sil["end_s"] -= s0
        sil["total_s"] = (z - a) / float(sample_rate)
        lines.append(
            f"trim_silence ON: audio cut to {s0:.2f}-{s1:.2f} s before transcription; the ABC starts at "
            f"{s0:.2f} s of the original file (YuE2 timing follows the trimmed audio)."
        )
    elif silence_rests:
        lines.append("Silence: the audio is not trimmed; bars inside the silence become rests (trim_silence off).")
    else:
        lines.append("Silence: silence_rests off; bars inside the silence are left as transcribed.")
    return item, sil, lines


def median_pass_bpm(raw_text: str, fallback):
    """Median Q: tempo over the raw passes in raw_text (v0.13.4, item 9); fallback when none is found.

    SheetSage2 writes one Q:1/4=N header per pass. The cleaned half takes its tempo from the cleanest
    (reference) pass; one odd reading there moved the whole half, so the median of all passes is used.
    """
    import re as _re
    import statistics as _st
    vals = []
    for m in _re.finditer(r"^Q:\s*1/4\s*=\s*(\d+(?:\.\d+)?)\s*$", raw_text or "", _re.M):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            pass
    if not vals:
        return fallback
    med = float(_st.median(vals))
    return int(med) if med == int(med) else med


def _tempo_of(abc_text: str) -> tuple[Optional[float], float]:
    """(BPM or None, bar length in Q: beats) from an ABC's Q: and M:.

    v2.1.0: the bar length is counted in the Q: beat note, so ``M:6/8`` at
    ``Q:1/4=93`` is 3 beats (1.935 s per bar), not 6 (v10 used the meter
    numerator and doubled compound-meter bars).
    """
    t = _ac._analysis_tune(abc_text or "")
    if t is None:
        return None, 4
    q = t.header_value("Q")
    _, bpm, assumed = _ac.parse_tempo(q)
    m = t.meter() or (4, 4)
    return (None if assumed else bpm), _ac.beats_per_bar_in_q(m, q)


def run_sheetsage2_split(
    audio_encoder: Any,
    audio: Any,
    split_overlap_s: float = DEFAULT_SPLIT_OVERLAP_S,
    split_min_score: float = DEFAULT_SPLIT_MIN_SCORE,
    on_overlap_mismatch: str = DEFAULT_OVERLAP_MISMATCH,
    vote_overlap: bool = DEFAULT_VOTE_OVERLAP,
    trim_noisy_tail: bool = DEFAULT_TRIM_NOISY_TAIL,
    **kw: Any,
) -> tuple[list[str], str, str]:
    """Split mode (v2.0.0): shared tempo, two overlapping halves, stitch.

    1. Clips shorter than 40 s run in normal mode.
    2. **Full-song reference pass.** One SheetSage2 pass (offset 0) on the
       whole clip gives the shared tempo (``Q:``), the meter, and the intro
       reference. If it fails, the halves' tempos are used instead.
    3. **BPM-scaled geometry** (:func:`abc_cleaner.split_geometry`): edge trim
       ``ceil(2 s / bar)`` bars, overlap ``2 * trim + 6`` bars (at least
       ``split_overlap_s``), at most 25 % of the song; a song too short for
       that overlap runs in normal mode and the report says why.
    4. **Quiet split point** (:func:`find_quiet_split_point`) on a whole bar.
    5. Each half gets the normal multi-pass vote + clean (half 1 always gets
       end padding because it is cut mid-music).
    6. **Shared tempo** (:func:`abc_cleaner.resolve_shared_tempo`): full-song
       pass + both halves; half/double-tempo readings are normalized and the
       halves and the output are locked to it.
    7. **Intro anchor** (:func:`abc_cleaner.anchor_intro`) fixes an extra
       leading rest bar / intro octave jump in half 1 against the reference.
    8. Stitch with :func:`abc_cleaner.stitch_abc` (optional ``vote_overlap``,
       optional ``trim_noisy_tail``). On a poor overlap match ``best_guess``
       joins with a WARNING (+ ComfyUI toast), ``error`` saves the full
       report to ComfyUI's output folder and raises OverlapMismatchError,
       ``fallback_normal`` reruns the whole clip in normal mode.

    ``vocal_to_ins`` is applied after the stitch (or on a full-song run), not
    on each half, so the overlap comparison sees the original layout.
    """
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise TypeError("audio must be a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'")
    if "debug_force_overlap_fault" in kw:
        raise TypeError("debug_force_overlap_fault was removed in abc_cleaner 2.0.0 (v10)")
    on_mismatch = normalize_overlap_mismatch(on_overlap_mismatch)
    try:
        overlap_req = float(split_overlap_s)
    except (TypeError, ValueError):
        overlap_req = DEFAULT_SPLIT_OVERLAP_S
    if not (overlap_req == overlap_req) or overlap_req <= 0:
        overlap_req = DEFAULT_SPLIT_OVERLAP_S
    overlap_req = max(MIN_SPLIT_OVERLAP_S, min(MAX_SPLIT_OVERLAP_S, overlap_req))
    try:
        min_score = float(split_min_score)
    except (TypeError, ValueError):
        min_score = DEFAULT_SPLIT_MIN_SCORE
    if not (min_score == min_score):
        min_score = DEFAULT_SPLIT_MIN_SCORE
    min_score = max(0.0, min(1.0, min_score))
    vote_overlap = bool(vote_overlap)
    trim_noisy_tail = bool(trim_noisy_tail)

    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    n_batch = _batch_size(waveform)
    if n_batch <= 0:
        return [], "No audio waveform to transcribe.\n", ""
    max_duration = kw.pop("max_duration", DEFAULT_MAX_DURATION_S)
    pad_end_ms = kw.pop("pad_end_ms", DEFAULT_PAD_END_MS)
    vocal_to_ins = bool(kw.pop("vocal_to_ins", False))
    kw.pop("split_mode", None)
    silence_rests = bool(kw.pop("silence_rests", DEFAULT_SILENCE_RESTS))
    trim_silence = bool(kw.pop("trim_silence", DEFAULT_TRIM_SILENCE))
    # v2.2.0: the opt-in rewrites act on the stitched song, not on each half.
    inline_odd_meters = bool(kw.pop("inline_odd_meters", False))
    drop_echo_licks = bool(kw.pop("drop_echo_licks", False))
    rebar_odd_meter = bool(kw.pop("rebar_odd_meter", False))
    v12_opts = dict(inline_odd_meters=inline_odd_meters, drop_echo_licks=drop_echo_licks,
                    rebar_odd_meter=rebar_odd_meter)
    # v2.2.1
    drop_inserted_repeats = bool(kw.pop("drop_inserted_repeats", False))
    try:
        split_shift_s = float(kw.pop("split_shift_s", 0.0) or 0.0)
    except (TypeError, ValueError):
        split_shift_s = 0.0
    if split_shift_s != split_shift_s:
        split_shift_s = 0.0
    n_pass_used = len(pass_offsets_ms(int(kw.get("passes", 5) or 1), int(kw.get("offset_ms", DEFAULT_OFFSET_MS) or 0)))
    try:
        pad_ms = max(0, min(MAX_PAD_END_MS, int(pad_end_ms or 0)))
    except (TypeError, ValueError):
        pad_ms = 0
    bars_per_line = int(kw.get("bars_per_line", 4) or 4)
    melody_only = str(kw.get("mode", "full")).strip().lower() != "full"

    def normal_run(one, head, note_label=None, sil=None):
        """Split-mode helper: run the whole clip in normal mode (skip / not split / fallback); returns (abc list, report, raw, details)."""
        c, r, raw = run_sheetsage2_multipass(
            audio_encoder, one, max_duration=max_duration, pad_end_ms=pad_ms,
            vocal_to_ins=vocal_to_ins, trim_noisy_tail=trim_noisy_tail, _finalize_report=False,
            silence_rests=silence_rests, trim_silence=False, _silence=sil, **v12_opts,
            drop_inserted_repeats=drop_inserted_repeats, **kw
        )
        det = (getattr(run_sheetsage2_multipass, "last_details", None) or [{}])[0]
        return c, r, raw, det

    cleaned_out: list[str] = []
    reports: list[str] = []
    raws: list[str] = []
    split_details: list[dict] = []
    run_sheetsage2_split.last_details = split_details  # type: ignore[attr-defined]
    for b in range(n_batch):
        item = _batch_item(waveform, b)
        item, sil, sil_lines = _silence_prepare(item, sample_rate, silence_rests, trim_silence)
        n_samples = int(item.shape[-1])
        total_s = n_samples / float(sample_rate) if sample_rate > 0 else 0.0
        head = [
            f"SPLIT MODE (batch item {b + 1}/{n_batch}): clip {total_s:.1f} s ({_ac._mmss_floor(total_s)}), "
            f"overlap {overlap_req:.1f} s, threshold {min_score:.2f}, on mismatch: {on_mismatch}"
            + (", vote_overlap ON" if vote_overlap else "")
            + (", trim_noisy_tail ON" if trim_noisy_tail else "")
        ]
        head.extend(sil_lines)
        one = {"waveform": item, "sample_rate": sample_rate}
        det_b: dict = {"split": False}
        split_details.append(det_b)
        # v0.13.10: the music length (leading/trailing silence left out) decides the 5:00 auto-skip.
        music_len_s = total_s
        if sil and sil.get("detected"):
            music_len_s = max(0.0, float(sil["end_s"]) - float(sil["start_s"]))
        auto_skip = (total_s >= MIN_SPLIT_TOTAL_S and _ac.SPLIT_AUTO_SKIP_S is not None
                     and music_len_s < _ac.SPLIT_AUTO_SKIP_S)
        if total_s < MIN_SPLIT_TOTAL_S or auto_skip:
            # v2.3.2 (Jenkins d): no "SPLIT MODE" header when the clip was not split.
            head = head[1:]
            if auto_skip:
                head.append(_ac.split_auto_skip_line(music_len_s, total_s))
            else:
                head.append(
                    f"Clip is shorter than {MIN_SPLIT_TOTAL_S:.0f} s, too short to split; ran normal mode instead."
                )
            head.extend(_ac.split_shift_ignored_lines(
                split_shift_s, "split mode was skipped automatically" if auto_skip else "the clip is too short to split"))
            c, r, raw, det = normal_run(one, head, sil=sil)
            cleaned_out.extend(c)
            det_b["lyric_tags"] = list(det.get("lyric_tags") or [])
            det_b["normal"] = det  # v2.3.2: the grade line reads votes / tempo check from here
            rep_item = _ac.finalize_report("\n".join(head) + "\n\n" + r, det.get("weakest_lines"),
                                          abc=c[0] if c else "")
            if auto_skip:
                # v2.3.1: framed banner above everything else in this item's report (verdict included).
                rep_item = "\n".join(_ac.split_auto_skip_banner(music_len_s)) + "\n" + rep_item
            reports.append(rep_item)
            raws.append(raw)
            continue

        # --- full-song reference pass (shared tempo + intro anchor) ---
        ref_raw = ""
        ref_note = ""
        try:
            ref_audio = pad_end_silence(item, sample_rate, pad_ms) if pad_ms > 0 else item
            try:
                ref_res = _call_generate_abc(audio_encoder, ref_audio, sample_rate, melody_only, seed=None)
            except Exception as _rexc:
                if not _is_abc_rebuild_error(_rexc):
                    raise
                ref_res = _call_generate_abc(
                    audio_encoder, pad_end_silence(ref_audio, sample_rate, REBUILD_RETRY_PAD_MS),
                    sample_rate, melody_only, seed=None,
                )
            ref_list = normalize_abc_list(ref_res)
            ref_raw = ref_list[0] if ref_list else ""
        except Exception as exc:  # noqa: BLE001 - never lose the run over the reference pass
            ref_note = f"WARNING: full-song reference pass failed ({type(exc).__name__}: {exc}); using the halves' tempos."
        raws.append("####### FULL-SONG REFERENCE PASS (tempo + intro anchor) #######\n"
                    + (ref_raw if ref_raw else "(empty)") + "\n")
        ref_clean = ""
        if ref_raw.strip():
            try:
                ref_clean, _ = clean_abc([ref_raw], trim_trailing_rests=1 if pad_ms > 0 else None,
                                         copy_ins_to_vocal=bool(kw.get("copy_ins_to_vocal", False)),
                                         max_duration=0, report_banner=False)
            except Exception as exc:  # noqa: BLE001
                ref_note = f"WARNING: full-song reference pass could not be cleaned ({exc}); using it raw."
                ref_clean = ref_raw
        elif not ref_note:
            ref_note = "WARNING: full-song reference pass returned no ABC; using the halves' tempos."
        full_bpm, bpb = _tempo_of(ref_clean) if ref_clean else (None, 4)
        if ref_note:
            head.append(ref_note)
        else:
            head.append(
                f"Full-song reference pass: Q:{_ac._analysis_tune(ref_clean).header_value('Q') or '?'} "
                f"({full_bpm:g} BPM), M:{_ac.format_meter(_ac._analysis_tune(ref_clean).meter() or (4, 4))}; "
                "used for the shared tempo and the intro anchor."
                if full_bpm else
                "Full-song reference pass: no Q: found; tempo comes from the halves."
            )

        plan_bpm = full_bpm or _ac.DEFAULT_BPM
        geo = _ac.split_geometry(plan_bpm, bpb, overlap_req)
        mid_s, qinfo = find_quiet_split_point(item, sample_rate, total_s, geo["bar_s"])
        quiet_mid_s = mid_s  # v2.3.0: the quiet-spot result, before any split_shift_s
        # v2.2.1 (item 6): split_shift_s moves the split point, snapped to a bar line.
        shift_info = {}
        if split_shift_s:
            _ov_guess = max(overlap_req, geo["required_overlap_s"])
            mid_s, shift_info = _ac.shift_split_point(mid_s, split_shift_s, geo["bar_s"], total_s, _ov_guess)
        plan = plan_split_bpm(total_s, plan_bpm, bpb, overlap_req, mid_s=mid_s)
        det_b["split_shift"] = shift_info
        det_b.update(plan=plan, quiet=qinfo, full_bpm=full_bpm)
        head.append(
            f"Geometry at {plan_bpm:g} BPM{'' if full_bpm else ' (assumed)'}: bar = {geo['bar_s']:.3f} s; edge trim "
            f"{geo['trim_bars']} bar(s) per side (ceil(2 s / bar)); overlap needs {geo['overlap_bars']} bars "
            f"= {geo['required_overlap_s']:.2f} s; search window +/-{geo['search_radius']} bars."
        )
        if not plan["split"]:
            head[0] = head[0].replace("SPLIT MODE", "SPLIT MODE NOT USED", 1)
            head.append(f"Not split: {plan['reason']}. Ran normal mode instead.")
            head.extend(_ac.split_shift_ignored_lines(split_shift_s, "the clip was not split"))
            c, r, raw, det = normal_run(one, head, sil=sil)
            cleaned_out.extend(c)
            det_b["lyric_tags"] = list(det.get("lyric_tags") or [])
            det_b["normal"] = det  # v2.3.2: the grade line reads votes / tempo check from here
            reports.append(_ac.finalize_report("\n".join(head) + "\n\n" + r, det.get("weakest_lines"),
                                               abc=c[0] if c else ""))
            raws.append(raw)
            continue
        if plan.get("capped"):
            head.append(
                f"Overlap capped at 25% of the clip: {plan['overlap_s']:.2f} s (split_overlap_s {overlap_req:.1f} s)."
            )
        head.append(
            f"Overlap used: {plan['overlap_s']:.2f} s = {plan['overlap_bars_actual']:.1f} bars "
            f"(max(split_overlap_s {overlap_req:.1f} s, {geo['overlap_bars']} bars x {geo['bar_s']:.3f} s))."
        )
        if qinfo.get("quiet"):
            head.append(
                f"Quiet spot: split moved to the bar line at {quiet_mid_s:.2f} s (energy {qinfo['ratio']:.2f}x "
                f"the median nearby; middle bar line {qinfo['middle_s']:.2f} s)."
            )
        else:
            r_s = f" (quietest bar line only {qinfo['ratio']:.2f}x the median)" if qinfo.get("ratio") is not None else ""
            head.append(f"Quiet spot: none clearly quieter near the middle{r_s}; split at the middle bar line.")
        _after_quiet_s = float(plan["mid_s"])
        if shift_info and shift_info.get("to_s") is not None:
            _after_quiet_s = float(shift_info["to_s"])
        if abs(_after_quiet_s - float(quiet_mid_s)) > 0.01 and not shift_info.get("requested_s"):
            head.append(f"Split point: moved from the quiet-spot bar line at {quiet_mid_s:.2f} s to "
                        f"{_after_quiet_s:.2f} s so the split stays within the middle 40-60% of the song.")
        head.extend(_ac.split_shift_lines(shift_info))
        s1_end = int(round(plan["h1_end"] * sample_rate))
        s2_start = int(round(plan["h2_start"] * sample_rate))
        half1 = {"waveform": _crop_samples(item, 0, s1_end), "sample_rate": sample_rate}
        half2 = {"waveform": _crop_samples(item, s2_start, n_samples), "sample_rate": sample_rate}
        pad1 = max(pad_ms, DEFAULT_PAD_END_MS)
        head.append(
            f"Split point {plan['mid_s']:.2f} s: half 1 = 0.00-{plan['h1_end']:.2f} s, "
            f"half 2 = {plan['h2_start']:.2f}-{total_s:.2f} s "
            f"(shared {plan['overlap_s']:.2f} s)."
        )
        if pad1 != pad_ms:
            head.append(
                f"Half 1 end padding raised to {pad1} ms (it is cut mid-music; pad_end_ms={pad_ms})."
            )
        ref_tb = ref_clean if ref_clean.strip() else None
        c1, r1, raw1 = run_sheetsage2_multipass(
            audio_encoder, half1, max_duration=0, pad_end_ms=pad1, _finalize_report=False,
            _edge="half1", _reference_abc=ref_tb, _reference_offset=0, **kw
        )
        d1 = (getattr(run_sheetsage2_multipass, "last_details", None) or [{}])[0]
        c2, r2, raw2 = run_sheetsage2_multipass(
            audio_encoder, half2, max_duration=0, pad_end_ms=pad_ms, _finalize_report=False,
            _edge="half2", _reference_abc=ref_tb,
            _reference_offset=int(round(plan["h2_start"] / geo["bar_s"])) if geo["bar_s"] > 0 else 0,
            _music_end_s=(max(0.0, float(sil["end_s"]) - float(plan["h2_start"]))
                          if (sil and sil.get("detected")) else None), **kw
        )
        d2 = (getattr(run_sheetsage2_multipass, "last_details", None) or [{}])[0]
        raws.append("####### SPLIT HALF 1 #######\n" + raw1 + "####### SPLIT HALF 2 #######\n" + raw2)
        abc1 = c1[0] if c1 else ""
        abc2 = c2[0] if c2 else ""

        # --- shared tempo ---
        b1, _ = _tempo_of(abc1)
        b2, _ = _tempo_of(abc2)
        # v0.13.4 (item 9): each half's tempo is the median reading of all its passes, not the reference pass.
        b1 = median_pass_bpm(raw1, b1)
        b2 = median_pass_bpm(raw2, b2)
        tempo = _ac.resolve_shared_tempo(full_bpm, [b1, b2])
        shared = None if tempo["assumed"] else tempo["bpm"]
        det_b["tempo"] = tempo
        if shared is not None:
            head.append(
                f"Shared tempo: {shared:g} BPM from the {tempo['source']}; readings: "
                + ", ".join(f"{lab} {v:g}" for lab, v in tempo["readings"])
                + ". Locked on both halves and the stitched output."
            )
        else:
            head.append("Shared tempo: no tempo readings (no Q:); halves stitched as they are.")
        head.extend(f"Shared tempo: {n}" for n in tempo["notes"])
        # v0.13.5 (item 3): halves on opposite sides of the shared tempo, each ~8%+ away = a tempo change.
        _tchange = None
        try:
            _tchange = _ac.tempo_change_info(shared, b1, b2)
        except Exception:  # noqa: BLE001 - report only
            _tchange = None
        det_b["tempo_change"] = _tchange
        if _tchange:
            head.extend(_ac.tempo_change_warning_lines(_tchange))
            head.extend(_ac.point_tempo_warnings_to_change(tempo["warnings"]))
        else:
            head.extend(tempo["warnings"])
        # v0.13.5 (item 2): one half 4/4 and the other 2/4 at the same tempo is the same music counted two
        # ways: re-bar one half to the full-song pass's meter (else 4/4) and stitch normally. A real odd
        # meter (3/4 vs 4/4, or passes full of folded odd-beat bars) still warns and falls back as before.
        # v0.13.6 (item 7, bug fix): a half read at half (or double) tempo is only put on the shared tempo
        # inside stitch_abc, AFTER the meter compare below. A 2/4 half read at 70 BPM next to a 4/4 half at
        # 137 BPM then looked like "different tempo, different meter": no meter fix, a false odd-meter warning
        # and a fallback to normal mode. When the halves differ in 2/4 vs 4/4, normalize the half/double
        # reading first (same re-bar stitch_abc would do), then compare the meters at the same tempo.
        _b1m, _b2m = b1, b2
        try:
            if shared is not None and abc1.strip() and abc2.strip():
                _mc1 = _ac.canon_2_4_4_4(_ac.parse_tune(abc1).meter() or (4, 4))
                _mc2 = _ac.canon_2_4_4_4(_ac.parse_tune(abc2).meter() or (4, 4))
                if _mc1 and _mc2 and _mc1 != _mc2:
                    for _h in (1, 2):
                        _bh = b1 if _h == 1 else b2
                        _relh = _ac.tempo_relation(_bh, shared) if _bh else None
                        if _relh not in (2.0, 0.5):
                            continue
                        _txt = abc1 if _h == 1 else abc2
                        _new, _nn = _ac.lock_abc_tempo(_txt, shared, f"half {_h}")
                        if not any("re-barred to the shared" in x for x in _nn):
                            continue
                        _dd = dict(d1 if _h == 1 else d2)
                        _dd["agreements"] = _ac._regrid_per_bar(list(_dd.get("agreements") or []), _relh)
                        if _dd.get("slot_votes"):
                            _dd["slot_votes"] = _ac._regrid_per_bar(list(_dd.get("slot_votes") or []), _relh)
                        if _dd.get("lead_collapsed"):
                            _lc0 = int(_dd.get("lead_collapsed") or 0)
                            _dd["lead_collapsed"] = _lc0 * 2 if _relh == 0.5 else _lc0 // 2
                        _kind = "half-tempo" if _relh == 0.5 else "double-tempo"
                        _mh = _mc1 if _h == 1 else _mc2
                        head.append(
                            f"Meter fix (halves): half {_h} read {float(_bh):g} BPM in {_mh[0]}/{_mh[1]}, a {_kind} "
                            f"reading of the shared {float(shared):g} BPM. It was put on the shared tempo first "
                            f"(note lengths x{1.0 / _relh:g}) so its meter could be compared fairly with the other half.")
                        if _h == 1:
                            abc1, d1, _b1m = _new, _dd, shared
                        else:
                            abc2, d2, _b2m = _new, _dd, shared
        except Exception as exc:  # noqa: BLE001 - keep the old behaviour
            head.append(f"Meter fix (halves): tempo normalization skipped ({type(exc).__name__}: {exc}).")
        _hfix = {"action": None}
        try:
            _hfix = _ac.plan_halves_meter_fix(
                abc1, abc2, (ref_raw or ref_clean or None), _b1m, _b2m,
                raw_passes=_ac.split_raw_passes(raw1) + _ac.split_raw_passes(raw2))
        except Exception as exc:  # noqa: BLE001 - keep the old behaviour
            head.append(f"Meter fix (halves): skipped ({type(exc).__name__}: {exc}).")
            _hfix = {"action": None}
        det_b["halves_meter_fix"] = {k: v for k, v in _hfix.items() if k != "abc"}
        if _hfix.get("action") == "convert":
            _rel = float(_hfix["rel"])
            _dd = dict(d1 if _hfix["half"] == 1 else d2)
            _units = _hfix.get("units")
            if _units:
                # v0.13.7 (item 4a): pairs, kept lone 2/4 bars (marked _odd) and a front-padded first bar.
                _dd["agreements"] = _ac._regrid_by_units(list(_dd.get("agreements") or []), _units)
                if _dd.get("slot_votes"):
                    _dd["slot_votes"] = _ac._regrid_by_units(list(_dd.get("slot_votes") or []), _units)
            else:
                _dd["agreements"] = _ac._regrid_per_bar(list(_dd.get("agreements") or []), _rel)
                if _dd.get("slot_votes"):
                    _dd["slot_votes"] = _ac._regrid_per_bar(list(_dd.get("slot_votes") or []), _rel)
            if _dd.get("lead_collapsed"):
                _lc0 = int(_dd.get("lead_collapsed") or 0)
                _dd["lead_collapsed"] = _lc0 * 2 if _rel == 0.5 else _lc0 // 2
            if _hfix["half"] == 1:
                abc1, d1 = _hfix["abc"], _dd
            else:
                abc2, d2 = _hfix["abc"], _dd
            head.append(_hfix["line"])
            if _hfix.get("target") == (4, 4) and not _hfix.get("units") and _hfix.get("lone_reason"):
                _lm = _hfix.get("lone_match")
                _lm_s = f"; match {float(_lm):.2f}" if _lm is not None else ""
                head.append(
                    f"Meter fix (lone 2/4 check): fell back to plain 2/4->4/4 pairing "
                    f"({_hfix['lone_reason']}{_lm_s})."
                )
        else:
            # v2.2.2: halves split between 2/4 and 4/4 = possible odd meter (about the song, so it stays at the
            # top even if the halves are discarded below).
            try:
                head.extend(_ac.odd_meter_disagreement_lines([
                    ("half 1", _ac.parse_tune(abc1).meter()), ("half 2", _ac.parse_tune(abc2).meter())]))
            except Exception:  # noqa: BLE001 - report only
                pass

        # --- intro anchor (half 1 vs full-song pass) ---
        agreements1 = list(d1.get("agreements") or [])
        agreements2 = list(d2.get("agreements") or [])
        votes1 = list(d1.get("slot_votes") or []) or None
        votes2 = list(d2.get("slot_votes") or []) or None
        if ref_clean and abc1.strip():
            h1_locked, n1 = _ac.lock_abc_tempo(abc1, shared, "half 1") if shared else (abc1, [])
            ref_locked, nr = _ac.lock_abc_tempo(ref_clean, shared, "reference") if shared else (ref_clean, [])
            head.extend(n1 + nr)
            abc1_anch, anotes, adet = _ac.anchor_intro(h1_locked, ref_locked, bars_per_line=bars_per_line)
            head.extend(anotes)
            det_b["intro"] = adet
            if abc1_anch is not h1_locked:
                abc1 = abc1_anch
                rs = int(adet.get("rest_shift") or 0)
                if rs < 0:
                    agreements1 = agreements1[-rs:]
                    votes1 = votes1[-rs:] if votes1 else votes1
                elif rs > 0:
                    agreements1 = [None] * rs + agreements1
                    votes1 = [None] * rs + votes1 if votes1 else votes1
            else:
                abc1 = h1_locked
            ref_for_vote = ref_locked
        else:
            head.append("Intro anchor: skipped (no full-song reference pass).")
            ref_for_vote = None

        stitch_mode = "error" if on_mismatch == "fallback_normal" else on_mismatch

        def do_stitch(bpm, source, mode):
            """Split-mode helper: stitch_abc on the two halves at tempo bpm with the run's settings; returns (abc, report)."""
            return stitch_abc(
                abc1,
                abc2,
                overlap_s=plan["overlap_s"],
                min_score=min_score,
                on_mismatch=mode,
                bars_per_line=bars_per_line,
                max_duration=max_duration,
                vocal_to_ins=vocal_to_ins,
                shared_bpm=bpm,
                shared_tempo_source=source if bpm is not None else None,
                edge_bars=geo["trim_bars"],
                search_radius=geo["search_radius"],
                vote_overlap=vote_overlap,
                reference_abc=ref_for_vote,
                agreements1=agreements1,
                agreements2=agreements2,
                trim_noisy_tail=trim_noisy_tail,
                save_report_on_error=False,
                report_banner=False,
                votes1=votes1,
                votes2=votes2,
                cap_trailing_rests=1 if pad_ms > 0 else None,
                stitch_n_passes=n_pass_used,
                half2_double_respells=int(d2.get("double_respells") or 0),
                half_read_bpm=(b1, b2),
                music_end_s=(float(sil["end_s"]) if (sil and sil.get("detected")) else None),
                **v12_opts,
            )

        try:
            stitched, srep = do_stitch(shared, tempo["source"], stitch_mode)
        except OverlapMismatchError as exc:
            partial = exc.details.get("report", "")
            if on_mismatch == "error":
                full = (
                    "\n".join(head) + "\n\nERROR: " + _ac.strip_mismatch_advice(str(exc)) + "\n\n" + partial
                    + "\n=== Half 1 report ===\n" + r1
                    + "\n=== Half 2 report ===\n" + r2
                )
                full = _ac.finalize_report(full)
                path = _ac.save_report_file(
                    f"SheetSage2 ABC Cleaner {_ac.__version__} - split mode overlap mismatch\n\n" + full
                )
                det = dict(exc.details)
                msg = _ac.strip_mismatch_advice(str(exc))
                if path:
                    det["report_path"] = path
                    msg += f" Full report saved to: {path}."
                else:
                    msg += " (The report could not be saved.)"
                raise OverlapMismatchError(msg, det) from None
            head.extend(_ac.fallback_line(exc))
            c, r, raw, det = normal_run(one, head, sil=sil)
            cleaned_out.extend(c)
            det_b["lyric_tags"] = list(det.get("lyric_tags") or [])
            det_b["normal"] = det  # v2.3.2: the grade line reads votes / tempo check from here
            raws.append("####### FALLBACK NORMAL RUN #######\n" + raw)
            reports.append(_ac.finalize_report(
                "\n".join(head)
                + "\n\n=== Normal-mode report (used) ===\n" + r
                + ("\n=== Split stitch (discarded) ===\n" + _ac.mark_discarded_text(partial) if partial else "")
                + "\n=== Half 1 report (discarded) ===\n" + _ac.mark_discarded_text(r1)
                + "\n=== Half 2 report (discarded) ===\n" + _ac.mark_discarded_text(r2),
                det.get("weakest_lines"),
                abc=c[0] if c else "", parse_stitch=False,
            ))
            continue
        sd = getattr(stitch_abc, "last_details", {}) or {}
        det_b["copied_ins_to_vocal"] = bool(d1.get("copied_ins_to_vocal") or d2.get("copied_ins_to_vocal"))
        # --- v2.1.0 tempo sanity check + silence rests on the stitched song ---
        readings_t = [("full-song pass", full_bpm), ("half 1", b1), ("half 2", b2)]
        # v2.2.1 (item 1): every removed leading rest bar counts: the in-half
        # collapse plus the intro anchor (a negative rest_shift removed bars).
        _lc = int(d1.get("lead_collapsed") or 0)
        _rs = int((det_b.get("intro") or {}).get("rest_shift") or 0)
        _lead = max(0, _lc - _rs)
        _ld_parts = ([f"{_lc} collapsed in half 1"] if _lc else []) + (
            [f"{-_rs} removed by the intro anchor"] if _rs < 0 else []) + (
            [f"{_rs} added back by the intro anchor"] if _rs > 0 else [])
        _ts_kw = dict(lead_dropped=_lead, raw_texts=[ref_raw] if ref_raw else None,
                      drop_inserted_repeats=drop_inserted_repeats,
                      lead_detail=", ".join(_ld_parts) if _ld_parts else None)
        new_abc, e_lines, e_det = _tempo_and_silence(
            stitched, sil, total_s, readings_t, True, silence_rests, bars_per_line, pad_ms > 0,
            padded=sd.get("odd_padding"), **_ts_kw)
        if e_det.get("bpm"):
            # The halves agree on a better tempo: lock and stitch again at it.
            _relock_bpm = float(e_det["bpm"])
            try:
                st2, srep2 = do_stitch(float(e_det["bpm"]), "tempo check (the halves agree)", "best_guess")
                sd = getattr(stitch_abc, "last_details", {}) or {}
                srep = srep2
                new_abc, e_lines2, e_det = _tempo_and_silence(
                    st2, sil, total_s, readings_t, True, silence_rests, bars_per_line, pad_ms > 0,
                    padded=sd.get("odd_padding"), **_ts_kw)
                e_lines = ([ln for ln in e_lines if ln.startswith(("Tempo check", "WARNING: tempo"))]
                           + ["Tempo check: re-stitched both halves at the corrected tempo."] + e_lines2)
                # v2.3.2 (Jenkins c): the earlier "Shared tempo" line is stale now; say what the ABC uses.
                _fin = _relock_bpm
                if _fin:
                    head = [(ln + f" (Later re-locked by the tempo check: the final ABC uses {_fin:g} BPM.)")
                            if ln.startswith("Shared tempo: ") and "BPM from the" in ln else ln for ln in head]
            except Exception as exc:  # noqa: BLE001 - keep the first stitch, Q re-locked
                e_lines.append(f"WARNING: tempo check re-stitch failed ({exc}); only Q: was re-locked.")
        stitched = new_abc
        head.extend(e_lines)
        det_b["tempo_check"] = e_det
        det_b.update(split=True, stitch=dict(sd))
        # v0.13.4 (item 14): how many passes really voted in each half (after outlier rejection).
        det_b["half_voters"] = [d1.get("n_passes"), d2.get("n_passes")]
        # v2.2.1 (item 6): section change at the split point; split_shift_s hint on a weak stitch.
        sec_note = None
        try:
            sec_note = _ac.split_section_note(stitched, float(plan["mid_s"]), bool(qinfo.get("quiet")))
        except Exception:  # noqa: BLE001 - report only
            sec_note = None
        if sec_note:
            head.append(_ac.tag_section_note(sec_note, sd.get("score")))
        head.extend([] if _tchange else _ac.split_shift_hint_lines(
            sd.get("score"), float(plan.get("overlap_bars_actual") or geo["overlap_bars"]), geo["bar_s"],
            split_shift_s, ("The split landed on a section change, so a shift may help." if sec_note else None)))
        det_b["lyric_tags"] = _ac.timed_tag_lines(sd.get("sections") or [], stitched, e_det.get("removed_bars"))
        cleaned_out.append(stitched)
        reports.append(_ac.finalize_report(
            "\n".join(head)
            + "\n\n" + srep
            + "\n=== Half 1 report ===\n" + r1
            + "\n=== Half 2 report ===\n" + r2,
            sd.get("weakest_lines"),
            abc=stitched, stitch_score=sd.get("score"),
        ))
    report_out = "\n".join(reports) if reports else "No passes produced ABC.\n"
    raw_out = "\n".join(x.rstrip("\n") for x in raws).rstrip() + ("\n" if raws else "")
    return cleaned_out, report_out, raw_out


def run_sheetsage2_bypass(
    audio_encoder: Any,
    audio: Any,
    mode: str = "full",
    pad_end_ms: int = DEFAULT_PAD_END_MS,
) -> tuple[list[str], str, str]:
    """v0.13.8 (item 7): bypass_cleaner mode — run one standard SheetSage2 pass with no cleaner transforms.

    No multi-pass voting, no split mode, no ABC cleaning or output options. Still produces a short report
    with tempo, bar count, duration and recommended YuE2 max_duration.
    """
    if audio is None or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("audio must be a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'")
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    melody_only = str(mode).strip().lower() == "melody"
    pad_ms = max(0, min(MAX_PAD_END_MS, int(pad_end_ms)))
    n_batch = _batch_size(waveform)
    cleaned_list: list[str] = []
    reports: list[str] = []
    raw_parts: list[str] = []
    details_list: list[dict] = []
    for b in range(n_batch):
        item = _batch_item(waveform, b)
        clip_s = int(item.shape[-1]) / float(sample_rate) if sample_rate > 0 else 0.0
        if pad_ms > 0:
            item = pad_end_silence(item, sample_rate, pad_ms)
        try:
            result = _call_generate_abc(audio_encoder, item, sample_rate, melody_only, seed=None)
        except Exception as exc:
            if not _is_abc_rebuild_error(exc):
                raise
            result = _call_generate_abc(
                audio_encoder, pad_end_silence(item, sample_rate, REBUILD_RETRY_PAD_MS),
                sample_rate, melody_only, seed=None,
            )
        abc_list = normalize_abc_list(result)
        text = abc_list[0] if abc_list else ""
        cleaned_list.append(text)
        raw_parts.append(f"======= batch {b}  bypass (plain SheetSage2 pass) =======")
        raw_parts.append(text if text else "(empty)")
        raw_parts.append("")
        dur = _ac.abc_duration_info(text) if text.strip() else {}
        bpm, _ = _tempo_of(text) if text.strip() else (None, 4)
        n_bars = int(dur.get("bars") or 0)
        abc_s = float(dur.get("duration_s") or 0.0)
        rec_max = int(math.ceil(max(abc_s, clip_s) + 5.0)) if (abc_s or clip_s) else 0
        rep_lines = [
            f"SheetSage2 ABC Cleaner {_ac.__version__} — BYPASS MODE (plain SheetSage2, no cleaner transforms)",
            f"Mode: {'melody' if melody_only else 'full'} | Single standard pass (no multi-pass voting, no split mode, no ABC cleaning).",
            f"Audio length: {clip_s:.1f} s ({_ac.format_mmss(clip_s)})",
            f"Tempo: {bpm:g} BPM | Bars: {n_bars} | ABC length: {abc_s:.1f} s ({_ac.format_mmss(abc_s)})" if bpm else f"Bars: {n_bars}",
        ]
        if rec_max:
            rep_lines.append(f"Set YuE2 max_duration to at least {rec_max} seconds.")
        reports.append(chr(10).join(rep_lines))
        details_list.append({"bypass": True, "bars": n_bars, "bpm": bpm, "duration_s": abc_s, "lyric_tags": []})
    run_sheetsage2_bypass.last_details = details_list  # type: ignore[attr-defined]
    return cleaned_list, (chr(10)*2).join(reports) + (chr(10) if reports else ""), chr(10).join(raw_parts).rstrip() + (chr(10) if raw_parts else "")


__all__ = [
    "DEFAULT_OFFSET_MS",
    "MAX_PASSES",
    "pass_offsets_ms",
    "shift_waveform",
    "pad_end_silence",
    "DEFAULT_PAD_END_MS",
    "MAX_PAD_END_MS",
    "normalize_abc_list",
    "collect_abc_texts",
    "leading_silence_ms",
    "run_sheetsage2_multipass",
    "run_sheetsage2_bypass",
    "run_sheetsage2_split",
    "plan_split",
    "plan_split_bpm",
    "find_quiet_split_point",
    "audio_energy_envelope",
    "OverlapMismatchError",
]
