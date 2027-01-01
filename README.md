# SheetSage2 ABC Cleaner

Cleans SheetSage2 ABC before it goes into **YuE2 Generate Music** (ComfyUI). Version **0.13.10** (beta). See [New in 0.13.10](#new-in-01310).

## Why clean SheetSage2 output?

SheetSage2 often adds junk where one section changes into the next: stray short bars such as `M:1/4` and `M:3/8`, long rests spanning several bars, and small timing hitches. YuE2 can lose its timing at these points. The cleaner removes that junk, keeps the short bars that really belong to the song, preserves the `%` section markers, and gives YuE2 one steady tempo.

The cleaner runs several transcriptions of the same song, aligns them bar by bar, and votes on each bar. Official SheetSage2 `generate_abc` is deterministic, so the cleaner shifts the audio slightly on each pass to make the transcriptions differ.

Cleaned ABC is not always better to listen to. If a cover sounds worse after cleaning, turn on `bypass_cleaner` to compare it with one plain SheetSage2 transcription, or try a few seeds as described in [YuE2 Quirks & Seed Luck](YUE2_QUIRKS.md).

Songs in 5/4, 7/4 or 9/4 should be expected to give an unusable YuE2 cover in most cases, but not always. See [Known limits](#known-limits).

## Contents

- [Why clean SheetSage2 output?](#why-clean-sheetsage2-output)
- [Requirements](#requirements)
- [Install (ComfyUI)](#install-comfyui)
- [Install from GitHub](#install-from-github)
  - [Load the example workflow](#load-the-example-workflow)
- [Workflow (covers)](#workflow-covers)
  - [Offset policy](#offset-policy)
  - [Node inputs](#node-inputs)
  - [Manual cleaner node (removed in 0.13.2)](#manual-cleaner-node-removed-in-0132)
- [CLI and library](#cli-and-library)
- [Tests](#tests)
- [Tips for good results](#tips-for-good-results)
- [Polishing the ABC with an AI assistant](#polishing-the-abc-with-an-ai-assistant)
- [Reading the report](#reading-the-report)
- [Known limits](#known-limits)
- [Recent test results](#recent-test-results)
- [Songs tested](#songs-tested)
- [Version summaries](#version-summaries)
- [New in 0.13.10](#new-in-01310)
- [New in 0.13.9](#new-in-0139)
- [New in 0.13.8](#new-in-0138)
- [New in 0.13.7](#new-in-0137)
- [New in 0.13.6](#new-in-0136)
- [New in 0.13.5](#new-in-0135)
- [New in 0.13.4](#new-in-0134)
- [New in 0.13.3](#new-in-0133)
- [New in 0.13.2](#new-in-0132)
- [New in 0.13.2 (earlier work)](#new-in-0132-earlier-work)
- [New in 0.13.1](#new-in-0131)
- [New in 0.13.0](#new-in-0130)
- [New in 0.12.2](#new-in-0122)
- [New in 0.12.1](#new-in-0121)
- [New in 0.12.0](#new-in-0120)
- [New in 0.11.0](#new-in-0110)
- [Tested songs (0.11.0 stress tests)](#tested-songs-0110-stress-tests)
- [New in 0.10.0](#new-in-0100)
- [New in 1.5.0: duration check, section map, end padding](#new-in-150-duration-check-section-map-end-padding)
- [Split mode](#split-mode)
  - [How the halves are stitched](#how-the-halves-are-stitched)
  - [When the overlap does not match](#when-the-overlap-does-not-match)
  - [Report](#report)
- [New in 1.7.0: vocal_to_ins (instrumental covers)](#new-in-170-vocal_to_ins-instrumental-covers)
- [Two-voice SheetSage2 ABC](#two-voice-sheetsage2-abc)
- [Code walkthrough (0.10.0)](#code-walkthrough-0100)
  - [Package layout](#package-layout)
  - [abc_cleaner.py: parsing and model](#abc_cleanerpy-parsing-and-model)
  - [abc_cleaner.py: alignment and voting](#abc_cleanerpy-alignment-and-voting)
  - [abc_cleaner.py: cleanup and rendering](#abc_cleanerpy-cleanup-and-rendering)
  - [abc_cleaner.py: duration and section map](#abc_cleanerpy-duration-and-section-map)
  - [abc_cleaner.py: split mode, stitching (1.6.0 base)](#abc_cleanerpy-split-mode-stitching-160-base)
  - [abc_cleaner.py: new in 0.10.0](#abc_cleanerpy-new-in-0100)
  - [multipass.py](#multipasspy)
  - [comfy_node/__init__.py](#comfy_node__init__py)
  - [web/js/abc_cleaner_toast.js](#webjsabc_cleaner_toastjs)
  - [tests/fault_helpers.py (new)](#testsfault_helperspy-new)
- [Code walkthrough: vocal_to_ins (1.7.0)](#code-walkthrough-vocal_to_ins-170)
- [MIDI comparison (optional)](#midi-comparison-optional)
- [Aberration trapping and auto-drop](#aberration-trapping-and-auto-drop)
- [YuE2 limitations (learned from testing)](#yue2-limitations-learned-from-testing)
- [Caveats](#caveats)

## Requirements

- **ComfyUI v0.37.0 or newer.** v0.37.0 fixed a precision bug in ComfyUI's own SheetSage2 code that made transcriptions drift off the beat partway through a song ([release notes](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.37.0), [issue #16392](https://github.com/Comfy-Org/ComfyUI/issues/16392)). The fix is in ComfyUI, not in the model file, so a fresh `sheetsage2_bf16.safetensors` download does not include it. Check your version under Settings → About.
- No extra Python packages. Split mode's quiet-spot search uses numpy, which ComfyUI already ships.

## Install (ComfyUI)

1. **Delete the old folder** `ComfyUI/custom_nodes/abc_cleaner/` completely. Don't copy over it: old files (such as the removed fault code) or a stale `__pycache__` can linger.
2. **Paste the new `abc_cleaner` folder** from the zip into `ComfyUI/custom_nodes/`. You should end up with `ComfyUI/custom_nodes/abc_cleaner/__init__.py` and `ComfyUI/custom_nodes/abc_cleaner/web/js/abc_cleaner_toast.js`.
3. **Restart ComfyUI** fully; reloading the browser tab is not enough. Then hard-refresh the browser page (Ctrl+F5) so the new toast script loads.
4. **From 0.10.0: in each saved workflow, delete the old node and add it again**, then reconnect it and save. (0.11.0 only *appends* inputs at the end, so a 0.10.0 workflow keeps its values; the new inputs get their defaults.) ComfyUI stores widget values by position. 0.10.0 removed `debug_force_overlap_fault` and added `vote_overlap` and `trim_noisy_tail`, so an old node's saved values would land in the wrong boxes. Bad values fall back to defaults, but only a fresh node is guaranteed to be right.
5. **0.13.2: delete and re-add the multi-pass node in each saved workflow again.** 0.13.2 removed the unused `seed` widget, which sat between `bars_per_line` and `max_duration`. Saved workflows map widget values by position, so an old node's values after `bars_per_line` would shift by one slot, or by two if ComfyUI also saved the `control_after_generate` dropdown that it adds under `seed`. Delete the old node, add it again, reconnect it, check the settings, and save.

The nodes appear under **model / conditioning / yue2**, next to the built-in SheetSage2 and YuE2 nodes:
- **SheetSage2 Song to ABC (cleaned, multi-pass)** (class id SheetSage2MultiPassABCCleaner; called "SheetSage2 Multi-Pass ABC (Cleaned)" before 0.13.5; the only node since 0.13.2; the old manual "SheetSage2 ABC Cleaner" test node was removed)

The official `sheetsage2_bf16.safetensors` encoder is loaded with ComfyUI's **Load Audio Encoder** node as usual (`ComfyUI/models/audio_encoders/`).

## Install from GitHub

This repository is the node folder that goes in `ComfyUI/custom_nodes/`. SheetSage2 and YuE2 are **not** included: they are ComfyUI's own built-in nodes (**SheetSage2 Audio to ABC**, **Load Audio Encoder** and **YuE2 Generate Music**), so you need a ComfyUI version that has them (v0.37.0 or newer, see [Requirements](#requirements)) and the `sheetsage2_bf16.safetensors` encoder.

**With git** (recommended, easy to update later):

1. Open a terminal in `ComfyUI/custom_nodes/` (on Windows portable, `ComfyUI\custom_nodes\` inside the portable folder). If an old `abc_cleaner` folder is there, delete it first (see step 1 of [Install (ComfyUI)](#install-comfyui)).
2. Clone the repository into a folder named `abc_cleaner`:

   ```bash
   git clone https://github.com/atomicdog602/SheetSage2-multipass-abc-cleaner-for-ComfyUI.git abc_cleaner
   ```

3. **Restart ComfyUI** fully, then hard-refresh the browser page (Ctrl+F5).

To update later, open a terminal in `ComfyUI/custom_nodes/abc_cleaner/` and run `git pull`, then restart ComfyUI and press Ctrl+F5.

**Without git:** on the GitHub page, click **Code → Download ZIP** and extract it. Open the extracted folder until you reach the one that directly holds `README.md`, `__init__.py` and `comfy_node`, and move that folder into `ComfyUI/custom_nodes/`. You don't need to rename it: the default name GitHub gives it (`SheetSage2-multipass-abc-cleaner-for-ComfyUI-main`) works fine. Check that you have `ComfyUI/custom_nodes/<folder>/comfy_node/__init__.py` (not nested one level deeper). Then restart ComfyUI and press Ctrl+F5.

**Only one copy:** keep just one copy of the cleaner in `custom_nodes`. If you install a new copy under a different folder name, move or delete the old one first, and keep any backup outside `custom_nodes`, or ComfyUI may load the wrong copy.

If you are updating from an older version, also see steps 4 and 5 of [Install (ComfyUI)](#install-comfyui) about re-adding the node in saved workflows.

### Load the example workflow

The ready-made workflow is `example_workflows/sheetsage2_cleaner_v0_13_10.json`, with **ABC Cleaner Advanced Settings** already wired in. Any of these works:

- **Drag and drop:** drag the `.json` file onto the ComfyUI page.
- **Templates:** newer ComfyUI versions list a custom node's `example_workflows` automatically under **Workflow → Browse Templates**.
- **Workflows sidebar:** copy the `.json` into `ComfyUI/user/default/workflows/` and it appears in the **Workflows** list in the sidebar.

Then pick your song in the **Load Audio** node (the workflow has a placeholder name, `your_song.mp3`) and click Run.

## Workflow (covers)

```
Load Audio ──────────────────────────────┐
                                         ▼
Load Audio Encoder                  SheetSage2 Song to ABC (cleaned, multi-pass)
(sheetsage2_bf16.safetensors) ──────► audio_encoder / audio / mode
                                         │
                                         ├─ abc         ──►  YuE2 Generate Music (abc)  [normal cleaned ABC]
                                         ├─ report      ──►  Preview as Text
                                         ├─ raw_passes  ──►  Preview as Text (optional)
                                         ├─ lyric_tags  ──►  Preview as Text (section start times for your lyric tags)
                                         └─ abc_yue2    ──►  Preview as Text, or YuE2 Generate Music (abc) [YuE2-format copy]
```

1. **Load Audio**: the reference song. Use the **original song with vocals** (see [Tips](#tips-for-good-results)).
2. **Load Audio Encoder**: `sheetsage2_bf16.safetensors`.
3. **SheetSage2 Song to ABC (cleaned, multi-pass)**: connect `audio_encoder` and `audio`, then set the inputs below.
4. Wire the **abc** output to **YuE2 Generate Music** → `abc`. That socket is a plain STRING. This node marks `abc` as a list output, the same as the built-in SheetSage2 Audio to ABC node, so YuE2 runs once per audio batch item with a single ABC string. Do not wire `report` or `raw_passes` into YuE2.
5. Continue the usual YuE2 graph (conditioning → Empty YuE2 Latent Audio with the `seconds` output → sampler → decode).

### Offset policy

Pass *i* is a **duration-preserving start-shift** of `i * offset_ms` milliseconds (0, 120, 240, 360, 480 ms with the defaults). Silence is padded at the start, and the same number of samples is trimmed from the end. Every pass therefore has the same length, and SheetSage2's duration-based ABC rebuild stays comparable. The cleaner then aligns bars and drops leading and trailing rest artifacts that only some passes contain. Setting `offset_ms` to 0 skips the extra passes, since the model would just repeat itself.

The official encoder has no seed. (Up to 0.13.1 the multi-pass node had an optional **seed** widget for forks whose `generate_abc` accepts `seed`; it was removed in 0.13.2. The library function still has a `seed` argument.)

### Node inputs

**SheetSage2 Song to ABC (cleaned, multi-pass)**, in widget order:

| Input | Default | What it does |
|---|---|---|
| audio_encoder | (socket) | `sheetsage2_bf16.safetensors` from Load Audio Encoder. |
| audio | (socket) | The song (AUDIO). |
| mode | full (since 0.13.4; was melody) | SheetSage2 mode. `full` also transcribes the chord/harmony part (the `Ins` voice); `melody` keeps it lighter. It is **not** a vocals-vs-instrumental switch; that is `vocal_to_ins`. Use the same mode on YuE2 Generate Music. `ar_lora_inst_v3abc` needs `full`. |
| passes | 5 | Offset transcriptions to vote (1–9; 1 = cleanup only). |
| offset_ms | 120 | Milliseconds between pass start-shifts (0–2000). |
| max_rest_bars | 1 | Max consecutive whole-rest bars kept (both voices). |
| max_internal_rest | -1 | Max rest inside a bar in L units (-1 = half a bar). |
| drop_minority_insertions | on | Drop bars that fewer than a majority of passes have. |
| drop_minority_min | 0 | Passes needed to keep a bar (0 = ceil(N/2)). |
| structure_aware | on | Prefer a 4/8-bar phrase grid when aligning. |
| phrase_vote | on | Take mixed or low-confidence phrase windows whole from one pass. |
| phrase_len | 4 | Phrase window length for phrase_vote (2–16). |
| refill_sparse | on | Refill gappy low-vote bars from a denser pass. |
| copy_ins_to_vocal | on | Only when Vocal is all rests: copy Ins onto Vocal. |
| bars_per_line | 4 | Bars per output line. |
| max_duration | 420 (0.13.0; was 300) | Seconds; report-only duration check. 0 = skip. |
| pad_end_ms | 2000 | Silence appended to the audio end (0–10000 ms). 0 = off. |
| split_mode | on (0.13.0; was off) | Transcribe two overlapping halves and stitch them. See [Split mode](#split-mode). |
| split_overlap_s | 12.0 | **Minimum** seconds the halves share (4–60). 0.10.0 widens it automatically to fit the tempo (see below). |
| split_min_score | 0.60 | Overlap agreement (0–1) needed to call the halves matching. |
| on_overlap_mismatch | best_guess | What to do below the threshold: `best_guess`, `error`, or `fallback_normal`. |
| vocal_to_ins | off | Move Vocal pitched notes into Ins and leave rests in Vocal (instrumental covers). |
| **vote_overlap** (new in 0.10.0) | off | Split mode only: in the overlap bars, let half 1, half 2 and the full-song reference pass vote bar by bar instead of a hard cut. |
| **trim_noisy_tail** (new in 0.10.0) | off | Conservatively remove a short run of chaotic or low-agreement bars at the very end (at most 8 bars and at most 10% of the song). Listed in the report. |
| **silence_rests** (new in 0.11.0) | on | Find where the music starts and stops (50 ms loudness slices) and turn bars that lie entirely in leading/trailing silence into rests. Only true silence near the noise floor counts, so fade-outs keep their notes. The audio is not changed. |
| **trim_silence** (new in 0.11.0) | off | Instead, cut the leading/trailing silence from the audio before transcription (keeps 0.25 s before and 0.5 s after the music). |
| **reject_outlier_passes** (new in 0.11.0) | on | Drop a pass that is far messier than the others, or agrees far less with them, before voting. Needs 3+ passes, never drops a majority, and each drop is a WARNING. |
| **inline_odd_meters** (new in 0.12.0) | off | Write real odd bars (a 2/4 or 3/4 bar inside 4/4 that most passes wrote) as short bars (since 0.13.7 with the `M:` change on its own line, in both voices) instead of padding them with rest. Since 0.13.7, short bars that all passes agree on are kept as short bars even when this is off; the switch also keeps the less certain ones. When off, a HINT names the padded bars. |
| **drop_echo_licks** (new in 0.12.0) | off | Rest out an Ins bar that only repeats the previous bar's Vocal lick (SheetSage2 timing glitch; after `vocal_to_ins` the lick would play twice). When off, a HINT names the bars. |
| **rebar_odd_meter** (new in 0.12.0) | off | Re-bar a song whose melody repeats in a cycle the bar line does not fit (Take Five's 5 beats read as 4/4) to that meter. Basic: notes are kept, only bar lines move. When off, a HINT gives the cycle (only when re-barring can help; otherwise the report says plainly it can't). |
| **drop_inserted_repeats** (new in 0.12.1) | off | When the ABC runs more than ~2 bars longer than the music, remove bars flagged "duplicated phrase ... possible insertion", most confident first, until it fits within ~1 bar. Never removes more than the excess; every removed bar is listed. When off, a HINT says when it would help. |
| **split_shift_s** (new in 0.12.1) | 0 | Split mode only: move the split point this many seconds (+ later, - earlier), snapped to a bar line and kept inside the middle 40-60%. The report suggests ±(half the overlap + one bar) when the stitch score is below 0.80. |
| **save_files** (new in 0.12.1) | on | Save the cleaned ABC and the report to `<ComfyUI output>/abc_cleaner/<song>_<YYYYmmdd_HHMMSS>.abc` / `_report.txt`. The report lists the paths. |
| **reset_to_defaults_after_run** (new in 0.12.2) | on (0.13.0; was off) | Last widget. After a successful run, reset this node's widget settings to their defaults (the switch itself stays on; linked inputs such as audio are untouched; nothing resets after a failed or interrupted run). Needs the browser extension `web/js/abc_cleaner_reset.js`; restart ComfyUI and hard-refresh the page (Ctrl+F5) after installing. |
| **song_name** (new in 0.12.1) | "" | File name for the saves when the audio file name can't be found (the manual node has no audio, so this is its name). |
| **rest_vocal_duplicates** (new in 0.13.6) | off | Advanced. Turns Vocal bars into rests where they only copy the instrument line note for note (chord names stay). Worth a try if YuE2 gets stuck looping a part; it may or may not help. |
| **collapse_stacked_chords** (new in 0.13.6) | off | Advanced. Where several chord names are piled up in one bar (like `"D#m""A#m7""D#m"`), keeps one chord name for that bar (the one used most in it). Worth a try if YuE2 gets stuck looping a part; it may or may not help. |
| **instrumental_output** (new in 0.13.6) | sing | Advanced, last widget. `sing` = normal output. `band only` = the Vocal part becomes rests (chord names stay) for a backing track. `melody as instrument` = the sung melody moves into the instrument part (same octave) and the Vocal part becomes rests, so an instrument plays the tune. For the last two, leave the YuE2 lyrics empty. Changes both the `abc` and `abc_yue2` outputs. |

**Removed in 0.10.0:** `debug_force_overlap_fault` (and the CLI `--debug-force-overlap-fault`). The tests now inject overlap faults with test helpers (`tests/fault_helpers.py`).

**SheetSage2 ABC Cleaner** (manual node), in widget order: `pass1` (required), `max_rest_bars`, `max_internal_rest`, `bars_per_line`, then optional `pass2`–`pass5`, `drop_minority_insertions`, `drop_minority_min`, `structure_aware`, `phrase_vote`, `phrase_len`, `refill_sparse`, `copy_ins_to_vocal`, `max_duration`, `vocal_to_ins`, `trim_noisy_tail`, **`reject_outlier_passes`** (new in 0.11.0), then **`inline_odd_meters`**, **`drop_echo_licks`** and **`rebar_odd_meter`** (new in 0.12.0; all off), then **`save_files`** (on) and **`song_name`** (new in 0.12.1, last). The multi-pass node appends **`drop_inserted_repeats`**, **`split_shift_s`**, **`save_files`**, **`song_name`** after its 0.12.0 switches. It has no split inputs, since it never sees audio. Use the CLI's `--stitch` to join two halves you cleaned yourself.

**Outputs.** The multi-pass node returns `abc` (list output for YuE2), `report` (text), `raw_passes` (every SheetSage2 pass, labeled) and, new in 0.12.1, `lyric_tags` (timed section tags, one per line, e.g. `[0:25.9] B verse?`). The manual node returns `abc`, `report` and `lyric_tags`. Existing outputs keep their order, so old wires stay connected.

Any bad saved value in an input falls back to the default (for example, a number that an old workflow shifted into `on_overlap_mismatch`). A non-boolean in a switch counts as off.

### Manual cleaner node (removed in 0.13.2)

The old **SheetSage2 ABC Cleaner** node (paste passes by hand) was an early test build and has been removed. Everything it did is inside the multi-pass node. If an old workflow still contains it, ComfyUI shows it in red as a missing node: just delete it. The command line (`abc_cleaner.py PASS1.abc PASS2.abc ...`) still cleans ABC text you already have.

## CLI and library

```bash
python3 abc_cleaner.py pass1.abc pass2.abc pass3.abc pass4.abc pass5.abc \
    -o cleaned.abc --report report.txt [--trim-noisy-tail]
```

A single input runs cleanup only. Any number of passes is supported.

```python
from abc_cleaner import clean_abc
abc, report = clean_abc([text1, text2, text3, text4, text5], max_rest_bars=1, trim_noisy_tail=False)
```

Options:
- `--max-duration SECONDS`: default 420 (0.13.0; was 300); 0 skips the report warning.
- `--max-rest-bars`: default 1.
- `--max-internal-rest`: in L units; default a full bar.
- `--bars-per-line`: default 4.
- `--drop-minority-insertions`: default on; `--keep-minority-insertions` turns it off.
- `--drop-minority-min N`: 0 = ceil(passes/2).
- `--structure-aware`: default on; `--no-structure-aware` turns it off.
- `--vocal-to-ins`: default off.
- `--trim-noisy-tail`: default off.
- `--no-reject-outliers`: new in 0.11.0; keeps every pass in the vote.
- `--inline-odd-meters`, `--drop-echo-licks`, `--rebar-odd-meter`: new in 0.12.0, all off by default (same as the node switches). They also work with `--stitch`.
- New in 0.12.1: `--music-end-s S` (where the music ends; enables the tempo / length check the node does from audio), `--drop-inserted-repeats` (needs `--music-end-s`), `--split-shift-s S` (with `--stitch`; the CLI has no audio, so it only feeds the stitch hint), `--lyric-tags FILE`, `--song-name NAME`, `--save-dir DIR`, `--no-save-files`. By default the CLI also saves a time-stamped copy of the ABC and report to `$ABC_CLEANER_OUTPUT_DIR/abc_cleaner`, else an `abc_cleaner` folder next to `-o`.

**Stitch two halves.** The CLI can't cut audio, but it can join two halves you have already cleaned:

```bash
python3 abc_cleaner.py --stitch half1_cleaned.abc half2_cleaned.abc -o song.abc --report stitch.txt \
    [--split-overlap 12] [--split-min-score 0.6] \
    [--on-overlap-mismatch best_guess|error|fallback_normal] \
    [--shared-bpm 120] [--reference full_song_pass.abc] [--vote-overlap] [--trim-noisy-tail] \
    [--inline-odd-meters] [--drop-echo-licks] [--rebar-odd-meter]
```

- `--shared-bpm`: lock both halves to this tempo. Without it, the tempo is resolved from `--reference` and the halves.
- `--reference`: a single full-song pass, used for the shared tempo, the intro anchor and (with `--vote-overlap`) as the tie-breaker.

Exit code 0 means the halves were stitched; check the report's top banner for warnings. Exit code 3 means `Overlap not matching` with `error`, or with `fallback_normal`, since the CLI has no audio to re-run. The message goes to stderr. With `error`, it names the saved report file.

```python
from abc_cleaner import stitch_abc, OverlapMismatchError
abc, report = stitch_abc(half1_text, half2_text, overlap_s=12.0, min_score=0.6, on_mismatch="best_guess",
                         shared_bpm=None, reference_abc=None, vote_overlap=False, trim_noisy_tail=False,
                         inline_odd_meters=False, drop_echo_licks=False, rebar_odd_meter=False)
```

`clean_abc(...)` and `multipass.run_sheetsage2_multipass(...)` take the same three switches (default `False`).

## Tests

The test suite is not included in this GitHub repository. The notes below describe how the cleaner was tested during development.

```bash
python3 tests/run_tests.py          # whole suite
python3 tests/test_v10.py           # 0.10.0 checks only
python3 tests/test_v11.py           # 0.11.0 checks only
python3 tests/test_v12.py           # 0.12.0 checks only (one block per fix item)
python3 tests/test_v12_1.py         # 0.12.1 checks only (items 1-8, A-C, CLI)
python3 tests/test_v12_2.py         # 0.12.2 checks only (items 1-7; the JS part runs under node when installed)
python3 tests/test_v13.py           # 0.13.0 checks only (new defaults, split auto-skip, quiet-spot line, hints, junk passes)
```

The multi-pass node is tested with a fake `audio_encoder`, so the 1.4 GB weights and a GPU are not needed. Split mode uses a fake encoder that "transcribes" whichever stretch of a known song it is given, which tests the whole path:
- the reference pass
- cutting at a quiet bar line
- 5 passes per half
- tempo locking
- the intro anchor
- stitching
- all three mismatch choices
- saved error reports
- the toast
- the CLI

Overlap faults are injected by `tests/fault_helpers.py`; no test ABC is hand-corrected. The padding and split tests also run on a real torch tensor when torch is installed and are skipped otherwise.

## Tips for good results

- **Feed SheetSage2 the original song with vocals, not an instrumental or karaoke version.** SheetSage2 is trained to pick out the sung line. Without a singer it transcribes guitar and bass instead, which are rhythm parts (long runs of repeated `A4A4A4A4`), so YuE2 gets a much weaker melody to follow. On the Footloose test, the instrumental version lost the chorus hook entirely. For an instrumental *cover*, still feed the vocal original and choose an instrumental setting under `instrumental_output`.
- **`ar_lora_inst_v3abc` (Mothersuperior instrumental LoRA) needs mode = `full` and cot = `full`.** Set `mode` to `full` on this node *and* on YuE2 Generate Music, set cot to `full`, and turn `vocal_to_ins` on so the melody is in `Ins` and `Vocal` is rest-only. The LoRA goes only on the CLIP (AR planner) slot; the matching NAR LoRA goes on the MODEL slot.
- **`mode` is about chords, not singing.** `full` vs `melody` decides how much harmony SheetSage2 writes. `instrumental_output` decides whether the melody is sung or played as an instrument.
- **Read the top of the report first.** Any warning or error is in the banner at the very top, followed by the 5 weakest bars with timestamps. Listen around those times.
- **Match your lyric section tags to the report's section map.** It now shows start times (`m:ss`) at the locked tempo and a "Timed tags" line. Suppose your lyrics have a normal-length chorus where the song has a chant, a bridge, a solo and a double-length final chorus. YuE2 runs out of melody for your words and starts improvising. Give each section roughly the number of lines the map suggests, and leave instrumentals and breaks without lyrics.
- **Set YuE2's max_duration from the report.** Since 0.12.0 the report prints `Recommended YuE2 max_duration: N s` (ABC duration + ~5 s). Since 0.12.1 the warning uses the same +5 s margin: it fires when ABC + 5 s is above the node's `max_duration` and asks for that same number. The one-line verdict at the top repeats it.
- Keep the YuE2 style text free of a BPM; the ABC's `Q:` already sets the tempo.
- If a song ends in a mess (SheetSage2 rambling over a fade-out), try `trim_noisy_tail`.

## Polishing the ABC with an AI assistant

The cleaner gets the ABC most of the way there, but a few small hand edits often fix what is left. You don't need to know ABC notation yourself: an AI chat assistant that can read and edit text files (for example Grok, Gemini, Claude or ChatGPT) can make these edits if you give it the ABC file, the cleaner report, and a description of what you heard and at what time in the cover.

During testing, nearly 40 ABC files were edited by hand or written from scratch: about 18 for real covers and original pieces, and the rest as experiments with how YuE2 reads ABC. These are examples of edits that worked or helped:

- Key changes: On Livin' on a Prayer, the last chorus played in the wrong key. Adding the missing key change near bar 104 in both voices put that chorus back in key.
- Instrumentals: On Wish You Were Here, turning the vocal line into rests while keeping its chords made a backing track. Moving the vocal melody into the instrument line instead made YuE2 play the tune on an instrument without singing.
- Repeated phrases and chord labels: On Take Five, the opening vocal line duplicated the piano part and many chords were stacked on the same notes. Replacing those vocal bars with rests and removing the chord labels let one render follow the song for a few minutes, whereas the earlier version looped from the start.
- Unusual time signatures: On Money, the 7/4 riff had been spread across 4/4 bars. Rewriting those sections in 7/4 and keeping the guitar solo in 4/4 gave a usable cover that did not loop.
- Stutters and short pickup bars: On Rosanna, held notes had been written as fast repeated notes, and the short pickup bars before the choruses had been padded with silence. Merging the repeated notes and restoring the short 2/4 bars helped YuE2 pronounce the name better, though the lyrics still drifted.
- Original music: An assistant wrote a 90-second piano and violin piece in A minor for a charity commercial from a short description. It later extended the same ABC to about two and a half minutes by adding bars in the middle and keeping the original opening and ending.

An assistant can also spot problems in the ABC:

- Sour notes: On Layla, the recording sits between keys, and the piano coda put melody notes in D-flat over C chords, which sounded harsh. On Penny Lane, an isolated melody note clashed with the chord under it.
- Wrong octaves: On Fool in the Rain, the opening riff came out an octave too low. On Black Dog, the main riff jumped back and forth by two octaves.
- Stutters and repeated licks: On Hey Jude, bars 28–29 and 48–49 each repeated the same short lick, which could sound like a stutter around 1:30 and 2:36.
- Locating a glitch you heard: On Live and Let Die, a stray one-second voice at 1:59 was traced to bar 69, where the two halves of the song were joined and the passes disagreed. A wrong note in the repeating riff at 1:02 was traced to bars 37–42.
- Padded short bars: On Rosanna, stumbles before each chorus came from real 2-beat pickup bars that had been filled out to 4/4 with silence. Rerunning the cleaner with `inline_odd_meters` fixed those stumbles.
- Phantom vocals: On Live and Let Die, bar 69 falls at a sudden drop into a quiet instrumental stretch with no vocal notes, and with an empty lyrics box YuE2 slipped in a brief voice there. On Red House, a few stray notes in an otherwise empty vocal line confused YuE2.
- Arrangement buildup: In the charity piano and violin piece, YuE2 grew more intense and added extra violins. The score was fine; naming the instruments exactly in the style prompt (`chamber duet, solo piano, single solo violin, sparse, intimate, flat dynamics, no vocals`) kept it to one quiet violin.

Ask the assistant to check afterwards that every bar in both voices still adds up to the bar length in `M:` and `L:`. A bar that is too long or too short is the most common way a hand edit breaks a render. Keep a copy of the original ABC so you can compare the two in YuE2 with the same seed.

## Reading the report

Start with the warnings at the top, then look at the weakest bars and listen around their timestamps.

Many low-confidence flags on the instrument line are normal during improvised solos. Each transcription hears free playing a little differently, so the passes disagree more often. This does not mean the ABC is bad.

## Known limits

- **Odd meters.** Songs in 5/4, 7/4 or 9/4 should be expected to give an unusable YuE2 cover in most cases, but not always. SheetSage2 writes bars of three or four beats, and YuE2 tends to loop on these songs.
- **Alternating meters do not fix odd meters.** We tried alternating `M:3/4` and `M:4/4` bars to imitate 7/4, and alternating `M:2/4` and `M:3/4` bars to imitate 5/4. The 7/4 test broke down after about 11 seconds. The 5/4 test broke down after about 3.3 seconds. Both drifted back to 4/4. Occasional real short bars, such as the 2/4 bars in Rosanna, can still work.
- **6/8 works.** In tests, 6/8 songs such as House of the Rising Sun still sounded like the original when written as 3/4. No special setting is needed.
- **Cross-rhythms.** A riff that keeps cycling against a different drum beat, such as the triplet and straight rhythms in Black Dog, is difficult for SheetSage2 to write in a simple meter.
- **Dense choirs and overlapping vocals.** On Man in the Mirror, SheetSage2 flattened a long stretch of overlapping gospel vocals into one chord and mixed up the lead and backing parts. The resulting cover sounded repetitive.
- **Bends and expressive playing.** SheetSage2 writes a single melody line on a fixed grid. Bends, slides, vibrato and double-stops can be flattened or written as separate notes.
- **Recordings between two keys.** When a recording is tuned between two semitones, as in the piano ending of the 1970 recording of Layla, SheetSage2 can write the melody in one key and some chords in another, which causes clashing notes.
- **Songs with several distinct parts.** The cleaner locks one tempo for the whole song and writes instruments to one `V: Ins` line. If a song changes tempo and switches instruments, as Layla does when it moves from rock to a slower piano ending, YuE2 may not make that change.
- **YuE2's output can vary by seed.** See [YuE2 Quirks & Seed Luck](YUE2_QUIRKS.md).

## Recent test results

These are short notes from tests of earlier versions, not a fresh test of every song on 0.13.10.

| Song | Version and test | Result |
|---|---|---|
| Pride and Joy | 0.13.7, split mode | Good. The shuffle survived and junk 2/4 bars at the start and end were removed. No problems were heard in either the cleaned or the plain version. |
| Hotel California | 0.13.7, split mode | Good, no warnings. The key change and the long twin-guitar outro were kept. It sounded essentially the same as plain. |
| Johnny B. Goode | 0.13.8, non-split | Good. The fast tempo, intro riff, solo and stop-time chorus came through cleanly. |
| The Sound of Silence | 0.13.8 | All six real 2/4 bars were kept. In that test, part of the quiet ending was cut off. Later trailing-rest handling keeps ringing endings up to where the music ends. |
| Feels So Good | 0.13.9, instrumental | The cleaner handled the silence before and after the music and kept the fast runs. That run also stacked chord names on rest bars, which a later 0.13.9 fix addressed. |
| Layla | 0.13.8, non-split | Questionable. A failed pass recovered on retry, but the song exposed the limits for recordings between keys and songs with several parts. |
| Red House | 0.13.9, with lyrics | Plain SheetSage2 worked much better than the cleaned ABC. Copying the lead guitar into the vocal line and losing section markers were the main causes. 0.13.10 turns that copying off by default and preserves the markers. |

To compare plain and cleaned results yourself, use the same `mode` for both, because `full` writes chords and `melody` does not.

## Songs tested

The cleaner was developed and tested on the songs below, from the 1950s to the 2010s and across rock, pop, blues, jazz, soul, reggae, punk, Broadway and rap. Most were tested on more than one version. The version column gives the latest version a song is known to have been tested on, where the notes say so. These are notes from development testing, not a fresh run of every song on 0.13.10.

| Song | Artist | What it tested | Version |
|---|---|---|---|
| Hey Jude | The Beatles | Split mode on a long song (about 7:00), pickup bar, long fade-out, real 2/4 bars | 0.13.6 |
| Billie Jean | Michael Jackson | Long intro, split mode, split_shift_s, lyrics | 0.13.4 |
| Footloose | Kenny Loggins | Fast tempo (about 180 BPM), instrumental vs vocal source recording | 0.12.0 |
| I Saw Her Standing There | The Beatles | Untrimmed file with leading silence (a faint lead-in), tempo re-lock | 0.13.4 |
| Bohemian Rhapsody | Queen | Several distinct sections, key change in the split overlap, half read at double tempo | 0.13.4 |
| Take Five | The Dave Brubeck Quartet | 5/4 odd meter, half read at double tempo | 0.13.6 |
| Norwegian Wood | The Beatles | 3/4 waltz, reference pass read 6/8, outlier pass, stray tail bars | 0.11.0 |
| Livin' on a Prayer | Bon Jovi | Mid-song key change (Em to Gm), 3/4 lead-in, slow fade-in and long fade-out | 0.13.6 |
| Jenkins piece | Karl Jenkins | 2/4 meter, short clip | 0.12.0 |
| Jenkins, Palladio-like piece | Karl Jenkins | Ringing ending, tempo-check false alarm | 0.12.0 |
| Jenkins, death metal version | (YuE2-generated) | Short song (2:27) in split mode, which led to the short-song auto-skip | 0.13.0 |
| Still | Geto Boys | Rap: SheetSage2 writes the beat, not the rapped words | 0.12.0 |
| B.O.B. | OutKast | Rap, fast tempo, all-2/4 ABC | 0.12.0 |
| Mission Impossible theme | Lalo Schifrin | 5/4, halves read 2/4 and 4/4, inline_odd_meters | 0.12.2 |
| Stairway to Heaven | Led Zeppelin | Long song (about 8:00) that speeds up, split mode | 0.12.2 |
| Free Bird | Lynyrd Skynyrd | Long song, sparse slow organ intro, real speed-up into the solo | 0.12.2 |
| Pride and Joy | Stevie Ray Vaughan | Shuffle / swing feel, split vs normal mode | 0.13.7 |
| Piano Man | Billy Joel | 3/4 waltz read as 3/4 and 6/8 by different passes | 0.13.4 |
| Blitzkrieg Bop | Ramones | Very fast tempo (175 BPM) | 0.13.4 |
| Girls Just Want to Have Fun | Cyndi Lauper | High female vocal. Passed on 0.13.10 (fresh GitHub install): `instrumental_output = melody as instrument` gave a fair instrumental cover even without `[instrumental]` in the lyrics | 0.13.10 |
| Eight Days a Week | The Beatles | Fade-in opening | 0.13.4 |
| Wish You Were Here | Pink Floyd | Minute-long quiet radio intro, halves read 4/4 and 2/4 | 0.13.5 |
| Money | Pink Floyd | 7/4 odd meter, cash-register intro | 0.13.5 |
| Blackbird | The Beatles | Real 1-beat (M:1/4) bars, inline_odd_meters | 0.13.6 |
| Hotel California | Eagles | Long song, key change, long twin-guitar outro, passes split between 2/4 and 4/4 | 0.13.7 |
| Fool in the Rain | Led Zeppelin | Split mode, intro octave fix, samba middle section | 0.13.6 |
| Rosanna | Toto | Real lone 2/4 bars, split point on a section change, fast lyric lines, split-mode % markers | 0.13.9 |
| Live and Let Die | Wings / Paul McCartney | Half read at half tempo in 2/4, real 3/4 bars, ringing ending, instrumental output | 0.13.9 |
| Red House | Jimi Hendrix | 6/8 blues, expressive guitar intro, nearly empty vocal line, % section markers, lyrics | 0.13.9 |
| Man in the Mirror | Michael Jackson | Dense gospel choir and overlapping vocals | 0.13.7 |
| Perfect | Ed Sheeran | Meter and rhythm batch | 0.13.7 |
| House of the Rising Sun | traditional (The Animals) | 6/8 written as 3/4 | 0.13.7 |
| Love on the Brain | Rihanna | Meter and rhythm batch | 0.13.7 |
| Three Little Birds | Bob Marley & The Wailers | Reggae feel | 0.13.7 |
| Black Dog | Led Zeppelin | Cross-rhythm (a 3/4 riff over a 4/4 beat) | 0.13.7 |
| 5/4 | Gorillaz | 5/4 odd meter | 0.13.7 |
| Layla | Derek and the Dominos | Busy arrangement, recording tuned between two keys, rock half then slower piano coda | 0.13.8 |
| The Sound of Silence | Simon & Garfunkel | Real 2/4 bars, quiet ringing ending, instrumental output | 0.13.8 |
| Johnny B. Goode | Chuck Berry | Fast tempo, intro riff, solo, stop-time chorus | 0.13.8 |
| Penny Lane | The Beatles | Trailing outro chord bars, beat-4 pickups, trumpet solo | 0.13.9 |
| Feels So Good | Chuck Mangione | Instrumental jazz, silence before and after the music, fast runs, beat-spaced chords | 0.13.9 |
| Shall We Dance? (from The King and I) | Rodgers and Hammerstein | Broadway cast recording with spoken dialogue mixed in, two key changes, many meter switches | 0.13.9 |

## Version summaries

Version: **0.13.10** (beta; the previous release was 0.13.9): 5:00 auto-split cutoff, `copy_ins_to_vocal` default OFF, `%` section marker preservation across all post-processing & re-barring, split-mode reference `%` alignment & rogue `% intro`/`% outro` scrubber, nearly-empty `V: Vocal` stray-bar cleanup, full COMBO/callback `reset_to_defaults_after_run` audit, default-wired Advanced Settings workflow, and doubled-chord collapse on `2/4 -> 4/4` rest bars. See [New in 0.13.10](#new-in-01310).

Previous release: **0.13.7** (beta; the previous release was 0.13.6): no widget changes. Near-empty Vocal fix, mode first on the Settings line, mid-song meter and key changes on their own lines, and real short bars kept. See [New in 0.13.7](#new-in-0137).

Previous release: **0.13.6** (beta; the previous release was 0.13.5): three new widgets at the end of the list (`rest_vocal_duplicates`, `collapse_stacked_chords`, `instrumental_output`), meter-fix and grade fixes. See [New in 0.13.6](#new-in-0136).

Previous release: **0.13.5** (alpha/beta numbering; the previous release was 0.13.4): 2/4 vs 4/4 meter fix (inside a run and between split halves), tempo change warning, odd-meter warning for many padded 3/4 bars, new node display name, bug-report email removed. See [New in 0.13.5](#new-in-0135).

Previous release: **0.13.4** (alpha/beta numbering; the previous release was 0.13.3): waltz (3/4 vs 6/8) pass fix, fairer weak-bar count, full is the default mode, and report fixes. See [New in 0.13.4](#new-in-0134).

Previous release: 0.13.2 (0.13.2): a grade line and a plain-English report, automatic YuE2-format copy (`abc_yue2`), a show_advanced switch that hides the technical settings, and the old manual node removed. See [New in 0.13.2](#new-in-0132). Earlier 0.13.2 work: unused `seed` widget (and its automatic `control_after_generate` dropdown) removed from the multi-pass node. See [New in 0.13.2](#new-in-0132-earlier-work).

Previous: **0.13.1**: framed banner at the top of the report when split mode is auto-skipped (clip under 3:00). See [New in 0.13.1](#new-in-0131).

Previous: **0.13.0**: new defaults (reset_to_defaults_after_run on, split mode on, max_duration 420), split mode auto-skips songs under 3:00, split_shift_s ignored note, quiet-spot line shows the pre-shift point, split_shift_s hint mentions the tempo check, junk passes left out of the odd-meter warning, and a "YuE2 limitations" section. See [New in 0.13.0](#new-in-0130).

Previous: **0.12.2**: warnings from discarded split halves no longer reach the top block, clearer fallback wording, a possible-odd-meter warning, YuE2 loop caution for inline meters, a "found nothing" line for rebar_odd_meter, correct pre-lock tempos in the stitch section, and the `reset_to_defaults_after_run` node switch. See [New in 0.12.2](#new-in-0122).

Previous: **0.12.1**: tempo-check and display fixes, a HINTS block and one-line verdict at the top of the report, `split_shift_s`, `drop_inserted_repeats` (off), a half-2 key sanity check, auto-save of the ABC + report, and a `lyric_tags` output. See [New in 0.12.1](#new-in-0121).

Previous: **0.12.0**. 0.12.0 is the fix list from the 0.11.0 stress tests (Footloose, Jenkins, I Saw Her Standing There, Bohemian Rhapsody, Take Five): tempo-check false alarms, faint lead-ins, overlap voting and keys, reference grids after tempo changes, edge rest rules, and three opt-in switches (`inline_odd_meters`, `drop_echo_licks`, `rebar_odd_meter`, all off). See [New in 0.12.0](#new-in-0120) and [Tested songs (0.11.0 stress tests)](#tested-songs-0110-stress-tests).

Previous version 0.11.0 added a tempo sanity check, automatic rests over leading/trailing silence (fade-outs kept), a fade-safe tail rule, kept key changes, compound-meter fixes, outlier-pass rejection and padding for real odd-meter bars. See [New in 0.11.0](#new-in-0110).

Version 0.10.0 had a smarter split mode: a shared full-song tempo, a quiet split point snapped to a bar line, an overlap scaled to the BPM, and an intro anchor. It also adds a warnings/errors banner and weakest-bars summary at the top of the report, timestamps in the section map, saved error reports, a ComfyUI toast, and optional `vote_overlap` and `trim_noisy_tail`. `debug_force_overlap_fault` is removed. See [New in 0.10.0](#new-in-0100).

## New in 0.13.10

1. **Auto-skip split mode under 5:00**: raised `SPLIT_AUTO_SKIP_S` from 3:00 (180 s) to 5:00 (300 s). Songs under 5 minutes automatically run all 5 voting passes in normal mode (no half-song stitch risk, full-song `%` section markers); songs 5:00+ still auto-split when `split_mode` is ON.
2. **`copy_ins_to_vocal` default OFF**: leaves `V: Vocal` cleanly chords + rests when SheetSage2 omits vocal notes instead of copying busy lead guitar or horn lines into `V: Vocal`. Still available as an opt-in switch in `ABC Cleaner Advanced Settings`.
3. **Preserve `%` section markers everywhere**: fixed `copy_ins_melody_to_vocal`, `convert_bars_meter` (`2/4 <-> 4/4`), `lock_mixed_phrases`, `refill_sparse_bars`, `reference_tiebreak`, `rest_out_slot`, `move_vocal_notes_to_ins`, and `rebar_abc_sections_to_meter` so no post-processing or re-barring step drops `bar.section`.
4. **Split-mode `%` alignment & rogue `% intro`/`% outro` scrubber**: split mode now aligns `%` markers from the full-song reference pass when available, scrubs any rogue Half-1 `% outro` or Half-2 `% intro`, converts mid-song instrumental-break `% outro` tags to `% interlude` (or removes rogue tags), and adds a soft informational note if a real `% outro` starts before 70% of the song.
5. **Clean up nearly-empty `V: Vocal` on vocal songs**: when `copy_ins_to_vocal` is OFF and `V: Vocal` is >= 95% rests (<= 5% stray bars while `V: Ins` carries the song), stray vocal notes move into `V: Ins` (where `V: Ins` rests) and `V: Vocal` stays cleanly 100% chords + rests with chords and `%` markers preserved.
6. **Full `reset_to_defaults_after_run` widget audit**: `web/js/abc_cleaner_reset.js` now handles ComfyUI v2 `["COMBO", {options, default}]` specs and invokes `w.callback` + `node.onWidgetChanged` so dropdowns like `instrumental_output` and `mode` reliably reset on both the main node and connected `ABC Cleaner Advanced Settings` subnode.
7. **Default-wired `ABC Cleaner Advanced Settings` workflow**: `example_workflows/sheetsage2_cleaner_v0_13_10.json` wires Node 9 into Node 3's `advanced_settings` input by default with `copy_ins_to_vocal` set to `false`.
8. **Collapse doubled identical chords on `2/4 -> 4/4` rest bars**: merges consecutive identical chord labels separated only by rests (e.g. `"G"z8"G"z8` -> `"G"z16`) while keeping distinct beat-spaced chords intact (`"E6"z8"F#7"z8`).

## New in 0.13.9

1. **Revert `max_internal_rest = -1`:** `-1` is back to full-bar / off for normal in-bar rests (only trims over-full-bar junk rests) so valid 3-beat leading rests before beat-4 pickups are never shifted early.
2. **Tempo check includes preserved trailing chord-only outro bars:** Preserved trailing chord/rest outro bars inside detected `music_end_s` are counted in the tempo check alongside the detected ring-out point, eliminating false `Poor`/`Questionable` downgrades on ringing endings.
3. **Renamed Advanced subnode:** Display title shortened to **ABC Cleaner Advanced Settings**.
4. **Moved `inline_odd_meters`:** Moved into **ABC Cleaner Advanced Settings** (main node slims down to 11 widgets; old workflows stay compatible).
5. **Settings header typo fixed:** Removed stray `k "collapse_stacked_chords"` from report Settings lines.
6. **Full `reset_to_defaults_after_run` audit & subnode reset:** When ON on the main node, resets BOTH the main node (11 widgets) AND any connected **ABC Cleaner Advanced Settings** subnode (24 widgets) back to their exact defaults.
7. **Instrumental-safe `%` section markers:** `melody as instrument` (and other instrumental modes) never leave vocal cues (`% verse`, `% chorus`, `% bridge`, etc.) in `abc_yue2`, preventing YuE2 phantom-chorus hallucinations.
8. **Systemic SheetSage2 `%` markers, `M:6/8` `L:1/32`, and beat-spaced chords on rest bars:** Real SheetSage2 `%` section markers (`% intro`, `% verse`, `% chorus`, `% interlude`, `% outro`) are parsed, voted across passes, carried through split-mode stitching, and emitted in `abc_yue2`; `M:6/8` keeps native `L:1/32` (24 L-units/bar) in `abc_yue2`; chords on emptied/empty rest bars keep their beat spacing (e.g. `"Dm"z4"Dm/E"z4"Dm/F"z4"Ebmaj7"z4`, `"F"z6"Bb"z6`) instead of piling onto beat 1.

## New in 0.13.8

Version **0.13.8** brings 10 stability fixes and UI improvements:

1. **Silence-aware trailing rest cap:** Preserves trailing chord-rest outro bars (such as quiet ringing acoustic/band endings) up to the detected music end instead of truncating them to 1 bar; only excess end-padding bars beyond the music end are capped.
2. **Per-pass `AbcRebuildError` resilience:** If a SheetSage2 pass throws `AbcRebuildError`, the cleaner retries that pass once with +500 ms extra end padding; if it still fails, only that pass is dropped and voting continues with the remaining passes.
3. **Lone `M:2/4` bar fixes (Rosanna):** Passes the raw full-song reference (`ref_raw`) into lone 2/4 bar planning, logs the fallback reason/match score in the report, allows majority agreement for rest-only short bars after the first note, and prevents `refill_sparse` from overwriting them.
4. **Nearly-empty Vocal handling:** Treats a nearly-empty Vocal line (only a few stray notes across substantial `Ins` melody) as empty and copies `Ins` cleanly.
5. **`copy_ins_to_vocal` vs `rest_vocal_duplicates` guard:** Skips `rest_vocal_duplicates` when `copy_ins_to_vocal` just populated Vocal from Ins so it cannot undo the copy.
6. **`max_internal_rest` default fix:** `-1` now caps internal rests at half a bar as documented in the tooltip.
7. **New `bypass_cleaner` switch (right above `split_mode`):** Runs one standard SheetSage2 pass with no cleaner transforms while still outputting standard ABC, YuE2 ABC, and a short report.
8. **Merged `vocal_to_ins` into `instrumental_output`:** Added `"blend melody and instrument"` as the 4th choice in `instrumental_output` (keeping `Ins` turnaround riffs/fills in vocal gaps vs `"melody as instrument"` clean rests).
9. **Slim main node face + optional advanced subnode:** Keeps 12 core widgets on the main node and moves 23 deep-tuning parameters into the optional `SheetSage2 ABC Cleaner (Advanced Settings)` subnode.
10. **Experimental section-aware `rebar_odd_meter`:** Re-bars detected odd-meter spans (like 7/4 verses) while leaving 4/4 sections (like solos) untouched, cleaning duplicate mid-bar chords and merging adjacent rests.

## New in 0.13.7

Beta. No widgets were added, renamed or moved; saved 0.13.6 workflows load unchanged. All four changes are default behaviour.

- **Near-empty Vocal line:** `copy_ins_to_vocal` now also fills a Vocal line that is only a few stray notes over a long stretch of music (judged per half in split mode, e.g. Red House). "Nearly empty" means: Ins has notes in at least 8 bars, Vocal has notes in at most 15% as many bars, and at most 1 Vocal note per 4 Ins bars. The stray-note bars are replaced by the Ins copy too (chord names kept). A Vocal line with real singing is never touched.
- **Settings line:** the report's Settings line now starts with the mode, e.g. `Settings: v0.13.7. Mode: full. Switches on: ...` (the mode is still listed under Values too).
- **Meter and key changes on their own lines:** a mid-song meter or key change is written like plain SheetSage does: an `M:2/4` or `K:Gm` line before the bar, in both voices, with the line broken where the change happens, instead of `[M:2/4]` or `[K:Gm]` inside the bar. This applies to the standard ABC and the YuE2-format ABC, and to `inline_odd_meters` output. (YuE2 stumbled after inline switches in Rosanna, Blackbird and Livin' on a Prayer.)
- **Real short bars are kept:** a short bar that all passes agree on (at least 3 passes), such as Rosanna's 2-beat bar at the end of each pre-chorus or Blackbird's 1-beat bars, is now kept as a short bar by default instead of being padded with rest. A short bar of rests only is kept too when most passes show it at the same point of the song (Rosanna's 2-beat rest after each chorus); it is never kept before the first note. Short bars with lower agreement are still padded, and `inline_odd_meters` keeps its meaning for them. SheetSage junk (`M:1/4` / `M:3/8` slivers, long `Z` rests, one-off meter switches only one pass shows) is still cleaned.
- **Split mode, 2/4 half joined into 4/4:** when one half is read in 2/4 and re-barred into 4/4, the pairing no longer runs through the song's real lone 2/4 bars. The half is lined up with the full-song reference pass; where the reference has a real 2/4 bar, that bar is kept on its own and the pairing restarts after it, so the rest of the song stays on the downbeat. If the half starts on the second half of a bar, its first bar gets 2 beats of rest in front. The Meter fix line in the report lists the kept bars.

## New in 0.13.6

Beta. Three widgets were added at the END of the list, so saved workflows keep their values (the new ones start at their defaults). The fuller write-up comes with the next documentation pass.

- **New widgets:** `rest_vocal_duplicates` (off), `collapse_stacked_chords` (off) and `instrumental_output` (sing / band only / melody as instrument). See [Node inputs](#node-inputs).
- **Meter fix tolerance** raised from 3% to 7.5% (inside a half and between halves), so halves read at 59 and 62 BPM are joined normally. The report says when a small tempo mismatch was caught.
- **Half-tempo half in a different meter** (bug fix): a half read at half tempo in 2/4 next to a 4/4 half is put on the shared tempo first, then compared, re-barred and stitched (no false odd-meter warning, no fallback).
- **Padded short bars:** when short bars padded with rests explain why the ABC runs long, the tempo check says so (instead of blaming repeated bars), the grade does not drop to Questionable or Poor for it, and the report recommends `inline_odd_meters`. The odd-meter warning also counts padded 1-beat bars in 2/4 songs.
- **Grade length check** is judged in bars or percent of the song, whichever is kinder (see the grade line below).
- **Split tips:** the plain tip keeps the suggested `split_shift_s` number; on songs under 5 minutes with a poor join, "turn split mode off" comes first.

## New in 0.13.5

- **2/4 vs 4/4 fix inside one run.** When the passes agree on the tempo (within about 3%) but some read the song as 4/4 and others as 2/4, the odd ones are re-barred to the meter most passes used (each 4/4 bar split into two 2/4 bars, or each pair of 2/4 bars joined into one 4/4 bar; notes over the new bar lines are split and tied, and a leftover odd bar is padded with rest) before the vote. Before, those passes scored 0.000 and were thrown out (Hotel California lost 2 of 5 passes in each half). On an even split the full-song reference pass decides, otherwise 4/4. The report's Removed/normalized section says which passes were re-barred.
- **2/4 vs 4/4 fix between split halves.** When one half comes back as 4/4 and the other as 2/4 at the same tempo, one half is re-barred to the full-song reference pass's meter (4/4 if that is unclear) and the halves are stitched normally, instead of falling back to normal mode with a false "possible odd meter" warning (Wish You Were Here).
- **Real odd meters are still caught.** If the passes are full of odd-beat bars (3/4 bars mixed into 4/4 or 2/4, the way SheetSage2 folds a 7/4 or 5/4 song), nothing is re-barred and the old warning and fallback happen as before. A 3/4 vs 4/4 mismatch between halves also behaves as before.
- **Tempo change warning (split mode).** When half 1 and half 2 read tempos on opposite sides of the shared tempo, each at least about 8% away (and not a half/double reading), a warning at the top says the song probably changes tempo, that one tempo for the whole song puts both parts off, and that the length check can still pass because the errors cancel out. Fix: cut the audio where the tempo changes (for example in Audacity) and run each part as its own song. The per-half tempo warnings point to it instead of suggesting split_shift_s. It counts as a warning that needs a look for the grade.
- **Odd-meter warning for many padded 3/4 bars.** When many bars (at least 8, or 5% of the bars, never fewer than 5) look like real 3/4 bars padded with rest and most passes agree on them, a plain warning says the song may be in 7/4 or 5/4 and suggests inline_odd_meters (Money). The detailed HINT that lists the bars is still there. A song with only a few such bars stays quiet.
- **New display name:** the node is now called "SheetSage2 Song to ABC (cleaned, multi-pass)". The class id (SheetSage2MultiPassABCCleaner), the widgets and the outputs are unchanged, so saved workflows load as before.
- **Bug-report email removed.** No contact address is shown anywhere for now. BUG_REPORT_CONTACT in report_view.py is empty; set it to a link later and the failure note shows it again.
- No widget, input or output was added, renamed or reordered (still 33 widget values). No reload of old workflows is needed.


**Known limit:** the 2/4 vs 4/4 fix assumes the passes are really in the same meter. If SheetSage2 writes a song that is really in 5/4 or 7/4 using only 4/4 and 2/4 bars (no short 3-beat bars at all) and the tempo matches, the cleaner may convert it to one meter without any warning. This should be rare. Songs like Money, where SheetSage2 leaves short 3-beat bars padded with rest, still get the odd-meter warning. If a song you know is in an odd meter comes out with no warning, check the "Meter fix" line in the report.

## New in 0.13.4

- **Waltz fix (3/4 and 6/8 count as the same meter).** SheetSage2 sometimes writes a waltz as 3/4 on some passes and 6/8 on others. Both have the same bar length, but the cleaner used to treat every bar of the "other" label as a glitch, so those passes scored 0.000 and were thrown out (Piano Man lost 2 to 4 passes per run). Now they are relabelled to the main meter and vote normally. The same goes for 2/2 vs 4/4 and 2/4 vs 4/8. Real short glitch bars (like an M:3/8 bar inside 3/4) are still removed.
- **Weak bars are counted against the passes that really voted.** If messy passes are left out, a bar is weak when 40% or fewer of the remaining passes agree (2 of 5, 1 of 3, 1 of 4, 3 of 9). In split mode each half uses its own count. With 5 voting passes nothing changes. The plain-words line now says, for example, "2 or fewer of 5 voting passes agree".
- **Weak-bar share printed with one decimal** (for example 5.5%).
- **"Questionable" now says why** (weak bars, a poor join, or a tempo that is off) instead of "check the warnings".
- **"Saved files" moved below the grade block**, in the node's report box and in the saved _report.txt.
- **Default mode is now full** (melody plus chord names). The report's YuE2 export line tells you which mode to set on YuE2 Generate Music, matching the mode the ABC was made in.
- **YuE2 export section comments fixed:** in full mode a vocal bar that is only a chord name over a rest (like "F#m"z16) now counts as a rest bar, so the song is no longer labelled one long verse.
- **Tempo re-lock:** when the tempo check re-locks the tempo, the grade, the ABC length, the max_duration line and the "Bars worth a listen" times are now worked out at the corrected tempo.
- **Split mode:** each half's tempo is the middle (median) reading of all its passes, not just the reference pass.
- **New warning** when leaving out messy passes leaves fewer than 3 passes to vote, with a tip (use the default 5 passes, or if you already used 5 or more, move the split with split_shift_s or turn split mode off).
- **New tip** when you used more than 5 passes, the grade is Questionable or Poor and the passes disagreed on the tempo: try again with the default 5 passes.
- **"Split landed on a section change"** is tagged "could be a false positive ... okay to ignore" when the halves still joined well (0.80 or better).
- No widget, input, output or node was renamed and the widget order is the same. Only the default of `mode` changed (melody to full).

## New in 0.13.3

Version numbers now use the alpha/beta scheme 0.13.x. The previous release, 0.13.2 (abc_cleaner 2.3.2), is this line's predecessor.

- **Fixed: the report stayed in the old layout on songs with an odd-meter bar.** When the cleaner marked a bar as a real short bar (for example a 2/4 bar inside 4/4, like Bohemian Rhapsody's bar 32), building the new report failed and the old-style report was shown without any message: no Grade line, no join score, no settings line. The report now uses the new layout on these songs too.
- **Visible note if the plain-English report ever fails again:** the top of the report says so, names the error, and asks you to report it. Your ABC is not affected.
- **Join read from the report text as a fallback:** in split mode, if the join score is missing from the run's details, it is read from the stitch score in the report (for example "stitch 0.74"), so the grade still counts the join.
- The settings line now reads Settings: v0.13.3.
- Settings, widgets and their order are unchanged, so existing 0.13.2 workflows keep working.

Version numbers: since 0.13.3 the builds use alpha/beta numbers 0.xx.x. Older notes used the "abc_cleaner 2.x" package numbers; they map like this: 2.3.2 = 0.13.2, 2.3.1 = 0.13.1, 2.3.0 = 0.13.0, 2.2.2 = 0.12.2, 2.2.1 = 0.12.1, 2.2.0 = 0.12.0, 2.1.0 = 0.11.0, 2.0.0 = 0.10.0. Still older package numbers (1.x) are kept as they were.

## New in 0.13.2

**After updating: delete the node and add it again** in each saved workflow (then reconnect it and save). Saved workflows remember widget values by position, and 0.13.2 moved the basic settings to the top and removed two widgets, so an old node would get shuffled values. Or simply load the current example workflow, `example_workflows/sheetsage2_cleaner_v0_13_10.json`.

- **Grade line at the very top of the report**: `Grade: Excellent` / Very good / Good / Acceptable / Questionable / Poor, plus one plain-English sentence. The weakest of these checks decides it: warnings (none = best; only "Okay to ignore" ones = Good at most), the join of the two halves (split mode only: 0.90 / 0.85 / 0.80 / 0.70 / 0.60), the tempo check (ABC length vs the song: within 1 bar or 1%, 2 bars or 2%, 4 bars or 4%, whichever is kinder; since 0.13.6 a length the tempo check calls OK never makes the grade worse than Good, and padding of short bars is not counted against it) and weak bars (bars with 2 or fewer of 5 passes agreeing: 2% / 5% / 10% / 15%).
- **"Set YuE2 max_duration to at least X seconds"** near the top (ABC length + 5 s, rounded up). The max_duration widget is gone; the CLI still accepts `--max-duration`.
- **Automatic YuE2 export**: new last output **abc_yue2** (L:1/16, Z rests, section comments, same notes). `abc` stays the normal cleaned ABC. With save_files on, both `<song>_<date>.abc` and `_yue2.abc` are saved. If the conversion ever fails, abc_yue2 carries the normal ABC and the report warns. The yue2_export switch and the CLI's need for `--yue2-export` are gone (the flag still works and does nothing).
- **show_advanced** (off by default): the node shows only mode, passes, split_mode, save_files, song_name, reset_to_defaults_after_run and show_advanced. Turn it on to see every other setting. Hidden settings keep their values, are saved and are used. reset_to_defaults_after_run never changes show_advanced.
- **Report**: settings line (version, switches that are on, changed values marked *), run time, "Join of the two halves score: .xx/1.00", what agreement means, each warning says what to do or "Okay to ignore", tips in plain words, "Bars worth a listen", a key above the per-bar table, section letters and lyric_tags explained, developer notes moved to "Technical details", and in split mode each half's full report moved to "Details" at the end.
- **vote_overlap is on by default.**
- Fixes: the SPLIT MODE header no longer appears when split mode was skipped (and uses the same m:ss as the skip line); a tempo re-locked by the tempo check is stated on the Shared tempo line; split_shift_s is always passed, so normal mode prints its "ignored" note; "low confidence" beside 5/5 votes now says which part (Vocal or Ins) is weak.
- Jenkins fixes: the possible-odd-meter warning ignores every pass that was rejected as an outlier (and passes with cleanliness 0.05 or less); after a pass is rejected the others keep their original numbers (the report says "pass 3 rejected" instead of renumbering).
- Every function in the code now has a short header comment (comments only, no behaviour change).
- Plain-English tooltips on every widget.
- **YuE2 lyric rigidity**: YuE2 follows the ABC's melody and phrasing closely, so lyrics that don't fit the original song's syllables can sound forced. For brand-new lyrics, give YuE2 an empty ABC (no melody guide) instead.

## New in 0.13.2 (earlier work)

- **`seed` widget and its `control_after_generate` companion removed from the multi-pass node** (SheetSage2 Multi-Pass ABC (Cleaned)). Official SheetSage2 `generate_abc` is greedy/deterministic and has no seed, so the widget did nothing. ComfyUI's frontend automatically adds a `control_after_generate` dropdown (fixed / increment / decrement / randomize) under any INT widget named `seed`; the package never declared it itself, so it goes away together with `seed`. The node's `generate` parameter and the pass-through to the library were removed too. The library functions in `multipass.py` keep their `seed` argument for backward compatibility (it defaults to none). The report line "SheetSage2 generate_abc is greedy/deterministic (argmax, no seed/temperature/top_p); diversity comes only from the audio offsets." is unchanged. The single-pass cleaner node never had a seed widget.
- **Install note: delete and re-add the multi-pass node in saved workflows.** ComfyUI stores widget values by position. `seed` sat between `bars_per_line` and `max_duration`, so in a workflow saved with an older version every value after `bars_per_line` (`max_duration`, `pad_end_ms`, `split_mode`, ...) would move one slot to the left (two if ComfyUI also saved the automatic `control_after_generate` dropdown under `seed`) and land in the wrong box. After installing, delete the old multi-pass node and add it again, reconnect it, check the settings, and save. Bad values fall back to defaults, but only a fresh node is guaranteed to be right.

- **Opt-in YuE2 export (`yue2_export`, off by default).** New BOOLEAN toggle on **both** nodes (manual SheetSage2 ABC Cleaner and SheetSage2 Multi-Pass ABC (Cleaned)), appended as the **last** widget after `reset_to_defaults_after_run`, so saved workflows keep their widget positions. The CLI has `--yue2-export`. When on, the cleaned ABC **output** is rewritten in YuE2's native dialect:
  - `L:1/32` becomes `L:1/16` and every duration is halved **exactly**. An odd 1/32 length becomes a half-unit (`C/`, `C3/2`), never rounded; the report says how many there were and where. Other source units (L:1/8, L:1/4) are rescaled to L:1/16 exactly too, and the report says so.
  - A bar that is one full-bar rest becomes `Z`; consecutive `Z` bars on one line merge (`Z2`, `Z3`, `Z4`).
  - No spaces between notes or around bar lines. Blocks of up to 4 bars per voice inside each section.
  - The header (X, T, M, L, Q, K) and the `V: ... name=...` definitions are kept; block lines are standalone `V: Vocal` / `V: Ins`.
  - Section comments from where the vocal sings: leading no-vocal run = `% intro`, vocal runs = `% verse` (a no-vocal gap of up to 2 bars inside a vocal run stays in the verse), middle no-vocal runs = `% solo`, trailing no-vocal run = `% outro`. A vocal run whose length is a multiple of 12 bars is split into 12-bar `% verse` pieces (as in the Pride and Joy example). 8-bar splits are not used, because they would cut 16-bar verses in half.
  - No notes are changed: accidentals, ties, chord symbols `[CEG]` and quoted chord symbols are kept exactly. Checked by expanding the export back to L:1/32 and comparing with the original bars (the Pride and Joy fixture matches the hand-made reference file exactly).
  - **Saved files:** with `save_files` on, the normal cleaned ABC is still saved as `<song>_<date>.abc`, and the YuE2 version is saved next to it as `<song>_<date>_yue2.abc`. The "Saved files:" line lists both. The ABC **output** of the node (and CLI `-o`) is the YuE2 version, so it can go straight to YuE2.
  - **Report:** one line near the top, under the verdict and the "Saved files:" line: `YuE2 export: ABC written in YuE2 format (L:1/16, Z rests, section comments), 117 bars at 128 BPM.`
  - Caveat: the section labels are guesses from vocal activity only; a long instrumental intro with a short vocal pickup is still labeled by that rule.

## New in 0.13.1

- **Split-skip banner at the top of the report:** when split mode is auto-skipped because the music is under 3:00, the report now starts with a framed all-caps banner, above the usual first line (the `CHECK: ...` / `OK: ...` verdict):

```
############################################################
###  SPLIT MODE SKIPPED - SHORT CLIP (2:27, UNDER 3:00)  ###
### Ran in normal mode. See "Split mode skipped" below.  ###
############################################################
```

  The time uses the same format as the detailed line. That detailed line (`Split mode skipped: clip is 2:27, under 3:00; ran in normal mode ...`) stays where it was, lower in the report. The banner appears in the node report output and in the auto-saved `_report.txt` (the `Saved files:` line stays directly under the verdict). The CLI has no split mode, so it never auto-skips. In a batch, each skipped item gets its own banner at the top of that item's part of the report. No banner when split mode runs normally or is off. Nothing else in the report changed.

## New in 0.13.0

Dropped by the user, **not built**: `force_meter` and half-beat 5/4 re-bar detection.

1. **New defaults:** `reset_to_defaults_after_run` on (both nodes); `split_mode` on (multi-pass node); YuE2 `max_duration` 420 (was 300; both nodes and the CLI `--max-duration`). Saved workflows keep the values stored in them; only newly added nodes get the new defaults.
2. **Split mode auto-skip under 3:00:** with split mode on, if the music (leading/trailing silence left out) is under 180 s, the run uses normal mode and the report says: `Split mode skipped: clip is 2:27, under 3:00; ran in normal mode (short songs stitch poorly). This was automatic: no setting needs changing.` (Jenkins 2:27 split stitched 0.53 with +16.6 s extra bars; normal mode was clean.)
3. **split_shift_s ignored:** when `split_shift_s` is not 0 but split mode is off or was auto-skipped, the report notes `Note: split_shift_s = +6 s was ignored because split mode is off (it only moves the split point in split mode).`
4. **Quiet-spot line:** it reports the quiet-spot result (the point before any `split_shift_s`); the separate `split_shift_s` line describes the shift.
5. **split_shift_s HINT:** now says to keep the run with the higher stitch score only if its tempo check is also OK (no tempo WARNING); a higher stitch score with a large tempo-check gap means bars were lost or added (Bohemian: -16.9 s stitched 0.78 but lost ~7 bars / 23 s; +16.9 s at 0.74 was the keeper).
6. **Odd-meter warning ignores junk passes:** passes with cleanliness ~0 (rejected as outliers or not) are left out of the 2/4-vs-4/4 disagreement (a single garbage pass reading M:2/4 fired it on Bohemian and Jenkins). Clean passes that read the other meter still count, even if rejected as outliers.

## New in 0.12.2

1. **Discarded split halves:** warnings and hints from a half whose result was thrown away (the split fell back to normal mode) are kept in the body but tagged `(from a discarded split half)`; they are not shown in the top WARNINGS block and do not count in the verdict.
2. **Fallback wording:** when the halves come back in different meters (e.g. M:2/4 vs M:4/4) the report says so and that the whole song was run in one piece (normal mode); it no longer advises settings that are already in effect.
3. **Possible odd meter:** when halves or passes disagree between M:2/4 and M:4/4, a WARNING says the song may be 5/4 or 7/4 ("this could be a false positive"). It is about the song, so it stays in the top block even when the halves are discarded.
4. **inline_odd_meters caution:** the HINT ends with a note that YuE2 may lose the bar count after an inline meter change and repeat a phrase (keep the padded version if the render loops). With the switch on and inline bars written, the report adds a Caution line.
5. **rebar_odd_meter on, nothing found:** the report now says `rebar_odd_meter is on but found no steady odd-meter cycle (strongest non-bar repeat: N beats, match X vs Y at the 4-beat bar); the song stays in 4/4.` (Half-beat cycle detection is deferred to 0.13.0.)
6. **Stitch "Tempo:" line bug:** it now shows each half's tempo as read, before locking (Stairway: half 1 read 76, not 83), matching the "Shared tempo ... readings:" line.
7. **reset_to_defaults_after_run** (BOOLEAN, off, last widget of both nodes): the node sends `abc_cleaner.run_done`; `web/js/abc_cleaner_reset.js` waits for the whole prompt to succeed (`execution_success`), then ~0.4 s later resets that node's widgets to the defaults from the node definition. The switch stays on, wired inputs are skipped, the Show Text boxes are never touched, and a failed or interrupted run resets nothing. The existing clear-on-Run of the report/ABC boxes is unchanged. After installing: restart ComfyUI and hard-refresh the browser.

## New in 0.12.1

Fixes from the 0.12.0 test songs, plus three conveniences. Small fixes that change the output are switches, **off by default**, with a HINT when they would have helped. New node inputs and the new output are appended at the end.

1. **Tempo check counts every removed leading rest bar** (the in-half collapse *and* the intro anchor's removed bars) and lets a final held note sound until the ring-out starts (Jenkins false alarm, 91.4 vs 94 BPM / -4.2 s). The line says what was counted.
2. **inline_odd_meters display:** the duration line adds up (`132 bars: 130 x 3.243 s + 2 x 1.622 s`), and the section map / timed tags use the real (shifted) bar times after inline short bars.
3. **Hints are visible:** a `>>> HINTS <<<` block right under the warnings banner; hints are `HINT:` lines (no longer `WARNING: hint:`). The inline-odd-meter hint says when all passes agree on the bar.
4. **rebar_odd_meter:** no suggestion when it would refuse (e.g. the cycle covers only 56% of Take Five); the report says plainly it can't help.
5. **One max_duration margin (+5 s)** for the warning and the recommendation.
6. **`split_shift_s`** (float seconds, default 0): moves the split point, snapped to a bar. A stitch score under 0.80 gives a HINT with ±(half the overlap + one bar) seconds; the report notes when the split landed on a section change.
7. **ABC longer than the music** ("Still", +7.1 s): wording fixed both ways; more than ~2 bars too long gives a WARNING (could be a false positive) about inserted repeats that points at the "duplicated phrase ... possible insertion" aberrations. **`drop_inserted_repeats`** (off) removes them most-confident-first until the ABC fits within ~1 bar, never more than the excess, and lists every bar.
8. **Key-change sanity between halves:** half 2's key is kept only when its notes clearly move to it (and more than half 1's do). Double-sharp/flat respellings raise the bar. A rejected change is re-spelled into half 1's key (same sound) and reported; a change kept on weak evidence gets a "could be a false positive" HINT.

Conveniences (on by default):

- **A. One-line verdict** as the first report line: `OK: 88 BPM, stitch 0.88, 92 bars, ABC 4:11, set max_duration 256 s` or `CHECK: 2 warning(s) below; ...` (`; N hint(s) below` when there are hints).
- **B. Auto-save** of the ABC and report to `<ComfyUI output>/abc_cleaner/`, named after the audio file (else `song_name`) plus date and time (`save_files`, on). The paths are listed under the verdict.
- **C. `lyric_tags` output** (last output on both nodes): the timed section tags, one per line. CLI: `--lyric-tags FILE`.

## New in 0.12.0

Fixes from the 0.11.0 stress tests (fix list items in brackets). Small fixes that change the output are switches, **off by default**; when a switch is off but would have changed something, the report has a `WARNING: hint:` line naming the bars and the switch. New node inputs are appended at the end.

Always on (bug fixes):

1. **Cleanliness is capped at 1.0** [1]. The raw score (used only to rank passes) can still go higher.
2. **Weakest bars use the bars actually chosen** [2]. After the phrase lock, sparse refill, tie-break or overlap vote swapped a bar, its votes and agreement are re-scored; in the stitch, a bar the overlap vote switched shows its own half's agreement.
3. **Finer-`L:` reference is rescaled, not skipped** [3], in the tie-break and in `vote_overlap`.
4. **Edge rest-out cutoffs** [4, 18]. Trailing side: a 1-vote bar up to confidence 0.22 is rested (Norwegian Wood's 0.21 after an outlier drop); 2-3 vote fade bars are still never rested. Intro side: 1-vote bars up to 0.20.
5. **Absolute-floor warnings** [5, 23]. A WARNING (could be a false positive) when the median pass cleanliness is below 0.55, the median pass-to-pass agreement below 0.25, or the median per-bar agreement below 0.60. Warn only.
6. **Overlap vote** [8, 12, 25]. The reference decides a disagreeing overlap bar only where it lines up with the neighbouring bars (local match ≥ 0.8); elsewhere the half whose bar had more votes wins (a tie keeps the cut). The reference is aligned inside the overlap, not on the song's first 16 bars.
7. **Pre-onset notes** [9]. In the bar where the music starts, notes that start more than 0.5 s before the music (SheetSage2 timing slack) and end by then + 0.5 s are rested. Tied notes are left alone.
8. **Section map** [10] splits a long section where a repeat of the section's start (or an earlier section's start) begins.
9. **Riffs** [11]. A riff bar one octave off its neighbours is replaced by a pass's reading in the riff's octave (only if a pass wrote one; otherwise reported). A riff that keeps repeating (a 1-bar riff, or 3 full rounds of a 3-bar riff) is no longer flagged as a "duplicated phrase".
10. **Rest collapse at the edges only** [13]. With several passes, `max_rest_bars` collapses rest runs only at the song's start and end; a rest run inside the song is a real break and keeps its length. The report names the collapsed bars. A single pass works as before.
11. **Phrase lock never takes a 1-vote bar** [14] over a bar with 2+ votes; the report says which bar was kept.
12. **Intro octave wording** [15]. In a split half it no longer says "no full-song reference pass".
13. **Tempo check false alarms** [16]. An ending that rings out (the tail after the last strong sound, up to 12 s) is accepted; collapsed leading rest bars are counted back in; no warning when every reading agrees and the raw passes' own lengths fit the audio; any remaining warning says "could be a false positive" (likely a ringing ending or empty bars the cleaner dropped).
14. **Faint lead-in = silence** [17]. A sustained stretch before the music about 40 dB or more below the music's typical level (a podcast left playing quietly) counts as leading silence; the report says so. The trailing side stays strict, so fades are kept.
15. **Reference on the right grid** [19, 22]. When the passes read double or half the reference's tempo, the tie-break re-bars the reference to the passes' grid first and scales the offset. After a tempo re-lock (156 → 160) the tie-break and the overlap vote follow the drift along the song. A half re-barred from double tempo also gets its per-bar agreements and votes mapped onto the new bars.
16. **Double accidentals** [20]. `^^F` / `__B` are written as plain notes that sound the same (`G`, `A`).
17. **One key change across the overlap** [21]. When the voted overlap mixes halves in different keys, the bars on the wrong side are respelled (same sound) and the key changes once instead of ping-ponging (Bohemian Rhapsody bars 54-59).
18. **Recommended max_duration** [26]. The report prints `Recommended YuE2 max_duration: N s` (ABC + ~5 s).

Opt-in (off by default, hinted when they would act):

- **`inline_odd_meters`** [6]: real odd bars as inline `[M:2/4] ... [M:4/4]` in both voices (only bars most passes wrote in that meter, padded in 0.11.0).
- **`drop_echo_licks`** [7]: rests out an Ins bar that echoes the previous bar's Vocal lick (Hey Jude bars 28-29, 48-49 style). Vamps (the Vocal repeating the lick) are not touched.
- **`rebar_odd_meter`** [24]: odd-meter cycle detection (note onsets on a half-beat grid; a cycle of 2-12 beats that does not fit the bar and clearly beats the bar length) is always on and gives a WARNING hint. With the switch on and the cycle holding over at least 60% of the song, the whole song is re-barred to that meter (notes unchanged, only bar lines move, with a pickup bar for the phase). This is basic; listen and check.

Tests: `tests/test_v12.py` (synthetic fixtures, one block per item).

## New in 0.11.0

Default behaviour changes only where listed. New node inputs are appended at the end (old widget values stay in place).

1. **Tempo sanity check.** The ABC's length (bar 1 to the last note at the locked `Q:`) is compared with where the music actually ends (silence excluded). Off by more than 1.5% and a bar: split mode re-locks to the halves' tempo when the halves agree with each other (within 1.5%) and sit closer to what the bar count implies, then stitches again; normal mode re-locks only when most passes agree. Otherwise a WARNING (beyond 2% and 2 bars) says the cover may drift. A gap too big to be a tempo error (over 25%) is left alone.
2. **Silence → rests, by default (`silence_rests`).** Loudness in 50 ms slices finds where the music starts and stops; bars that end before it starts, or start 0.5 s after it stops, become rests (using the locked tempo). Trailing bars are rested only when the ABC overshoots the music by at most 2 bars, so a wrong tempo can never cut real final bars. The old low-vote rule stays as a backup at the intro (bars with 1 vote and confidence ≤ 0.15 before the first well-voted bar).
3. **`trim_silence`** (off by default) cuts the silence from the audio instead.
4. **True silence only.** The threshold is 60 dB below the loud level, or 6 dB above the noise floor when that floor is at least 45 dB down. A long fade-out is quiet, not silent, and is kept.
5. **Tail rule.** A trailing bar is rested only with 1/5 votes and confidence ≤ 0.15; a 2/5 or 3/5 fade bar stops the walk. Then the output keeps at most **one** trailing all-rest bar (a rest with only a chord symbol counts as rest). The cap runs in the multi-pass node when `pad_end_ms` > 0 and on every split stitch; the manual cleaner and `clean_abc` keep their old default (`cap_trailing_rests=None`).
6. **vocal_to_ins.** A merge never stacks two notes with the same letter and octave but different accidentals (`[f'^f']`; Vocal wins). Ins notes in a bar with only 1/5 votes are dropped when the Vocal has notes there.
7. **Split tie-break.** With 3+ passes, a voice-bar with ≤ 2 votes may take another pass's reading when the full-song pass matches the surrounding bars strongly (≥ 0.8) and favours that reading by 0.10. Never invents notes.
8. **vote_overlap** never switches to a bar that had only 1 vote in its half.
9. **Clear on Run.** The web extension empties the Show Text / Preview boxes wired to the cleaner's outputs when Run is clicked. Only display-type nodes are touched.
10. **Compound meter.** 6/8 at `Q:1/4` is 3 beats a bar (Norwegian Wood at 93 BPM = 1.935 s a bar). 6/8 and 3/4 are treated as compatible in stitching, the intro anchor and the tie-break.
11. **Cleanliness and outliers.** The score now uses the share of odd-meter bars and real hitches, not raw `M:` field counts (Livin' on a Prayer passes went from 0.03-0.11 to 0.97). Then a pass far below the median score or agreement is rejected before voting (3+ passes, never a majority; the report maps the kept passes to their original numbers).
12. **Key changes kept.** Mid-tune `K:` (header-line or inline) survives voting, stitching and `vocal_to_ins`. Keys are voted per bar and written as inline `[K:x]` at the start of the bar in both voices; the report lists them. A key change on a trailing rest bar (`[K:Em]` after the last note) is dropped as junk.
13. **Odd-meter bars padded.** A real `M:3/4` lead-in with notes, present in most passes, is padded with rests to a full bar instead of dropped. One-pass slivers (`M:1/4`) are still dropped.
14. **Section map from Vocal** before `vocal_to_ins` moves it into Ins.
15. **Shorter report.** Repeated "expanded Z" lines collapse into one summary per pass (meter switches, key changes, Z count).

Tests: `tests/test_v11.py` (fixtures `tests/data/lop_keychange_pass.abc`, `tests/data/lop_kGm_patch.abc`).

## Tested songs (0.11.0 stress tests)

| Song | What it stress-tested | Result | Fix that came from it |
|---|---|---|---|
| Hey Jude (74 BPM, 422 s, split mode) | Pickup bar, long fade-out | Passed: fade kept real notes, stitch 0.955 | Tail rule never rests out 2-3/5 fade bars |
| Billie Jean (117 BPM, F#m, 146 bars) | Long intro | Low stitch score (0.722) but structurally correct; the stitch is inaudible | Cap trailing rest bars at one |
| Footloose (181 BPM; 174 BPM in the 0.11.0 stress test) | Fast tempo | Passed; 0.11.0 stress test: 174 BPM, stitch 0.864, pass | Weakest bars from chosen bars, cleanliness cap [1, 2] |
| Jenkins piece (103 BPM, 2/4) | Non-4/4 meter | Passed | — |
| Jenkins, Palladio-like (94 BPM) | Ringing ending | Stitch 1.000; the tempo WARNING was a false alarm | Ring-out accepted, no warning when every reading agrees and raw passes fit, "could be a false positive" wording [16] |
| I Saw Her Standing There (untrimmed) | ~5 s leading silence; intro junk | Tempo re-lock 156 → 160 worked; the intro junk came from a podcast left playing at low volume | Faint lead-in counts as silence, looser intro rest-out, pre-onset notes, reference follows the re-lock [9, 17, 18, 19] |
| Bohemian Rhapsody (71 BPM) | Half 2 read 143 BPM; key change in the overlap | Stitch 0.620; key ping-pong (bar 54 Eb, 55 A, 56 Eb, 57 A, 59 Eb); tie-break matched only 0.27 | Reference re-barred to each half's grid, overlap vote by votes when the reference does not fit, one key change, respelled doubles [8, 12, 19, 20, 21, 22] |
| Take Five (86 BPM = half of the true ~172) | 5/4 | Stitch 0.771; SheetSage2 only reads 4/4 | Odd-meter cycle hint, opt-in `rebar_odd_meter` [24] |
| Norwegian Wood (3/4, 93 BPM) | Reference pass read 6/8; one outlier pass; stray tail bars | Fixed in 0.11.0 | Compound-meter bar math and 6/8~3/4 compatibility; outlier rejection; 1/5-vote tail rest-out |
| Livin' on a Prayer (123 BPM, Em→Gm) | Key change dropped; 3/4 lead-in dropped; broken cleanliness scores | Fixed in 0.11.0 | Inline `[K:]` kept; odd-meter bars padded; cleanliness score fixed |

Re-test after 0.12.0: Hey Jude (fade, pickup; check bars 28-29 / 48-49 hints for `drop_echo_licks`), Take Five (cycle hint; try `rebar_odd_meter`), Bohemian Rhapsody (overlap keys and votes), and I Saw Her Standing There untrimmed (faint lead-in).

## New in 0.10.0

With every new option off and `split_mode` off, the cleaned `abc` is the same as in 1.7.0. The report changed: it now starts with the banner and the weakest-bars summary. Most 0.10.0 work is in split mode.

1. **`debug_force_overlap_fault` removed** from the node, `run_sheetsage2_multipass`, `stitch_abc` and the CLI. Passing it to `run_sheetsage2_split` raises a `TypeError`. The tests break overlaps with `tests/fault_helpers.py` instead (`inject_overlap_fault`, `stitch_with_fault`).
2. **Shared full-song tempo (split mode).**
   - One extra SheetSage2 pass on the whole clip (offset 0) gives a reference tempo, meter and intro.
   - The full-song pass and the two halves' `Q:` values are compared, and readings at **half or double** tempo are recognized (within 4%).
   - The locked BPM is the full-song value when it agrees with the others, otherwise the first agreeing reading. It is **never an average**.
   - A half-tempo half has its note lengths doubled and is re-barred; a double-tempo half is halved.
   - Both halves and the output carry the same `Q:`. `stitch_abc` writes the locked tempo instead of the old bar-weighted average.
3. **Intro anchor.**
   - Half 1 is compared with the full-song pass. If half 1 starts with an **extra rest bar** (or one too few), and the music lines up better without it, the leading rests are fixed. This was the "extra leading rest bar" bug.
   - An intro run that sits exactly **one octave off** the reference, and matches it once moved, is moved back. This is logged in the report.
   - Without a reference (normal mode, CLI without `--reference`), an **intro octave check** still runs. It compares the intro with later bars and only *reports* a possible octave jump; the notes are not changed.
4. **Quiet, bar-snapped split point and BPM-scaled overlap.**
   - `bar_s = 60 / bpm * beats_per_bar`. A missing tempo, or one outside 40–250 BPM, is treated as 120.
   - `trim_bars = ceil(2 / bar_s)`: the bars at each cut edge that are ignored when scoring (at least 2 s of audio).
   - `overlap_bars = 2 * trim_bars + 6`, so at least 6 bars are always compared.
   - `overlap = max(split_overlap_s, overlap_bars * bar_s)`, capped at **25% of the song**. If the *required* overlap would be over 25%, or the song is under 40 s, split mode is skipped cleanly: a normal run, with the reason in the report.
   - The split point is the **quietest bar line** within ±10% of the middle (RMS energy of the bar around it). It must be clearly quiet (below 60% of the median candidate); otherwise the bar line nearest the middle is used. It always stays within 40–60% of the song.
   - The stitch search window scales with the overlap: ±max(trim+1, overlap_bars/2) bars.
   - **`vote_overlap`** (optional): inside the overlap, where the halves disagree on a bar, the half closer to the full-song pass wins that bar.
5. **Errors and warnings.**
   - `OverlapMismatchError` messages always end with: *"Try a different configuration, like on_overlap_mismatch = best_guess or fallback_normal."*
   - Every WARNING / FALLBACK / ERROR line is repeated in a **banner at the very top** of the report: `!!! WARNINGS / ERRORS - read these first !!!`.
   - With `error`, the full report is **saved** as `abc_cleaner_overlap_error_YYYYmmdd_HHMMSS.txt` in ComfyUI's **output** folder, and the error message names the file. Outside ComfyUI it goes to `$ABC_CLEANER_OUTPUT_DIR` or `<temp>/abc_cleaner_reports`.
   - A `best_guess` join on a poor match sends a **toast** to the ComfyUI page (`PromptServer.instance.send_sync("abc_cleaner.warning", …)`, shown by `web/js/abc_cleaner_toast.js`). Old frontends without toasts get an alert.
6. **Report extras.**
   - **Weakest bars** right under the banner: the 5 lowest-agreement bars, with bar number, `m:ss.s` start time and agreement. In split mode each is labeled `half 1 vote`, `half 2 vote` or `overlap match`.
   - The **section map** shows start times at the locked tempo and adds a `Timed tags:` line you can copy next to your lyric tags.
   - **`trim_noisy_tail`** (optional, default off, last input on both nodes, CLI `--trim-noisy-tail`) removes a short run of chaotic bars at the end. Chaotic means many notes with wild leaps, or a span over two octaves, or low vote agreement while busy. A held last note or a sparse ending is never trimmed, and a run longer than 8 bars or 10% of the song is reported but left alone. On the real test songs it trims nothing.
7. Unchanged: `vocal_to_ins`, multi-pass voting and cleaning, and the three `on_overlap_mismatch` modes.

## New in 1.5.0: duration check, section map, end padding

None of these change the cleaned notes. For the same passes and settings, the `abc` output is byte-identical to 1.4.0 (checked on the Footloose and MIDI-render test songs). The one exception is the multi-pass node's trailing-rest trim described below.

**Duration check.** The second line of the report is the total ABC duration, for example:

```
ABC duration: 214.9 s (3:35)  [163 bars x 1.319 s/bar, Q:1/4=182, M:4/4]
Duration check: OK (within max_duration 300 s).
```

Seconds per bar are `beats_per_bar × 60 / BPM`, using `M:`, `L:` and the beat note in `Q:` (`Q:1/4=182`, `Q:3/8=60`, a bare `Q:182` is read as quarter notes). Each bar is timed from its actual content, so a short pickup bar counts as short. If the ABC is longer than `max_duration`, the report says so and suggests a YuE2 `max_duration` of at least the ABC length + 10 s.

**Section map.** After the Aberrations block, the report lists the song's sections with bar range, start–end time, bar count, label, a guessed role, and estimated lines and notes. It analyses the Vocal voice (Ins when Vocal is all rests). How it works:

1. Rest runs in the analysed voice of 4+ bars become `intro` / `instrumental` / `outro` rows; 2–3 bar runs become `break` rows; a single rest bar joins its neighbour.
2. Sung material is split into phrase groups wherever there is at least one bar of silence.
3. The most-repeated bars (the hook) are found by comparing every sung bar to every other. Dense runs of hook bars that recur at least twice are labelled `chorus?`.
4. Other sung sections get letters; two sections share a letter when their note sequences are similar. Roles such as `verse?`, `pre-chorus?`, `post-chorus?`, `bridge?` and `outro?` are guesses from position and repetition.
5. `lines` counts phrases separated by rests of half a bar or more (tiny 1–2 note fragments join the previous line; very long phrases count as about one line per 10 notes). `notes` is an approximate syllable count; tied notes count once.

If repetition is unclear, the map still lists sung vs instrumental regions and says so. Output on the Footloose test song (`tests/real/song2/cleaned_v8_report.txt`):

```
  bars      time        #bars  label role          lines notes
  1-23      0:00-0:30      23  -     intro             -     -
  24-36     0:30-0:47      13  A     verse?            5    38
  37-38     0:47-0:50       2  -     break             -     -
  39-43     0:50-0:57       5  B     pre-chorus?       2    15
  44-46     0:57-1:01       3  -     break             -     -
  47-63     1:01-1:23      17  C     chorus?           5    43
  64-66     1:23-1:27       3  -     break             -     -
  67-80     1:27-1:45      14  A     verse?            6    47
  81-89     1:45-1:57       9  D     pre-chorus?       4    30
  90-106    1:57-2:20      17  C     chorus?           5    40
  107-113   2:20-2:29       7  E     post-chorus?      3    24
  114-120   2:29-2:38       7  F     bridge?           4    32
  121-127   2:38-2:47       7  -     instrumental      -     -
  128-154   2:47-3:23      27  C     chorus?           8    66
  155-163   3:23-3:35       9  G     outro?            4    37
```

**End-of-audio padding (multi-pass node).** Audio that stops mid-note can crash SheetSage2 Audio to ABC ([ComfyUI PR #17464](https://github.com/Comfy-Org/ComfyUI/pull/17464)). Before any pass, the node appends `pad_end_ms` of silence (default 2000 ms) to each audio item, matching its channels, dtype, device and sample rate. Offset crops are applied afterwards; they trim from the end, so they now eat into the padding instead of the last notes of the song. Because the padding can add rest bars at the end, trailing bars where every voice is a whole rest are trimmed to at most one after cleaning (only when `pad_end_ms` > 0). The manual cleaner node and the CLI do not pad or trim.

## Split mode

SheetSage2 transcribes short clips more reliably than a whole 3–4 minute song. With **split_mode** on, for each audio item the node:

1. **Skips short clips.** Clips under 40 seconds, and songs with less than 5 minutes of music, run in normal mode. Songs skipped because they are under 5 minutes still run all voting passes.
2. **Runs one full-song reference pass** (offset 0, padded). This gives the song's tempo, meter and intro. If that pass fails, a WARNING is logged and the halves' own tempos are used.
3. **Plans the cut from the tempo** with `split_geometry` / `plan_split_bpm`. The edge trim and overlap scale with the BPM, the overlap is capped at 25% of the song, and the cut goes on a quiet bar line near the middle. If the needed overlap does not fit, it runs normal mode and says why.
4. **Runs the normal multi-pass vote and clean on each half.** Half 1 always gets at least 2000 ms of end padding, because a mid-note cut can crash SheetSage2. Split mode costs 2 × passes + 1 SheetSage2 calls.
5. **Locks both halves to the shared tempo** (re-barring a half/double-tempo half), then **anchors half 1's intro** to the reference pass.
6. **Stitches the two halves into one ABC.** There is one header with a single `X:`, `M:`, `L:`, `Q:` (the locked tempo) and `K:`, and both voices stay in sync. YuE2 gets one score, so there is no audio seam.

**When to use it:** long songs where the normal run looks right at the start but gets messy later. It makes the transcription more accurate. It does not change anything YuE2 does with the ABC.

### How the halves are stitched

- **Sliding the halves.** Half 2's bars are slid along the end of half 1, one bar at a time. The search starts where the overlap should be (overlap seconds → bars at the locked tempo, counted back from half 1's last bar with notes). It checks ±max(trim+1, overlap_bars/2) bars around that spot.
- **Scoring each position.**
  - Every overlapping bar pair is compared in **both voices**, using the same note-and-duration similarity as the vote, with accidentals ignored.
  - Pairs where both bars are rests count only a little.
  - The `trim_bars` bars at each cut edge (at least 2 s of audio, where SheetSage2 is least reliable) are not scored.
  - On a repetitive chorus, a tiny tie-break prefers the position closest to the expected one.
- **Bar-line offset.** If half 2 picked a different downbeat, the stitcher also tries moving half 2's bar lines by 1–3 beats (re-barring and tying as needed). It uses the moved version only if it scores at least 0.10 higher.
- **The join.** If the best score is at least `split_min_score`, the halves are joined near the middle of the overlap. The join prefers the start of a 4-bar line and a spot where the halves agree, and the ties at the join are repaired. With `vote_overlap`, disagreeing overlap bars are then decided by the full-song pass.
- **Header.** The tempo is the locked shared tempo. If `K:` differs, half 2's `K:` is written at the join. Halves with different `M:` cannot be joined and always raise an error.
- **Split in a silence.** If there's nothing to compare (half 1's music ends before the overlap and half 2 opens with rest), the halves are joined end to start, and the report says so.

### When the overlap does not match

If the best score is below `split_min_score`, **on_overlap_mismatch** decides what happens:

| Choice | What happens |
|---|---|
| **best_guess** (default) | Joins anyway at the best position, using half 2's bars for the whole overlap. A `WARNING: overlap NOT matching …` line names the output bar to listen around. It appears in the top banner, and a toast pops up in ComfyUI. |
| **error** | Saves the full report to ComfyUI's output folder and stops the queue with a readable message, ending with the saved path and the advice: `… Full report saved to: …/abc_cleaner_overlap_error_20261119_204512.txt. Try a different configuration, like on_overlap_mismatch = best_guess or fallback_normal.` |
| **fallback_normal** | Re-runs the whole song in normal (non-split) mode and returns that ABC. The report starts with the banner and `FALLBACK: Overlap not matching …`, and keeps both half reports for reference. |

A good overlap usually scores 0.8–1.0. 0.6 leaves room for a noisy bar or two while still catching a real mismatch.

### Report

The report opens with the **warnings/errors banner** (if any) and the **weakest bars**. Next comes `SPLIT MODE`, with these lines:
- clip length
- requested and used overlap
- threshold
- mismatch choice
- quiet spot
- split point
- shared tempo

Then come the **Split stitch** block (alignment, score, stitch bar), the intro anchor notes, the duration check, and the section map for the stitched ABC. The full-song reference pass and the cleaner report for each half come last. `raw_passes` labels every pass (`FULL-SONG REFERENCE`, `SPLIT HALF 1`, `SPLIT HALF 2`).

## New in 1.7.0: vocal_to_ins (instrumental covers)

`vocal_to_ins` is an optional switch, **off by default**. With it off, the cleaned ABC is byte-identical to 1.6.0. With it on, after cleaning (and after split-mode stitching) every pitched note is moved from the `Vocal` voice into `Ins` and replaced in `Vocal` with a rest of the same duration. `Vocal` keeps the same bar count and durations; only rests remain (quoted chord symbols stay on `Vocal`).

This is for **instrumental covers**: the YuE2 instrumental LoRA should see the melody in `Ins` and silence in `Vocal`. That LoRA must be used with mode/cot = **full**.

**Merge rule** (`Ins` is a single-line voice):

- Where `Ins` has a rest and `Vocal` has a note, the Vocal note is taken.
- Where both have notes that start and end at the same time (rhythms align), they are combined into an ABC chord `[..]` of that duration. Duplicate pitches are dropped, so a Vocal `C4` over an Ins `C4` stays `C4`, not `[CC]4`.
- Where both have notes but the rhythms do not line up, the **Vocal melody is kept** for that span (an Ins note that only partly overlaps a Vocal note is split, and the overlapping part is dropped).
- Where `Vocal` is already a rest, the Ins notes are left alone.
- Quoted chord symbols (`"Bb"`, `"G"`) stay on `Vocal` with the replacement rests — that is the official SheetSage2 layout the LoRA was trained on. Pitch chords such as `[CE]4` are notes and do move.
- Decorations and grace notes immediately before a moved Vocal note travel with it. Slurs around Vocal notes are dropped. Tuplets are re-emitted as explicit fractional durations rather than `(3` notation.
- Meter, key and `Q:` headers, mid-tune `K:`, and every bar's total length are preserved in both voices.

The flag is on every node that emits cleaned ABC (**SheetSage2 Multi-Pass ABC (Cleaned)** and **SheetSage2 ABC Cleaner**), added **last** so existing workflow widgets do not shift, and on the CLI as `--vocal-to-ins` (also works with `--stitch`). In split mode the move happens *after* the two halves are stitched, so the overlap comparison still sees the original Vocal/Ins layout. A monophonic score with no `V: Vocal` / `V: Ins` is left unchanged.

## Two-voice SheetSage2 ABC

Official SheetSage2 (`score_to_abc`) writes a two-voice score:

```
X:1
T:
M:4/4
L:1/32          (L can also be 1/16 — the cleaner normalizes every pass to the finest L)
Q:1/4=186
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:Bb
V: Vocal
"Bb"z32|"Bb"z32|"Bb"z32|"Bb"z32|
V: Ins
z28B,2B,2|B,12D4z4B,4_A8-|_A4B4B8B8B8|B8B4B8B4B8-|
```

In melody mode the Vocal part is often all rests but carries quoted chord symbols (`"Bb"`, `"Eb"`, sometimes two per bar). Those bars are kept. Rest collapsing only happens when *both* voices are rest-only and have no chords, so the voices stay bar-synchronized.

Spurious mid-tune `M:1/4` hitch bars (inserted in both voices, then `M:4/4`) are removed together. If a hitch contains real notes they are folded into a neighbour (replacing leading/trailing rests, or dropped when a tied note already continues in the next bar). Multi-bar `Z`/`Z2`/`Z3` are expanded on parse and written back as ordinary `z` (never `Z`). Consecutive rests inside a bar are merged into one token (`"Bb"z2z24z6` → `"Bb"z32`). `%` structure comments are dropped. Mid-tune `K:` is emitted only when the key at a group boundary changes.

## Code walkthrough (0.10.0)

A function-by-function guide to the package. **New in 0.10.0** marks 0.10.0 additions.

### Package layout

| File | Role |
|---|---|
| `__init__.py` | ComfyUI entry point. Re-exports `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS` from `comfy_node`, the main library functions, and **`WEB_DIRECTORY = "./web"`**, which tells ComfyUI to serve `web/js/*.js` to the browser. |
| `abc_cleaner.py` | The pure-Python library and CLI: parsing, alignment, voting, cleaning, reporting, split geometry, tempo locking, the intro anchor, stitching. No ComfyUI or torch imports, except optional `folder_paths` / `server` lookups inside try blocks. |
| `multipass.py` | Runs SheetSage2 on audio: offsets, padding, multi-pass, split mode, quiet-spot search. |
| `comfy_node/__init__.py` | The two ComfyUI node classes and their input definitions. |
| `web/js/abc_cleaner_toast.js` | **New in 0.10.0.** Browser extension that shows the split-mode warning toast. |
| `tests/` | `run_tests.py` (runner), `test_*.py` modules, `fault_helpers.py` (**new**: overlap fault injection for tests), and real/synthetic ABC data. |

### abc_cleaner.py: parsing and model

| Function / class | What it does |
|---|---|
| `Token`, `Bar` | A parsed ABC token (note, rest, chord, decoration, inline field…) and one bar of tokens with its meter, length, key and voice. |
| `parse_voice_id`, `voice_defs_from_header` | Read `V:` ids and the header's voice definitions. |
| `Tune` | Parsed tune: header lines plus `voices` (name → list of `Bar`), with `header_value`, `meter()` and `length()`. |
| `parse_meter`, `format_meter`, `parse_length`, `format_length`, `expected_bar_units` | `M:` / `L:` parsing and formatting, and how many L-units fill a bar. |
| `parse_duration_suffix`, `format_duration`, `render_rest` | ABC duration suffixes (`3/2`, `/`, `4`) ↔ fractions; write a rest of a given length. |
| `_parse_barline_end`, `_chord_pitch_id`, `tokenize_body`, `_event_indices`, `_apply_broken_rhythms`, `_apply_tuplets` | Tokenizer for the tune body: bar lines, chords, broken rhythms (`>`/`<`), and tuplets. |
| `split_header_body`, `_strip_edge_ws`, `_has_events`, `_make_full_rest_bar`, `tokens_to_voices`, `tokens_to_bars`, `parse_tune` | Split header from body, turn tokens into bars per voice (handling `V:` blocks and inline fields), and build a `Tune`. |

### abc_cleaner.py: alignment and voting

| Function | What it does |
|---|---|
| `bar_similarity`, `bars_near_identical` | Note-and-duration similarity of two bars (0–1). |
| `needleman_wunsch_align`, `_pair_score` | Global alignment of two bar sequences with gaps. |
| `cleanliness`, `_choose_reference` | Score a pass for hitches/rests/Z and choose the alignment reference. |
| `align_all_to_reference`, `align_all_sequences` | Align every pass to the reference on a shared bar grid. |
| `majority_pick`, `bar_confidence` | Per-slot vote: pick the winning bar and report votes, agreement and confidence. |
| `cheap_bar_similarity`, `_slot_or_bar_similarity`, `phrase_shuffle_similarity`, `_make_window_sim`, `tighten_phrase_insertions` | Phrase-aware alignment refinements (structure_aware). |
| `lock_mixed_phrases`, `_phrase_similarity` | phrase_vote: take a mixed phrase window whole from one pass. |
| `refill_sparse_bars`, `_bar_note_density`, `_longest_rest` | refill_sparse: refill gappy low-vote bars from a denser pass. |
| `minority_keep_min`, `build_pairs`, `pair_similarity`, `pair_is_collapsible`, `pair_has_notes`, `collect_voice_names`, `tune_voice_bars` | Two-voice slot helpers and the drop_minority threshold. |

### abc_cleaner.py: cleanup and rendering

| Function | What it does |
|---|---|
| `_clone_rest_bar`, `_set_token_duration`, `trim_internal_rests`, `pad_trim_bar`, `is_full_bar_rest`, `collapse_rest_runs`, `collapse_pair_rest_runs` | Rest control: trim long internal rests, pad/trim bars to the meter, collapse long whole-rest runs to `max_rest_bars`. |
| `_copy_token`, `copy_bar`, `length_frac`, `finest_length`, `scale_bar_to_length`, `scale_tune_to_length` | Copy bars and convert between `L:` units. |
| `merge_consecutive_rests`, `cleanup_ties`, `repair_invalid_ties` and the `_first_note` … `_drop_tie_on_note` helpers | Merge split rests and remove ties that point at rests or across voices. |
| `_prepend_replacing_leading_rests`, `_append_replacing_trailing_rests`, `_fold_hitch_into_neighbor`, `strip_meter_hitches` | Remove spurious `M:1/4` hitch bars and fold their notes into neighbours. |
| `equalize_voice_lengths`, `postprocess_bar` | Keep voices the same length; final per-bar normalization. |
| `copy_ins_melody_to_vocal`, `_primary_voice`, `_voice_has_notes` | copy_ins_to_vocal (only when Vocal is all rests). |
| `move_vocal_notes_to_ins` and helpers (`_parse_pitch_list` … `_merge_vocal_into_ins`) | vocal_to_ins (see the 1.7.0 walkthrough below). |
| `render_header`, `render_body`, `render_two_voice_body` | Write the official two-voice SheetSage2 layout. |
| `body_has_v_inside_bars`, `body_has_meter_switch`, `body_has_z` | Detection used in the report. |
| `CleanOptions`, `_dominant_meter_and_length` | Option bundle; choose the dominant `M:`/`L:`. |
| `detect_aberrations`, `_bar_has_notes`, `_dominant_phrase_phase`, `parse_q_bpm` | Flag aberrations (section-length, hitches) for the report and auto-drop. |
| `clean_abc(passes, …, vocal_to_ins, trim_noisy_tail=False, report_banner=True)` | The main entry: parse → align → vote → clean → post-process → render, plus the report. **0.10.0:** optional noisy-tail trim, intro octave check, per-bar agreements in `clean_abc.last_details`, and banner + weakest bars at the top (`report_banner=False` lets split mode add them once for the whole report). |

### abc_cleaner.py: duration and section map

| Function | What it does |
|---|---|
| `parse_tempo`, `bar_seconds`, `seconds_per_bar`, `format_mmss`, `abc_duration_info`, `duration_report_lines` | `Q:` → BPM, seconds per bar, bar start times, total duration, and the max_duration check. |
| `_analysis_tune`, `_tune_voice_lists`, `_bar_notes`, `_bar_ends_tied`, `_notes_lcs_ratio`, `analyze_sections` | Section analysis: repeated melody → letters and guessed roles, with start/end times. |
| `section_map_lines(analysis, tempo_q=None, tempo_note=None)` | The section map table. **0.10.0:** "Times use Q:…" note (locked tempo in split mode) and a `Timed tags: [m:ss.s] label role | …` line. |
| `trim_trailing_rest_slots` | Trim padding rest bars at the end (multi-pass node). |

### abc_cleaner.py: split mode, stitching (1.6.0 base)

| Function | What it does |
|---|---|
| `DEFAULT_SPLIT_*`, `OVERLAP_MISMATCH_CHOICES`, `STITCH_*` | Defaults and tuning constants. |
| `MISMATCH_ADVICE`, `strip_mismatch_advice` | **New.** The fixed advice sentence, and a helper that removes it (used when a message is re-wrapped, so it is never doubled). |
| `OverlapMismatchError` | `RuntimeError` whose message starts with `Overlap not matching:` and **always ends with the advice exactly once**. `.details` holds the score, threshold, bars and (0.10.0) `report` / `report_path`. |
| `plan_split(total_s, overlap_s, mid_s=None)` | Split times from a middle point (0.10.0: the middle can be given). |
| `normalize_overlap_mismatch` | Bad value → `best_guess`. |
| `key_signature`, `_split_pitch`, `_flatten_voice`, `_rebar_events`, `shift_voices_by_units` | Flatten a voice to timed events with explicit accidentals and re-bar it; used by the beat-shift check and (0.10.0) tempo rescaling. |
| `_norm_bar_for_stitch`, `_slot_stitch_score`, `_score_offset`, `_slots`, `find_overlap_alignment` | Score each bar offset (both voices, accidentals stripped, edge bars skipped) and find the best. |

### abc_cleaner.py: new in 0.10.0

| Function | What it does |
|---|---|
| `_valid_bpm` | A BPM within 40–250, else None. |
| `split_geometry(bpm, beats_per_bar, split_overlap_s)` | `bar_s`, `trim_bars = ceil(2/bar_s)`, `overlap_bars = 2*trim+6`, `overlap_s = max(split_overlap_s, overlap_bars*bar_s)`, `search_radius`, `min_split_total_s`. An invalid BPM uses 120. |
| `snap_to_bar` | Round a time to the nearest bar line. |
| `plan_split_bpm(total_s, bpm, beats_per_bar, split_overlap_s, mid_s)` | Full plan: refuses (with a reason) under 40 s or when the required overlap exceeds 25%; caps the overlap at 25%; snaps the middle to a bar line within 40–60%. |
| `tempo_relation` | Two BPMs → `same` / `half` / `double` / None (4% tolerance). |
| `resolve_shared_tempo(full_bpm, bpm1, bpm2)` | Picks the locked BPM (never averaged) and a length factor per reading (1, 2, 0.5, or None). |
| `_set_header_q`, `rescale_abc_durations`, `lock_abc_tempo` | Write the locked `Q:`; double or halve note lengths and re-bar a half/double-tempo reading (finer `L:` only when needed, trailing rest count kept). |
| `_PITCH_RE`, `shift_pitch_octave`, `transpose_bar_octave`, `_bar_pitch_heights`, `_median` | Octave helpers. |
| `_slot_silent`, `_leading_silent_slots`, `_window_score`, `_render_like` | Intro-anchor helpers. |
| `anchor_intro(abc1, reference_abc, …)` | Fix half 1's extra or missing leading rest bars and intro octave jumps against the reference; returns notes and `rest_shift` / `octave_bars`. |
| `intro_octave_warnings(voices, names)` | No-reference check: intro bars that match later bars only when moved an octave → report line; nothing changed. |
| `_align_reference`, `_vote_overlap_bars` | vote_overlap: line the reference up with the output and let it decide disagreeing overlap bars. |
| `_bar_intervals`, `_bar_note_count`, `find_noisy_tail`, `trim_noisy_tail_slots` | trim_noisy_tail detection (chaos / low agreement, capped at 8 bars and 10%) and removal. |
| `format_mmss_t` | `m:ss.s` timestamps. |
| `collect_report_warnings`, `finalize_report` | Gather WARNING / FALLBACK / ERROR lines and put the banner + weakest-bars summary on top. |
| `weakest_bars_lines`, `slot_agreements_from_meta` | Per-bar agreements → "Weakest bars" lines with times and labels. |
| `report_output_dir`, `save_report_file` | ComfyUI output folder (via `folder_paths`), else `$ABC_CLEANER_OUTPUT_DIR`, else `<temp>/abc_cleaner_reports`; timestamped, never overwrites. |
| `send_frontend_warning` | `PromptServer.instance.send_sync("abc_cleaner.warning", {title, message, kind, …})`; returns False outside ComfyUI. |
| `_tune_for_stitch`, `_format_q` | Parsing and `Q:` formatting helpers. |
| `stitch_abc(abc1, abc2, …, shared_bpm, edge_bars, vote_overlap, reference_abc, agreements1/2, trim_noisy_tail, save_report_on_error, report_banner, notify)` | The whole join: meter check, tempo lock, finer `L:`, BPM-scaled edge trim and search window, alignment with beat-shift, silence handling, the matched / best_guess / error / fallback decision (error saves the report), cut and tie repair, optional vote and tail trim, one header with the locked `Q:`, the report and a toast. Details are in `stitch_abc.last_details`. |
| `_build_parser`, `_write_outputs`, `_q_of`, `_main_stitch`, `main` | CLI. **0.10.0:** `--shared-bpm`, `--reference`, `--vote-overlap`, `--trim-noisy-tail`; `--debug-force-overlap-fault` removed. |

### multipass.py

| Function | What it does |
|---|---|
| `pass_offsets_ms` | Offsets for each pass (`i * offset_ms`). |
| `_is_torch_tensor`, `_torch_cat`, `_crop_samples`, `_to_numpy`, `_batch_size`, `_batch_item` | Tensor/array helpers (torch or numpy). |
| `shift_waveform` | Duration-preserving start shift. |
| `pad_end_silence`, `leading_silence_ms` | End padding; detect leading silence. |
| `normalize_abc_list`, `collect_abc_texts`, `_call_generate_abc` | Call SheetSage2's `generate_abc` (with seed only if supported) and normalize its output to a list of strings. |
| `run_sheetsage2_multipass(audio_encoder, audio, mode, passes, …, split_mode, …, vocal_to_ins, vote_overlap, trim_noisy_tail)` | Normal mode: N offset passes → `clean_abc` → trailing-rest trim → banner/weakest report. Split mode hands off to `run_sheetsage2_split`. |
| `audio_energy_envelope` | **New.** RMS energy in 50 ms windows. |
| `find_quiet_split_point` | **New.** Quietest bar line within ±10% of the middle (must be < 60% of the median), else the middle bar line. |
| `_tempo_of` | **New.** BPM and beats per bar from an ABC. |
| `run_sheetsage2_split` | **Rewritten.** Short-clip guard → full-song reference pass → BPM geometry + quiet split → halves → shared tempo lock → intro anchor → stitch → handles error (saves the full report, re-raises with the path) and fallback_normal (re-runs normal). Combines reports and raw passes. |

### comfy_node/__init__.py

| Function / class | What it does |
|---|---|
| `_max_duration_input`, `_trim_noisy_tail_input` (**new**) | Shared input definitions. |
| `_first`, `_safe_float`, `_safe_bool`, `_safe_choice`, `_safe_int` | Unwrap list inputs; fall back to defaults when a saved widget value is shifted or garbled. |
| (removed in 0.13.2) | Manual node: collect `pass1`–`pass5` (or a list), call `clean_abc` (with `trim_noisy_tail`), return `(abc list, report)`. |
| `SheetSage2MultiPassABCCleaner.INPUT_TYPES` | Multi-pass node inputs (fault input removed; `vote_overlap`, `trim_noisy_tail` added last). |
| `generate` / `_run` | Pass settings to `run_sheetsage2_multipass` (split settings only when split mode is on). An `OverlapMismatchError` is re-raised as a one-line `RuntimeError` (`SheetSage2 Multi-Pass split mode: Overlap not matching: … Full report saved to: … Try a different configuration, …`) shown in ComfyUI's error popup. |
| `NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS` | Registration. |

### web/js/abc_cleaner_toast.js

| Part | What it does |
|---|---|
| `import { app } … import { api } …` | ComfyUI's frontend modules (`../../../scripts/app.js`, `api.js`, relative to `/extensions/abc_cleaner/js/`). |
| `EVENT = "abc_cleaner.warning"` | Must match `WARNING_EVENT` in `abc_cleaner.py`. |
| `showWarning(detail)` | Builds the title and message (+ "Open the node's report output for details.") and shows it with `app.extensionManager.toast.add` (severity warn/error, 20 s). On old frontends without the toast API it falls back to `window.alert`. |
| `app.registerExtension({ name: "abc_cleaner.toast", setup() { api.addEventListener(EVENT, …) } })` | Registers once at page load and listens for the server event. |

### tests/fault_helpers.py (new)

| Function | What it does |
|---|---|
| `damage_voices` | Reverse and rotate (`shift`) or replace with seeded random sharpened notes (`scramble`) a range of bars in every voice. |
| `inject_overlap_fault(abc, fault, region, seed)` | Apply a fault to the first `region` bars of a half-2 ABC. |
| `stitch_with_fault(h1, h2, fault, region, **kw)` | Fault half 2 and stitch. If `shift` still matches on repetitive music, it falls back to `scramble`, like the old debug option. |

## Code walkthrough: vocal_to_ins (1.7.0)

New code in `abc_cleaner.py`, immediately after `copy_ins_melody_to_vocal`:

| Function / name | What it does |
|---|---|
| `_parse_pitch_list`, `_note_pitches`, `_pitch_height`, `_unique_pitches` | Split an ABC chord body into pitch ids, take the union (Vocal first, then Ins, then sorted low-to-high), and drop duplicates. |
| `_make_note_token`, `_make_rest_token` | Build a note, rest, or `[CEG]4` token with a written duration and optional tie. |
| `_sounding_events`, `_quotes_at_times`, `_event_at` | Flatten a bar into timed note/rest events (with ties and leading decorations/grace) and locate quoted chord symbols. |
| `_vocal_bar_to_rests` | Replace every pitched note in a Vocal bar with a rest of the same duration; keep quoted chord symbols; merge consecutive rests. |
| `_merge_vocal_into_ins` | Rebuild one Ins bar from the merge rule above: common time grid, chord when rhythms align, otherwise prefer Vocal, keep Ins notes under Vocal rests, pad/trim to the expected bar length. |
| `move_vocal_notes_to_ins(voices, voice_names, …)` | Walk every Vocal/Ins slot, skip bars that are already rest-only on Vocal, apply the two functions above, preserve meter/key/voice metadata, and return report lines. No-ops when either official voice is missing. |

`clean_abc(..., vocal_to_ins=False)` applies this as the last post-step, after `copy_ins_to_vocal` and trailing-rest trim, then repairs ties again so a Vocal note that used to tie across a bar line does not leave a dangling tie on a rest. `stitch_abc(..., vocal_to_ins=False)` does the same after the join, before rendering. The CLI flag `--vocal-to-ins` is passed to both. The report's Post-process section lists how many bars moved.

New wiring in `multipass.py` and `comfy_node/__init__.py`:

| Function / input | What it does |
|---|---|
| `run_sheetsage2_multipass(..., vocal_to_ins=False)` | Forwards the flag to `clean_abc` in normal mode. In split mode it is *not* applied to each half; `run_sheetsage2_split` pops it from the per-half kwargs and passes it only to `stitch_abc` (and to a short-clip or `fallback_normal` full-song run). |
| `vocal_to_ins` on both ComfyUI nodes | New optional BOOLEAN, default `False`, added **last**. Garbled saved values fall back to off via `_safe_bool`. |

## MIDI comparison (optional)

The source MIDI that was rendered to WAV and fed to SheetSage2 lives at `tests/real/source.mid`. After cleaning:

```bash
python tests/compare_to_midi.py \
    --midi tests/real/source.mid \
    --abc tests/real/real_single_pass.abc
```

This tool is test-only (stdlib MIDI reader, no extra packages) and reports bar counts, double-time section lengths (1 MIDI bar = 2 ABC bars, offset 13), where the `M:1/4` hitches sit on the true grid, and a rough per-bar pitch overlap against the MIDI melody track. `tests/real/skeleton.mid` is a reduced MIDI (Melody, LeadGuita, Gtr 2, Strings; same timing) for future use.

## Aberration trapping and auto-drop

From v1.2.0 the cleaner **auto-drops** aligned slots present in fewer than a majority of passes (`ceil(N/2)`, configurable with `--drop-minority-min`), even when those slots contain notes. Both voices are dropped together so the grid stays in sync. A slot that a majority of passes agree on is never dropped. Structure-aware alignment prefers a 4/8-bar phrase grid and treats a shuffled or near-duplicate phrase that only some passes have as a gap so it can be dropped. The alignment reference is the cleanest pass whose bar count is close to the median.

From v1.3.0 the cleaner also **repairs invalid ties** after the vote. Mixing bars from different passes can leave a note tied into a rest (`d4-|z12g8`) or into a different pitch (`g4-|f8g8`); those ties are stripped. A tie that continues into the same pitch is kept.

From v1.4.0 mixed/low-confidence 4-bar windows are **locked to a single pass** so the cleaner does not stitch incompatible bars (a note from one pass next to a rest-gap from another). Low-vote bars with a long rest gap can be **refilled** from a denser pass; a rest that a majority of passes agree on (for example a chorus `d8z24`) is kept. If Vocal is entirely rest-only, the Ins melody is **copied onto Vocal** so YuE2 melody mode has a vocal line; if Vocal already has any real notes, it is left unchanged.

The report still has an **Aberrations** section and a per-bar `conf=` score (vote share × agreement). Auto-drops are listed with bar position, which passes had the slot, and the contents. Remaining flags:

- Tempo/`Q:` disagreement across passes
- Bars whose notes are present in only a minority of passes (possible alignment insertions)
- Low cross-pass agreement / low `conf=`
- Hitch folds or pad/trim that change a bar's duration
- Long held notes and ties that span a bar line
- Duplicated phrases that restart after 2 or 3 bars (off a 4-bar grid)
- Total length not a multiple of 4 (phrases are typically 4 or 8 bars)

## YuE2 limitations (learned from testing)

Things YuE2 does that the cleaner cannot fix; they explain some of its choices.

- **YuE2 cannot play 5/4.** A steady `M:5/4` test ABC at 120 BPM came out with 2.01 s bars (= 4/4), ran about 4:00 instead of 1:42, and looped. So the cleaner keeps odd-meter songs in 4/4, padding real odd bars with rest, and only warns (the "possible odd meter" warning). `rebar_odd_meter` stays opt-in.
- **YuE2 ignores tempo changes.** It ignores inline `[Q:]` tempo changes (ramp test) and ignores a BPM written in the style text. So the cleaner locks one tempo for the whole song.
- **Inline meter changes can make YuE2 lose the bar count and loop** (seen on Hey Jude). That is why `inline_odd_meters` is opt-in, and its hint / caution lines say so.
- **YuE2 may skip sparse or quiet intros and endings** by writing the end token early (Free Bird's organ intro was skipped).
- **A fixed seed reproduces a take only if every setting is unchanged**, including one character of the style text or `max_duration`.
- **Render length varies from take to take.**
- **SheetSage2 writes one melody line plus chords**, so layered or harmonized guitar parts lose flavor, and voting drops fast ornaments. The words in the style text (genre, instruments) are the lever for flavor.

## Caveats



- Official SheetSage2 is greedy: without offsets, extra passes are identical and wasted.
- Offsets of a few hundred milliseconds usually change hitch/rest artifacts; they will not invent a different melody if the transcription is already stable.
- The last `offset_ms * (passes-1)` milliseconds of the clip are trimmed on the last pass (duration is preserved by padding the start). With the default `pad_end_ms` of 2000 that trim falls inside the added silence. Keep `offset_ms * (passes-1)` below `pad_end_ms`.
- The section map is a heuristic. Labels with `?` are guesses, and a sung section whose transcription varies a lot between repeats may get a new letter.
- Spurious `M:1/4` hitches are stripped (and their notes folded when possible). A *genuine* mid-tune meter change to the non-dominant meter would also be stripped; this corpus uses a single 4/4 grid.
- Mid-tune key changes are kept and written on their own `K:` line before the bar in both voices. The `%` section comments, such as `% verse` and `% chorus`, are preserved in the YuE2 export.
- Official SheetSage2 sometimes splits a rest (`z24z4`) to stay in its duration table; the cleaner merges consecutive rests into one token (e.g. `z28`). YuE2 accepts this.
- Already-scrambled ABC that lost its `V: Vocal` markers cannot be perfectly un-mixed; the cleaner still stops `V:` leaking into bar text, equalizes voice lengths, and merges ties/rests.
- Pickup/anacrusis bars are padded to full meter length so YuE2 does not drift.
- Split mode (0.10.0) costs one extra SheetSage2 call (the full-song reference pass): 2 × passes + 1 in total.
- Split mode: the full-song reference pass is a single pass (not voted). It is only used for the tempo, the intro anchor and, with `vote_overlap`, as a tie-breaker; its notes are never copied wholesale.
- Tempo locking can re-bar a half that SheetSage2 read at half or double tempo. It can't re-bar material with chords, tuplets or grace notes; that half keeps its own bars and the report warns.
- Without a reference (normal mode, CLI without `--reference`), the intro octave check only reports; it never moves notes.
- `trim_noisy_tail` is deliberately conservative: a long noisy ending (more than 8 bars or 10%) is reported, not trimmed.
- The toast needs the browser page to have loaded `web/js/abc_cleaner_toast.js` (restart ComfyUI and refresh the page after installing). The warning is always in the report either way.
- Split mode: if the two halves disagree inside the overlap, the stitcher can't tell which half is right. It keeps half 1 before the cut and half 2 after it. Every bar outside the overlap is exactly what that half's vote produced.
- Split mode: the beat-shift check needs a key it understands and no chords, tuplets or grace notes in half 2. Otherwise it is skipped, and the report notes it.
- Split mode: when the split falls in a long silence, the exact number of silent bars at the join can't be known. Normal mode collapses long rests to `max_rest_bars` anyway.
- The ComfyUI manual node has five STRING slots; six or more already-transcribed passes can be passed as a list into `pass1`, or via the CLI / `clean_abc()`.
- `vocal_to_ins`: when Vocal and Ins notes overlap but do not share a start and duration, the Ins notes in that span are dropped in favour of the Vocal melody. Tuplets lose `(3` notation and are written as fractions. Slurs on the Vocal line are not moved.

## License

This project is licensed under the **GNU General Public License v3.0** (GPL-3.0), the same license as ComfyUI. See [LICENSE](LICENSE) for the full license text.
