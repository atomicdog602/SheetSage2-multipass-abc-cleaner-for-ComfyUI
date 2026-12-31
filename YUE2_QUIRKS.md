# YuE2 Quirks & Seed Luck

YuE2 generates a performance from the ABC rather than playing it exactly. The same ABC can sound great with one seed and strange with another. If a render sounds wrong, check the cleaner report and the ABC at the time where it went wrong, then try a couple of different seeds before changing the ABC or the cleaner's settings.

A fixed seed reproduces a take only when every setting stays the same, including the style text and `max_duration`. To see which ABC produced an earlier render, drag the saved MP3 onto a blank ComfyUI tab and inspect the embedded workflow.

## Problems seen even with clean ABC

- **Odd instrument sounds.** A guitar can have an unusual voicing or off-sounding vibrato on one seed and sound normal on another.
- **Loops and early endings.** YuE2 may loop, especially over long repetitive sections, or stop early. It may also skip sparse or quiet intros and endings.
- **Tempo drift.** The tempo can drift during sustained or repetitive stretches. A large change of tempo or style within a song, such as a rock section followed by a slower piano coda, can cause the render to stop early.
- **Different openings.** Over leading rest bars, YuE2 sometimes adds a quick drum count-in or a drum fill of up to about a bar, and other times goes straight into the music.
- **Skipped or repeated lyrics.** YuE2 can skip or repeat a short lyric line next to an instrumental fill, even when the notes are present in the ABC.
- **Spoken-dialogue gaps.** In one musical-film scene, the cleaner wrote rests where the original had dialogue, and YuE2 filled those gaps by continuing the chords.

## Lyrics

- Match the `%` section comments in the ABC to the section tags in your lyrics, using the timestamps in the report's section map. If a long `% verse` actually contains several sections, splitting it can help YuE2 keep track.
- Lyrics copied from websites can contain invisible zero-width spaces, headings with artist names, unbracketed section names, or no blank lines between sections. Use plain tags such as `[verse]`, `[chorus]`, `[bridge]` and `[outro]`, with a blank line between sections.
- Very fast lyric lines followed by short call-and-response phrases after rests are difficult for YuE2. On Rosanna, the exact notes were present in the ABC, but YuE2 still stuttered on a name and lost its place by the chorus.

## Keeping an arrangement small

For a single instrument, name it explicitly in the style prompt. A piano and violin score brought in several violins and grew more intense, while this prompt kept the same score to a quiet duet:

`chamber duet, solo piano, single solo violin, sparse, intimate, flat dynamics, no vocals`

For instrumental pieces, put `[instrumental]` in the lyrics box.
