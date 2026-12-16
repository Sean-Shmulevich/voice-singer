# voice-singer

A live sing-along with your own recording. Sing a line and it picks up from your next word, finishes the
line and hands back. Everything runs locally; there is no LLM, just rules.

No song, stems or lyrics are included: bring your own copy of a recording. Git ignores audio and lyric files.

## Set up

Needs macOS on Apple silicon (the only place it has been tested), [uv](https://docs.astral.sh/uv/) and ffmpeg.
Built and tested in simulation; real singing is still to be tried.

    sh scripts/get-model.sh
    uv run --group prepare python -m singalong.prepare songs/life_is_a_highway.mp3

Then the same for any other song, for example "Happy Together" by The Turtles:

    uv run --group prepare python -m singalong.prepare songs/happy_together.mp3

Preparing splits the recording into vocal and instrumental stems (Demucs) and times every word (Whisper).
It runs once per song. If words come out wrong, put your own text in a file, one sung line per row, and add
`--lyrics that-file.txt`. You can also edit `song.json` by hand.

## Sing

    uv run python -m singalong                 # trade lines
    uv run python -m singalong happy_together  # pick a song by name ("happy" is enough)
    uv run python -m singalong --list-songs    # what's ready
    uv run python -m singalong --mode duet     # together, following your pace
    uv run python -m singalong --mode karaoke  # instrumental; the lead vocal helps if you drop out

| Say (or press) | What happens |
| --- | --- |
| "now you", "my turn" (n) | it leaves at the line break and listens |
| "your turn" (y) | it sings the next line |
| "sing it with me" (w) | duet |
| "karaoke mode", "just the band" (k) | karaoke |
| "no band" (a), "with the band" (b), "mix it up" (x) | a cappella, full band, a mix of both |
| "from the top" (0), "stop the music" (space) | |

A phrase that is also in the lyric is switched off as a command; startup lists any.

Useful flags: `--balance -3` (recorded singer relative to you, in dB), `--delay MS` (if a duet feels
consistently early or late), `--no-guide`, `--no-aec`, `--no-denoise`, `--list-devices`, `--input N`.
Bluetooth adds its own delay of a tenth of a second or more; wired is tighter.

## How it works

mic → high-pass → echo canceller (knows what we play) → RNNoise (blended in as noise rises) → voice activity
and a Vosk recogniser limited to the lyric's words → fuzzy match → engine with both stems in memory.

- `ears.py` listening, `match.py` where you are, `director.py` who sings, `engine.py` playback and speed
- Waits 120 ms after a finished line, 260 ms mid-line (a breath), a little longer in noise: constants at the
  top of `director.py`.
- `uv run pytest` sings to it in a simulated room, with an original test song.

`singer.py` is the first, simple version that plays clips when you stop talking.

## License

MIT, for the code in this repo. It doesn't cover any recording or lyrics you use with it.
