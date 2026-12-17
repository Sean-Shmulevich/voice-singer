# voice-singer

A live sing-along with your own recording. It follows you through the song, sings with you, and can turn your
voice into a small harmony group. Everything runs on your Mac; there is no LLM, just rules.

No song, stems or lyrics are included: bring your own copy of a recording. Git ignores audio and lyric files.

## Start

1. Put a song in the `songs` folder, for example `songs/happy_together.mp3`.
2. Double-click `Sing.command`.
3. Sing.

The first time, it gets each song ready, which takes several minutes and downloads about 3 GB of models.
Needs a mic, macOS on Apple silicon (the only place it has been tested), [uv](https://docs.astral.sh/uv/) and
ffmpeg. Headphones sound best; speakers work too. Built and tested in simulation; real singing is still to be tried.

## A cappella

There is no band. Your voice comes back as one to four harmony singers, in the song's own chords.

**Space bar** (or a click) fades to the next mix:

1. **Just you** and your harmonies
2. **You and the backing singers** from the record
3. **Everyone**: lead, backing and you

Or use no buttons at all: start singing and the others find you. Stop for a couple of lines and they wait.
Say "two singers", "four singers", "backing singers", "everyone in" or "just me" to change things.

## Karaoke, five ways

    uv run python -m singalong happy --mode karaoke --lane gentle

The band plays and the app works out how well you know the words. Help comes and goes gradually. Press **L** for
the next lane, or say the phrase.

| Lane | Words on screen | Guide voice | Say |
| --- | --- | --- | --- |
| `gentle` | always | fades as you show you know it; returns if you slip | "show the words" |
| `letgo` | fade once the guide has gone | the same | "fade the words" |
| `jump` | always | sings the song; steps back when you come in, takes over when you stop | "let me jump in" |
| `memory` | only a hint when you stall | silent until you are lost | "hide the words" |
| `solo` | always | starts at a line of the chorus; come in and everything stops, so you're on your own; stop and the record comes back | "solo mode" |

In `jump`, the song follows your tempo (up to 18% either way) while the part is yours. Talking over the music does
nothing: only the song's own words, in the right place, count.

In `solo`, the record dips when it hears you and stops once it knows your words. Sing as long as you like: it waits
through breaths and returns when your next word is about a second late. Press **S** or say "new spot" for another line.
The chorus is whatever lines come back in the song; to choose your own, add `"chorus": [12, 13]` (the `line` numbers)
to its `song.json`.

Stop singing and start talking to somebody, and the song pauses after a couple of seconds. Sing a few words from where
you left off and the band comes back in under you, or say "keep going" (or press **R**) for a short run-up. Singing the
wrong words, humming or going quiet doesn't pause it. This works in every mode where the music plays along with you.

Each recording notes its lane, so after a few sessions you can see them side by side:

    uv run python -m singalong.compare

## The screen

You are the gold shape and the record is the blue-green one. Whoever is singing takes the middle and moves with
the sound; at each handover a stream of light crosses from one to the other. Sing together and they overlap.

Except in the karaoke lanes that show the words, it is also a memory game. No words while you're on it. Stall, and the
next word's first letter appears. Still stuck, and you get that one word. Each line you sing from memory adds a
ring of light; needing a whole word lets them go. `--hints letter` never gives the word; `--hints off` gives nothing.

## Recordings

Every performance is kept in `takes/`, one folder each, so the singing can be studied later. A small red dot shows
on screen while it records. Nothing is uploaded, git ignores the folder, and you can delete any of it.

- `voice.flac`: the singer, with the song cancelled out. `mic.flac`: the microphone untouched.
- `take.json`: the song, the date, and every sung part with its time in the recording and its place in the song.
- `timeline.jsonl`: the same story ten times a second.

Expect roughly 5 to 10 MB a minute. A session where nobody sings isn't kept, and recording stops if
the disk drops to 1 GB free. `--no-record` turns it off. Tell people before they sing.

While the song is paused for a conversation, the recording goes silent: only the first few seconds of talk, before the
app notices, and the 3 seconds before the song comes back are kept.

## Other ways to sing

    uv run python -m singalong happy              # take turns: it picks up from your next word
    uv run python -m singalong happy --mode duet      # together, following your pace
    uv run python -m singalong happy --mode karaoke   # the band, with help that fades (see above)
    uv run python -m singalong happy --mode acappella --singers 4
    uv run python -m singalong --list-songs

| Say (or press) | What happens |
| --- | --- |
| "now you", "my turn" (n) | it leaves at the line break and listens |
| "your turn" (y) | it sings the next line |
| "sing it with me" (w) | duet |
| "karaoke mode", "just the band" (k) | karaoke |
| "choir mode", "harmonize with me" (a) | a cappella |
| "two singers" and so on (1-4) | how many harmony singers |
| "no band" (v), "with the band" (b), "mix it up" (x) | how it sounds when taking turns |
| "from the top" (0), "stop the music" | |

A phrase that is also in the lyric is switched off as a command; startup lists any.

Other flags: `--balance -3` (recorded singer relative to you, in dB), `--delay MS` (if a duet feels
consistently early or late), `--no-guide`, `--no-screen`, `--no-aec`, `--no-denoise`, `--list-devices`,
`--input N`. Bluetooth adds a tenth of a second or more; wired is tighter.

## Preparing a song by hand

    sh scripts/get-model.sh
    uv run --group prepare python -m singalong.prepare songs/happy_together.mp3

This splits the recording into band, lead and backing (Demucs, then a karaoke model), finds its key and chords, and
times every word (Whisper). If words come out wrong, put your own text in a file, one sung line per row, and add
`--lyrics that-file.txt`, or edit `song.json`. Running it again keeps the words; `--again` redoes them.

## How it works

mic → high-pass → echo canceller (knows what we play) → RNNoise (blended in as noise rises) → voice activity and
a Vosk recogniser limited to the lyric's words and the commands. A second one that only knows the lyric decides
whether you were singing or giving a command.

- `ears.py` listening, `match.py` where you are, `director.py` who sings, `engine.py` playback and speed
- `harmony.py` the song's chords and the live harmony singers (pitch-synchronous overlap-add)
- `hints.py` the memory game, `stage.py` and `stage.html` the screen (served to this computer only)
- `uv run pytest` sings to it in a simulated room, with an original test song

`singer.py` is the first, simple version that plays clips when you stop talking.

## License

MIT, for the code in this repo. It doesn't cover any recording or lyrics you use with it.
