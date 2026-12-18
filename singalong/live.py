"""Run it with a real mic and speakers."""
from __future__ import annotations

import argparse
import gc
import queue
import select
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .coach import LANES
from .director import Director
from .ears import BLOCK, load_model
from .engine import Engine
from .song import SR, Song

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = "life_is_a_highway"
KEYS = {"n": "now_you", "y": "your_turn", "t": "trade", "w": "duet", "k": "karaoke",
        "a": "acappella", "v": "noband", "b": "full", "x": "auto", "0": "top", "l": "next_lane", "r": "resume", "s": "spot", " ": "stop",
        "1": "singers_1", "2": "singers_2", "3": "singers_3", "4": "singers_4"}


def hello(chords) -> np.ndarray:
    """A soft strum of the song's home chord. It gives you your note, and lets the echo canceller learn
    the room before anybody sings."""
    t = np.arange(int(1.6 * SR)) / SR
    y = np.zeros(len(t))
    rng = np.random.default_rng(0)
    root = 48 + chords.home[0] % 12
    third = 3 if chords.home[0] >= 12 else 4
    for i, k in enumerate((root, root + 7, root + 12, root + 12 + third, root + 19)):
        f, s = 440 * 2 ** ((k + chords.tune - 69) / 12), t - i * 0.09
        y += (s > 0) * np.exp(-2.5 * np.maximum(s, 0)) * sum(np.sin(2 * np.pi * f * h * s) / h for h in range(1, 12)) * 0.05
        y += (s > 0) * np.exp(-9 * np.maximum(s, 0)) * rng.normal(0, 0.035, len(t))   # a brush: every pitch at once
    return np.repeat((y * np.minimum(1, (t[-1] - t) / 0.3))[:, None], 2, 1)


def keyboard(q: queue.Queue):
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)

    def run():
        while True:
            if select.select([sys.stdin], [], [], 0.2)[0]:
                q.put(sys.stdin.read(1))
    tty.setcbreak(fd)
    threading.Thread(target=run, daemon=True).start()
    return lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old)


def find_song(name: str | None) -> Path:
    """A folder, or a song's name, loosely: 'happy', 'Happy Together', 'happy_together'."""
    if name and Path(name).is_dir():
        return Path(name)
    songs = ROOT / "songs"
    ready = sorted(p.parent for p in songs.glob("*/song.json"))
    # Punctuation never matters: "I'm Gonna Be (500 Miles)" is im_gonna_be_500_miles.
    slug = lambda s: "_".join("".join(c if c.isalnum() else "" if c in "'" + chr(0x2019) else " " for c in s.lower()).split())
    if name is None:
        return songs / DEFAULT
    want = slug(name)
    hits = [p for p in ready if slug(p.name) == want] or [p for p in ready if want in slug(p.name)]
    if len(hits) > 1:
        sys.exit(f"'{name}' could be: " + ", ".join(p.name for p in hits))
    return hits[0] if hits else songs / want


def main():
    ap = argparse.ArgumentParser(prog="singalong", description="Live sing-along with your own recording.")
    ap.add_argument("song", nargs="?", help=f"song name, or a folder made by singalong.prepare (default: {DEFAULT})")
    ap.add_argument("--list-songs", action="store_true", help="show the songs that are ready")
    ap.add_argument("--mode", choices=["trade", "duet", "karaoke", "acappella"], default="trade")
    ap.add_argument("--lane", choices=LANES, default="gentle", help="karaoke: how it helps")
    ap.add_argument("--singers", type=int, choices=[1, 2, 3, 4], default=3, help="a cappella: harmony singers beside you")
    ap.add_argument("--style", choices=["auto", "full", "noband"], default="auto",
                    help="how it answers in trade mode (auto: drops the band now and then)")
    ap.add_argument("--hints", choices=["both", "letter", "off"], default="both",
                    help="when you stall: first letter then the word, only ever the letter, or nothing")
    ap.add_argument("--no-screen", action="store_true", help="don't open the stage in the browser")
    ap.add_argument("--no-record", action="store_true", help="don't keep a recording of the singing")
    ap.add_argument("--takes", type=Path, default=ROOT / "takes", help="where recordings go (default: %(default)s)")
    ap.add_argument("--no-aec", action="store_true", help="skip echo cancelling (headphones only)")
    ap.add_argument("--no-denoise", action="store_true", help="skip RNNoise")
    ap.add_argument("--balance", type=float, default=-3.0,
                    help="recorded singer relative to you at the mic, in dB (default %(default)s; higher = louder)")
    ap.add_argument("--no-balance", action="store_true", help="leave the volume alone")
    ap.add_argument("--no-guide", action="store_true", help="karaoke: never bring the lead vocal in to help")
    ap.add_argument("--delay", type=float, help="override speaker+mic delay in ms (for duet sync)")
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "vosk-model-small-en-us-0.15")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()

    if a.list_songs:
        print("\n".join(sorted(p.parent.name for p in (ROOT / "songs").glob("*/song.json"))) or "none prepared yet")
        return
    a.song = find_song(a.song)

    import sounddevice as sd
    if a.list_devices:
        print(sd.query_devices())
        return
    if not (a.song / "song.json").exists():
        sys.exit(f"{a.song.name} isn't prepared yet. Put your copy at songs/{a.song.name}.mp3 and run:\n"
                 f"  uv run --group prepare python -m singalong.prepare songs/{a.song.name}.mp3")
    if not a.model.exists():
        sys.exit(f"speech model missing: {a.model}\n  run scripts/get-model.sh")
    if not any(d["max_input_channels"] for d in sd.query_devices()):
        sys.exit("No microphone found. Plug one in (or connect AirPods) and try again.")

    song = Song.load(a.song)
    eng = Engine(song.lead, song.band, song.backing)
    frames: queue.Queue = queue.Queue()
    drops = [0]

    def callback(indata, outdata, n, _time, status):
        if status:
            drops[0] += 1
        out = eng.render(n)
        outdata[:] = out
        frames.put((indata[:, 0].copy(), out.mean(1)))

    dev = lambda d: int(d) if d and d.isdigit() else d
    stream = sd.Stream(samplerate=SR, blocksize=BLOCK, dtype="float32", channels=(1, 2), latency="low",
                       device=(dev(a.input), dev(a.output)), callback=callback)
    delay = a.delay / 1000 if a.delay is not None else sum(stream.latency)
    d = Director(song, eng, load_model(a.model), mode="trade", style=a.style, aec=not a.no_aec,
                 denoise=not a.no_denoise, balance=None if a.no_balance else a.balance,
                 io_delay=delay, guide=not a.no_guide, singers=a.singers, hints=a.hints, lane=a.lane)
    print(f"ready. audio delay {delay * 1000:.0f} ms. Sing a line from anywhere in the song.")
    if a.mode == "acappella":
        print("SPACE = next mix.   Or say: \"two singers\", \"backing singers\", \"everyone in\", \"just me\".   q = quit")
    elif a.mode == "karaoke":
        print("L = next lane.   Or say: \"show the words\", \"fade the words\", \"let me jump in\", \"hide the words\", \"solo mode\".   S = solo, new spot   q = quit")
    else:
        print("say: " + ", ".join(f'"{p}"' for p in ("now you", "sing it with me", "karaoke mode", "your turn",
                                                      "choir mode", "no band", "with the band", "from the top", "stop the music")
                                  if p in d.commands))
        print("keys: " + "  ".join(f"{'space' if k == ' ' else k}={v}" for k, v in KEYS.items()) + "  q=quit")
    if d.clashes:
        print("(in the lyric, so not usable as commands: " + ", ".join(d.clashes) + ")")
    sys.setswitchinterval(0.0005)  # let the audio thread in promptly
    gc.collect()
    gc.freeze()                    # and never stop it to re-scan everything loaded so far
    take = None
    if not a.no_record:
        from .takes import KEEP_FREE, Take, folder_size
        a.takes.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(a.takes).free < KEEP_FREE * 2:
            print("(not recording: the disk is nearly full)")
        else:
            take = Take(a.takes, a.song, song, d, delay)
            print(f"● recording the singing to {take.dir}   (--no-record to turn off)")
    keys: queue.Queue = queue.Queue()
    restore = keyboard(keys) if sys.stdin.isatty() else lambda: None
    stage = None
    if not a.no_screen:
        import webbrowser

        from .stage import Stage
        stage = Stage(keys, "".join(KEYS) + "q")
        print(f"stage: {stage.url}")
        webbrowser.open(stage.url)
    try:
        with stream:
            eng.cue(hello(d.harm.chords))
            if a.mode != "trade":
                d.do(a.mode)
            while True:
                try:
                    mic, ref = frames.get(timeout=2)
                except queue.Empty:
                    print("The audio stopped - was the mic or speaker unplugged?")
                    return
                d.feed(mic, ref)
                if take:
                    take.feed(mic)
                if stage and d.t % 3 == 0:
                    stage.show(d, bool(take and not take.failed))
                while not keys.empty():
                    k = keys.get()
                    if k == "q":
                        return
                    if k == " " and d.mode == "acappella":
                        d.do("next_mix")
                    elif k in KEYS:
                        d.do(KEYS[k])
    except KeyboardInterrupt:
        pass
    finally:
        restore()
        if take:
            got = take.close()
            if take.failed:
                print(f"(the recording stopped early: {take.failed})")
            if got:
                print(f"Saved {got['seconds_sung']:.0f}s of singing ({folder_size(take.dir) / 1e6:.0f} MB): {take.dir}")
                print(f"All recordings together: {folder_size(a.takes) / 1e6:.0f} MB")
        if d.hint.best:
            print(f"Best run: {d.hint.best} line{'s' * (d.hint.best != 1)} from memory.")
        if drops[0]:
            print(f"({drops[0]} audio glitches)")


if __name__ == "__main__":
    main()
