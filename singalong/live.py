"""Run it with a real mic and speakers."""
from __future__ import annotations

import argparse
import queue
import select
import sys
import threading
import time
from pathlib import Path

from .director import COMMANDS, Director
from .ears import BLOCK, load_model
from .engine import Engine
from .song import SR, Song

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = "life_is_a_highway"
KEYS = {"n": "now_you", "y": "your_turn", "t": "trade", "w": "duet", "k": "karaoke",
        "a": "acappella", "b": "full", "x": "auto", "0": "top", " ": "stop"}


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
    slug = lambda s: "_".join(s.lower().replace("-", " ").replace("_", " ").split())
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
    ap.add_argument("--mode", choices=["trade", "duet", "karaoke"], default="trade")
    ap.add_argument("--style", choices=["auto", "full", "acappella"], default="auto",
                    help="how it answers in trade mode (auto: a cappella now and then)")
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
    eng = Engine(song.vocals, song.band)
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
                 io_delay=delay, guide=not a.no_guide)
    print(f"ready. audio delay {delay * 1000:.0f} ms. Sing a line from anywhere in the song.")
    print("say: " + ", ".join(f'"{p}"' for p in ("now you", "sing it with me", "karaoke mode", "your turn",
                                                  "no band", "with the band", "from the top", "stop the music")
                              if p in d.commands))
    print("keys: " + "  ".join(f"{'space' if k == ' ' else k}={v}" for k, v in KEYS.items()) + "  q=quit")
    if d.clashes:
        print("(in the lyric, so not usable as commands: " + ", ".join(d.clashes) + ")")
    sys.setswitchinterval(0.0005)  # let the audio thread in promptly
    keys: queue.Queue = queue.Queue()
    restore = keyboard(keys) if sys.stdin.isatty() else lambda: None
    try:
        with stream:
            if a.mode != "trade":
                d.do(a.mode)
            while True:
                try:
                    mic, ref = frames.get(timeout=2)
                except queue.Empty:
                    print("The audio stopped - was the mic or speaker unplugged?")
                    return
                d.feed(mic, ref)
                while not keys.empty():
                    k = keys.get()
                    if k == "q":
                        return
                    if k in KEYS:
                        d.do(KEYS[k])
    except KeyboardInterrupt:
        pass
    finally:
        restore()
        if drops[0]:
            print(f"({drops[0]} audio glitches)")


if __name__ == "__main__":
    main()
