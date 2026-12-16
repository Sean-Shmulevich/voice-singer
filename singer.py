#!/usr/bin/env python3
"""voice-singer: talk to it, it sings back. Not smart, just fast.

Pipeline (all local, no network):
  mic -> 10 ms energy VAD -> trigger -> already-open output stream starts the
  preloaded song on its very next audio callback.

The output stream runs continuously (playing silence), so starting the song is
just swapping a buffer pointer: no device open, no decode, no model.
"""
from __future__ import annotations

import argparse
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

SR = 48_000
BLOCK = 480  # 10 ms at 48 kHz
DEFAULT_SONG = Path(__file__).parent / "songs" / "life_is_a_highway.mp3"


# ---------------------------------------------------------------- audio loading
def load_song(path: Path, start: float, duration: float | None) -> np.ndarray:
    """Decode any file ffmpeg understands to float32 stereo at SR, fully in RAM."""
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found (brew install ffmpeg)")
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.float32).reshape(-1, 2).copy()
    if not len(audio):
        sys.exit(f"decoded 0 samples from {path}")
    return fade(audio)


def placeholder_tune() -> np.ndarray:
    """An original little synth riff so the app works before you add the real song."""
    bpm, beat = 150, 60 / 150
    # (MIDI note, beats) - a made-up road-trip riff, not any real song's melody.
    notes = [(64, .5), (67, .5), (69, 1), (67, .5), (64, .5), (62, 1),
             (64, .5), (67, .5), (72, 1), (71, .5), (69, .5), (67, 2)]
    out = []
    for midi, beats in notes:
        n = int(SR * beats * beat)
        t = np.arange(n) / SR
        f = 440 * 2 ** ((midi - 69) / 12)
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)) * 0.25
        env = np.minimum(1, t / 0.01) * np.exp(-3 * t)
        out.append(tone * env)
    mono = np.concatenate(out).astype(np.float32)
    return fade(np.stack([mono, mono], axis=1))


def parse_time(s: str) -> float:
    """'83.5', '1:23' or '1:23.5' -> seconds."""
    sec = 0.0
    for part in s.split(":"):
        sec = sec * 60 + float(part)
    return sec


def load_cues(path: Path) -> list[tuple[float, float, str]]:
    """Cue file: one clip per line, 'START END [label]', times as seconds or m:ss. # comments ok."""
    cues = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        start, end, *label = line.split(maxsplit=2)
        s, e = parse_time(start), parse_time(end)
        if e <= s:
            sys.exit(f"{path}:{n}: end {end} is not after start {start}")
        cues.append((s, e, label[0] if label else f"{start}-{end}"))
    if not cues:
        sys.exit(f"{path}: no cues")
    return cues


def slice_clip(whole: np.ndarray, start: float, end: float) -> np.ndarray:
    return fade(whole[int(start * SR):int(end * SR)].copy(), fin=0.01, fout=0.15)


def fade(a: np.ndarray, fin=0.005, fout=0.3) -> np.ndarray:
    i, o = min(len(a), int(fin * SR)), min(len(a), int(fout * SR))
    a[:i] *= np.linspace(0, 1, i, dtype=np.float32)[:, None]
    a[len(a) - o:] *= np.linspace(1, 0, o, dtype=np.float32)[:, None]
    return a


# ---------------------------------------------------------------- playback
class Player:
    """Always-open output stream; play() takes effect on the next callback (~10 ms)."""

    def __init__(self, device=None):
        self._lock = threading.Lock()
        self._buf: np.ndarray | None = None
        self._pos = 0
        self._t_trigger = 0.0
        self.first_sound_ms: float | None = None
        self.done = threading.Event()
        self.done.set()
        self.stream = sd.OutputStream(samplerate=SR, blocksize=BLOCK, channels=2,
                                      dtype="float32", latency="low", device=device,
                                      callback=self._cb)

    def _cb(self, out, frames, _time, _status):
        with self._lock:
            buf, pos = self._buf, self._pos
            if buf is None:
                out.fill(0)
                return
            if pos == 0:
                self.first_sound_ms = (time.perf_counter() - self._t_trigger) * 1000
            chunk = buf[pos:pos + frames]
            out[:len(chunk)] = chunk
            out[len(chunk):] = 0
            self._pos = pos + frames
            if self._pos >= len(buf):
                self._buf = None
                self.done.set()

    def play(self, audio: np.ndarray):
        with self._lock:
            self._t_trigger = time.perf_counter()
            self.first_sound_ms = None
            self._buf, self._pos = audio, 0
            self.done.clear()

    def stop(self):
        with self._lock:
            self._buf = None
            self.done.set()

    @property
    def playing(self) -> bool:
        return not self.done.is_set()


# ---------------------------------------------------------------- voice activity
class Vad:
    """Energy VAD on 10 ms frames with an adaptive noise floor. Pure; easy to test."""

    def __init__(self, margin_db=12.0, onset_ms=60, hangover_ms=350, min_speech_ms=200):
        self.margin = margin_db
        self.onset_n = max(1, onset_ms // 10)
        self.hang_n = max(1, hangover_ms // 10)
        self.min_n = max(1, min_speech_ms // 10)
        self.floor = -60.0
        self.reset()

    def reset(self):
        self.in_speech = False
        self.loud_run = 0
        self.quiet_run = 0
        self.speech_n = 0

    def feed(self, frame: np.ndarray) -> str | None:
        """Returns 'onset', 'end' or None."""
        db = 10 * np.log10(np.mean(frame.astype(np.float64) ** 2) + 1e-12)
        loud = db > self.floor + self.margin
        if not loud:  # track the room's noise floor (fast down, slow up)
            self.floor += (db - self.floor) * (0.2 if db < self.floor else 0.01)
        if not self.in_speech:
            self.loud_run = self.loud_run + 1 if loud else 0
            if self.loud_run >= self.onset_n:
                self.in_speech, self.speech_n, self.quiet_run = True, self.loud_run, 0
                return "onset"
            return None
        self.speech_n += 1
        self.quiet_run = 0 if loud else self.quiet_run + 1
        if self.quiet_run >= self.hang_n:
            long_enough = self.speech_n - self.quiet_run >= self.min_n
            self.reset()
            return "end" if long_enough else None
        return None


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--song", type=Path, default=DEFAULT_SONG, help="audio file to sing back (default: %(default)s)")
    ap.add_argument("--cues", type=Path, help="cue file of clips to cut from the recording (default: <song>.cues if it exists)")
    ap.add_argument("--order", choices=["next", "random"], default="next", help="which clip to play each turn")
    ap.add_argument("--start", type=float, default=0.0, help="no cue file: seconds into the file to start")
    ap.add_argument("--duration", type=float, default=20.0, help="no cue file: seconds to play; 0 = whole file")
    ap.add_argument("--on", choices=["end", "onset"], default="end",
                    help="sing when you stop talking (end) or the instant you start (onset, fastest)")
    ap.add_argument("--hangover", type=int, default=350, help="ms of silence that ends your turn")
    ap.add_argument("--margin", type=float, default=12.0, help="dB above room noise that counts as speech")
    ap.add_argument("--barge-in", action="store_true",
                    help="talking during the song stops it (use headphones, or the song triggers itself)")
    ap.add_argument("--input", help="input device name/index")
    ap.add_argument("--output", help="output device name/index")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()

    if a.list_devices:
        print(sd.query_devices())
        return

    cue_path = a.cues or a.song.with_suffix(".cues")
    if not a.song.exists():
        print(f"[!] {a.song} not found - using a placeholder riff. Drop your copy of the recording there.")
        clips = [("placeholder riff", placeholder_tune())]
    elif cue_path.exists():
        whole = load_song(a.song, 0, None)
        clips = [(label, slice_clip(whole, s, e)) for s, e, label in load_cues(cue_path)]
        print(f"cut {len(clips)} clips from {a.song.name} using {cue_path.name}")
    else:
        clips = [(a.song.name, load_song(a.song, a.start, a.duration or None))]
    for label, c in clips:
        print(f"  {label}: {len(c) / SR:.1f}s")
    turn = 0

    dev = lambda d: int(d) if d and d.isdigit() else d
    player = Player(dev(a.output))
    vad = Vad(margin_db=a.margin, hangover_ms=a.hangover)
    frames: queue.Queue[np.ndarray] = queue.Queue()
    mic = sd.InputStream(samplerate=SR, blocksize=BLOCK, channels=1, dtype="float32",
                         latency="low", device=dev(a.input),
                         callback=lambda d, *_: frames.put(d[:, 0].copy()))

    with player.stream, mic:
        print("calibrating room noise (stay quiet ~1s)...")
        for _ in range(100):
            vad.feed(frames.get())
        vad.reset()
        print(f"noise floor {vad.floor:.0f} dBFS. Say something! (Ctrl-C to quit)")
        was_playing, cooldown_until = False, 0.0
        while True:
            f = frames.get()
            now = time.perf_counter()
            if player.playing:
                was_playing = True
                if a.barge_in and vad.feed(f) == "onset":
                    player.stop()
                    print("  (stopped - you interrupted)")
                continue
            if was_playing:  # song just finished: let the room ring out before listening
                was_playing, cooldown_until = False, now + 0.4
                vad.reset()
                if player.first_sound_ms is not None:
                    print(f"  done. (trigger -> first sample handed to audio device: {player.first_sound_ms:.0f} ms)")
            if now < cooldown_until:
                continue
            ev = vad.feed(f)
            if ev == "onset":
                print("  hearing you...", flush=True)
            if ev == a.on:
                i = int(np.random.randint(len(clips))) if a.order == "random" else turn % len(clips)
                label, clip = clips[i]
                turn += 1
                print(f"  🎤 {label}", flush=True)
                player.play(clip)
                vad.reset()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nbye")
