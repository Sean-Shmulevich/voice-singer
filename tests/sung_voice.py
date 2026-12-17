"""Turns a spoken line into a sung one: drawn out, with each stretch bent onto a held note with vibrato."""
import subprocess

import numpy as np

from singalong.harmony import BLOCK, DELAY, SR, Chords, Harmoniser

TUNE = (57, 60, 62, 60, 64, 62, 60, 57)


class OnNote(Harmoniser):
    def _tune(self, hz, where):
        t = self.t / SR
        want = TUNE[int(t / 0.7) % len(TUNE)] + 0.4 * np.sin(2 * np.pi * 5.5 * t)
        self.note = 60
        self.shift[0] = want - (69 + 12 * np.log2(hz / 440))


def sung(x, slower=1.5):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af",
                          f"atempo={1 / slower}", "-f", "f32le", "-"], input=np.asarray(x, np.float32).tobytes(),
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(float)
    h = OnNote(Chords(dict(tune=0.0, key=0, chords=[[0, 0]])), 1)
    h.reverb = lambda d: np.zeros((BLOCK, 2))
    pad = np.concatenate([x, np.zeros(DELAY + 4 * BLOCK)])
    out = [h(pad[i:i + BLOCK], bool(np.abs(pad[i:i + BLOCK]).max() > 0.005), None).mean(1)
           for i in range(0, len(pad) - BLOCK + 1, BLOCK)]
    return np.concatenate(out)[DELAY:]
