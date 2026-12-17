"""Are they still singing the song, or talking to somebody?

Two clues, both needed: no words of the song where the song is, and a voice that moves like speech. Sung notes hold
still (vibrato averages out); speech slides all the time. Wrong words, humming or la-la-la are still singing.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .harmony import DEC, Pitch

TALK = 2.2          # seconds of talking before we believe it
STEADY = 0.3        # share of the voice that holds a note: below this it is speech
HOLD = 0.4          # semitones a held note may drift in 0.15 s (tried on five voices, spoken and put to a tune)
LATE = 25           # blocks: the recogniser shows a word about this long after it was sung


class Attention:
    def __init__(self):
        self.pitch = Pitch()
        self.buf = np.zeros(1920)
        self.notes: deque = deque(maxlen=25)      # the last 0.25 s of pitch, None where there is none
        self.reset()

    def reset(self):
        self.frames: deque = deque(maxlen=1200)   # (block, voiced, steady: True/False/None)
        self.hit = None                           # (block, word) of the last lyric words they sang
        self.hits = 0

    def feed(self, t: int, x: np.ndarray, voiced: bool):
        """Every 10 ms: the cleaned 48 kHz voice."""
        self.buf = np.concatenate([self.buf[len(x):], x])
        hz = self.pitch(self.buf.reshape(-1, DEC).mean(1)) if voiced else 0.0
        self.notes.append(12 * np.log2(hz) if hz else None)
        steady = None
        if hz and len(self.notes) == self.notes.maxlen:
            n = list(self.notes)
            a, b = ([v for v in part if v is not None] for part in (n[:10], n[15:]))
            if len(a) >= 7 and len(b) >= 7:
                steady = abs(float(np.median(a)) - float(np.median(b))) < HOLD
            else:
                steady = False                    # chopped into short pieces: speech does that
        self.frames.append((t, voiced, steady))

    def sang(self, t: int, word: int):
        """They sang real words of the song, in the right place, at block t."""
        if self.hit is None or t > self.hit[0]:
            self.hit = (t, word)
        self.hits += 1

    def since_hit(self) -> tuple[float, float]:
        """(seconds of voice, share of it holding a note) since the last lyric words."""
        t0 = self.hit[0] if self.hit else -1
        after = [(v, s) for t, v, s in self.frames if t > t0]
        judged = [s for v, s in after if v and s is not None]
        return sum(v for v, _ in after) / 100, (sum(judged) / len(judged) if judged else 1.0)

    def talking(self) -> bool:
        if self.hit is None or self.hits < 3:
            return False                          # they haven't been singing, so they can't have stopped
        voice, steady = self.since_hit()
        return voice >= TALK and steady < STEADY

    def began(self) -> int:
        """The block where the talking began."""
        end = self.stopped_at()
        return next((t for t, v, _ in self.frames if v and t > end), end)

    def stopped_at(self) -> int:
        """The block where the singing ended: the end of the breath that held the last lyric words."""
        t0 = last = self.hit[0]
        for t, v, _ in self.frames:
            if t <= t0:
                continue
            if v:
                if t - last > 25:                 # a gap, then a voice again: that is the talking
                    break
                last = t
        return last if last - t0 < 150 else t0    # ran straight from singing into talking
