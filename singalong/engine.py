"""Playback: both stems always in RAM, sample-accurate entry, live speed changes (WSOLA)."""
from __future__ import annotations

import threading
from collections import deque

import numpy as np

from .song import SR

HOP = 960        # 20 ms crossfade when splicing
SEARCH = 480     # +-10 ms search for a splice that lines the waveforms up
DRIFT = 240      # splice only once playback is 5 ms off the ideal position
DEC = 4          # the search runs on a decimated mono mix
RAMP = np.linspace(0, 1, HOP, endpoint=False, dtype=np.float32)[:, None]
UP = np.sin(RAMP * np.pi / 2) ** 2


class Engine:
    def __init__(self, vocals: np.ndarray, band: np.ndarray):
        pad = np.zeros((SR, 2), np.float32)
        self.voc, self.band = np.concatenate([vocals, pad]), np.concatenate([band, pad])
        mono = (self.voc + self.band).mean(1)
        self.mono = mono[:len(mono) // DEC * DEC].reshape(-1, DEC).mean(1)
        self.n = len(vocals)
        v = vocals.mean(1)[:len(vocals) // 480 * 480].reshape(-1, 480)
        p = np.mean(v ** 2, axis=1)
        self.vocal_pow = float(np.mean(p[p > 0.1 * np.percentile(p, 95)]))  # while actually singing
        self.lock = threading.RLock()
        self.playing = False
        self.rate = 1.0
        self.stop_at: int | None = None
        self.stop_fade = 1
        self.clock = 0                                   # output samples since start
        self.hist: deque = deque(maxlen=1000)            # (clock, song sample or None) per block
        self._g = np.zeros(2, np.float32)                # current gains: vocals, band
        self._target = np.zeros(2, np.float32)
        self._slew = 1 / (0.03 * SR)
        self.level = np.ones(2)                          # auto-balance: vocals, band (slow)
        self._lv = np.ones(2, np.float32)
        self._nat = 0                                    # where the source continues seamlessly
        self._ideal = 0.0
        self._seek: int | None = None
        self._fifo: list = []

    # ---- control (any thread)
    def play(self, at: float, vox: float, band: float, until: float | None = None, fade: float = 0.12):
        with self.lock:
            p = min(max(0, int(at * SR)), self.n - 1)
            if self.playing:
                self._seek = p
                self._target[:] = vox, band
            else:
                self._nat, self._ideal, self._seek, self._fifo = p, float(p), None, []
                self._g[:] = 0
                self._target[:] = vox, band
                self._slew = 1 / (0.005 * SR)            # 5 ms: instant, but no click
                self.rate = 1.0
            self.playing = True
            self.set_stop(until, fade)

    def set_stop(self, until: float | None, fade: float = 0.12):
        with self.lock:
            self.stop_at = None if until is None else int(until * SR)
            self.stop_fade = max(1, int(fade * SR))

    def fade_to(self, vox: float, band: float, seconds: float = 0.15):
        with self.lock:
            self._target[:] = vox, band
            self._slew = 1 / (max(0.005, seconds) * SR)

    def halt(self, seconds: float = 0.12):
        with self.lock:
            if self.playing:
                self.set_stop(self._nat / SR + seconds, seconds)

    @property
    def pos(self) -> float:
        with self.lock:
            return self._nat / SR

    def pos_at(self, clock: float) -> float | None:
        """Song time that was playing at an output clock time (samples)."""
        for c, p in reversed(self.hist):
            if c <= clock:
                return None if p is None else (p + (clock - c) * self.rate) / SR
        return None

    # ---- audio thread
    def _hop(self):
        """Next 20 ms of both stems, plus the song position of its first sample."""
        nat, start = self._nat, self._nat
        if self._seek is not None:
            start, self._seek = self._seek, None
            self._ideal = float(start)
        elif abs(self._ideal - nat) > DRIFT:
            start = self._best_splice(nat, int(self._ideal))
        start = max(0, min(start, len(self.voc) - HOP))
        nat = max(0, min(nat, len(self.voc) - HOP))
        v, b = self.voc[start:start + HOP], self.band[start:start + HOP]
        if start != nat:
            v = v * UP + self.voc[nat:nat + HOP] * (1 - UP)
            b = b * UP + self.band[nat:nat + HOP] * (1 - UP)
        self._nat = start + HOP
        self._ideal += HOP * self.rate
        return v, b, start

    def _best_splice(self, nat: int, ideal: int) -> int:
        a = self.mono[nat // DEC:(nat + HOP) // DEC]
        lo = max(0, ideal - SEARCH) // DEC
        seg = self.mono[lo:lo + (2 * SEARCH + HOP) // DEC]
        if len(a) < HOP // DEC or len(seg) <= len(a):
            return ideal
        corr = np.correlate(seg, a, "valid")
        c = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64) ** 2)])
        energy = c[len(a):] - c[:-len(a)]
        return (lo + int(np.argmax(corr / np.sqrt(energy + 1e-6)))) * DEC

    def render(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 2), np.float32)
        with self.lock:
            self.hist.append((self.clock, self._pos_next() if self.playing else None))
            self.clock += frames
            i = 0
            # Balance moves at most ~10 dB/s, so you feel it rather than hear it.
            ratio = np.clip(self.level / self._lv, 0.988, 1.012) ** (frames / 480)
            lv0, self._lv = self._lv, (self._lv * ratio).astype(np.float32)
            lv = np.linspace(lv0, self._lv, frames, dtype=np.float32)
            while self.playing and i < frames:
                if not self._fifo:
                    self._fifo = list(self._hop())
                v, b, p = self._fifo
                k = min(frames - i, len(v))
                step = self._slew * np.arange(1, k + 1, dtype=np.float32)[:, None]
                d = self._target - self._g
                g = self._g + np.sign(d) * np.minimum(np.abs(d), step)
                self._g = g[-1].astype(np.float32)
                g = g * lv[i:i + k]
                y = v[:k] * g[:, :1] + b[:k] * g[:, 1:]
                if self.stop_at is not None:
                    left = self.stop_at - (p + np.arange(k))
                    y = y * np.clip(left / self.stop_fade, 0, 1).astype(np.float32)[:, None]
                    if left[-1] <= 0:
                        self._stopped()
                if p + k >= self.n:
                    self._stopped()
                out[i:i + k] = y
                self._fifo = [v[k:], b[k:], p + k] if k < len(v) else []
                i += k
        # Soft limiter: transparent below 0.8, never clips above it.
        hot = np.abs(out) > 0.8
        out[hot] = np.sign(out[hot]) * (0.8 + 0.2 * np.tanh((np.abs(out[hot]) - 0.8) / 0.2))
        return out

    def _pos_next(self) -> int:
        return self._fifo[2] if self._fifo else self._nat

    def _stopped(self):
        self.playing, self._fifo, self.stop_at = False, [], None
