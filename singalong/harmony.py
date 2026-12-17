"""Your voice -> a small group singing with you, in the song's own chords, in real time.

Pitch-synchronous overlap-add (PSOLA): the voice is cut into single vocal-cord pulses and re-spaced to
other notes. It keeps your words and tone, and adds only ~25 ms of delay.
"""
from __future__ import annotations

import numpy as np

SR = 48_000
BLOCK = 480
DELAY = 1200                     # 25 ms: two periods of the lowest note
LOW_HZ, HIGH_HZ = 80.0, 700.0
KEEP = 9600                      # 200 ms of history
DEC = 4

#          detune  timbre  pan   lag(samples)   (timbre > 1 = smaller, brighter singer)
SINGERS = [(+0.05, 1.06, -0.55, 130), (-0.06, 0.94, +0.55, 310), (+0.08, 1.12, -0.25, 430), (-0.04, 0.88, +0.2, 220)]


# ---------------------------------------------------------------- the song's chords
def analyse(band: np.ndarray) -> dict:
    """Tuning, key and a chord every 0.1 s, from the instrumental."""
    x = band.mean(1)[::DEC]
    sr, n, hop = SR // DEC, 4096, SR // DEC // 10
    if len(x) < n + hop:
        x = np.pad(x, (0, n + hop))
    win, f = np.hanning(n), np.fft.rfftfreq(n, 1 / sr)
    use = (f > 80) & (f < 2000)
    midi = 69 + 12 * np.log2(f[use] / 440)
    frames = np.array([np.abs(np.fft.rfft(win * x[i:i + n]))[use] for i in range(0, len(x) - n, hop)])
    # How far the record sits from A=440 (old tapes are often off).
    peak = np.zeros_like(frames)
    peak[:, 1:-1] = frames[:, 1:-1] * ((frames[:, 1:-1] > frames[:, :-2]) & (frames[:, 1:-1] > frames[:, 2:]))
    hi = midi > 60
    tune = float(np.angle((peak[:, hi] * np.exp(2j * np.pi * midi[hi])).sum()) / (2 * np.pi))
    pc = np.round(midi - tune).astype(int) % 12
    near = np.exp(-((midi - tune - np.round(midi - tune)) / 0.2) ** 2)
    chroma = np.array([(np.sqrt(frames) * near)[:, pc == k].sum(1) for k in range(12)]).T
    chroma /= np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9
    chroma -= chroma.mean(1, keepdims=True)
    T = np.zeros((24, 12))
    for c in range(24):
        for k, w in ((0, 1.0), (3 if c >= 12 else 4, 0.9), (7, 0.8)):
            T[c, (c + k) % 12] = w
    T -= T.mean(1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    fit = chroma @ T.T
    # Viterbi: chords last a while, so changing has a cost.
    score, back = fit[0].copy(), []
    for row in fit[1:]:
        best = int(np.argmax(score))
        jump = score[best] - 1.2 > score
        back.append(np.where(jump, best, np.arange(24)))
        score = np.where(jump, score[best] - 1.2, score) + row
    path = [int(np.argmax(score))]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path = path[::-1]
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    total = chroma.sum(0)
    keys = [np.corrcoef(total, np.roll(p, k))[0, 1] for p in (major, minor) for k in range(12)]
    chords = [[round(i * 0.1 + n / sr / 2, 2), c] for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
    chords[0][0] = 0.0
    return dict(tune=round(tune, 3), key=int(np.argmax(keys)), chords=chords)


def triad(c: int) -> list[int]:
    return [c % 12, (c + (3 if c >= 12 else 4)) % 12, (c + 7) % 12]


class Chords:
    def __init__(self, info: dict):
        self.tune, key = info["tune"], info["key"]
        self.times = np.array([t for t, _ in info["chords"]])
        self.names = [c for _, c in info["chords"]]
        r = key % 12
        # The key's everyday chords, commonest first: for when we don't know where in the song you are.
        self.home = ([r, r + 5, r + 7, 12 + r + 9, 12 + r + 2, 12 + r + 4] if key < 12 else
                     [12 + r, 12 + r + 5, r + 8, r + 3, r + 10, 12 + r + 7])
        self.home = [c % 12 + (12 if c >= 12 else 0) for c in self.home]
        self.last = self.home[0]

    def at(self, t: float | None, note: int) -> list[int]:
        """Chord notes to harmonise with. Known place in the song: the record's chord. Otherwise one that
        fits the note you're on, changing only when it has to."""
        if t is not None:
            self.last = self.names[max(0, int(np.searchsorted(self.times, t, "right")) - 1)]
        elif note % 12 not in triad(self.last):
            self.last = next((c for c in self.home if note % 12 in triad(c)), self.last)
        return triad(self.last)


def parts(note: int, chord: list[int], n: int) -> list[int]:
    """Notes for n singers around yours: one above, one below, a high one, a low one."""
    up = [k for k in range(note + 3, note + 20) if k % 12 in chord]
    down = [k for k in range(note - 3, note - 20, -1) if k % 12 in chord]
    return [up[0], down[0], up[1], down[1]][:n]


# ---------------------------------------------------------------- the voices
class Pitch:
    """Your note, every 10 ms."""

    def __init__(self):
        self.hz, self.sure = 0.0, 0.0

    def __call__(self, x: np.ndarray) -> float:
        """x: the latest 40 ms at 12 kHz. Returns Hz, or 0 if it isn't a sung sound."""
        n = len(x)
        x = x - x.mean()
        e0 = float(x @ x)
        self.sure = 0.0
        if e0 < 1e-5:
            self.hz = 0.0
            return 0.0
        F = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(F * np.conj(F))[:n]
        c = np.concatenate([[0.0], np.cumsum(x * x)])
        lag = np.arange(n)
        ac = 2 * ac / (c[n - lag] + c[n] - c[lag] + 1e-9)
        lo, hi = int(SR / DEC / HIGH_HZ), int(SR / DEC / LOW_HZ)
        seg = ac[lo:hi + 1]
        top = float(seg.max())
        if top < 0.6:
            self.hz = 0.0
            return 0.0
        # First strong peak, not the strongest: otherwise it drops an octave.
        pk = np.flatnonzero((seg[1:-1] >= seg[:-2]) & (seg[1:-1] > seg[2:]) & (seg[1:-1] > 0.88 * top)) + 1
        k = lo + (int(pk[0]) if len(pk) else int(seg.argmax()))
        a, b, d = ac[k - 1], ac[k], ac[k + 1]
        bend = a - 2 * b + d
        if bend < -1e-9:                          # a true peak; at the edge of the range it may not be one
            k = k + min(0.5, max(-0.5, 0.5 * (a - d) / bend))
        self.hz, self.sure = SR / DEC / k, top
        return self.hz


class Reverb:
    """A small room, so it sounds like people and not a gadget."""
    LAGS = (1427, 1637, 1811, 2003, 2269, 2467)

    def __init__(self, decay=0.72):
        self.lines = [np.zeros(l) for l in self.LAGS]
        self.decay = decay
        self.lp = np.zeros(6)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        taps = np.array([l[:BLOCK] for l in self.lines])
        taps = 0.5 * (taps + np.concatenate([self.lp[:, None], taps[:, :-1]], axis=1))
        self.lp = taps[:, -1].copy()
        mixed = taps - taps.sum(0) / 3            # Householder: lossless, dense
        for i, l in enumerate(self.lines):
            self.lines[i] = np.concatenate([l[BLOCK:], x + self.decay * mixed[i]])
        return np.stack([taps[::2].sum(0), taps[1::2].sum(0)], 1) * 0.35


class Harmoniser:
    def __init__(self, chords: Chords, singers=3):
        self.chords, self.n = chords, singers
        self.x = np.zeros(KEEP)                   # your voice, newest last
        self.t = 0                                # samples in so far
        self.marks = [0.0]                        # pulse positions in your voice
        self.pitch = Pitch()
        self.note = None                          # the note you're on, with hysteresis
        self.steady = 0.0                         # your pitch, smoothed, so vibrato survives
        self.P = 240.0
        k = len(SINGERS)
        self.next = [0.0] * k                     # next pulse time per singer
        self.shift = [None] * k                   # semitones, gliding
        self.ola = np.zeros((k, BLOCK + 4 * DELAY))
        self.gain = 0.0
        self.level = np.zeros(k)
        self.agc = 1.0
        self.max_gain = 8.0                       # lowered by the caller when speakers could feed back
        self.reverb = Reverb()
        self.targets: list[int] = []

    def __call__(self, x: np.ndarray, active: bool, where: float | None) -> np.ndarray:
        """10 ms of your (echo-cancelled) voice -> 10 ms of the group, stereo.

        active: you are singing now. where: song time, if known."""
        self.x = np.concatenate([self.x[BLOCK:], x])
        self.t += BLOCK
        low = self.x[-1920 - DEC:].copy()
        low = low[:len(low) // DEC * DEC].reshape(-1, DEC).mean(1)
        hz = self.pitch(low) if active else 0.0
        if hz:
            self._tune(hz, where)
        self._mark(hz)
        # Level: mics differ wildly, so bring your voice to a standard loudness first.
        p = float(np.mean(x ** 2))
        if active and hz:
            want = min(self.max_gain, 0.1 / (np.sqrt(p) + 1e-4))
            self.agc += (0.03 if want > self.agc else 0.15) * (want - self.agc)
        self.agc = min(self.agc, self.max_gain)
        g0, goal = self.gain, 1.0 if active and self.note is not None else 0.0
        self.gain += (0.35 if goal else 0.12) * (goal - self.gain)
        dry = np.zeros((BLOCK, 2))
        for i, (_, timbre, pan, lag) in enumerate(SINGERS):
            l0 = self.level[i]
            self.level[i] += 0.06 * ((i < self.n) - l0)          # singers walk in and out, not pop
            if self.level[i] < 0.003 and i >= self.n:
                self.next[i] = 0.0
                continue
            y = self._sing(i, timbre, lag) * np.linspace(l0, self.level[i], BLOCK)
            dry[:, 0] += y * np.sqrt(0.5 * (1 - pan))
            dry[:, 1] += y * np.sqrt(0.5 * (1 + pan))
        dry *= (np.linspace(g0, self.gain, BLOCK) * self.agc * 1.3 / np.sqrt(max(1, self.n)))[:, None]
        return (dry + 0.5 * self.reverb(dry.mean(1))).astype(np.float32)

    def _tune(self, hz: float, where):
        m = 69 + 12 * np.log2(hz / 440) - self.chords.tune
        if self.note is None or abs(m - self.steady) > 1.5:
            self.steady = m
        self.steady += 0.12 * (m - self.steady)
        if self.note is None or abs(self.steady - self.note) > 0.65:
            self.note = int(round(self.steady))
        self.targets = parts(self.note, self.chords.at(where, self.note), len(SINGERS))
        for i, k in enumerate(self.targets):
            want = k - self.steady + SINGERS[i][0]
            s = self.shift[i]
            self.shift[i] = want if s is None or abs(want - s) > 9 else s + 0.3 * (want - s)

    def _mark(self, hz: float):
        """Place marks on the new audio, one per vocal-cord pulse, by matching each to the one before."""
        self.P = SR / hz if hz else 240.0
        P, base = self.P, self.t - KEEP
        w = int(P / 2)
        while self.marks[-1] + P * 1.25 + w < self.t:
            m = self.marks[-1] + P
            if hz:
                a = int(self.marks[-1]) - base
                r = int(P * 0.2)
                lo = int(m) - r - base
                if a - w >= 0 and lo - w >= 0 and lo + 2 * r + w <= KEEP:
                    ref, seg = self.x[a - w:a + w], self.x[lo - w:lo + 2 * r + w]
                    m = base + lo + int(np.argmax(np.correlate(seg, ref, "valid")))
            self.marks.append(float(m))
        while len(self.marks) > 3 and self.marks[0] < self.t - KEEP / 2:
            self.marks.pop(0)

    def _sing(self, i: int, timbre: float, lag: int) -> np.ndarray:
        buf, base = self.ola[i], self.t - KEEP
        start = self.t - BLOCK - DELAY - lag           # the input time this output block stands for
        P = self.P
        ratio = 2 ** ((self.shift[i] or 0.0) / 12) if self.pitch.hz else 1.0
        if self.next[i] < start - P:
            self.next[i] = start
        marks = np.array(self.marks)
        half = int(min(P, DELAY // 2))
        while self.next[i] < start + BLOCK + half:
            s = self.next[i]
            m = marks[np.abs(marks - s).argmin()]
            c = int(m) - base
            reach = int(half * max(1.0, timbre)) + 2
            if c - reach >= 0 and c + reach < KEEP:
                at = np.arange(-half, half)
                grain = np.interp(c + at * timbre, np.arange(c - reach, c + reach), self.x[c - reach:c + reach])
                o = int(round(s - start)) + DELAY
                if o - half >= 0 and o + half <= len(buf):
                    buf[o - half:o + half] += grain * np.hanning(2 * half) / np.sqrt(ratio)
            self.next[i] = s + P / ratio
        out = buf[DELAY:DELAY + BLOCK].copy()
        self.ola[i] = np.concatenate([buf[BLOCK:], np.zeros(BLOCK)])
        return out
