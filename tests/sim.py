"""A simulated room: scripted singer + speaker bleed + noise -> the real engine and director."""
import numpy as np

from singalong.director import Director
from singalong.ears import BLOCK
from singalong.engine import Engine
from singalong.live import hello

SR = 48000


def car_noise(n, seed=1):
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / SR)
    X = np.fft.rfft(rng.normal(size=n)) / np.maximum(f, 30) * (1 + 6 * np.exp(-((f - 70) / 40) ** 2))
    x = np.fft.irfft(X, n)
    t = np.arange(n) / SR
    x = x / x.std() + sum(0.5 / k * np.sin(2 * np.pi * 38 * k * t) for k in range(1, 6))
    return x / x.std()


class Room:
    def __init__(self, song, model, echo=0.0, noise=None, voice=0.1, seed=3, strum=False, **kw):
        self.eng = Engine(song.lead, song.band, song.backing)
        self.lines = []
        self.d = Director(song, self.eng, model, say=self.lines.append, seed=seed, **kw)
        if strum:
            self.eng.cue(hello(self.d.harm.chords))
        self.noise = noise            # function(block index) -> noise rms
        self.hiss = np.random.default_rng(5)
        self.car = car_noise(SR * 20)
        self.voice = voice
        self.todo = np.zeros(0)       # scripted singing still to come
        self.out, self.mic = [], []
        rng = np.random.default_rng(9)
        L = 4800                      # 25 ms of delay, then a 100 ms decaying room
        h = np.zeros(1200 + L)
        h[1200:] = rng.normal(size=L) * np.exp(-np.arange(L) / 900)
        h[1200] = 4
        self.h = echo * h / np.sqrt((h ** 2).sum())
        self.past = np.zeros(len(self.h) - 1)

    def sing(self, x):
        x = x / np.sqrt(np.mean(x[np.abs(x) > 0.05 * np.abs(x).max()] ** 2)) * self.voice
        self.todo = np.concatenate([self.todo, x])

    def wait(self, s):
        self.todo = np.concatenate([self.todo, np.zeros(int(s * SR))])

    def step(self):
        ref = self.eng.render(BLOCK).mean(1)
        me, self.todo = self.todo[:BLOCK], self.todo[BLOCK:]
        mic = np.concatenate([me, np.zeros(BLOCK - len(me))]) + self.hiss.normal(0, 3e-4, BLOCK)
        if self.h.any():
            from scipy.signal import fftconvolve
            buf = np.concatenate([self.past, ref])
            mic += fftconvolve(buf, self.h, "valid")
            self.past = buf[-len(self.past):]
        t = self.d.t
        if self.noise:
            i = t * BLOCK % (len(self.car) - BLOCK)
            mic += self.noise(t) * self.car[i:i + BLOCK]
        self.out.append(ref)
        self.mic.append(mic)
        self.d.feed(mic, ref)

    def run(self, seconds=None, until=None, limit=20.0):
        """Run for a time, or until a condition; always finishes the scripted singing first."""
        n = 0
        while True:
            self.step()
            n += 1
            if seconds is not None and n * BLOCK >= seconds * SR:
                return n
            if until and not len(self.todo) and until():
                return n
            assert n * BLOCK < limit * SR or seconds is not None, f"timed out; log={self.d.log[-6:]}"

    def events(self, kind):
        return [e for e in self.d.log if e[1] == kind]
