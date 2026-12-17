"""The pitch finder must never return an impossible note, whatever it is fed."""
import numpy as np

from singalong.harmony import DEC, SR, Pitch


def test_pitch_is_always_silent_or_in_range():
    rng = np.random.default_rng(1)
    t = np.arange(480) / (SR / DEC)
    p = Pitch()
    voiced = 0
    for _ in range(20000):
        f = rng.uniform(20, 2500)                     # far outside the range on both sides
        x = sum(rng.uniform(0, 1) * np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6.3)) for h in (1, 2, 3))
        x = x * np.exp(rng.uniform(-60, 60) * t) / 10 + rng.normal(0, rng.uniform(0, 0.02), len(t))
        hz = p(x)
        voiced += hz > 0
        assert hz == 0 or 40 < hz < 2000, hz
    assert voiced > 2000


def test_pitch_is_accurate():
    t = np.arange(480) / (SR / DEC)
    for f in (90, 130, 220, 330, 440):
        x = 0.2 * np.sin(2 * np.pi * f * t) + 0.1 * np.sin(4 * np.pi * f * t)
        assert abs(12 * np.log2(Pitch()(x) / f)) < 0.15
