import numpy as np
import pytest

from singalong.harmony import BLOCK, SR, Chords, Harmoniser, Pitch, analyse, parts

C, F, G, Am = 0, 5, 7, 21


def glottal(hz, seconds, vib=0.0):
    """A sung 'ah': a pulse train through vowel resonances."""
    from scipy.signal import lfilter
    n = int(seconds * SR)
    f = hz * 2 ** (vib * np.sin(2 * np.pi * 5.5 * np.arange(n) / SR) / 12)
    ph = np.cumsum(f) / SR
    x = np.diff(np.floor(ph), prepend=0) * 1.0
    for fc, bw in ((700, 90), (1200, 110), (2600, 160)):
        r = np.exp(-np.pi * bw / SR)
        x = lfilter([1], [1, -2 * r * np.cos(2 * np.pi * fc / SR), r * r], x)
    x -= x.mean()
    return 0.1 * x / x.std() + np.random.default_rng(0).normal(0, 2e-4, n)


def run(h, x, where=None):
    return np.concatenate([h(x[i:i + BLOCK], True, where) for i in range(0, len(x) - BLOCK + 1, BLOCK)])


def strength(y, midi):
    """Level of a note's first harmonics, dB."""
    y = y[-32768:].mean(1) * np.hanning(32768)
    S, f = np.abs(np.fft.rfft(y)), np.fft.rfftfreq(32768, 1 / SR)
    hz = 440 * 2 ** ((midi - 69) / 12)
    return 20 * np.log10(sum(S[(f > hz * k * 0.988) & (f < hz * k * 1.012)].max() for k in (1, 2, 3)) + 1e-9)


def test_parts_are_chord_notes_and_do_not_crowd_you():
    for note in range(45, 75):
        for chord in ([0, 4, 7], [9, 0, 4], [7, 11, 2]):
            p = parts(note, chord, 4)
            assert len(set(p)) == 4 and all(k % 12 in chord and abs(k - note) >= 3 for k in p)


@pytest.mark.parametrize("midi", [45, 52, 60, 67, 72])
def test_pitch(midi):
    hz = 440 * 2 ** ((midi - 69) / 12)
    x = glottal(hz, 0.5)[-1920:].reshape(-1, 4).mean(1)
    assert abs(12 * np.log2(Pitch()(x) / hz)) < 0.2


@pytest.mark.parametrize("midi", [48, 55, 64])
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_sings_the_right_notes(midi, n):
    h = Harmoniser(Chords(dict(tune=0.0, key=0, chords=[[0, C]])), n)
    y = run(h, glottal(440 * 2 ** ((midi - 69) / 12), 2.0, vib=0.2), 1.0)
    want = parts(midi, [0, 4, 7], n)
    off = np.median([strength(y, k) for k in range(midi - 12, midi + 13) if k % 12 in (1, 3, 6, 8, 10)])
    for k in want:
        assert strength(y, k) > off + 10, (k, want)
    assert np.abs(y).max() < 1.5 and np.sqrt(np.mean(y[SR:] ** 2)) > 0.03


def test_quick_and_quiet_mics_are_fine():
    import time
    h = Harmoniser(Chords(dict(tune=0.0, key=0, chords=[[0, C]])), 4)
    x = glottal(330, 3.0)
    loud = np.sqrt(np.mean(run(h, x)[SR:] ** 2))
    h = Harmoniser(Chords(dict(tune=0.0, key=0, chords=[[0, C]])), 4)
    t = time.perf_counter()
    soft = np.sqrt(np.mean(run(h, x * 0.25)[SR:] ** 2))
    ms = (time.perf_counter() - t) / 300 * 1000
    print(f"\nharmoniser, 4 singers: {ms:.2f} ms per 10 ms block")
    assert ms < 3 and abs(20 * np.log10(loud / soft)) < 3


def test_finds_the_songs_chords_and_key():
    seq, t = [C, F, G, Am, C, F, G, C], np.arange(2 * SR) / SR
    out = []
    for c in seq:
        third = 3 if c >= 12 else 4
        notes = [48 + c % 12, 60 + c % 12, 60 + (c + third) % 12, 60 + (c + 7) % 12]
        out.append(sum(np.sin(2 * np.pi * 440 * 2 ** ((k + 0.2 - 69) / 12) * h * t) / h for k in notes for h in (1, 2, 3)))
    band = np.repeat(np.concatenate(out)[:, None] * 0.05, 2, 1).astype(np.float32)
    info = analyse(band)
    assert info["key"] == 0 and abs(info["tune"] - 0.2) < 0.06
    ch = Chords(info)
    ch.at(0.5, 60)
    got = []
    for i in range(len(seq)):
        ch.at(i * 2 + 1.0, 60)
        got.append(ch.last)
    assert got == seq
