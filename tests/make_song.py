"""Builds a small ORIGINAL test song (our own words, macOS voices, synth band) with known timings."""
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 48000
LINES = """copper kettle humming on the window sill
seven yellow lanterns walking up the hill
tell the quiet river we are coming home
every little pebble has a song of its own
roll the morning over roll it nice and slow
carry me a candle everywhere we go
silver buttons rattle in a wooden drawer
grandma keeps a tiger by the kitchen door
roll the morning over roll it nice and slow
carry me a candle everywhere we go""".split("\n")
STEP = 4.0   # seconds per line
LEAD = 3.0


def say(text: str, voice: str, rate: int, tmp: Path) -> np.ndarray:
    f = tmp / "say.wav"
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(f), "--data-format=LEI16@48000", text], check=True)
    x = np.frombuffer(wave.open(str(f)).readframes(10 ** 9), np.int16) / 32768
    on = np.flatnonzero(np.abs(x) > 0.01)
    return x[on[0]:on[-1]]


def word_times(x: np.ndarray, text: str, model) -> list:
    """Real word times, from the same recogniser forced onto the known line."""
    from vosk import KaldiRecognizer
    d = np.convolve(x, np.sinc(np.arange(-32, 33) * 14 / 48) * np.hamming(65) * 14 / 48, "same")[::3]
    r = KaldiRecognizer(model, 16000, json.dumps([text]))
    r.SetWords(True)
    r.AcceptWaveform((np.concatenate([d, np.zeros(8000)]) * 32767).astype("<i2").tobytes())
    got = json.loads(r.FinalResult()).get("result", [])
    assert [w["word"] for w in got] == text.split(), text
    return [(w["start"], w["end"]) for w in got]


def build(out: Path, model):
    out.mkdir(parents=True, exist_ok=True)
    n = int((LEAD + STEP * len(LINES) + 1) * SR)
    voc, words = np.zeros(n), []
    for k, l in enumerate(LINES):
        x = say(l, "Daniel", 150, out)
        at = LEAD + k * STEP
        voc[int(at * SR):int(at * SR) + len(x)] += 0.5 * x / np.abs(x).max()
        words += [dict(text=w, s=round(at + s, 3), e=round(at + e, 3), line=k)
                  for w, (s, e) in zip(l.split(), word_times(x, l, model))]
    t = np.arange(n) / SR
    band = np.zeros(n)
    for k in range(int(t[-1] // 2) + 1):
        root = [130.8, 174.6, 196.0, 146.8][k % 4]
        a, b = k * 2 * SR, min(n, (k + 1) * 2 * SR)
        tt = t[a:b] - t[a]
        band[a:b] += sum(np.sin(2 * np.pi * root * r * h * tt) / h for r in (1, 1.25, 1.5) for h in (1, 2, 3)) * 0.04 * np.exp(-tt)
        for q in range(4):
            i = a + int(q * 0.5 * SR)
            m = min(2400, n - i)
            if m > 0:
                band[i:i + m] += np.random.default_rng(q).normal(0, 0.12, m) * np.exp(-np.arange(m) / 400)
    for name, x in (("vocals", voc), ("instrumental", band), ("mix", voc + band)):
        with wave.open(str(out / f"{name}.wav"), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.repeat(np.clip(x, -1, 1)[:, None], 2, 1) * 32767).astype("<i2").tobytes())
    (out / "song.json").write_text(json.dumps({"words": words}))
