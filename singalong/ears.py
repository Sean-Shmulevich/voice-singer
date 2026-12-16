"""Listening: 48k->16k, echo cancelling, voice activity, and the lyric-constrained recogniser."""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

BLOCK = 480   # 10 ms at 48 kHz


class Down3:
    """Streaming 48k -> 16k."""

    def __init__(self, taps=48):
        n = np.arange(taps) - (taps - 1) / 2
        h = np.sinc(n * 2 * 7000 / 48000) * np.hamming(taps)
        self.h = (h / h.sum()).astype(np.float32)
        self.tail = np.zeros(taps - 1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.tail, x])
        self.tail = buf[-len(self.tail):]
        return np.convolve(buf, self.h, "valid")[::3]


class HighPass:
    """Drops rumble (engine, tyres, handling) below the voice."""

    def __init__(self, hz=110):
        from scipy.signal import butter
        self.sos = butter(4, hz, "highpass", fs=48000, output="sos")
        self.z = np.zeros((len(self.sos), 2))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import sosfilt
        y, self.z = sosfilt(self.sos, x, zi=self.z)
        return y


class EchoCanceller:
    """Partitioned-block frequency-domain adaptive filter. We know exactly what we play, so we can
    subtract the room's copy of it from the mic and hear the singer over the song. As a by-product it
    measures how loud our own sound is AT THE MIC, whatever the speakers, mic and room are."""

    def __init__(self, parts=24):  # 240 ms: device delay plus room
        B = self.B = BLOCK
        self.X = np.zeros((parts, B + 1), complex)
        self.W = np.zeros((parts, B + 1), complex)
        self.xold = np.zeros(B)
        self.pow = np.full(B + 1, 1e-3)
        self.seen = 0
        self.trust = 1.0     # below 1 while we play live harmonies: they resemble your voice, and
                             # learning from them would teach it to cancel YOU
        self.echo_pow = self.err_pow = self.ref_pow = 1e-9
        self.ref_peak = 0.0
        self.gain = 0.0      # power gain from our output to the mic; 0 = none heard (headphones)
        self.residual = 0.0  # expected leftover echo power in this block

    def __call__(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        B = self.B
        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = np.fft.rfft(np.concatenate([self.xold, ref]))
        self.xold = np.asarray(ref, float)
        y = np.fft.irfft((self.W * self.X).sum(0))[B:]
        e = mic - y
        xp = (np.abs(self.X) ** 2).sum(0)
        self.pow = np.maximum(0.9 * self.pow + 0.1 * xp, xp * 0.5)
        rp, ey, ee = (float(np.mean(v ** 2)) for v in (ref, y, e))
        self.echo_pow += 0.1 * (ey - self.echo_pow)
        self.err_pow += 0.1 * (ee - self.err_pow)
        self.ref_pow += 0.1 * (rp - self.ref_pow)
        self.ref_peak = max(rp, 0.94 * self.ref_peak)    # what the room may still be ringing with
        if rp > 1e-7:
            self.seen += 1
            # Adapt hard at first, then only as much as the error looks like echo, not singing.
            mu = 0.5 if self.seen < 150 else 0.5 * min(1.0, 0.3 * self.echo_pow / (self.err_pow + 1e-12))
            mu *= self.trust
            E = np.fft.rfft(np.concatenate([np.zeros(B), e]))
            g = np.fft.irfft(np.conj(self.X) * E * (mu / (self.pow + 1e-2)), axis=1)
            g[:, B:] = 0
            self.W += np.fft.rfft(g, axis=1)
            # Only while it is really playing: in a pause the room's tail would look like huge gain.
            if self.seen > 100 and self.trust > 0.5 and rp > 0.2 * self.ref_peak:
                self.gain += 0.02 * (self.echo_pow / (self.ref_pow + 1e-12) - self.gain)
        self.residual = max(0.03 * ey, 0.04 * self.gain * self.ref_peak)
        return e


class Denoiser:
    """RNNoise, blended in by how noisy it is. It was trained on speech: in a car it is a clear win,
    in a quiet room it chews on sung notes, so there it mostly stays out of the way."""

    def __init__(self):
        from pyrnnoise import rnnoise
        self.rn, self.state = rnnoise, rnnoise.create()
        self.prev = np.zeros(BLOCK)
        self.voice = 0.0      # RNNoise's own voice probability
        self.noise = deque([1e-7] * 20, maxlen=300)
        self.wet, self.k, self.noise_db = 0.0, 0, -70.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = 0.0
        if self.noise_db > -60:   # quiet room: don't even run it
            y, self.voice = self.rn.process_mono_frame(self.state, np.clip(x, -1, 1).astype(np.float32))
            y = y / 32768.0
        dry, self.prev = self.prev, x          # RNNoise is one block late; line the dry path up
        self.noise.append(float(np.mean(x ** 2)))
        self.k += 1
        if self.k % 10 == 0:
            self.noise_db = 10 * np.log10(float(np.percentile(self.noise, 10)) + 1e-10)
        target = float(np.clip((self.noise_db + 58) / 18, 0, 1)) * 0.85   # -58 dB quiet, -40 dB car
        self.wet += 0.02 * (target - self.wet)
        return self.wet * y + (1 - self.wet) * dry


class Vad:
    """10 ms loud/quiet. The noise floor is the quietest part of the last few seconds, so it keeps
    up as a car speeds up, slows down or somebody opens a window."""

    def __init__(self, margin_db=11.0, onset=4):
        self.margin, self.onset = margin_db, onset
        self.hist = deque([-65.0] * 30, maxlen=300)
        self.run = self.quiet = self.k = 0
        self.speech = False
        self.level = self.floor = -70.0

    def feed(self, x: np.ndarray, residual: float = 0.0) -> bool:
        p = float(np.mean(np.asarray(x, np.float64) ** 2))
        self.level = 10 * np.log10(p + 1e-10)
        self.hist.append(self.level)
        self.k += 1
        if self.k % 5 == 0:
            self.floor = max(-70.0, float(np.percentile(self.hist, 10)))
        # Being in speech makes it slightly harder to fall out, so soft line-ends survive.
        thr = self.floor + (self.margin if not self.speech else self.margin - 3)
        loud = self.level > thr and p > 3 * residual
        self.run = self.run + 1 if loud else 0
        self.quiet = 0 if loud else self.quiet + 1
        if self.run >= self.onset:
            self.speech = True
        return loud


class Ears:
    """mic + what we played -> clean 16 kHz voice."""

    def __init__(self, aec=True, denoise=True):
        self.hp_mic, self.hp_ref = HighPass(), HighPass()
        self.aec = EchoCanceller() if aec else None
        self.dn = Denoiser() if denoise else None
        self.down = Down3()

    def __call__(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        x = self.hp_mic(mic)
        if self.aec:
            x = self.aec(x, self.hp_ref(ref))
        self.clean = x           # 48 kHz, undelayed: what the harmoniser sings from
        if self.dn:
            x = self.dn(x)
        return self.down(x)

    @property
    def noisy(self) -> float:
        """0 in a quiet room, 1 in a loud car."""
        return self.dn.wet / 0.85 if self.dn else 0.0

    @property
    def residual(self) -> float:
        return self.aec.residual if self.aec else 0.0


class Recogniser:
    """Vosk limited to the lyric's words plus the spoken commands, so it is tiny and quick."""

    def __init__(self, model, vocab: list[str], timed=False):
        from vosk import KaldiRecognizer
        self.rec = KaldiRecognizer(model, 16000, json.dumps(vocab + ["[unk]"]))
        self.timed = timed
        if timed:
            self.rec.SetWords(True)
            self.rec.SetPartialWords(True)
        self.n = 0        # samples fed since reset
        self.partial: list = []

    def feed(self, x: np.ndarray) -> list | None:
        """Returns a finished utterance if the recogniser closed one, else None (see .partial)."""
        pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        self.n += len(x)
        if self.rec.AcceptWaveform(pcm):
            self.partial = []
            return self._words(json.loads(self.rec.Result()))
        self.partial = self._words(json.loads(self.rec.PartialResult()))
        return None

    def _words(self, d: dict) -> list:
        if self.timed:
            return [(w["word"], w["start"]) for w in d.get("result") or d.get("partial_result") or []]
        return (d.get("text") or d.get("partial") or "").split()

    def flush(self) -> list:
        """Everything heard so far, right now (about 1 ms), and start afresh."""
        out = self._words(json.loads(self.rec.FinalResult()))
        self.reset()
        return out

    def reset(self):
        self.rec.Reset()
        self.n, self.partial = 0, []


def load_model(folder: Path):
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    return Model(str(folder))
