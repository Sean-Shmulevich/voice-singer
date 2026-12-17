"""The song map: words with times, grouped into lines, plus the two stems in RAM."""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .harmony import analyse

SR = 48_000


def norm(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower().replace("’", "'")).strip("'")


@dataclass
class Word:
    text: str   # as displayed
    key: str    # normalised, what the recogniser hears
    s: float
    e: float
    line: int


class Song:
    def __init__(self, words: list[Word], vocals: np.ndarray, band: np.ndarray,
                 backing: np.ndarray | None = None, chords: dict | None = None,
                 chorus: list | None = None):
        self.words, self.vocals, self.band = words, vocals, band
        self.backing = backing                  # backing singers alone, if they were split out
        self.lead = vocals if backing is None else vocals - backing
        self.chords = chords or analyse(band)   # tuning, key and chords, for the harmonies
        self.chorus = chorus                    # line numbers, if marked by hand
        n = words[-1].line + 1
        self.lines = [[i for i, w in enumerate(words) if w.line == k] for k in range(n)]
        self.first = [ix[0] for ix in self.lines]
        self.last = [ix[-1] for ix in self.lines]

    @classmethod
    def load(cls, folder: Path) -> "Song":
        data = json.loads((folder / "song.json").read_text())
        words = [Word(w["text"], norm(w["text"]), w["s"], w["e"], w["line"]) for w in data["words"]]
        voc, band = decode(folder / "vocals.wav"), decode(folder / "instrumental.wav")
        back = decode(folder / "backing.wav") if (folder / "backing.wav").exists() else None
        n = min(len(x) for x in (voc, band, back) if x is not None)
        return cls(words, voc[:n], band[:n], None if back is None else back[:n], data.get("harmony"),
                   data.get("chorus"))

    def word_at(self, t: float) -> int:
        """Index of the word being sung at time t (or the last one started)."""
        lo, hi = 0, len(self.words)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.words[mid].s <= t:
                lo = mid + 1
            else:
                hi = mid
        return max(0, lo - 1)

    def onset(self, i: int) -> float:
        """Where to start playing word i: its first audible moment, so an entry never opens on silence."""
        s = max(0.0, self.words[i].s - 0.02)
        a = self.vocals[int(s * SR):int((s + 0.25) * SR), 0]
        a = np.abs(a[:len(a) // 240 * 240]).reshape(-1, 240).max(1)  # 5 ms steps
        loud = np.flatnonzero(a > 0.02)
        return s + max(0, int(loud[0]) - 2) * 0.005 if len(loud) else s

    def line_text(self, k: int) -> str:
        return " ".join(self.words[i].text for i in self.lines[k])


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()
