"""Fuzzy 'where in the song are they?' A local alignment of heard words against the lyric."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

UNK = "[unk]"
GAP_SONG = 0.45   # singer skipped a lyric word
GAP_HEARD = 0.35  # singer added a word / recogniser noise


@dataclass
class Match:
    end: int        # index of the last song word they sang
    score: float    # about 1 per correctly heard word
    n: int          # heard words that matched a lyric word


def similar(a: str, b: str) -> float:
    if a == b:
        return 1.0
    r = SequenceMatcher(None, a, b).ratio()
    # A misheard word still means they sang SOMETHING there, so a swap costs less than an extra word.
    return 0.6 if r >= 0.72 else -0.3


class Matcher:
    def __init__(self, keys: list[str], lines: list[int]):
        self.keys, self.lines = keys, lines
        self._row: dict[str, np.ndarray] = {}

    def _sim(self, w: str) -> np.ndarray:
        if w not in self._row:
            self._row[w] = np.array([similar(w, k) for k in self.keys])
        return self._row[w]

    def find(self, heard: list[str], expect: int, tail: int = 9) -> Match | None:
        """Best song position for the END of what was heard.

        expect: the word index we think comes next. Repeated lines (choruses) score the same on
        words alone, so nearness to this decides between them.
        """
        heard = [w for w in heard if w and w != UNK][-tail:]
        if not heard:
            return None
        m = len(self.keys)
        prev, prev_n = np.zeros(m + 1), np.zeros(m + 1, int)
        for w in heard:
            sim = self._sim(w)
            cur, cur_n = np.zeros(m + 1), np.zeros(m + 1, int)
            for j in range(1, m + 1):
                hit = sim[j - 1]
                best, cnt = prev[j - 1] + hit, prev_n[j - 1] + (hit > 0)
                if prev[j] - GAP_HEARD > best:
                    best, cnt = prev[j] - GAP_HEARD, prev_n[j]
                if cur[j - 1] - GAP_SONG > best:
                    best, cnt = cur[j - 1] - GAP_SONG, cur_n[j - 1]
                if best > 0:
                    cur[j], cur_n[j] = best, cnt
            prev, prev_n = cur, cur_n
        # Where would they be if they carried on from the expected word?
        dist = np.arange(m) - (expect + len(heard) - 1)
        prior = 0.7 * np.exp(-np.abs(dist) / 8.0) - 0.0015 * np.abs(dist)
        total = prev[1:] + np.where(prev[1:] > 0, prior, 0)
        j = int(np.argmax(total))
        score, n = float(prev[j + 1]), int(prev_n[j + 1])
        near = abs(int(dist[j])) <= 4
        # One or two words only count where we already expected them.
        need = 0.6 if near else 2.2
        if score < need or score / len(heard) < (0.3 if near else 0.5):
            return None
        return Match(j, score, n)
