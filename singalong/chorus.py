"""Where are the song's choruses? They are the lines that come back."""
from __future__ import annotations

from difflib import SequenceMatcher

ALIKE = 0.75     # share of words two lines must have in common, in order, to be the same line
SHORTEST = 3     # words: anything less is an 'oh yeah', not a line you'd recognise


def spots(song) -> list[int]:
    """Lines (by number) worth dropping in on. A song file may name its own: "chorus": [line, line, ...]"""
    n = len(song.lines)
    marked = [k for k in (song.chorus or []) if isinstance(k, int) and 0 <= k < n]
    if marked:
        return marked
    keys = [[song.words[i].key for i in ix] for ix in song.lines]
    long = [k for k in range(n) if len(keys[k]) >= SHORTEST]
    same = {k: [j for j in long if j != k and SequenceMatcher(None, keys[k], keys[j], False).ratio() >= ALIKE] for k in long}
    again = [k for k in long if same[k]]
    # A chorus is a block: its neighbour comes back beside it too. A lone repeated line is second best.
    block = [k for k in again if any(k + d in same and j + d in same[k + d] for d in (-1, 1) for j in same[k])]
    pool = block or again
    if not pool:
        return long or list(range(n))
    most = max(len(same[k]) for k in pool)
    return [k for k in pool if len(same[k]) >= most / 2]


def pick(song, options: list[int], last: int | None, rng) -> int:
    """A line at random, but not the one we just had, nor the same words in another chorus."""
    text = lambda k: [song.words[i].key for i in song.lines[k]]
    fresh = [k for k in options if last is None or text(k) != text(last)] or [k for k in options if k != last]
    return rng.choice(fresh or options)
