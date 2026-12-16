"""The memory game: dark while you're on it, a letter when you stall, then the word."""
import json
import queue
import urllib.error
import urllib.request

import numpy as np
import pytest

from make_song import LINES, STEP
from sim import SR, Room


def watch(r, seconds):
    """Every distinct hint shown over a stretch of time."""
    seen = []
    for _ in range(int(seconds * 100)):
        r.step()
        if r.d.hint.text != (seen[-1] if seen else ""):
            seen.append(r.d.hint.text)
    return seen


def sing_along(r, voice, lines, upto=None):
    """Script the singer beside the music, in time with it."""
    track = np.zeros(int(len(lines) * STEP * SR))
    for n, k in enumerate(lines):
        x = voice(" ".join(LINES[k].split()[:upto]) if upto and k == lines[-1] else LINES[k])
        track[int(n * STEP * SR):int(n * STEP * SR) + len(x)] = x
    r.sing(track)


@pytest.mark.parametrize("mode", ["karaoke", "duet"])
def test_dark_while_you_are_on_it_and_lines_count(song, model, voice, mode):
    r = Room(song, model, echo=0.3, strum=True, lane="memory")
    r.d.do(mode)
    r.run(until=lambda: r.eng.pos >= song.words[0].s)
    sing_along(r, voice, [0, 1, 2, 3])
    assert watch(r, 4 * STEP - 0.5) == []
    assert r.d.hint.streak >= 3


def test_stall_gives_the_letter_then_the_word_then_dark_again(song, model, voice):
    r = Room(song, model, echo=0.3, strum=True, guide=False, lane="memory")
    r.d.do("karaoke")
    r.run(until=lambda: r.eng.pos >= song.words[0].s)
    sing_along(r, voice, [0, 1], upto=3)
    seen = [h for h in watch(r, 2 * STEP + 4) if h]
    keys = {w.key for w in song.words}
    assert seen and len(seen[0]) == 1 and any(h in keys and len(h) > 1 for h in seen), seen
    assert all(" " not in h for h in seen)              # never more than one word
    assert r.d.hint.streak == 0
    r.sing(voice(LINES[3]))
    r.run(0.8)
    assert r.d.hint.text == ""


def test_your_turn_hint_is_the_word_you_owe(song, model, voice):
    r = Room(song, model, echo=0.3, strum=True)
    r.run(1.0)
    r.sing(voice(LINES[0]))
    r.run(until=lambda: r.eng.playing, limit=8)
    r.run(until=lambda: not r.eng.playing, limit=8)
    owed = song.words[song.first[2]].key
    assert watch(r, 0.9) == []                          # no nagging
    assert [h for h in watch(r, 4.5) if h] == [owed[0], owed]


def test_solo_follows_you_and_prompts_the_next_word(song, model, voice):
    r = Room(song, model)
    r.d.do("acappella")
    r.run(1.0)
    assert watch(r, 3) == []                            # hasn't started: nothing to say
    r.sing(voice(" ".join(LINES[0].split()[:4])))
    r.run(until=lambda: True)
    seen = [h for h in watch(r, 4) if h]
    owed = LINES[0].split()[4]
    assert seen == [owed[0], owed], seen


def test_letter_only_and_off(song, model):
    for kind, biggest in (("letter", 1), ("off", 0)):
        r = Room(song, model, hints=kind, guide=False, lane="memory")
        r.d.do("karaoke")
        assert max([len(h) for h in watch(r, 9)] or [0]) == biggest


def test_screen_shows_whose_turn_it_is(song, model, voice):
    from types import SimpleNamespace

    from singalong.stage import Stage
    r = Room(song, model, echo=0.3, strum=True)
    s = SimpleNamespace()                      # show() only needs somewhere to put the state
    show = lambda: (Stage.show(s, r.d), s.state)[1]
    r.run(1.5)
    assert show()["turn"] == "you" and show()["track"] == 0
    r.sing(voice(LINES[0]))
    r.run(until=lambda: r.eng.playing, limit=8)
    r.run(0.8)
    assert show()["turn"] == "track" and show()["track"] > 0.05
    r.run(until=lambda: not r.eng.playing, limit=8)
    r.step()
    assert show()["turn"] == "you" and show()["track"] == 0
    r.d.do("duet")
    r.run(0.5)
    assert show()["turn"] == "both"


def test_stage_is_private_and_takes_only_known_keys(song, model):
    from singalong.stage import Stage
    keys = queue.Queue()
    s = Stage(keys, " n")
    r = Room(song, model)
    s.show(r.d)
    assert b"<canvas" in urllib.request.urlopen(s.url).read()
    with urllib.request.urlopen(s.url + "live") as f:
        assert json.loads(f.readline()[6:])["mode"] == "trade"
    for k in ("space", "n", "z", "zz"):
        urllib.request.urlopen(urllib.request.Request(s.url + "key/" + k, method="POST"))
    assert [keys.get_nowait() for _ in range(keys.qsize())] == [" ", "n"]
    for bad in (f"http://127.0.0.1:{s.port}/", f"http://localhost:{s.port}/" + s.url.split("/")[3] + "/"):
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
    s.server.shutdown()
