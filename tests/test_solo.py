"""Solo lane: the record starts in the chorus, stops when you come in, and returns when you stop."""
import random
from types import SimpleNamespace

import numpy as np
import pytest

from make_song import LINES, STEP
from sim import SR, Room
from singalong.chorus import pick, spots
from singalong.ears import BLOCK
from singalong.song import Word
from sung_voice import sung
from test_attention import chat
from test_coach import CHAT


def fake(lines, chorus=None):
    words = [Word(x, x, i, i + 1, k) for k, l in enumerate(lines) for i, x in enumerate(l.split())]
    ix = [[i for i, w in enumerate(words) if w.line == k] for k in range(len(lines))]
    return SimpleNamespace(words=words, lines=ix, chorus=chorus)


def test_finds_the_chorus(song):
    assert spots(song) == [4, 5, 8, 9]
    s = fake(["a b c d", "paper boats sail on", "down to the sea", "e f g h", "la la", "paper boats sail along", "down to the sea", "la la"])
    assert spots(s) == [1, 2, 5, 6]                      # nearly the same is the same; 'la la' is too short
    assert spots(fake(["a b c", "d e f", "g h i"])) == [0, 1, 2]
    assert spots(fake(["a b c", "d e f"], chorus=[1, 99])) == [1]


def test_never_the_same_spot_twice_running(song):
    rng, last, seen = random.Random(1), None, set()
    for _ in range(200):
        k = pick(song, spots(song), last, rng)
        assert last is None or LINES[k] != LINES[last]
        last = k
        seen.add(k)
    assert seen == {4, 5, 8, 9}


def start(song, model, line=4, echo=0.5, **kw):
    r = Room(song, model, echo=echo, strum=True, lane="solo", **kw)
    r.d.spots = [line]
    r.d.do("karaoke")
    r.run(until=lambda: r.events("spot"))
    return r


def sing(r, voice, lines, gap=None, how=None):
    """Lines in time with the record (gap=None), or with this many seconds between them."""
    for i, k in enumerate(lines):
        x = voice(LINES[k])
        x = x if how is None else how(x)
        r.sing(x)
        if i + 1 < len(lines):
            r.wait(max(0.1, STEP - len(x) / SR) if gap is None else gap)


def test_starts_on_the_first_word_after_the_strum(song, model):
    r = start(song, model)
    assert not r.eng.cueing and r.eng.playing
    assert abs(r.eng.pos - song.words[song.first[4]].s) < 0.15
    r.run(1)
    assert r.eng._g[0] > 0.8 and r.eng._g[1] > 0.9


@pytest.mark.parametrize("echo", [0.0, 0.5, 1.2])
def test_comes_in_alone_then_the_record_returns_at_the_next_word(song, model, voice, echo):
    r = start(song, model, echo=echo)
    r.run(0.1)
    sing(r, voice, (4, 5, 6))
    began = r.d.t
    r.run(until=lambda: r.d.alone and not r.eng.playing)if False else None
    while not r.events("takeover"):
        r.step()
        assert r.d.t - began < 400, "never noticed"
    took = (r.d.t - began) / 100
    r.run(0.5)
    assert not r.eng.playing
    while len(r.todo):                                   # two more lines, breaths between them: silence throughout
        r.step()
        assert not r.eng.playing
    stopped = r.d.last_voice
    r.run(until=lambda: r.events("handback"))
    n = r.events("handback")[0][2]
    back = (r.d.t - stopped) / 100
    print(f"\necho {echo}: record stopped {took:.2f} s after you came in, back {back:.2f} s after you stopped, at word {n} (want {song.first[7]})")
    assert abs(n - song.first[7]) <= 1 and back < 3.2
    r.run(0.3)
    assert r.eng.playing and r.eng._g[0] > 0.8 and abs(r.eng.rate - 1) < 0.02
    s = r.events("solo")[0][2]
    assert s["seconds"] > 6 and s["heard"] >= 0.8 * (s["last"] - s["first"] + 1)
    sing(r, voice, (8,))                                 # and you can do it all again
    at = song.words[song.first[8]].s
    x, r.todo = r.todo, np.zeros(0)
    r.run(until=lambda: r.eng.pos >= at)
    r.todo = x
    r.run(until=lambda: len(r.events("takeover")) == 2)


def test_stopping_mid_line_gets_you_the_missing_word(song, model, voice):
    r = start(song, model)
    r.sing(voice(" ".join(LINES[4].split()[:6])))
    r.run(until=lambda: r.events("handback"))
    assert abs(r.events("handback")[0][2] - (song.first[4] + 6)) <= 1


def test_a_sung_voice_works_too(song, model, voice):
    r = start(song, model)
    sing(r, voice, (4, 5), how=lambda x: sung(x, 1.2))
    r.run(until=lambda: r.events("handback"))
    assert r.events("takeover") and abs(r.events("handback")[0][2] - song.first[6]) <= 2


@pytest.mark.parametrize("wait", [0.4, 1.0, 1.7])
@pytest.mark.parametrize("echo", [0.5, 1.2])
def test_a_cough_never_stops_it(song, model, wait, echo):
    r = start(song, model, echo=echo)
    r.run(wait)
    rng = np.random.default_rng(2)
    for _ in range(4):
        n = int(0.3 * SR)
        r.sing(rng.normal(0, 1, n) * np.exp(-np.arange(n) / 3000))
        r.wait(0.9)
    r.run(5)
    assert not r.events("takeover") and r.eng.playing


@pytest.mark.parametrize("wait", [0.4, 1.0, 1.7])
def test_talk_dips_and_comes_back(song, model, voice, wait):
    r = start(song, model)
    r.run(wait)
    r.sing(voice(CHAT))
    low = 1.0
    while len(r.todo):
        r.step()
        low = min(low, r.eng._g[1])
    r.run(1.5)
    assert low < 0.6 and r.eng._g[1] > 0.9 and not r.events("takeover")


@pytest.mark.parametrize("echo", [0.5, 1.5])
def test_the_record_alone_never_stops_itself(song, model, echo):
    r = start(song, model, echo=echo)
    low = 1.0
    for _ in range(1800):
        r.step()
        low = min(low, r.eng._g[1]) if r.eng.pos > song.words[song.first[4]].s + 1 and r.eng.playing else low
    print(f"\necho {echo}: lowest band level {low:.2f}")
    assert not r.events("takeover") and low > 0.9


def test_talking_while_alone_waits_for_you(song, model, voice):
    r = start(song, model)
    sing(r, voice, (4, 5))
    r.wait(0.4)
    r.todo = np.concatenate([r.todo, np.zeros(0)])
    r.sing(chat(voice, 3))
    r.run(until=lambda: r.events("paused"), limit=40)
    assert abs(r.d.paused["word"] - song.first[6]) <= 1
    r.run(5)
    assert not r.eng.playing
    r.sing(voice(LINES[6]))
    r.run(until=lambda: r.events("resumed"))
    assert r.d.alone and not r.eng.playing                # back to just you
    r.run(until=lambda: r.events("handback"))


def test_keys_mid_solo(song, model, voice):
    for cmd in ("spot", "lane_gentle", "stop", "top"):
        r = start(song, model)
        sing(r, voice, (4, 5))
        while not (r.d.alone and not r.eng.playing):
            r.step()
        r.todo = np.zeros(0)
        r.d.do(cmd)
        r.run(0.3)
        assert r.d.alone is None and r.eng.playing == (cmd != "stop")


def test_compare_shows_time_alone(song, model, voice, tmp_path):
    from singalong.compare import add, measure, table
    from singalong.takes import Take
    (tmp_path / "s").mkdir()
    r = start(song, model)
    take = Take(tmp_path / "takes", tmp_path / "s", song, r.d)
    sing(r, voice, (4, 5))
    while not r.events("handback"):
        r.step()
        take.feed(r.mic[-1])
    for _ in range(100):
        r.step()
        take.feed(r.mic[-1])
    got = take.close()
    out = table(add([measure(take.dir, tmp_path)]))
    print("\n" + out)
    assert "on your own: 1 times" in out
    assert any(p["how"] == "matched" and p.get("lines", [0])[0] in (4, 5) for p in got["parts"])


def test_car_noise_does_not_hold_the_record_back(song, model, voice):
    r = start(song, model, noise=lambda t: 0.02)
    sing(r, voice, (4, 5))
    while len(r.todo):
        r.step()
    ended = r.d.t
    r.run(until=lambda: r.events("handback"))
    assert abs(r.events("handback")[0][2] - song.first[6]) <= 1 and r.d.t - ended < 350
