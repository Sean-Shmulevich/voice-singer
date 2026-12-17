"""Karaoke lanes: help that fades when you know it and comes back when you don't."""
import json

import numpy as np
import pytest

from make_song import LINES, STEP
from sim import SR, Room
from sung_voice import sung

CHAT = "did you remember to buy some milk and bread yesterday"


def karaoke(song, model, voice, script, lane="gentle", pace=1.0, echo=0.5, sing_chat=False, **kw):
    """script: {line number: words to sing there}. Returns the room and one row per 0.1 s."""
    r = Room(song, model, echo=echo, strum=True, lane=lane, **kw)
    r.d.do("karaoke")
    r.run(until=lambda: r.eng.pos >= song.words[0].s)
    n = max(script) + 1
    track = np.zeros(int((n + 1) * STEP * SR))
    for k, text in script.items():
        x = sung(voice(text), 1.0) if text == CHAT and sing_chat else voice(text)
        a = int(k * STEP / pace * SR)
        track[a:a + len(x)] = x
    r.sing(track)
    return r


def follow(r, lines):
    rows = []
    for i in range(int(lines * STEP * 100)):
        r.step()
        if i % 10 == 0:
            rows.append((i / 100 / STEP, r.eng._g[0], r.d.coach.know, r.d.coach.holder, r.d.coach.words))
    return rows


def at(rows, line):
    return next(x for x in rows if x[0] >= line)


@pytest.mark.parametrize("echo", [0.0, 0.5])
def test_gentle_fades_the_guide_slowly_and_keeps_the_words(song, model, voice, echo):
    r = karaoke(song, model, voice, {k: LINES[k] for k in range(6)}, echo=echo)
    rows = follow(r, 6)
    g = np.array([x[1] for x in rows])
    print("\nguide by line:", [round(float(at(rows, k)[1]), 2) for k in range(6)])
    assert at(rows, 0.9)[1] > 0.6                     # one line in: still there
    assert g[-1] < 0.1                                # knows it: gone
    assert np.max(-np.diff(g)) < 0.05                 # and never a sudden drop
    assert all(x[4] == 1.0 for x in rows)


def test_help_comes_back_when_you_stop_and_when_you_get_it_wrong(song, model, voice):
    base = {k: LINES[k] for k in range(5)}
    r = karaoke(song, model, voice, base)              # then silence
    rows = follow(r, 7)
    assert at(rows, 4.9)[1] < 0.25 and at(rows, 5.6)[1] > 0.5
    wrong = {**base, 5: CHAT, 6: CHAT, 7: CHAT}        # still singing, but not the words
    r = karaoke(song, model, voice, wrong, sing_chat=True)
    rows = follow(r, 8)
    print("\nwrong words from line 5:", [round(float(at(rows, k)[1]), 2) for k in range(4, 8)])
    assert at(rows, 7)[1] > 0.4                        # within two lines


def test_letgo_fades_the_words_after_the_voice_and_returns_them(song, model, voice):
    r = karaoke(song, model, voice, {k: LINES[k] for k in range(7)}, lane="letgo")
    rows = follow(r, 8)
    voice_gone = next(x[0] for x in rows if x[1] < 0.05)
    words_gone = next(x[0] for x in rows if x[4] < 0.1)
    assert voice_gone < words_gone
    assert rows[-1][4] > 0.8                           # stopped singing: the words are back


@pytest.mark.parametrize("echo", [0.0, 0.5])
def test_jump_in_for_one_part_then_hand_back(song, model, voice, echo):
    r = karaoke(song, model, voice, {k: LINES[k] for k in (3, 4, 5)}, lane="jump", echo=echo)
    rows = follow(r, 8)
    ev = [(e[1], song.words[e[2]].line) for e in r.d.log if e[1] in ("takeover", "handback")]
    print("\n", ev, "guide by line:", [round(float(at(rows, k + 0.6)[1]), 2) for k in range(8)])
    assert ev[0] == ("takeover", 3) and ev[-1][0] == "handback" and ev[-1][1] in (5, 6) and len(ev) == 2
    assert at(rows, 2.5)[1] > 0.8 and at(rows, 4.5)[1] < 0.1 and at(rows, 7)[1] > 0.8
    g = np.array([x[1] for x in rows])
    assert np.abs(np.diff(g)).max() < 0.16             # both ways are fades


def test_jump_in_follows_your_tempo_only_while_it_is_yours(song, model, voice):
    r = karaoke(song, model, voice, {k: LINES[k] for k in (1, 2, 3, 4)}, lane="jump", pace=0.92)
    rates = []
    while r.d.t < 100 * 34:
        r.step()
        rates.append((r.d.coach.holder, r.eng.rate))
    yours = [x for h, x in rates if h == "you"]
    assert min(yours) < 0.95
    assert abs(rates[-1][1] - 1) < 0.02


@pytest.mark.parametrize("lane", ["gentle", "jump"])
def test_talking_over_the_song_changes_nothing(song, model, voice, lane):
    r = karaoke(song, model, voice, {k: CHAT for k in range(4)}, lane=lane)
    rows = follow(r, 4)
    assert min(x[1] for x in rows) > 0.8
    assert not r.events("takeover")


def test_guide_alone_on_loud_speakers_never_passes_for_you(song, model, voice):
    r = karaoke(song, model, voice, {0: "now"}, lane="jump", echo=1.5)
    r.todo = np.zeros(0)
    follow(r, 8)
    assert not r.events("takeover")


def test_screen_gets_the_line_being_sung_only_in_lanes_that_show_it(song, model):
    for lane in ("gentle", "memory"):
        r = Room(song, model, lane=lane)
        r.d.do("karaoke")
        r.run(until=lambda: r.eng.pos >= song.words[song.first[1]].s + 0.1)
        got = r.d.coach.lyrics(r.eng.pos)
        if lane == "memory":
            assert got is None
        else:
            assert got["line"] == 1 and got["at"] == 0 and got["now"] == LINES[1].split() and got["next"] == LINES[2]


def test_lanes_switch_live_without_a_jump_in_volume(song, model):
    r = Room(song, model)
    r.d.do("karaoke")
    r.run(4)
    last = r.eng._g[0]
    for lane in ("letgo", "jump", "memory", "gentle"):     # (solo starts somewhere else on purpose)
        r.d.do("lane_" + lane)
        for _ in range(60):
            r.step()
            assert abs(r.eng._g[0] - last) < 0.1
            last = r.eng._g[0]
    assert r.d.coach.lane == "gentle"


def test_compare_reads_the_recordings(song, model, voice, tmp_path):
    from singalong.compare import add, measure, table
    from singalong.takes import Take
    (tmp_path / "songs" / "s").mkdir(parents=True)
    (tmp_path / "songs" / "s" / "song.json").write_text(json.dumps(
        {"words": [dict(text=w.text, s=w.s, e=w.e, line=w.line) for w in song.words]}))
    for lane in ("gentle", "jump"):
        r = karaoke(song, model, voice, {k: LINES[k] for k in (2, 3)}, lane=lane)
        take = Take(tmp_path / "takes", tmp_path / "songs" / "s", song, r.d)
        for _ in range(int(5 * STEP * 100)):
            r.step()
            take.feed(r.mic[-1])
        take.close()
    total = add([measure(p, tmp_path / "songs") for p in sorted((tmp_path / "takes").iterdir())])
    print("\n" + table(total))
    assert set(total) == {"gentle", "jump"} and total["jump"]["takeover"] == 1
    for m in total.values():
        assert 0.25 < m["sung"] / m["due"] < 0.75 and m["heard"] / m["sung"] > 0.6
