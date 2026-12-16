"""End to end in a simulated room: the real recogniser, echo canceller, engine and director."""
import numpy as np
import pytest

from make_song import LINES, STEP
from sim import SR, Room

CAR = lambda t: 0.1  # road noise as loud as the singer
ROOMS = {"headphones": {}, "speakers": dict(echo=0.5), "loud speakers": dict(echo=1.5),
         "car": dict(echo=0.5, noise=CAR)}


def answer_after(room, x):
    """Sing x, then return (first word it answered with, milliseconds from your last sound to its first)."""
    room.run(1.5)
    room.sing(x)
    n0 = len(room.events("answer"))
    while len(room.todo):
        room.step()
    end = room.d.t
    room.run(until=lambda: len(room.events("answer")) > n0, limit=2)
    room.step()
    while np.abs(room.out[-1]).max() < 0.003:
        room.step()
    return room.events("answer")[-1][2][0], (room.d.t - end) * 10


@pytest.mark.parametrize("name", ROOMS)
def test_picks_up_from_the_very_next_word(song, model, voice, name):
    right, lags, near = 0, [], 0
    cases = [(k, c) for k in range(8) for c in (3, 5, len(LINES[k].split()))]
    for k, cut in cases:
        r = Room(song, model, **ROOMS[name])
        r.d.expect = song.first[k]
        got, ms = answer_after(r, voice(" ".join(LINES[k].split()[:cut])))
        off = got - (song.first[k] + cut)
        right += off == 0
        near += abs(off) <= 1
        lags.append(ms)
    print(f"\n{name}: {right}/{len(cases)} exact, {near} within a word, lag median {np.median(lags):.0f} max {max(lags)} ms")
    assert right >= len(cases) * (0.85 if name == "car" else 0.9)
    assert near >= len(cases) - 1
    assert np.median(lags) <= (400 if name == "car" else 320)


def test_stops_at_the_line_end_and_hands_back(song, model, voice):
    r = Room(song, model, echo=0.5)
    answer_after(r, voice(" ".join(LINES[0].split()[:4])))
    r.run(until=lambda: not r.eng.playing)
    assert r.events("answer")[0][2][1] == song.last[0]
    r.run(1.0)
    got, _ = answer_after(r, voice(LINES[1]))      # and the next turn carries straight on
    assert got == song.first[2]


def test_repeated_chorus_uses_where_we_are(song, model, voice):
    for k in (4, 8):
        r = Room(song, model)
        r.d.expect = song.first[k]
        assert answer_after(r, voice(LINES[k]))[0] == song.first[k + 1]


def test_jumping_elsewhere_in_the_song(song, model, voice):
    r = Room(song, model)
    assert answer_after(r, voice(LINES[6]))[0] == song.first[7]


def test_talking_does_not_set_it_off(song, model, voice):
    r = Room(song, model, echo=0.5)
    r.run(1.0)
    r.sing(voice("did you remember to buy some milk and bread yesterday"))
    r.run(until=lambda: True)
    r.run(2.0)
    assert not r.events("answer")


@pytest.mark.parametrize("name", ["speakers", "car"])
def test_spots_now_you_over_the_music_and_leaves_at_the_line_break(song, model, voice, name):
    r = Room(song, model, **ROOMS[name])
    r.d.do("duet")
    r.run(4.0)
    r.sing(voice("now you"))
    r.run(until=lambda: any(e[2] == "now_you" for e in r.events("command")), limit=4)
    r.run(until=lambda: not r.eng.playing, limit=8)
    assert r.d.mode == "trade"
    stopped = r.eng._nat / SR                       # between lines, never inside one
    assert not any(song.words[a].s + 0.05 < stopped < song.words[b].e for a, b in zip(song.first, song.last))


def test_spoken_mode_changes(song, model, voice):
    for phrase, mode in (("sing it with me", "duet"), ("karaoke mode", "karaoke")):
        r = Room(song, model, echo=0.5)
        r.run(1.0)
        r.sing(voice(phrase))
        r.run(until=lambda: r.eng.playing, limit=4)
        assert r.d.mode == mode


def test_echo_alone_never_triggers_anything(song, model):
    r = Room(song, model, echo=1.5, noise=CAR)
    r.d.do("duet")
    r.run(30)
    assert len(r.events("command")) == 1


def duet_error(song, model, voice, pace, start_off, **kw):
    """Sing four lines at our own pace beside it; how far apart are we at the end?"""
    r = Room(song, model, **kw)
    r.d.do("duet")
    r.run(until=lambda: r.eng.pos >= song.words[0].s + start_off)
    t0, gaps = r.d.t, []
    track = np.zeros(int(30 * SR))
    for k in range(6):
        x = voice(LINES[k], 150)
        at = int(k * STEP / pace * SR)
        track[at:at + len(x)] += x
    r.sing(track)
    while r.d.t - t0 < 6 * STEP / pace * 100:
        r.step()
        mine = song.words[0].s + (r.d.t - t0) / 100 * pace
        if r.eng.playing:
            gaps.append(r.eng.pos - mine)
    return np.array(gaps)


@pytest.mark.parametrize("pace,off", [(1.0, 0.35), (0.94, 0.0), (1.06, 0.0)])
def test_duet_follows_your_pace(song, model, voice, pace, off):
    g = duet_error(song, model, voice, pace, off, echo=0.5)
    free = abs(off + (1 - pace) * len(g) / 100)     # where we'd be with no nudging
    end = abs(np.median(g[-600:]))
    print(f"\npace {pace} start {off}: apart {end * 1000:.0f} ms, un-nudged {free * 1000:.0f} ms")
    assert end < 0.25 and end < free * 0.6


def test_karaoke_is_instrumental_and_guide_helps_when_you_drop_out(song, model, voice):
    r = Room(song, model, echo=0.5)
    r.d.do("karaoke")
    r.run(1.0)
    assert r.eng._g[0] == 0 and r.eng._g[1] > 0.9
    r.run(9.0)                                       # we don't sing: the lead vocal steps in
    assert r.events("guide_on") and r.eng._g[0] > 0.4
    r.sing(voice(LINES[2]))
    r.run(2.0)
    assert r.events("guide_off") and r.eng._g[0] == 0


@pytest.mark.parametrize("echo", [0.3, 1.2])
def test_recorded_singer_is_balanced_with_you_at_any_speaker_volume(song, model, voice, echo):
    r = Room(song, model, echo=echo)
    r.d.do("duet")
    r.run(until=lambda: r.eng.pos >= song.words[0].s)
    track = np.zeros(int(16 * SR))
    for k in range(4):
        x = voice(LINES[k])
        track[int(k * STEP * SR):int(k * STEP * SR) + len(x)] = x
    r.sing(track)
    r.run(16)
    room_gain = float((r.h ** 2).sum())
    singer = 10 * np.log10(r.eng.vocal_pow * 0.81 * room_gain * r.eng._lv[0] ** 2 / r.voice ** 2)
    before = 10 * np.log10(r.eng.vocal_pow * 0.81 * room_gain / r.voice ** 2)
    print(f"\necho {echo}: singer {before:+.1f} dB vs you before, {singer:+.1f} dB after")
    assert abs(singer - -3) < 4


def test_floor_adapts_when_the_car_speeds_up(song, model, voice):
    r = Room(song, model, echo=0.5, noise=lambda t: 0.02 if t < 500 else 0.1)
    r.run(10)
    assert not r.events("answer")
    r.d.expect = song.first[1]
    assert abs(answer_after(r, voice(LINES[1]))[0] - song.first[2]) <= 1


def test_playback_is_bit_exact_at_normal_speed(song):
    from singalong.engine import Engine
    e = Engine(song.vocals, song.band)
    e.play(5.0, 1, 1)
    y = np.concatenate([e.render(480) for _ in range(100)])
    a = int(5 * SR)
    assert np.allclose(y[2000:], (song.vocals + song.band)[a + 2000:a + 48000], atol=1e-4)
