"""A cappella mode in the simulated room."""
import numpy as np
import pytest

from make_song import LINES, STEP
from sim import SR, Room
from singalong.live import hello
from singalong.song import Song


@pytest.fixture(scope="module")
def choir_song(song):
    """The test song with a stand-in backing part: the lead, quieter and late."""
    back = 0.3 * np.roll(song.vocals, 2400, axis=0)
    return Song(song.words, song.vocals + back, song.band, back, song.chords)


def start(song, model, **kw):
    r = Room(song, model, **kw)
    r.eng.cue(hello(r.d.harm.chords))
    r.d.do("acappella")
    r.run(2.0)
    return r


def rms(x):
    return float(np.sqrt(np.mean(np.concatenate(x) ** 2)))


@pytest.mark.parametrize("echo", [0.0, 0.5, 1.5])
def test_just_you_harmonises_and_goes_quiet_with_you(choir_song, model, voice, echo):
    r = start(choir_song, model, echo=echo)
    assert rms(r.out[-20:]) < 1e-3
    n = len(r.out)
    r.sing(voice(LINES[0]))
    r.run(until=lambda: True)
    sung = rms(r.out[n + 30:])
    assert sung > 0.01 and not r.eng.playing
    r.run(3.0)                                  # no howl, no self-singing
    print(f"\necho {echo}: group {20 * np.log10(sung):.0f} dB, 2 s later {20 * np.log10(rms(r.out[-50:]) + 1e-9):.0f} dB")
    assert rms(r.out[-50:]) < sung / 30


def test_delay_is_small(choir_song, model, voice):
    r = start(choir_song, model)
    n = len(r.out)
    r.sing(voice(LINES[0]))
    r.run(2.0)
    mine = next(i for i in range(n, len(r.mic)) if np.abs(r.mic[i]).max() > 0.05)
    theirs = next(i for i in range(n, len(r.out)) if np.abs(r.out[i]).max() > 0.01)
    print(f"\nfirst harmony {10 * (theirs - mine)} ms after your first sound")
    assert theirs - mine <= 14


def test_one_button_steps_through_the_mixes(choir_song, model, voice):
    r = start(choir_song, model, echo=0.5)
    assert r.d.mix == "solo"
    r.d.do("next_mix")
    r.sing(voice(LINES[0]))
    r.wait(0.5)
    r.sing(voice(LINES[1]))
    r.run(until=lambda: r.eng.playing, limit=12)          # came in by itself, because you sang
    r.run(0.6)
    assert r.eng._g[0] < 0.05 and r.eng._g[1] == 0 and r.eng._g[2] > 0.5
    r.d.do("next_mix")
    r.run(1.2)
    assert r.eng._g[0] > 0.5 and r.eng._g[1] == 0 and r.eng._g[2] > 0.5
    r.d.do("next_mix")
    r.run(1.5)
    assert r.d.mix == "solo" and not r.eng.playing


def test_group_stops_when_you_stop_and_rejoins(choir_song, model, voice):
    r = start(choir_song, model, echo=0.5)
    r.d.do("everyone")
    r.sing(voice(LINES[0]))
    r.run(until=lambda: r.eng.playing, limit=8)
    r.run(4.0)
    assert r.eng.playing                                  # doesn't give up on you too soon
    r.run(until=lambda: not r.eng.playing, limit=16)
    r.run(1.0)
    r.sing(voice(LINES[6]))
    r.run(until=lambda: r.eng.playing, limit=8)
    assert abs(r.d.song.words[r.d.song.word_at(r.eng.pos)].line - 6) <= 1


@pytest.mark.parametrize("phrase,check", [
    ("choir mode", lambda d: d.mode == "acappella"), ("two singers", lambda d: d.harm.n == 2),
    ("four singers", lambda d: d.harm.n == 4), ("everyone in", lambda d: d.mix == "everyone"),
    ("backing singers", lambda d: d.mix == "backing")])
def test_spoken(choir_song, model, voice, phrase, check):
    r = Room(choir_song, model, echo=0.5)
    r.run(1.0)
    r.sing(voice(phrase))
    r.run(until=lambda: bool(r.events("command")), limit=4)
    assert check(r.d), r.events("command")


@pytest.mark.parametrize("noise", [0.05, 0.1])
def test_sung_words_are_not_taken_for_commands(song, model, voice, noise):
    for k in range(8):                                    # these lines used to set off four of them
        r = Room(song, model, echo=0.5, noise=lambda t: noise)
        r.d.expect = song.first[k]
        r.run(1.5)
        r.sing(voice(" ".join(LINES[k].split()[:3])))
        r.run(3)
        assert not r.events("command"), (LINES[k], r.events("command"))


def test_every_spoken_command_is_heard(song, model, voice):
    from singalong.director import COMMANDS
    missed = []
    for phrase, cmd in COMMANDS.items():
        r = Room(song, model, echo=0.5)
        r.run(1.0)
        r.sing(voice(phrase))
        r.run(2.5)
        if cmd not in [e[2] for e in r.events("command")]:
            missed.append(phrase)
    assert not missed


def test_works_without_split_backing(song, model):
    r = start(song, model)
    r.d.do("next_mix")
    assert r.d.mix == "everyone"


def test_singing_the_song_never_changes_the_mix(choir_song, model, voice):
    r = start(choir_song, model, echo=0.5)
    r.d.do("everyone")
    n = len(r.events("command"))
    for l in LINES[:5]:
        r.sing(voice(l))
        r.wait(1.0)
    r.run(until=lambda: True, limit=40)
    assert len(r.events("command")) == n
