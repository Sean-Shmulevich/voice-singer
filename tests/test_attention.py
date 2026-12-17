"""Talk to somebody and the song waits; sing again and it carries on from where you left it."""
import subprocess

import numpy as np
import pytest

from make_song import LINES, STEP, say
from sim import SR
from sung_voice import sung
from test_coach import follow, karaoke
from singalong.attention import STEADY, Attention

CHATS = ["did you remember to buy some milk and bread yesterday",
         "hang on can you open the other window and check the email",
         "what time are we leaving for dinner tonight",
         "I think we should change the colour of that button"]


def chat(voice, n=2):
    gap = np.zeros(int(0.35 * SR))
    return np.concatenate([np.concatenate([voice(c, 170), gap]) for c in (CHATS * 5)[:n]])


def sing_then_talk(song, model, voice, lines=3, n=2, **kw):
    r = karaoke(song, model, voice, {k: LINES[k] for k in range(lines)}, **kw)
    r.todo = r.todo[:int(lines * STEP * SR)]
    r.sing(chat(voice, n))
    return r


def test_speech_and_singing_sound_different(tmp_path):
    right = total = 0
    for who in ("Samantha", "Daniel", "Karen"):
        for text in CHATS + LINES[:4]:
            x = say(text, who, 170, tmp_path)
            for y, is_sung in ((x, False), (sung(x), True)):
                a, y = Attention(), y / np.abs(y).max() * 0.4
                for i in range(len(y) // 480):
                    b = y[i * 480:i * 480 + 480]
                    a.feed(i, b, bool(np.sqrt(np.mean(b ** 2)) > 0.01))
                right += (a.since_hit()[1] >= STEADY) == is_sung
                total += 1
    print(f"\ntold apart: {right}/{total}")
    assert right / total > 0.9


@pytest.mark.parametrize("echo,lane", [(0.0, "gentle"), (0.5, "gentle"), (1.2, "gentle"), (0.5, "jump"), (0.5, "letgo"), (0.5, "memory")])
def test_talking_pauses_and_singing_picks_up(song, model, voice, echo, lane):
    r = sing_then_talk(song, model, voice, echo=echo, lane=lane)
    r.run(until=lambda: r.events("paused"), limit=40)
    t, _, p = r.events("paused")[0]
    print(f"\n{lane} echo {echo}: stopped after word {song.last[2]}, paused at word {p['word']}, {p['talking']} s into the talking")
    assert abs(p["word"] - (song.last[2] + 1)) <= 1 and p["talking"] < 5
    know = r.d.paused["help"][0]
    r.run(6)                                           # the rest of the conversation, and a silence
    assert not r.eng.playing and not r.events("resumed")
    r.sing(voice(LINES[3]))
    r.run(until=lambda: r.events("resumed"))
    assert abs(r.d.coach.know - know) < 0.1             # talking didn't cost them anything
    r.run(0.3)
    assert r.eng.playing and song.words[song.word_at(r.eng.pos)].line in (3, 4)


def test_wrong_words_and_humming_do_not_pause(song, model, voice):
    r = karaoke(song, model, voice, {**{k: LINES[k] for k in range(3)}, **{k: "did you remember to buy some milk and bread yesterday" for k in (3, 4, 5)}}, sing_chat=True)
    follow(r, 6)
    assert not r.events("paused")


def test_singing_it_all_and_going_quiet_never_pause(song, model, voice):
    r = karaoke(song, model, voice, {k: LINES[k] for k in range(7)})
    follow(r, 9)
    assert not r.events("paused")


def test_long_conversation_does_not_start_the_song(song, model, voice):
    r = sing_then_talk(song, model, voice, n=12)
    for _ in range(int(60 * 100)):
        r.step()
    assert len(r.events("paused")) == 1 and not r.events("resumed")


def test_keep_going_gives_a_run_up_to_the_word_you_stopped_at(song, model, voice):
    r = sing_then_talk(song, model, voice)
    r.run(until=lambda: r.d.paused and not r.eng.playing, limit=40)
    i = r.d.paused["word"]
    r.d.do("resume")
    r.run(0.1)
    assert r.eng.playing and 1.5 < song.words[i].s - r.eng.pos < 2.6
    assert r.d.paused is None


def test_duet_pauses_too(song, model, voice):
    r = sing_then_talk(song, model, voice, lane="gentle")
    r.d.do("duet")
    r.run(until=lambda: r.events("paused"), limit=40)


def test_the_conversation_is_not_recorded(song, model, voice, tmp_path):
    from singalong.takes import Take
    (tmp_path / "s").mkdir()
    r = sing_then_talk(song, model, voice, n=5)
    take = Take(tmp_path / "takes", tmp_path / "s", song, r.d)
    n = 0
    while not (r.d.paused and not len(r.todo)):
        r.step()
        take.feed(r.mic[-1])
        n += 1
        assert n < 6000
    for x in (None, voice(LINES[3])):
        if x is not None:
            r.sing(x)
        for _ in range(500):
            r.step()
            take.feed(r.mic[-1])
    got = take.close()
    t = next(e["t"] for e in take.events if e["event"] == "paused")
    back = next(e["t"] for e in take.events if e["event"] == "resumed")
    for f in ("voice.flac", "mic.flac"):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(take.dir / f), "-f", "s16le", "-"], capture_output=True, check=True)
        x = np.frombuffer(raw.stdout, "<i2")
        assert len(x) == take.n * 480                   # still in step with the timeline
        assert not x[int((t + 0.1) * SR):int((back - 3.1) * SR)].any()
        assert x[int((back - 1) * SR):int(back * SR)].any()
    assert not [p for p in got["parts"] if t < p["from"] < back - 3.1]
