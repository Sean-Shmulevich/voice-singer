"""Recordings: the right audio, the right place in the song, and nothing lost."""
import json
import subprocess

import numpy as np
import pytest

from make_song import LINES, STEP
from sim import SR, Room
from singalong.takes import Take


def mono(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-"], capture_output=True, check=True)
    return np.frombuffer(raw.stdout, "<i2") / 32767


def record(room, tmp_path, song, io=0.0):
    (tmp_path / "my_song").mkdir(exist_ok=True)
    take = Take(tmp_path / "takes", tmp_path / "my_song", song, room.d, io)
    step = room.step

    def both():
        step()
        take.feed(room.mic[-1])
    room.step = both
    return take


def test_karaoke_parts_land_at_the_right_place(song, model, voice, tmp_path):
    r = Room(song, model, echo=0.5, strum=True)
    take = record(r, tmp_path, song)
    r.d.do("karaoke")
    r.run(until=lambda: r.eng.pos >= song.words[0].s)
    began = take.n / 100
    track = np.zeros(int(3 * STEP * SR))
    for k in (0, 2):                                    # sing lines 0 and 2, sit out line 1
        x = voice(LINES[k])
        track[int(k * STEP * SR):int(k * STEP * SR) + len(x)] = x
    r.sing(track)
    r.run(3 * STEP)
    got = take.close()
    assert got["song"] == "my_song" and not got["stopped_early"]
    assert {l for p in got["parts"] for l in p.get("lines", [])} >= {0, 2}
    for k in (0, 2):
        p = next(p for p in got["parts"] if abs(p["from"] - began - k * STEP) < 0.4)
        assert p["how"] == "playing" and abs(p["song_from"] - song.words[song.first[k]].s) < 0.4
    words = [w for p in got["parts"] for w in p.get("timed_words", [])]
    assert len(words) >= 5 and all(abs(w["late"]) < 1.5 for w in words)
    # both files hold every block, in step, and the cleaned one really has less of the song in it
    mic, clean = mono(take.dir / "mic.flac"), mono(take.dir / "voice.flac")
    assert len(mic) == len(clean) == take.n * 480
    assert np.allclose(mic, np.clip(np.concatenate(r.mic), -1, 1)[:len(mic)], atol=1e-4)   # sample for sample
    assert all(p["from"] > 1.5 for p in got["parts"])   # the opening strum isn't singing
    gap = slice(int((began + STEP + 1) * SR), int((began + STEP + 2.5) * SR))
    assert np.std(clean[gap]) < 0.5 * np.std(mic[gap])
    mb = sum(f.stat().st_size for f in take.dir.iterdir()) / 1e6
    print(f"\n{mb / got['seconds'] * 60:.1f} MB a minute")


def test_taking_turns_places_lines_by_their_words(song, model, voice, tmp_path):
    r = Room(song, model, echo=0.3, strum=True)
    take = record(r, tmp_path, song)
    r.run(2.5)
    r.sing(voice(LINES[2]))
    r.run(until=lambda: r.eng.playing, limit=8)
    r.run(until=lambda: not r.eng.playing, limit=8)
    part = next(p for p in take.close()["parts"] if p["how"] == "matched")
    assert part["lines"] == [2, 2]


def test_a_crash_still_leaves_usable_files(song, model, voice, tmp_path):
    r = Room(song, model)
    take = record(r, tmp_path, song)
    r.run(1)
    r.sing(voice(LINES[0]))
    r.run(6)
    take.thread.join(0.5)                               # let the writer catch up
    for p in take.enc:                                  # what happens when the app just disappears
        p.stdin.close()
        p.wait(10)
    assert len(mono(take.dir / "voice.flac")) > 5 * SR
    assert json.loads((take.dir / "take.json").read_text())["finished"] is False
    assert (take.dir / "timeline.jsonl").exists()


def test_silence_is_not_kept(song, model, tmp_path):
    r = Room(song, model)
    take = record(r, tmp_path, song)
    r.run(2)
    assert take.close() is None and not take.dir.exists()


def test_recording_trouble_never_stops_the_singing(song, model, voice, tmp_path):
    r = Room(song, model)
    take = record(r, tmp_path, song)
    for p in take.enc:
        p.kill()
        p.wait()
    r.sing(voice(LINES[0]))
    r.run(until=lambda: r.eng.playing, limit=8)         # still answers
    take.close()
    assert take.failed


def test_takes_are_kept_out_of_git():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run(["git", "check-ignore", "takes/x/voice.flac", "takes/x/take.json"], cwd=root, capture_output=True, text=True)
    assert len(out.stdout.split()) == 2
