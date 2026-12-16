import numpy as np
from pathlib import Path
from singer import Vad, placeholder_tune, load_cues, parse_time, slice_clip

def frames(db, n):
    amp = 10 ** (db / 20) * np.sqrt(2)
    rng = np.random.default_rng(0)
    return [amp * np.sin(np.linspace(0, 60, 480)) + rng.normal(0, 1e-5, 480) for _ in range(n)]

def run(vad, seq):
    return [(i, e) for i, f in enumerate(seq) if (e := vad.feed(f))]

def test_speech_then_silence_gives_onset_then_end():
    v = Vad(hangover_ms=300)
    seq = frames(-70, 100) + frames(-20, 80) + frames(-70, 40)
    evs = run(v, seq)
    assert [e for _, e in evs] == ["onset", "end"]
    assert evs[1][0] - 180 == 29  # end fires exactly at the hangover (30 frames)

def test_click_is_ignored():
    v = Vad(min_speech_ms=200)
    seq = frames(-70, 100) + frames(-20, 8) + frames(-70, 50)
    assert [e for _, e in run(v, seq)] == ["onset"]  # onset but no 'end' for an 80 ms click

def test_placeholder_tune():
    t = placeholder_tune()
    assert t.shape[1] == 2 and len(t) > 48000 and np.abs(t).max() <= 1

def test_cues(tmp_path: Path):
    p = tmp_path / "x.cues"
    p.write_text("# hi\n0:05 0:10 a\n\n65.5 1:10  the chorus  # c\n")
    assert load_cues(p) == [(5.0, 10.0, "a"), (65.5, 70.0, "the chorus")]
    assert parse_time("1:02.5") == 62.5

def test_slice():
    whole = np.ones((48000 * 10, 2), np.float32)
    c = slice_clip(whole, 1, 3)
    assert len(c) == 96000 and c[0, 0] == 0 and c[48000, 0] == 1
