import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


@pytest.fixture(scope="session")
def model():
    from singalong.ears import load_model
    f = ROOT / "models" / "vosk-model-small-en-us-0.15"
    if not f.exists():
        pytest.skip("run scripts/get-model.sh")
    return load_model(f)


@pytest.fixture(scope="session")
def song(model, tmp_path_factory):
    from make_song import build
    from singalong.song import Song
    d = tmp_path_factory.mktemp("song")
    build(d, model)
    return Song.load(d)


@pytest.fixture(scope="session")
def voice(tmp_path_factory):
    """voice("some words") -> a different macOS voice saying them, as our stand-in singer."""
    from make_song import say
    d, cache = tmp_path_factory.mktemp("voice"), {}

    def get(text, rate=150):
        if (text, rate) not in cache:
            cache[text, rate] = say(text, "Samantha", rate, d)
        return cache[text, rate]
    return get
