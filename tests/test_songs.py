import pytest

from singalong import live


def test_find_song_by_loose_name(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "ROOT", tmp_path)
    for n in ("happy_together", "life_is_a_highway"):
        (tmp_path / "songs" / n).mkdir(parents=True)
        (tmp_path / "songs" / n / "song.json").write_text("{}")
    for q in ("happy", "Happy Together", "happy-together", "happy_together"):
        assert live.find_song(q).name == "happy_together"
    assert live.find_song(None).name == live.DEFAULT
    assert live.find_song("Not Here Yet").name == "not_here_yet"   # so the error can say where to put it
    for q in ("She's From Texas", f"She{chr(0x2019)}s From Texas", "shes_from_texas"):
        assert live.find_song(q).name == "shes_from_texas"
    (tmp_path / "songs" / "youre_the_one_that_i_want").mkdir()
    (tmp_path / "songs" / "youre_the_one_that_i_want" / "song.json").write_text("{}")
    for q in ("You're the One That I Want", f"You{chr(0x2019)}re the One That I Want", "the one that i want"):
        assert live.find_song(q).name == "youre_the_one_that_i_want"
    (tmp_path / "songs" / "im_gonna_be_500_miles").mkdir()
    (tmp_path / "songs" / "im_gonna_be_500_miles" / "song.json").write_text("{}")
    for q in ("I'm Gonna Be (500 Miles)", "I'm Gonna Be", "500 miles", "im_gonna_be_500_miles"):
        assert live.find_song(q).name == "im_gonna_be_500_miles"
    assert live.find_song("Something (New)!").name == "something_new"
    with pytest.raises(SystemExit):
        live.find_song("h")                                        # matches both
