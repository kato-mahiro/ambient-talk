import wave

from ambient_talk.audio import sound_cues
from ambient_talk.audio.sound_cues import CUES, SoundCuePlayer, synth_cue, write_cue_wav


def test_synth_all_cues_quiet_and_short():
    for name in CUES:
        s = synth_cue(name, 0.15)
        assert 0 < len(s) < sound_cues.SAMPLE_RATE  # under 1 sec
        assert max(abs(x) for x in s) <= 0.15 + 1e-9


def test_unknown_cue_empty():
    assert synth_cue("nope") == []


def test_write_wav(tmp_path):
    p = tmp_path / "a.wav"
    assert write_cue_wav(p, "heard")
    with wave.open(str(p)) as wf:
        assert wf.getframerate() == sound_cues.SAMPLE_RATE and wf.getnchannels() == 1


def test_play_disabled_or_missing_player(tmp_path):
    assert SoundCuePlayer(enabled=False, cache_dir=tmp_path).play("heard") is False
    pl = SoundCuePlayer(cache_dir=tmp_path)
    pl._player = None
    assert pl.play("heard") is False


def test_play_failure_does_not_raise(tmp_path, monkeypatch):
    pl = SoundCuePlayer(cache_dir=tmp_path)
    pl._player = "/nonexistent/player"
    assert pl.play("heard") is False
    def boom(*a, **k):
        raise OSError("x")
    monkeypatch.setattr(sound_cues.subprocess, "Popen", boom)
    pl._player = "pw-play"
    assert pl.play("task_done") is False
    assert pl.play("unknown") is False
