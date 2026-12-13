"""Unit tests for application-level EchoGuard."""

from ambient_talk.tts.echo_guard import EchoGuard


def test_echo_guard_drops_exact_and_partial_tts_echo():
    guard = EchoGuard()
    guard.record_ai_speech("了解、裏で調べておくね。終わったら知らせるよ。", now=100.0)

    # Partial echo picked up by mic right after TTS ends
    res = guard.check(
        raw_text="裏で調べておくね",
        ai_speaking=False,
        last_tts_ended_at=101.0,
        faces=[{"face_id": "face_owner", "mouth_moving": True}],
        now=101.8,
    )
    assert res.is_echo is True
    assert "text_match" in res.reason


def test_echo_guard_drops_misheard_homophone_echo_via_kana():
    guard = EchoGuard()
    guard.record_ai_speech("高速で移行しておきますね。", now=100.0)

    # Soniox slightly misheard kanji, but phonetic kana matches
    res = guard.check(
        raw_text="拘束で以降しておきますね",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        now=100.5,
    )
    assert res.is_echo is True


def test_echo_guard_drops_during_tts_when_no_visible_mouth_moves():
    # By default (visual_mouth_drop=False), unrelated speech is NOT hard-dropped just because
    # camera mouth detection was false; opting in keeps the legacy strict visual drop.
    default_guard = EchoGuard()
    default_guard.record_ai_speech("今日の天気は晴れです。", now=100.0)
    res_default = default_guard.check(
        raw_text="もしもし、こんにちは。",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": False}],
        now=100.4,
    )
    assert res_default.is_echo is False

    strict_guard = EchoGuard(visual_mouth_drop=True)
    strict_guard.record_ai_speech("今日の天気は晴れです。", now=100.0)
    res = strict_guard.check(
        raw_text="あーなんかノイズ",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": False}],
        now=100.4,
    )
    assert res.is_echo is True
    assert res.reason == "no_visible_mouth_motion_during_tts"


def test_echo_guard_allows_real_human_barge_in():
    guard = EchoGuard()
    guard.record_ai_speech("長い説明を始めますね。まず最初に設定ファイルを確認します。", now=100.0)

    # User speaks different words while moving their mouth -> allowed for barge-in!
    res = guard.check(
        raw_text="あ、ちょっと待って別の話がある",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": True}],
        now=100.6,
    )
    assert res.is_echo is False


def test_echo_guard_does_not_false_positive_on_short_unrelated_human_phrase():
    guard = EchoGuard()
    guard.record_ai_speech(
        "調べ終わったよ。直近十分ほどは、テレビらしき声でフェルミのパラドックスの解説が流れていて、あなたの呼びかけ以外は記録されていなかったよ。",
        now=100.0,
    )
    res = guard.check(
        raw_text="無視ってなった。",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": True}],
        now=100.5,
    )
    assert res.is_echo is False


def test_echo_guard_allows_same_words_after_tail_window():
    guard = EchoGuard()
    guard.record_ai_speech("了解しました。", now=100.0)

    # 5 seconds after TTS ended -> outside echo window, human repeating it is allowed
    res = guard.check(
        raw_text="了解しました",
        ai_speaking=False,
        last_tts_ended_at=101.0,
        now=106.0,
    )
    assert res.is_echo is False


def test_echo_guard_matches_hiragana_ai_speech_against_kanji_soniox_echo():
    guard = EchoGuard()
    guard.record_ai_speech("あしたのなごやは、あめのよほうだよ。", now=100.0)

    res = guard.check(
        raw_text="明日の名古屋は雨の予報だよ。",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": True}],
        now=100.5,
    )
    assert res.is_echo is True
    assert "text_match" in res.reason


def test_echo_guard_allows_human_quoting_ai_while_speaking():
    guard = EchoGuard()
    guard.record_ai_speech(
        "どりーは、わたしのほうではくわしくわからないんだ。すらいどをつくるひとのなまえとして、でてきたくらいなんだけど、なにのことかな？",
        now=100.0,
    )

    # Human actively speaks and quotes/asks back about AI's words -> must NOT be dropped!
    res = guard.check(
        raw_text="え、スライドを作る人？ 何の話？",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": True}],
        now=101.0,
    )
    assert res.is_echo is False


def test_echo_guard_does_not_drop_long_unrelated_human_talk_during_tts():
    guard = EchoGuard()
    guard.record_ai_speech("ごめんね、わざとじゃないよ。", now=100.0)
    # First learn AI speaker label S2 via confirmed text match
    r_echo = guard.check(
        raw_text="ごめんね、わざとじゃないよ。",
        speaker_label="S2",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": False}],
        now=100.2,
    )
    assert r_echo.is_echo is True

    # Long unrelated sentence from S1 (e.g. off-axis human conversation) -> NOT dropped
    r_human = guard.check(
        raw_text="今これ、過去の周りで話してるやつを完全に無視してるじゃん。",
        speaker_label="S1",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": False}],
        now=100.5,
    )
    assert r_human.is_echo is False

    # Garbled audio from learned AI speaker label S2 -> still dropped
    r_ai_garbled = guard.check(
        raw_text="まったくちがうごにんしきぶんしょうだよ",
        speaker_label="S2",
        ai_speaking=True,
        last_tts_ended_at=0.0,
        faces=[{"face_id": "face_owner", "mouth_moving": False}],
        now=100.6,
    )
    assert r_ai_garbled.is_echo is True
