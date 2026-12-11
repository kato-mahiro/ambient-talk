"""Core unit tests for hiragana + homograph reading conversion and <speak> parser."""

from ambient_talk.agents.protocol import extract_speak_segments
from ambient_talk.reading import annotate_reading, to_hiragana_reading


def test_to_hiragana_reading_preserves_homophones_and_expands_homographs():
    s = "人気のない市場で、辛い料理を食べてさ、明日は日本の生ものを食べるよ。"
    kana = to_hiragana_reading(s)
    assert "(にんき|ひとけ" in kana
    assert "(しじょう|いちば)" in kana
    assert "(つらい|からい)" in kana
    assert "(あす|あした|みょうにち)" in kana
    assert "(にっぽん|にほん)" in kana
    assert "なまものをたべるよ。" in kana


def test_to_hiragana_reading_filters_conjugation_noise():
    s = "自信はないけど、大きい自信が来たら自身の判断で動くしかないね。"
    kana = to_hiragana_reading(s)
    assert kana == "じしんはないけど、おおきいじしんがきたらじしんのはんだんでうごくしかないね。"


def test_to_hiragana_reading_preserves_spaces_without_kigou():
    kana = to_hiragana_reading("ちゃんと撮れてるな。 ね、そうだよね。")
    assert "きごう" not in kana
    assert "ちゃんととれてるな。 ね、そうだよね。" == kana


def test_annotate_reading_skips_unambiguous_by_default():
    result = annotate_reading("あの、明日のデモのためにまとめて作ってるから、終わったら共有するよ。")
    assert "明日(あす|あした|みょうにち)" in result
    assert "作っ(" not in result
    assert "終わっ(" not in result
    assert "共有(" not in result


def test_extract_speak_segments_ignores_outside_text():
    raw = (
        "（裏でMySQL検索を実行します）\n"
        "<speak>了解、裏で調べておくね。</speak>\n"
        "タスクID: task_01\n"
        "<speak>終わったら知らせるよ。</speak>"
    )
    assert extract_speak_segments(raw) == [
        "了解、裏で調べておくね。",
        "終わったら知らせるよ。",
    ]


def test_extract_speak_segments_empty_when_silent():
    assert extract_speak_segments("黙って裏タスクを起動しました。") == []
