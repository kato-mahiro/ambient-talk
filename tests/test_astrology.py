"""占星術ツール（tools/astrology.py）の動作確認テスト."""

from ambient_talk.tools.astrology import SIGN_NAMES_JA, moon_sign_now, natal_chart


def test_natal_chart_returns_all_planets_and_ascendant():
    chart = natal_chart("1990-05-04T12:34:00+09:00", 35.1815, 136.9066)
    assert "error" not in chart
    assert set(chart["positions"]) == {
        "sun",
        "moon",
        "mercury",
        "venus",
        "mars",
        "jupiter",
        "saturn",
        "uranus",
        "neptune",
        "pluto",
    }
    # 1990-05-04 の太陽は牡牛座 13 度台（トロピカル方式）
    sun = chart["positions"]["sun"]
    assert sun["sign"] == "牡牛座"
    assert 13.0 <= sun["degree"] < 14.0
    assert chart["ascendant"]["sign"] in SIGN_NAMES_JA


def test_natal_chart_defaults_to_nagoya():
    chart = natal_chart("1990-05-04T12:34:00+09:00")
    assert chart["latitude"] == 35.1815
    assert chart["longitude"] == 136.9066


def test_natal_chart_returns_error_instead_of_raising():
    assert "error" in natal_chart("not-a-date")
    assert "error" in natal_chart("2020-01-01T00:00:00+09:00", 999.0, 0.0)


def test_moon_sign_now_returns_sign_name():
    text = moon_sign_now()
    assert any(text.startswith(name) for name in SIGN_NAMES_JA)
