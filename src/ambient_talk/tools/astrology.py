"""占星術（ネイタルチャート / 現在の月星座）の計算ツール.

Swiss Ephemeris の Python バインディング ``pyswisseph`` を使う。
天文暦ファイル（``sepl_*.se1`` など）が無い環境でも Moshier 法（``SEFLG_MOSEPH``）で
惑星位置を計算できるため、追加データなしで動作する（精度は約 1 秒角、占星術用途では十分）。

裏タスク（dispatch_task の sonnet / opus）からは::

    from ambient_talk.tools.astrology import natal_chart, moon_sign_now

で import して使う。計算に失敗しても例外は投げず、``{"error": "..."}`` か
日本語のエラーメッセージ文字列を返すので、アプリを落とすことはない。
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

# 黄道十二星座（トロピカル方式）。0 度 = 牡羊座 0 度
SIGN_NAMES_JA: tuple[str, ...] = (
    "牡羊座",
    "牡牛座",
    "双子座",
    "蟹座",
    "獅子座",
    "乙女座",
    "天秤座",
    "蠍座",
    "射手座",
    "山羊座",
    "水瓶座",
    "魚座",
)
SIGN_NAMES_EN: tuple[str, ...] = (
    "Aries",
    "Taurus",
    "Gemini",
    "Cancer",
    "Leo",
    "Virgo",
    "Libra",
    "Scorpio",
    "Sagittarius",
    "Capricorn",
    "Aquarius",
    "Pisces",
)

# (戻り値のキー, swisseph の惑星番号の名前)。番号は import 後に解決する
_PLANET_KEYS: tuple[tuple[str, str], ...] = (
    ("sun", "SUN"),
    ("moon", "MOON"),
    ("mercury", "MERCURY"),
    ("venus", "VENUS"),
    ("mars", "MARS"),
    ("jupiter", "JUPITER"),
    ("saturn", "SATURN"),
    ("uranus", "URANUS"),
    ("neptune", "NEPTUNE"),
    ("pluto", "PLUTO"),
)

PLANET_NAMES_JA: dict[str, str] = {
    "sun": "太陽",
    "moon": "月",
    "mercury": "水星",
    "venus": "金星",
    "mars": "火星",
    "jupiter": "木星",
    "saturn": "土星",
    "uranus": "天王星",
    "neptune": "海王星",
    "pluto": "冥王星",
}

# 黄道傾斜角・歳差などを使う標準的なトロピカル方式（アセンダント計算も同じ設定）
_EPHE_FLAGS_NAME = "FLG_MOSEPH"
_UNKNOWN_SIGN = "不明"


class AstrologyError(RuntimeError):
    """占星術計算の内部エラー（公開関数では捕捉してメッセージに変換する）。"""


@lru_cache(maxsize=1)
def _swe() -> Any:
    """pyswisseph を遅延 import する（未導入でもアプリ起動を妨げない）。"""
    try:
        import swisseph as swe  # 遅延 import（未導入環境でもアプリを止めない）
    except Exception as exc:  # pragma: no cover - 環境依存
        raise AstrologyError(
            "占星術ライブラリ pyswisseph が見つかりません。"
            "`uv pip install --python .venv/bin/python pyswisseph==2.10.3.2` で導入してください"
        ) from exc
    # 天文暦ファイルが無くても Moshier 法で計算できるようにしておく
    try:
        swe.set_ephe_path("")
    except Exception:  # pragma: no cover - 失敗しても致命的ではない
        logger.debug("swisseph の暦パス設定に失敗しました（Moshier 法で継続）", exc_info=True)
    return swe


@lru_cache(maxsize=1)
def _ephe_flag() -> int:
    swe = _swe()
    return int(getattr(swe, _EPHE_FLAGS_NAME))


def _default_place() -> tuple[float, float]:
    """config の既定観測地点（名古屋）を返す。読めなければ名古屋の値。"""
    try:
        from ambient_talk.config import load_settings

        settings = load_settings()
        return float(settings.astrology_default_lat), float(settings.astrology_default_lon)
    except Exception:  # pragma: no cover - config 不在時のフォールバック
        logger.debug("占星術の既定地点を config から読めませんでした", exc_info=True)
        return 35.1815, 136.9066


def _parse_datetime(value: str | datetime) -> datetime:
    """ISO 8601 文字列をタイムゾーン付き datetime に変換する（naive はローカル時刻扱い）。"""
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            raise AstrologyError("日時が空です。例: 1990-05-04T12:34:00+09:00")
        try:
            if text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise AstrologyError(
                f"日時を解釈できませんでした: {value!r}（例: 1990-05-04T12:34:00+09:00）"
            ) from exc
    if dt.tzinfo is None:
        # タイムゾーン省略時はこの PC のローカル時刻とみなす
        dt = dt.astimezone()
    return dt


def _to_julday(dt: datetime) -> float:
    """UTC の datetime をユリウス日（UT）に変換する。"""
    swe = _swe()
    utc = dt.astimezone(UTC)
    hour = utc.hour + utc.minute / 60.0 + utc.second / 3600.0 + utc.microsecond / 3.6e9
    return float(swe.julday(utc.year, utc.month, utc.day, hour))


def _sign_index(longitude: float) -> int:
    return int(float(longitude) % 360.0 // 30.0) % 12


def _degree_in_sign(longitude: float) -> float:
    return float(longitude) % 30.0


def _degree_dms(longitude: float) -> str:
    """「6°01'」形式の度数表記。"""
    deg = _degree_in_sign(longitude)
    whole = int(deg)
    minutes = round((deg - whole) * 60)
    if minutes == 60:
        whole += 1
        minutes = 0
    return f"{whole}°{minutes:02d}'"


def _describe(longitude: float, *, speed: float | None = None) -> dict[str, Any]:
    idx = _sign_index(longitude)
    info: dict[str, Any] = {
        "sign": SIGN_NAMES_JA[idx],
        "sign_en": SIGN_NAMES_EN[idx],
        "degree": round(_degree_in_sign(longitude), 2),
        "degree_dms": _degree_dms(longitude),
        "longitude": round(float(longitude) % 360.0, 4),
    }
    if speed is not None:
        info["retrograde"] = bool(speed < 0)
    return info


def _calc_body(swe: Any, jd: float, body: int, flags: int) -> tuple[float, float]:
    result = swe.calc_ut(jd, body, flags | swe.FLG_SPEED)
    values = result[0] if isinstance(result, tuple) else result
    longitude = float(values[0])
    speed = float(values[3])
    return longitude, speed


def natal_chart(
    datetime_iso: str | datetime,
    lat: float | None = None,
    lon: float | None = None,
) -> dict[str, Any]:
    """出生日時と地点からネイタルチャート（トロピカル方式）を計算する。

    Args:
        datetime_iso: ISO 8601 形式の日時。タイムゾーン省略時はローカル時刻扱い。
        lat: 緯度（北緯が正）。省略時は config の ``astrology_default_lat``。
        lon: 経度（東経が正）。省略時は config の ``astrology_default_lon``。

    Returns:
        惑星のサイン・度数・逆行、アセンダント・MC を含む辞書。
        失敗時は ``{"error": "分かりやすい日本語メッセージ"}`` を返す。
    """
    try:
        swe = _swe()
        flags = _ephe_flag()
        dt = _parse_datetime(datetime_iso)
        default_lat, default_lon = _default_place()
        latitude = default_lat if lat is None else float(lat)
        longitude = default_lon if lon is None else float(lon)
        if not -90.0 <= latitude <= 90.0:
            raise AstrologyError(f"緯度が範囲外です: {latitude}（-90〜90 で指定してください）")
        if not -180.0 <= longitude <= 180.0:
            raise AstrologyError(f"経度が範囲外です: {longitude}（-180〜180 で指定してください）")
        jd = _to_julday(dt)

        positions: dict[str, dict[str, Any]] = {}
        for key, const_name in _PLANET_KEYS:
            body = int(getattr(swe, const_name))
            lon_deg, speed = _calc_body(swe, jd, body, flags)
            info = _describe(lon_deg, speed=speed)
            info["name_ja"] = PLANET_NAMES_JA[key]
            positions[key] = info

        chart: dict[str, Any] = {
            "datetime_local": dt.astimezone().isoformat(timespec="seconds"),
            "datetime_utc": dt.astimezone(UTC).isoformat(timespec="seconds"),
            "julian_day_ut": round(jd, 6),
            "latitude": latitude,
            "longitude": longitude,
            "zodiac": "tropical",
            "ephemeris": "Moshier (built-in)",
            "positions": positions,
        }

        # アセンダント・MC（ハウス計算）。高緯度などで失敗しても惑星位置は返す
        house_chart: dict[str, Any] = {}
        for house_system in (b"P", b"W"):
            try:
                _cusps, ascmc = swe.houses_ex(jd, latitude, longitude, house_system)
                house_chart = {
                    "ascendant": _describe(float(ascmc[0])),
                    "midheaven": _describe(float(ascmc[1])),
                    "house_system": house_system.decode(),
                }
                break
            except Exception:
                logger.debug("ハウス計算に失敗しました（%r）", house_system, exc_info=True)
        if "ascendant" in house_chart:
            chart["ascendant"] = house_chart["ascendant"]
            chart["midheaven"] = house_chart["midheaven"]
            chart["house_system"] = house_chart["house_system"]
        else:
            chart["ascendant"] = None
            chart["ascendant_note"] = "この緯度ではアセンダントを計算できませんでした"

        return chart
    except AstrologyError as exc:
        logger.warning("ネイタルチャートの計算に失敗しました: %s", exc)
        return {"error": str(exc)}
    except Exception as exc:  # pragma: no cover - 予期しない失敗でもアプリを落とさない
        logger.exception("ネイタルチャートの計算で予期しないエラー")
        return {"error": f"占星術の計算中に予期しないエラーが発生しました: {exc}"}


def moon_sign_now(when: str | datetime | None = None) -> str:
    """現在（または指定日時）の月のサインを日本語で返す。軽い呼び出し用。

    失敗時は例外を投げず、日本語のエラーメッセージ文字列を返す。
    """
    try:
        swe = _swe()
        flags = _ephe_flag()
        dt = datetime.now().astimezone() if when is None else _parse_datetime(when)
        jd = _to_julday(dt)
        lon_deg, speed = _calc_body(swe, jd, int(swe.MOON), flags)
        idx = _sign_index(lon_deg)
        retro = "（逆行）" if speed < 0 else ""
        return f"{SIGN_NAMES_JA[idx]}{_degree_dms(lon_deg)}{retro}"
    except AstrologyError as exc:
        logger.warning("月星座の計算に失敗しました: %s", exc)
        return f"計算できませんでした: {exc}"
    except Exception as exc:  # pragma: no cover
        logger.exception("月星座の計算で予期しないエラー")
        return f"計算できませんでした: {exc}"


def moon_sign_name_now() -> str:
    """現在の月のサイン名だけを返す（例: "射手座"）。失敗時は "不明"。"""
    text = moon_sign_now()
    for name in SIGN_NAMES_JA:
        if text.startswith(name):
            return name
    return _UNKNOWN_SIGN


def _main(argv: list[str] | None = None) -> int:
    """簡易 CLI（裏タスクが bash から直接叩けるように）。

    例::

        .venv/bin/python -m ambient_talk.tools.astrology moon
        .venv/bin/python -m ambient_talk.tools.astrology chart 1990-05-04T12:34:00+09:00
    """
    import argparse
    import json

    parser = argparse.ArgumentParser(description="占星術の簡易計算（月星座 / ネイタルチャート）")
    sub = parser.add_subparsers(dest="command", required=True)
    moon = sub.add_parser("moon", help="現在（または指定日時）の月のサイン")
    moon.add_argument("when", nargs="?", default=None, help="ISO 8601 日時（省略時は現在）")
    chart = sub.add_parser("chart", help="ネイタルチャートを JSON で出力")
    chart.add_argument("datetime_iso", help="ISO 8601 日時（例: 1990-05-04T12:34:00+09:00）")
    chart.add_argument("--lat", type=float, default=None, help="緯度（省略時は config の既定値）")
    chart.add_argument("--lon", type=float, default=None, help="経度（省略時は config の既定値）")
    args = parser.parse_args(argv)

    if args.command == "moon":
        print(moon_sign_now(args.when))
        return 0
    print(json.dumps(natal_chart(args.datetime_iso, args.lat, args.lon), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
