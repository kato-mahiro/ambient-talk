"""Shared visual scene context schema for both local PC camera and phone browser vision.

Pure Python (no OpenCV/MediaPipe imports) so both the PC perception worker and the
phone WebSocket bridge can construct, serialize, and format identical lightweight
visual context for the LLM without sending raw images over the network.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

_POS_ORDER = {"left": 0.2, "center": 0.5, "right": 0.8}
_FACING_JA = {
    "front": "正面(カメラ向き)",
    "left": "左向き",
    "right": "右向き",
    "up": "上向き",
    "down": "下向き",
    "away": "よそ向き",
    "back": "後ろ向き",
    "unknown": "不明",
}
_DIST_JA = {"near": "近距離", "mid": "中距離", "far": "遠距離", "unknown": "不明"}
_TREND_JA = {"approaching": "接近中", "leaving": "離脱中", "steady": ""}
_POSTURE_JA = {
    "sitting": "着座",
    "standing": "立位",
    "leaning_in": "前傾",
    "unknown": "",
}
_GESTURE_JA = {"hand_raised": "挙手/手を振っている", "none": ""}
_POS_JA = {"left": "左", "center": "中央", "right": "右"}


def classify_position(x_norm: float | None) -> str:
    """Bucket normalized horizontal center x (0=left .. 1=right) into left/center/right."""
    if x_norm is None:
        return "center"
    if x_norm < 0.36:
        return "left"
    if x_norm > 0.64:
        return "right"
    return "center"


def classify_face_facing(yaw_deg: float | None, pitch_deg: float | None = None) -> str:
    """Map head yaw/pitch degrees in image coordinates to a coarse facing label."""
    if yaw_deg is None and pitch_deg is None:
        return "unknown"
    y = float(yaw_deg or 0.0)
    p = float(pitch_deg or 0.0)
    if y >= 22.0:
        return "right"
    if y <= -22.0:
        return "left"
    if p <= -22.0:
        return "down"
    if p >= 22.0:
        return "up"
    return "front"


def classify_distance_trend(prev_size: float | None, curr_size: float | None) -> str:
    """Detect whether a person is approaching or leaving based on relative apparent size."""
    if prev_size is None or curr_size is None or prev_size <= 1e-4:
        return "steady"
    ratio = curr_size / prev_size
    if ratio >= 1.15:
        return "approaching"
    if ratio <= 0.87:
        return "leaving"
    return "steady"


@dataclass
class PersonVisualState:
    id: str
    is_owner: bool = False
    display_name: str | None = None
    position: str = "center"  # left | center | right
    x_norm: float | None = None
    distance: str = "unknown"  # near | mid | far | unknown
    distance_trend: str = "steady"  # approaching | steady | leaving
    face_facing: str = "unknown"  # front | left | right | up | down | away | unknown
    body_facing: str = "unknown"  # front | left | right | back | unknown
    looking_at_cam: bool = False
    mouth_moving: bool = False
    asd_score: float | None = None
    posture: str = "unknown"  # sitting | standing | leaning_in | unknown
    gesture: str = "none"  # none | hand_raised
    yaw_deg: float | None = None
    pitch_deg: float | None = None

    def effective_facing(self) -> str:
        if self.face_facing not in ("", "unknown"):
            return self.face_facing
        return self.body_facing

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "is_owner": self.is_owner,
            "position": self.position,
            "distance": self.distance,
            "distance_trend": self.distance_trend,
            "face_facing": self.face_facing,
            "body_facing": self.body_facing,
            "looking_at_cam": self.looking_at_cam,
            "mouth_moving": self.mouth_moving,
            "posture": self.posture,
            "gesture": self.gesture,
        }
        if self.display_name:
            out["display_name"] = self.display_name
        if self.x_norm is not None:
            out["x_norm"] = round(float(self.x_norm), 3)
        if self.asd_score is not None:
            out["asd_score"] = round(float(self.asd_score), 2)
        if self.yaw_deg is not None:
            out["yaw_deg"] = round(float(self.yaw_deg), 1)
        if self.pitch_deg is not None:
            out["pitch_deg"] = round(float(self.pitch_deg), 1)
        return out

    def to_legacy_face_dict(self) -> dict[str, Any]:
        """Compatibility dict matching legacy `faces` snapshots used by TUI / approvals."""
        item: dict[str, Any] = {
            "face_id": self.id,
            "is_owner_face": self.is_owner,
            "looking_at_cam": self.looking_at_cam,
            "mouth_moving": self.mouth_moving,
            "distance": self.distance if self.distance != "unknown" else "mid",
            "position": self.position,
            "face_facing": self.face_facing,
            "body_facing": self.body_facing,
            "posture": self.posture,
            "distance_trend": self.distance_trend,
        }
        if self.asd_score is not None:
            item["asd_score"] = round(float(self.asd_score), 2)
        if self.display_name:
            item["display_name"] = self.display_name
        return item

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, index: int = 1) -> PersonVisualState:
        raw_x = data.get("x_norm")
        x_norm = float(raw_x) if isinstance(raw_x, (int, float)) else None
        raw_pos = str(data.get("position") or "").strip().lower()
        position = raw_pos if raw_pos in ("left", "center", "right") else classify_position(x_norm)
        raw_yaw = data.get("yaw_deg")
        raw_pitch = data.get("pitch_deg")
        yaw_deg = float(raw_yaw) if isinstance(raw_yaw, (int, float)) else None
        pitch_deg = float(raw_pitch) if isinstance(raw_pitch, (int, float)) else None
        face_facing = str(data.get("face_facing") or "").strip().lower()
        if face_facing not in _FACING_JA:
            face_facing = classify_face_facing(yaw_deg, pitch_deg)
        body_facing = str(data.get("body_facing") or "unknown").strip().lower()
        if body_facing not in ("front", "left", "right", "back", "unknown"):
            body_facing = "unknown"
        distance = str(data.get("distance") or "unknown").strip().lower()
        if distance not in _DIST_JA:
            distance = "unknown"
        trend = str(data.get("distance_trend") or "steady").strip().lower()
        if trend not in _TREND_JA:
            trend = "steady"
        posture = str(data.get("posture") or "unknown").strip().lower()
        if posture not in _POSTURE_JA:
            posture = "unknown"
        gesture = str(data.get("gesture") or "none").strip().lower()
        if gesture not in _GESTURE_JA:
            gesture = "none"
        raw_asd = data.get("asd_score")
        asd_score = float(raw_asd) if isinstance(raw_asd, (int, float)) else None
        pid = str(data.get("id") or data.get("face_id") or f"person_{index}").strip()
        disp = data.get("display_name")
        return cls(
            id=pid,
            is_owner=bool(data.get("is_owner", data.get("is_owner_face", False))),
            display_name=str(disp).strip() if disp else None,
            position=position,
            x_norm=x_norm,
            distance=distance,
            distance_trend=trend,
            face_facing=face_facing,
            body_facing=body_facing,
            looking_at_cam=bool(data.get("looking_at_cam", False)),
            mouth_moving=bool(data.get("mouth_moving", False)),
            asd_score=asd_score,
            posture=posture,
            gesture=gesture,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
        )


def infer_relations(people: list[PersonVisualState]) -> list[str]:
    """Derive high-level spatial interaction cues between detected people and the camera."""
    if not people:
        return []
    relations: list[str] = []

    if len(people) >= 2:
        ordered = sorted(
            people,
            key=lambda p: p.x_norm if p.x_norm is not None else _POS_ORDER.get(p.position, 0.5),
        )
        facing_each_other = False
        one_facing_other = False
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                left_p, right_p = ordered[i], ordered[j]
                lf = left_p.effective_facing()
                rf = right_p.effective_facing()
                if lf == "right" and rf == "left":
                    facing_each_other = True
                elif lf == "right" or rf == "left":
                    one_facing_other = True
        if facing_each_other:
            relations.append("facing_each_other")
        elif one_facing_other:
            relations.append("oriented_toward_other_person")

    if any(p.looking_at_cam and p.mouth_moving for p in people):
        relations.append("addressing_camera")
    elif any(p.looking_at_cam for p in people):
        relations.append("looking_at_camera")

    if any(p.distance_trend == "approaching" for p in people):
        relations.append("approaching_camera")

    if all(
        (p.body_facing == "back" or p.face_facing in ("away", "back")) and not p.looking_at_cam
        for p in people
    ):
        relations.append("all_turned_away")

    return relations


def summarize_visual_scene(scene: VisualScene) -> str:
    """Create a concise one-line Japanese summary of the current visual scene."""
    if not scene.camera_active:
        return "カメラ未使用（映像情報なし）"
    n = len(scene.people) if scene.people else max(0, int(scene.person_count))
    if n == 0:
        sec = scene.seconds_since_last_person
        if sec is not None and sec >= 1.0:
            return f"画面内に人は映っていない（最後に人が映ってから約{int(round(sec))}秒経過）"
        return "画面内に人は映っていない（カメラ範囲外）"

    notes: list[str] = []
    if "facing_each_other" in scene.relations:
        notes.append("互いに向き合っている")
    elif "oriented_toward_other_person" in scene.relations:
        notes.append("別の人の方を向いている")
    if "addressing_camera" in scene.relations:
        notes.append("カメラを見て口が動いている人がいる")
    elif "looking_at_camera" in scene.relations:
        notes.append("カメラを見ている人がいる")
    if "approaching_camera" in scene.relations:
        notes.append("カメラへ接近中")
    if "all_turned_away" in scene.relations:
        notes.append("カメラに背を向けている")

    suffix = f"（{'・'.join(notes)}）" if notes else ""
    return f"画面内に{n}人{suffix}"


@dataclass
class VisualScene:
    source: str = "none"  # local_camera | phone | none
    camera_active: bool = False
    person_count: int = 0
    seconds_since_last_person: float | None = None
    people: list[PersonVisualState] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    summary: str = ""
    updated_at: float = 0.0

    def finalize(self) -> VisualScene:
        self.person_count = max(len(self.people), int(self.person_count or 0))
        if not self.relations and self.people:
            self.relations = infer_relations(self.people)
        self.summary = summarize_visual_scene(self)
        if self.updated_at <= 0.0:
            self.updated_at = time.monotonic()
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "camera_active": self.camera_active,
            "person_count": self.person_count,
            "seconds_since_last_person": (
                round(self.seconds_since_last_person, 1)
                if self.seconds_since_last_person is not None
                else None
            ),
            "relations": list(self.relations),
            "summary": self.summary,
            "people": [p.to_dict() for p in self.people],
        }

    def to_legacy_faces(self) -> list[dict[str, Any]]:
        return [p.to_legacy_face_dict() for p in self.people]

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, default_source: str = "phone") -> VisualScene:
        raw_people = data.get("people") or []
        people = [
            PersonVisualState.from_dict(item, index=i + 1)
            for i, item in enumerate(raw_people)
            if isinstance(item, dict)
        ]
        raw_sec = data.get("seconds_since_last_person")
        sec_since = float(raw_sec) if isinstance(raw_sec, (int, float)) and raw_sec >= 0 else None
        raw_rels = [str(r) for r in (data.get("relations") or []) if str(r).strip()]
        rels = raw_rels or infer_relations(people)
        count = int(data.get("person_count", len(people)) or 0)
        scene = cls(
            source=str(data.get("source") or default_source),
            camera_active=bool(data.get("camera_active", True)),
            person_count=max(len(people), count),
            seconds_since_last_person=sec_since,
            people=people,
            relations=rels,
            updated_at=time.monotonic(),
        )
        return scene.finalize()

    @classmethod
    def from_legacy_faces(
        cls,
        faces: list[dict[str, Any]],
        *,
        camera_active: bool = True,
        source: str = "local_camera",
        seconds_since_last_person: float | None = None,
    ) -> VisualScene:
        people = [PersonVisualState.from_dict(f, index=i + 1) for i, f in enumerate(faces)]
        return cls(
            source=source if camera_active else "none",
            camera_active=camera_active,
            person_count=len(people),
            seconds_since_last_person=seconds_since_last_person,
            people=people,
        ).finalize()


def format_visual_context_for_prompt(
    scene: VisualScene | None,
    *,
    legacy_faces: list[dict[str, Any]] | None = None,
) -> str:
    """Format a VisualScene into a compact, readable reference block for the main LLM prompt."""
    eff = scene
    if eff is None:
        if legacy_faces:
            eff = VisualScene.from_legacy_faces(legacy_faces, camera_active=True)
        else:
            eff = VisualScene(source="none", camera_active=False).finalize()

    source_tag = {"local_camera": "PCカメラ", "phone": "スマホカメラ"}.get(eff.source, "カメラなし")
    if not eff.camera_active:
        return f"視覚コンテキスト(参照): {eff.summary}\n"

    lines = [f"視覚コンテキスト(参照 / {source_tag}): {eff.summary}"]
    for p in eff.people[:5]:
        name = p.id
        if p.display_name:
            name = f"{p.id}({p.display_name})"
        elif p.is_owner:
            name = f"{p.id}(OWNER)"
        parts = [f"位置={_POS_JA.get(p.position, p.position)}"]
        if p.distance != "unknown":
            dist_s = _DIST_JA.get(p.distance, p.distance)
            tr = _TREND_JA.get(p.distance_trend, "")
            parts.append(f"距離={dist_s}({tr})" if tr else f"距離={dist_s}")
        if p.face_facing != "unknown":
            parts.append(f"顔={_FACING_JA.get(p.face_facing, p.face_facing)}")
        if p.body_facing != "unknown":
            parts.append(f"体={_FACING_JA.get(p.body_facing, p.body_facing)}")
        parts.append("カメラ注視=はい" if p.looking_at_cam else "カメラ注視=いいえ")
        parts.append("口動き=あり" if p.mouth_moving else "口動き=なし")
        posture_ja = _POSTURE_JA.get(p.posture, "")
        if posture_ja:
            parts.append(f"姿勢={posture_ja}")
        gesture_ja = _GESTURE_JA.get(p.gesture, "")
        if gesture_ja:
            parts.append(f"ジェスチャ={gesture_ja}")
        lines.append(f"  - {name}: " + " / ".join(parts))
    return "\n".join(lines) + "\n"
