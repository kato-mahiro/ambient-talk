"""Lightweight shared visual context schema (face recognition + gaze + mouth motion).

Pure Python (no OpenCV/MediaPipe imports) so both PC CameraWorker and phone browser
FaceLandmarker produce the exact same lightweight reference context for the LLM.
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
    "unknown": "不明",
}
_DIST_JA = {"near": "近距離", "mid": "中距離", "far": "遠距離", "unknown": "不明"}
_POS_JA = {"left": "左", "center": "中央", "right": "右"}


def confidence_level_ja(score: float) -> str:
    """Map a 0..1 certainty score to a concise Japanese confidence tier."""
    if score >= 0.75:
        return "高"
    if score >= 0.45:
        return "中"
    return "低"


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


@dataclass
class PersonVisualState:
    id: str
    is_owner: bool = False
    display_name: str | None = None
    position: str = "center"  # left | center | right
    x_norm: float | None = None
    distance: str = "unknown"  # near | mid | far | unknown
    face_facing: str = "unknown"  # front | left | right | up | down | unknown
    looking_at_cam: bool = False
    mouth_moving: bool = False
    asd_score: float | None = None
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    presence_conf: float | None = None  # 0..1 fraction of recent frames where this face was detected
    id_conf: float | None = None  # 0..1 face embedding match confidence
    gaze_ratio: float | None = None  # 0..1 fraction of recent frames looking at camera
    mouth_ratio: float | None = None  # 0..1 fraction of recent frames with mouth moving

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "is_owner": self.is_owner,
            "position": self.position,
            "distance": self.distance,
            "face_facing": self.face_facing,
            "looking_at_cam": self.looking_at_cam,
            "mouth_moving": self.mouth_moving,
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
        if self.presence_conf is not None:
            out["presence_conf"] = round(max(0.0, min(1.0, float(self.presence_conf))), 2)
        if self.id_conf is not None:
            out["id_conf"] = round(max(0.0, min(1.0, float(self.id_conf))), 2)
        if self.gaze_ratio is not None:
            out["gaze_ratio"] = round(max(0.0, min(1.0, float(self.gaze_ratio))), 2)
        if self.mouth_ratio is not None:
            out["mouth_ratio"] = round(max(0.0, min(1.0, float(self.mouth_ratio))), 2)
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
        }
        if self.asd_score is not None:
            item["asd_score"] = round(float(self.asd_score), 2)
        if self.yaw_deg is not None:
            item["yaw_deg"] = round(float(self.yaw_deg), 1)
        if self.presence_conf is not None:
            item["presence_conf"] = round(max(0.0, min(1.0, float(self.presence_conf))), 2)
        if self.id_conf is not None:
            item["id_conf"] = round(max(0.0, min(1.0, float(self.id_conf))), 2)
        if self.gaze_ratio is not None:
            item["gaze_ratio"] = round(max(0.0, min(1.0, float(self.gaze_ratio))), 2)
        if self.mouth_ratio is not None:
            item["mouth_ratio"] = round(max(0.0, min(1.0, float(self.mouth_ratio))), 2)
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
        distance = str(data.get("distance") or "unknown").strip().lower()
        if distance not in _DIST_JA:
            distance = "unknown"
        raw_asd = data.get("asd_score")
        asd_score = float(raw_asd) if isinstance(raw_asd, (int, float)) else None

        def _unit(key: str) -> float | None:
            val = data.get(key)
            if isinstance(val, (int, float)):
                return max(0.0, min(1.0, float(val)))
            return None

        pid = str(data.get("id") or data.get("face_id") or f"face_{index}").strip()
        disp = data.get("display_name")
        return cls(
            id=pid,
            is_owner=bool(data.get("is_owner", data.get("is_owner_face", False))),
            display_name=str(disp).strip() if disp else None,
            position=position,
            x_norm=x_norm,
            distance=distance,
            face_facing=face_facing,
            looking_at_cam=bool(data.get("looking_at_cam", False)),
            mouth_moving=bool(data.get("mouth_moving", False)),
            asd_score=asd_score,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            presence_conf=_unit("presence_conf"),
            id_conf=_unit("id_conf"),
            gaze_ratio=_unit("gaze_ratio"),
            mouth_ratio=_unit("mouth_ratio"),
        )


def infer_relations(people: list[PersonVisualState]) -> list[str]:
    """Derive simple face-orientation cues between reliably detected faces and the camera."""
    stable = [p for p in people if p.presence_conf is None or p.presence_conf >= 0.35]
    if not stable:
        return []
    relations: list[str] = []
    if len(stable) >= 2:
        ordered = sorted(
            stable,
            key=lambda p: p.x_norm if p.x_norm is not None else _POS_ORDER.get(p.position, 0.5),
        )
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                if ordered[i].face_facing == "right" and ordered[j].face_facing == "left":
                    relations.append("facing_each_other")
                    break
            if "facing_each_other" in relations:
                break

    if any(p.looking_at_cam and p.mouth_moving for p in stable):
        relations.append("addressing_camera")
    elif any(p.looking_at_cam for p in stable):
        relations.append("looking_at_camera")
    return relations


def summarize_visual_scene(scene: VisualScene) -> str:
    """Create a concise one-line Japanese summary of detected faces."""
    if not scene.camera_active:
        return "カメラ未使用（映像情報なし）"
    n = len(scene.people) if scene.people else max(0, int(scene.person_count))
    if n == 0:
        sec = scene.seconds_since_last_person
        if sec is not None and sec >= 1.0:
            return f"顔は映っていない（最後に映ってから約{round(sec)}秒経過）"
        return "顔は映っていない"

    notes: list[str] = []
    if "facing_each_other" in scene.relations:
        notes.append("互いに向き合っている")
    if "addressing_camera" in scene.relations:
        notes.append("カメラを見て口が動いている人がいる")
    elif "looking_at_camera" in scene.relations:
        notes.append("カメラを見ている人がいる")

    suffix = f"（{'・'.join(notes)}）" if notes else ""
    return f"顔{n}人検出{suffix}"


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
    """Format a VisualScene into a compact reference block for the main LLM prompt."""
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
            parts.append(f"距離={_DIST_JA.get(p.distance, p.distance)}")
        if p.face_facing != "unknown":
            parts.append(f"顔向き={_FACING_JA.get(p.face_facing, p.face_facing)}")
        if p.gaze_ratio is not None:
            parts.append(f"カメラ注視={round(p.gaze_ratio * 100)}%")
        else:
            parts.append("カメラ注視=はい" if p.looking_at_cam else "カメラ注視=いいえ")

        if p.mouth_moving:
            m_details: list[str] = []
            if p.mouth_ratio is not None:
                m_details.append(f"確度{confidence_level_ja(p.mouth_ratio)}")
            if p.asd_score is not None:
                m_details.append(f"asd={p.asd_score:+.2f}")
            parts.append(f"口動き=あり({', '.join(m_details)})" if m_details else "口動き=あり")
        else:
            parts.append("口動き=なし")

        if p.presence_conf is not None:
            pct = round(p.presence_conf * 100)
            parts.append(f"認識安定度={confidence_level_ja(p.presence_conf)}({pct}%)")
        if p.id_conf is not None and p.id_conf < 0.45 and not p.id.startswith(("face_unknown", "face_pending")):
            parts.append("ID確度=低")
        lines.append(f"  - {name}: " + " / ".join(parts))
    return "\n".join(lines) + "\n"
