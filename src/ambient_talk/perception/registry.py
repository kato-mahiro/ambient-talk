"""Shared embedding + LRU identity registry for independent face IDs and voiceprint IDs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


@dataclass
class IdentityRecord:
    entity_id: str
    embedding: np.ndarray
    is_owner: bool = False
    is_pinned: bool = False
    display_name: str | None = None
    first_seen_at: str = ""
    last_seen_at: str = ""
    sample_count: int = 1

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "embedding": [round(float(x), 6) for x in self.embedding.tolist()],
            "is_owner": self.is_owner,
            "is_pinned": self.is_pinned,
            "display_name": self.display_name,
            "first_seen_at": self.first_seen_at,
            "last_seen_at": self.last_seen_at,
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> IdentityRecord:
        return cls(
            entity_id=str(data["entity_id"]),
            embedding=_l2_normalize(np.asarray(data["embedding"], dtype=np.float32)),
            is_owner=bool(data.get("is_owner", False)),
            is_pinned=bool(data.get("is_pinned", False)),
            display_name=data.get("display_name"),
            first_seen_at=str(data.get("first_seen_at", "")),
            last_seen_at=str(data.get("last_seen_at", "")),
            sample_count=int(data.get("sample_count", 1)),
        )


@dataclass
class MatchResult:
    entity_id: str | None
    is_owner: bool
    confidence: float
    is_new: bool
    display_name: str | None = None


class EmbeddingRegistry:
    """Stores independent face or voice embeddings with owner tagging, auto-ID, and LRU eviction."""

    def __init__(
        self,
        kind: Literal["face", "voice"],
        storage_path: Path,
        *,
        match_threshold: float = 0.45,
        max_unpinned: int = 50,
    ) -> None:
        self.kind = kind
        self.owner_id = f"{kind}_owner"
        self.storage_path = storage_path
        self.match_threshold = match_threshold
        self.max_unpinned = max_unpinned
        self._records: dict[str, IdentityRecord] = {}
        self._next_seq: int = 1
        self.load()

    @property
    def has_owner(self) -> bool:
        return self.owner_id in self._records

    @property
    def records(self) -> list[IdentityRecord]:
        return list(self._records.values())

    def load(self) -> None:
        if not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self._next_seq = int(raw.get("next_seq", 1))
        self._records = {}
        for item in raw.get("records", []):
            rec = IdentityRecord.from_dict(item)
            self._records[rec.entity_id] = rec

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": self.kind,
            "next_seq": self._next_seq,
            "records": [rec.to_dict() for rec in self._records.values()],
        }
        tmp = self.storage_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.storage_path)

    def enroll_owner(
        self,
        embeddings: np.ndarray | list[np.ndarray],
        *,
        display_name: str = "Owner",
    ) -> IdentityRecord:
        """Register or replace the owner's embedding (averaged if multiple samples are given)."""
        if isinstance(embeddings, list):
            if not embeddings:
                raise ValueError("embeddings must not be empty")
            normed = [_l2_normalize(e) for e in embeddings]
            centroid = _l2_normalize(np.mean(np.stack(normed, axis=0), axis=0))
            count = len(normed)
        else:
            centroid = _l2_normalize(embeddings)
            count = 1

        now = _now_iso()
        rec = IdentityRecord(
            entity_id=self.owner_id,
            embedding=centroid,
            is_owner=True,
            is_pinned=True,
            display_name=display_name,
            first_seen_at=now,
            last_seen_at=now,
            sample_count=count,
        )
        self._records[self.owner_id] = rec
        self.save()
        return rec

    def pin(self, entity_id: str, display_name: str) -> IdentityRecord:
        if entity_id not in self._records:
            raise KeyError(f"Unknown {self.kind} ID: {entity_id}")
        rec = self._records[entity_id]
        rec.is_pinned = True
        rec.display_name = display_name
        self.save()
        return rec

    def all_similarities(self, embedding: np.ndarray) -> list[tuple[str, float]]:
        """Return (entity_id, cosine_similarity) sorted descending for debugging."""
        vec = _l2_normalize(embedding)
        sims: list[tuple[str, float]] = []
        for rec in self._records.values():
            if rec.embedding.shape != vec.shape:
                continue
            sims.append((rec.entity_id, round(float(np.dot(vec, rec.embedding)), 3)))
        sims.sort(key=lambda item: item[1], reverse=True)
        return sims

    def identify_or_register(
        self,
        embedding: np.ndarray,
        *,
        allow_register: bool = True,
        ema_alpha: float = 0.0,
    ) -> MatchResult:
        """Match embedding against stored IDs; auto-assign a new ID with LRU eviction if unknown."""
        vec = _l2_normalize(embedding)
        best_rec: IdentityRecord | None = None
        best_sim = -1.0

        for rec in self._records.values():
            if rec.embedding.shape != vec.shape:
                continue
            sim = float(np.dot(vec, rec.embedding))
            if sim > best_sim:
                best_sim = sim
                best_rec = rec

        now = _now_iso()
        if best_rec is not None and best_sim >= self.match_threshold:
            best_rec.last_seen_at = now
            best_rec.sample_count += 1
            # Keep owner & pinned templates stable; gently adapt unpinned visitors
            if not best_rec.is_owner and not best_rec.is_pinned and ema_alpha > 0:
                best_rec.embedding = _l2_normalize(
                    (1.0 - ema_alpha) * best_rec.embedding + ema_alpha * vec
                )
            self.save()
            return MatchResult(
                entity_id=best_rec.entity_id,
                is_owner=best_rec.is_owner,
                confidence=round(best_sim, 3),
                is_new=False,
                display_name=best_rec.display_name,
            )

        if not allow_register:
            return MatchResult(
                entity_id=None,
                is_owner=False,
                confidence=round(max(0.0, best_sim), 3),
                is_new=False,
            )

        new_id = f"{self.kind}_{self._next_seq:03d}"
        self._next_seq += 1
        rec = IdentityRecord(
            entity_id=new_id,
            embedding=vec,
            is_owner=False,
            is_pinned=False,
            first_seen_at=now,
            last_seen_at=now,
            sample_count=1,
        )
        self._records[new_id] = rec
        self._evict_lru_if_needed()
        self.save()
        return MatchResult(
            entity_id=new_id,
            is_owner=False,
            confidence=1.0,
            is_new=True,
        )

    def _evict_lru_if_needed(self) -> list[str]:
        unpinned = [
            rec
            for rec in self._records.values()
            if not rec.is_owner and not rec.is_pinned and not rec.display_name
        ]
        if len(unpinned) <= self.max_unpinned:
            return []
        unpinned.sort(key=lambda r: r.last_seen_at)
        to_remove = unpinned[: len(unpinned) - self.max_unpinned]
        removed_ids: list[str] = []
        for rec in to_remove:
            self._records.pop(rec.entity_id, None)
            removed_ids.append(rec.entity_id)
        return removed_ids
