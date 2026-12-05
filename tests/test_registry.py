"""Unit tests for EmbeddingRegistry (owner enrollment, auto-ID, pinning, LRU eviction)."""

from pathlib import Path

import numpy as np

from ambient_talk.perception.registry import EmbeddingRegistry


def _basis(dim: int, idx: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def test_owner_enrollment_and_auto_id(tmp_path: Path):
    reg = EmbeddingRegistry("face", tmp_path / "faces.json", match_threshold=0.7, max_unpinned=2)
    assert not reg.has_owner

    reg.enroll_owner([_basis(8, 0), _basis(8, 0)])
    assert reg.has_owner

    # Owner recognized
    m_owner = reg.identify_or_register(_basis(8, 0))
    assert m_owner.entity_id == "face_owner"
    assert m_owner.is_owner is True
    assert m_owner.is_new is False

    # Unknown person 1 -> auto-assigned face_001
    m1 = reg.identify_or_register(_basis(8, 1))
    assert m1.entity_id == "face_001"
    assert m1.is_owner is False
    assert m1.is_new is True

    # Reload from disk and verify persistence
    reg2 = EmbeddingRegistry("face", tmp_path / "faces.json", match_threshold=0.7, max_unpinned=2)
    assert reg2.has_owner
    m1_again = reg2.identify_or_register(_basis(8, 1))
    assert m1_again.entity_id == "face_001"
    assert m1_again.is_new is False


def test_lru_eviction_preserves_owner_and_pinned(tmp_path: Path):
    reg = EmbeddingRegistry("voice", tmp_path / "voices.json", match_threshold=0.7, max_unpinned=2)
    reg.enroll_owner(_basis(8, 0))

    # Register voice_001 and pin it -> must never be evicted
    r1 = reg.identify_or_register(_basis(8, 1))
    assert r1.entity_id == "voice_001"
    reg.pin("voice_001", "Tanaka")

    # Register voice_002 (oldest unpinned) and voice_003
    r2 = reg.identify_or_register(_basis(8, 2))
    r3 = reg.identify_or_register(_basis(8, 3))
    assert r2.entity_id == "voice_002"
    assert r3.entity_id == "voice_003"

    # Register voice_004 -> exceeds max_unpinned=2, so voice_002 should be evicted
    r4 = reg.identify_or_register(_basis(8, 4))
    assert r4.entity_id == "voice_004"

    ids = {rec.entity_id for rec in reg.records}
    assert "voice_owner" in ids
    assert "voice_001" in ids
    assert "voice_002" not in ids
    assert "voice_003" in ids
    assert "voice_004" in ids
