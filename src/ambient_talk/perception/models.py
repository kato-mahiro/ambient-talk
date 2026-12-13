"""Automatic downloader and local cache for ONNX / MediaPipe perception models."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx

MODELS_DIR = Path("models")

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
POSE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MEDIAPIPE_WEB_VERSION = "0.10.18"
MEDIAPIPE_WEB_BASE_URL = f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MEDIAPIPE_WEB_VERSION}"
PHONE_VISION_ASSETS: dict[str, tuple[str, str]] = {
    "vision_bundle.mjs": ("web/mediapipe/vision_bundle.mjs", f"{MEDIAPIPE_WEB_BASE_URL}/vision_bundle.mjs"),
    "wasm/vision_wasm_internal.js": (
        "web/mediapipe/wasm/vision_wasm_internal.js",
        f"{MEDIAPIPE_WEB_BASE_URL}/wasm/vision_wasm_internal.js",
    ),
    "wasm/vision_wasm_internal.wasm": (
        "web/mediapipe/wasm/vision_wasm_internal.wasm",
        f"{MEDIAPIPE_WEB_BASE_URL}/wasm/vision_wasm_internal.wasm",
    ),
    "wasm/vision_wasm_nosimd_internal.js": (
        "web/mediapipe/wasm/vision_wasm_nosimd_internal.js",
        f"{MEDIAPIPE_WEB_BASE_URL}/wasm/vision_wasm_nosimd_internal.js",
    ),
    "wasm/vision_wasm_nosimd_internal.wasm": (
        "web/mediapipe/wasm/vision_wasm_nosimd_internal.wasm",
        f"{MEDIAPIPE_WEB_BASE_URL}/wasm/vision_wasm_nosimd_internal.wasm",
    ),
    "face_landmarker.task": ("face_landmarker.task", FACE_LANDMARKER_URL),
    "pose_landmarker_lite.task": ("pose_landmarker_lite.task", POSE_LANDMARKER_URL),
}
BUFFALO_S_ZIP_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
)
SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
LRASD_BASE_URL = (
    "https://huggingface.co/huyyxy/DeepTalk-ASD/resolve/"
    "d503621d075b63d9fa8cc5d4a3ba59ce51bd7905/v0.3.0"
)
LRASD_FILES = (
    "audio_frontend.onnx",
    "visual_frontend.onnx",
    "av_backend.onnx",
)
KOKORO_BASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
KOKORO_MODEL_FILE = "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
SENSE_VOICE_BASE_URL = (
    "https://huggingface.co/csukuangfj/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/resolve/main"
)
SENSE_VOICE_FILES = ("model.int8.onnx", "tokens.txt")


def _download_bytes(url: str, label: str) -> bytes:
    print(f"[models] Downloading {label} ...", flush=True)
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.content
    print(f"[models] Downloaded {label} ({len(data) / (1024 * 1024):.1f} MB)", flush=True)
    return data


def ensure_file(filename: str, url: str, *, models_dir: Path = MODELS_DIR) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    data = _download_bytes(url, filename)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def ensure_face_models(models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:
    """Ensure MediaPipe Face Landmarker and InsightFace MobileFaceNet (w600k_mbf.onnx)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    landmarker = ensure_file("face_landmarker.task", FACE_LANDMARKER_URL, models_dir=models_dir)
    embedder = models_dir / "w600k_mbf.onnx"
    if not (embedder.exists() and embedder.stat().st_size > 0):
        zip_bytes = _download_bytes(BUFFALO_S_ZIP_URL, "buffalo_s.zip (extracting w600k_mbf.onnx)")
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            target = next(
                (name for name in zf.namelist() if name.endswith("w600k_mbf.onnx")),
                None,
            )
            if target is None:
                raise RuntimeError("w600k_mbf.onnx not found inside buffalo_s.zip")
            tmp = embedder.with_suffix(".onnx.tmp")
            tmp.write_bytes(zf.read(target))
            tmp.replace(embedder)
            print(
                f"[models] Extracted w600k_mbf.onnx ({embedder.stat().st_size / (1024 * 1024):.1f} MB)",
                flush=True,
            )
    return landmarker, embedder


def ensure_pose_model(models_dir: Path = MODELS_DIR) -> Path:
    """Ensure MediaPipe Pose Landmarker Lite (~5.5 MB)."""
    return ensure_file("pose_landmarker_lite.task", POSE_LANDMARKER_URL, models_dir=models_dir)


def ensure_phone_vision_asset(asset_name: str, *, models_dir: Path = MODELS_DIR) -> Path:
    """Ensure a single allow-listed MediaPipe web JS/WASM/task asset is cached locally."""
    spec = PHONE_VISION_ASSETS.get(asset_name)
    if spec is None:
        raise KeyError(f"Unknown phone vision asset: {asset_name}")
    rel_path, url = spec
    dest = models_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    data = _download_bytes(url, f"phone-vision/{asset_name}")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def ensure_vad_model(models_dir: Path = MODELS_DIR) -> Path:
    """Ensure sherpa-onnx Silero VAD model."""
    return ensure_file("silero_vad.onnx", SILERO_VAD_URL, models_dir=models_dir)


def ensure_lrasd_models(models_dir: Path = MODELS_DIR) -> tuple[Path, Path, Path]:
    """Ensure the 3 LR-ASD ONNX models (audio_frontend, visual_frontend, av_backend; ~3.2 MB total)."""
    lrasd_dir = models_dir / "lrasd"
    paths = [
        ensure_file(name, f"{LRASD_BASE_URL}/{name}", models_dir=lrasd_dir)
        for name in LRASD_FILES
    ]
    return paths[0], paths[1], paths[2]


def ensure_sense_voice_model(sense_dir: Path = MODELS_DIR / "sense-voice") -> tuple[Path, Path]:
    """Ensure the SenseVoice int8 ASR model and tokens (~237 MB) for the wake monitor.

    ``sense_dir`` is the final directory holding ``model.int8.onnx`` and ``tokens.txt``.
    """
    model_path, tokens_path = (
        ensure_file(name, f"{SENSE_VOICE_BASE_URL}/{name}", models_dir=sense_dir)
        for name in SENSE_VOICE_FILES
    )
    return model_path, tokens_path


def ensure_kokoro_models(models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:
    """Ensure Kokoro v1.0 INT8 ONNX model (~88 MB) and voices pack (~28 MB)."""
    kokoro_dir = models_dir / "kokoro"
    model_path = ensure_file(
        KOKORO_MODEL_FILE,
        f"{KOKORO_BASE_URL}/{KOKORO_MODEL_FILE}",
        models_dir=kokoro_dir,
    )
    voices_path = ensure_file(
        KOKORO_VOICES_FILE,
        f"{KOKORO_BASE_URL}/{KOKORO_VOICES_FILE}",
        models_dir=kokoro_dir,
    )
    return model_path, voices_path
