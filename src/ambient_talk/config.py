"""Application configuration loaded from .env and runtime overrides."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    ai_gateway_api_key: str = ""
    soniox_api_key: str = ""

    # Jev (Vercel AI Gateway)
    jev_endpoint: str = "https://ai-gateway.vercel.sh/v1/evaluate"
    jev_model: str = "typesafe-ai/jev"

    # Soniox Real-time STT
    soniox_ws_url: str = "wss://stt-rt.soniox.com/transcribe-websocket"
    soniox_model: str = "stt-rt-v4"

    # MySQL 8
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_database: str = "ambient_talk"
    mysql_user: str = "ambient"
    mysql_password: str = ""  # set MYSQL_PASSWORD in .env (no built-in default)

    # TTS Engine ("gateway" = Vercel AI Gateway ElevenLabs Flash ~0.6s 0% CPU,
    #             "supertonic" / "kokoro" = local CPU ONNX, "voicevox" = Docker)
    tts_backend: str = "gateway"
    gateway_tts_url: str = "https://ai-gateway.vercel.sh/v4/ai/speech-model"
    gateway_tts_model: str = "elevenlabs/eleven-flash-v2.5"
    gateway_tts_voice: str = "morioki"
    gateway_tts_format: str = "pcm_24000"
    supertonic_voice: str = "F1"
    supertonic_speed_scale: float = 1.08
    supertonic_steps: int = 4
    kokoro_voice: str = "jf_alpha"
    kokoro_speed_scale: float = 1.08

    # VOICEVOX Engine (optional fallback)
    voicevox_url: str = "http://127.0.0.1:50021"
    voicevox_speaker_id: int = 3
    voicevox_speed_scale: float = 1.12

    # Agent & Threshold tuning (adjustable via single parameters)
    agent_name: str = "ドロシー"
    agent_aliases: str = "ドリー,ドロシー"
    wake_word: str = "ドリー"
    use_jev: bool = False  # False = Direct Sonnet decision (-0.65s, smarter); True = Jev pre-filter
    active_timeout_seconds: int = 600
    address_threshold: float = 0.60
    turn_complete_threshold: float = 0.60
    barge_in_threshold: float = 0.60
    # Lower TTS volume while someone seems to talk over it. Off by default because ambient
    # sound (radio, speakers) picked up by STT used to duck the voice. When enabled, ducking
    # only happens if the owner's face is visible AND the camera sees the mouth moving.
    # Barge-in full stop (barge_in_stop) is unaffected by this setting.
    tts_ducking_enabled: bool = False
    tts_duck_gain: float = 0.2
    # Per-sentence loudness normalization of synthesized TTS PCM (RMS target, gain clamped 0.5-2.0).
    tts_normalize_enabled: bool = True
    # Stop TTS immediately (on STT partials, before endpoint / Claude) when the owner's face is
    # visible with mouth moving and the partial is neither an echo nor a bare backchannel.
    barge_in_on_owner_mouth: bool = True
    # Minimum normalized chars of a partial before it may stop TTS (stop-intent words bypass this).
    barge_in_min_chars: int = 4
    # Track per-clause TTS playback (done / playing / pending). After a barge-in or <stop_tts/>
    # the next Claude input gets a one-shot note of what was actually voiced vs. left unsaid.
    tts_progress_tracking_enabled: bool = True
    # Interruption notes older than this are dropped instead of being attached.
    tts_interruption_note_max_age_sec: float = 180.0
    meaningful_log_threshold: float = 0.40
    proactive_threshold: float = 0.70

    # Claude Code models, dedicated workspace, persistent session & PC access
    claude_main_model: str = "sonnet"
    claude_sub_model: str = "opus"
    claude_workspace_dir: str = "~/.ambient-talk"
    claude_session_id: str = ""  # Optional fixed UUID or session name; empty = auto-save in <workspace>/session.json
    claude_session_name: str = "ambient-talk-dory"
    claude_autocompact_pct: int = 20  # Main session auto-compaction threshold (% of context window); 0 = Claude default
    # Notes vault (e.g. Obsidian). Empty = vault features disabled.
    obsidian_vault_dir: str = ""
    # Extra directories the background agent may access (comma separated). Empty = none.
    claude_add_dirs: str = ""
    permission_timeout_sec: float = 90.0

    # Local perception & identity registries
    data_dir: str = "data"
    models_dir: str = "models"
    face_match_threshold: float = 0.32
    asd_threshold: float = 0.0
    asd_hold_sec: float = 1.0
    asd_window_sec: float = 0.6
    mouth_delta_threshold: float = 0.06
    max_unpinned_identities: int = 50
    camera_index: int = 0
    camera_fps: float = 12.0


def load_settings() -> Settings:
    return Settings()
