"""Application configuration loaded from .env and runtime overrides."""

from __future__ import annotations

from pathlib import Path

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

    # Jev (Vercel AI Gateway — pre-reply filler/backchannel classifier)
    jev_endpoint: str = "https://ai-gateway.vercel.sh/v1/evaluate"
    jev_model: str = "typesafe-ai/jev"

    # Soniox Real-time STT
    soniox_ws_url: str = "wss://stt-rt.soniox.com/transcribe-websocket"
    soniox_model: str = "stt-rt-v4"
    # ElevenLabs Scribe v2 Real-time STT
    stt_provider: str = "soniox"  # "soniox" | "elevenlabs"
    elevenlabs_api_key: str = ""
    elevenlabs_stt_ws_url: str = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
    elevenlabs_stt_model: str = "scribe_v2_realtime"

    # MySQL 8
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_database: str = "ambient_talk"
    mysql_user: str = "ambient"
    mysql_password: str = ""  # set MYSQL_PASSWORD in .env (no built-in default)

    # Sound cues (short quiet beeps for heard / task / approval events)
    sound_cues: bool = True  # SOUND_CUES=1|0
    sound_cues_volume: float = 0.15  # SOUND_CUES_VOLUME (0..1)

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
    agent_name: str = "アシスタント"
    agent_aliases: str = ""  # Comma-separated call aliases (empty = derive from agent_name / wake_word)
    wake_word: str = ""  # Optional short nickname / wake word (empty = use agent_name)

    # SLEEP 中だけ動くローカル呼びかけ監視（Silero VAD + SenseVoice、Soniox 不使用）
    wake_monitor_enabled: bool = True
    wake_monitor_model_dir: str = ""  # 空なら <models_dir>/sense-voice
    wake_monitor_cooldown_seconds: float = 3.0
    wake_monitor_aliases: str = "もしもし,ねえ"  # agent_name / agent_aliases / wake_word は起動時に自動追加
    # True: カメラにオーナーが映っていて何か喋ったら(Silero VAD)文字起こしなしで即 ACTIVE にする
    wake_on_owner_speech: bool = True
    # SLEEP から呼びかけ検出で ACTIVE に戻ったとき、短い復帰メッセージを自動発話するか
    wake_resume_message_enabled: bool = True
    wake_resume_message: str = "ふつうの もーどに もどったよ。"

    # STT の ON/OFF（Soniox とローカル SenseVoice を並行/個別切替）
    # Soniox（クラウド）リアルタイム STT を使うか。False で API 課金を止める。
    stt_soniox_enabled: bool = True
    # ローカル SenseVoice を「影」で並行稼働させ、認識結果をログに出すか。
    # 現在は比較・調整用のログ出力のみで、応答判定には使わない。
    stt_local_enabled: bool = True
    # 将来用: ローカル STT を主系統にする。現状は未実装のため False 固定で、
    # 応答判定には一切使わない（Soniox のテキストのみが判定対象）。
    stt_local_as_primary: bool = False
    # ローカル STT のモデル置き場。空なら <models_dir>/sense-voice
    local_stt_model_dir: str = ""
    # 影 STT の入力キュー長（約80msチャンク x 50 ≒ 4秒）。溢れたら古いものを捨てる。
    local_stt_max_queue: int = 50
    # Soniox <end> 受信時に話者セグメントを 1 発話へ結合してキューに積むか（False で従来通り分割投入）。
    stt_merge_endpoint_segments: bool = True
    # Soniox の <end> は短い間でも出るため、すぐ応答せず「この秒数だけ続きの partial が
    # 来ない」ことを確認してから確定する（話し途中に返事を始めるのを防ぐ）。0 で無効。
    stt_endpoint_hold_sec: float = 0.9
    # 上記の保留は最大この秒数まで（長い発話でも無限に待たない）。
    stt_endpoint_hold_max_sec: float = 6.0
    # 返事を声に出す直前に、オーナーの partial がこの秒数静かになるまで待つ。0 で無効。
    stt_speak_quiet_sec: float = 0.6
    # 上記の待機の上限秒数。
    stt_speak_max_wait_sec: float = 5.0
    # 発話の重い判定・応答処理（LLM/TTS）を並列タスクとして実行し、次の発話のキュー待ちを無くすか。
    stt_parallel_processing: bool = False

    active_timeout_seconds: int = 600
    # Lower TTS volume while someone seems to talk over it. Off by default because ambient
    # sound (radio, speakers) picked up by STT used to duck the voice. When enabled, ducking
    # only happens if the owner's face is visible AND the camera sees the mouth moving.
    # Barge-in full stop (barge_in_stop) is unaffected by this setting.
    tts_ducking_enabled: bool = False
    tts_duck_gain: float = 0.2
    # Per-sentence loudness normalization of synthesized TTS PCM (RMS target, gain clamped 0.5-2.0).
    tts_normalize_enabled: bool = True
    # Master switch for provisional TTS ducking on STT partials while a reply is pending.
    barge_in_on_owner_mouth: bool = True
    # How camera evidence affects the provisional duck (never the later LLM decision):
    #   "threshold" (default): lower text-length threshold with visible owner mouth.
    #   "ignore": camera is not consulted (uses barge_in_min_chars).
    #   "gate": legacy camera gate for ducking only; finalized utterances still reach the LLM.
    barge_in_camera_mode: str = "threshold"
    # Minimum normalized chars of a partial before it may temporarily duck TTS. env: BARGE_IN_MIN_CHARS
    barge_in_min_chars: int = 4
    # Same threshold when the camera does not confirm the owner's mouth is moving.
    # Raise this (e.g. 12) for fewer TV/radio false ducks; lower it for faster reactions.
    # env: BARGE_IN_MIN_CHARS_NO_FACE
    barge_in_min_chars_no_face: int = 8
    # Long partials may trigger provisional duck regardless of camera. 0 disables.
    # env: BARGE_IN_LONG_CHARS
    barge_in_long_chars: int = 40
    # Safety timeout so a missing STT endpoint cannot leave playback ducked indefinitely.
    # env: BARGE_IN_CANDIDATE_DUCK_TIMEOUT_SEC
    barge_in_candidate_duck_timeout_sec: float = 8.0
    # Fuzzy self-echo guard for partials during TTS: a short partial whose kana/raw text is at least
    # this similar to recent AI speech (window-sliding ratio) never barges in. 0 disables.
    # env: BARGE_IN_ECHO_FUZZY_THRESHOLD / BARGE_IN_ECHO_FUZZY_MAX_CHARS
    barge_in_echo_fuzzy_threshold: float = 0.72
    barge_in_echo_fuzzy_max_chars: int = 24
    # Backchannel guard: a partial made only of short acknowledgements ("うんうん", "へぇそうなんだ",
    # "なるほどね") never stops TTS. False disables. env: BARGE_IN_IGNORE_BACKCHANNEL
    barge_in_ignore_backchannel: bool = True
    barge_in_backchannel_max_chars: int = 16
    # Listen-through guard: when the current input is only a backchannel ("うん", "なるほど") or the
    # turn resolves to "listen through", the model's <speak> is dropped before TTS and any queued
    # filler ack is discarded. Takes effect on the next app start. env: SKIP_BACKCHANNEL_TTS
    skip_backchannel_tts: bool = True
    # For this many seconds after TTS starts, suppress provisional ducking to avoid start-up echo.
    # 0 disables. env: BARGE_IN_GRACE_SEC
    barge_in_grace_sec: float = 1.5
    # Track per-clause TTS playback (done / playing / pending). After a barge-in or <stop_tts/>
    # the next Claude input gets a one-shot note of what was actually voiced vs. left unsaid.
    tts_progress_tracking_enabled: bool = True
    # Interruption notes older than this are dropped instead of being attached.
    tts_interruption_note_max_age_sec: float = 180.0
    # After a real interruption, if the next turn resolves to <silent/> (e.g. background audio),
    # resume the remaining unspoken part of the interrupted reply instead of losing it.
    # env: TTS_RESUME_AFTER_SILENT / TTS_RESUME_MAX_AGE_SEC
    tts_resume_after_silent: bool = True
    tts_resume_max_age_sec: float = 30.0

    # Claude Code models, dedicated workspace, persistent session & PC access
    claude_main_model: str = "sonnet"
    claude_sub_model: str = "opus"
    claude_workspace_dir: str = "~/.ambient-talk"
    work_dir: str = ""  # Optional default target project folder; empty = CLI cwd (or workspace_dir in library use)
    claude_session_id: str = ""  # Optional fixed UUID or session name; empty = auto-save in <workspace>/session.json
    claude_session_name: str = "ambient-talk"
    claude_autocompact_pct: int = 20  # Main session auto-compaction threshold (% of context window); 0 = Claude default
    # Notes vault (e.g. Obsidian). Empty = vault features disabled.
    obsidian_vault_dir: str = ""
    # 占星術ツール（tools/astrology.py）の既定の観測地点。既定は名古屋
    astrology_default_lat: float = 35.1815
    astrology_default_lon: float = 136.9066
    # Extra directories the background agent may access (comma separated). Empty = none.
    claude_add_dirs: str = ""
    permission_timeout_sec: float = 90.0
    # Duplicate-dispatch guard: a new <dispatch_task> whose goal overlaps (char-bigram Jaccard) at
    # least this much with a running / finished-but-unreported task started within the window is
    # skipped. threshold 0 disables. env: DISPATCH_DEDUP_THRESHOLD / DISPATCH_DEDUP_WINDOW_SEC
    dispatch_dedup_threshold: float = 0.6
    dispatch_dedup_window_sec: float = 900.0
    # Recently finished tasks shown to the main session so it does not re-request them.
    recent_tasks_window_sec: float = 900.0
    # 裏エージェント（サブエージェント）を起動する前に、何を・なぜ・何を変えるかを一言で
    # 話してオーナーに意図確認する。False = 確認せず即起動（旧挙動）。
    subagent_confirm_before_start: bool = False
    # True: 稼働中の ambient-talk 本体ファイル（src/ambient_talk/ 等）への直接編集時にツール承認を求める
    protect_self_source_edits: bool = False
    # 同様に、裏タスクを止める前にも確認する。False = 確認せず即停止（旧挙動）。
    subagent_confirm_before_stop: bool = False
    # 確認の返事を待つ秒数。過ぎたら「許可なし」として起動/停止しない（安全側）。
    subagent_confirm_timeout_sec: float = 20.0

    # Speech arbitration (background-task reports / permission prompts vs. normal replies).
    # During an active conversation (within `report_direct_after_dialogue_sec` of the last turn),
    # finished tasks are reported directly once the current exchange goes quiet. After a long
    # silence, a short offer ("◯◯のけん、おわったよ。いま話してもいい？") is spoken first.
    report_offer_enabled: bool = True
    # If the last user/AI turn was within this many seconds, report directly without offering.
    # 0 = always ask before reporting when report_offer_enabled is True.
    report_direct_after_dialogue_sec: float = 60.0
    # Required quiet time (no user speech / partials, no AI speech, no pending turn) before an offer.
    report_offer_silence_sec: float = 4.0
    # No answer within this many seconds -> treat as "later".
    report_offer_answer_timeout_sec: float = 25.0
    # After "later" / no answer, wait this long before offering the same report again.
    report_offer_retry_delay_sec: float = 60.0
    # Drop the report after it was offered this many times without consent (0 = never drop).
    report_offer_max_attempts: int = 3
    # Max characters of the task label spoken in the offer.
    report_offer_label_max_chars: int = 24
    # A clear spoken "いいよ/話して/おっけー" to a report offer is accepted even when the camera does
    # not see a moving mouth (camera = auxiliary signal only; reports are harmless narration).
    # Tool-permission approvals keep the strict camera check. env: REPORT_OFFER_TRUST_VOICE_ALLOW
    report_offer_trust_voice_allow: bool = True
    # After the owner approves a report, further reports within this many seconds are narrated
    # directly (still after the quiet stretch) without asking again. 0 disables.
    # env: REPORT_OFFER_APPROVAL_GRACE_SEC
    report_offer_approval_grace_sec: float = 600.0
    # Permission prompts wait for this much quiet before being spoken...
    permission_prompt_silence_sec: float = 1.0
    # ...but are spoken anyway after this many seconds (the background tool call is blocked).
    permission_prompt_max_wait_sec: float = 20.0

    # Main (conversational) session backend: "claude" (default) or "acp" (any ACP-compatible agent).
    # Default: deny every tool in the ACP main session; light questions are answered by the prompt
    # alone and hands-on work goes through dispatch. Opt in to a read-only tool overlay if needed.
    main_backend: str = "claude"
    acp_main_readonly_tools_enabled: bool = False  # env: ACP_MAIN_READONLY_TOOLS_ENABLED
    acp_main_command: str = ""  # empty = fall back to acp_command
    acp_main_model: str = ""  # empty = acp_model, then the agent's own default
    # Background-task backend: "claude" (default, Claude Code CLI) or "acp" (any Agent Client Protocol agent)
    sub_backend: str = "claude"
    acp_sub_command: str = ""  # empty = fall back to acp_command
    acp_command: str = "opencode acp"  # fallback ACP command (OpenCode gets a per-process ask-all overlay)
    acp_model: str = ""  # e.g. "opencode-go/deepseek-v4.1-flash"; empty = the agent's own default
    acp_force_ask: bool = True  # inject per-process config so every tool call asks the host (never edits global config)
    acp_trust_unverified_agent: bool = False  # allow ACP agents whose approval behaviour cannot be enforced
    acp_request_timeout_sec: float = 60.0

    # macOS native CoreAudio VoiceProcessingIO (hardware-assisted AEC; ignored on Linux)
    macos_aec_enabled: bool = True
    # Local perception & identity registries
    data_dir: str = "data"
    models_dir: str = "models"
    # Structured per-turn diagnostic trace (JSONL with size rotation)
    turn_trace_enabled: bool = True
    turn_trace_path: str = "logs/turns.jsonl"
    turn_trace_max_bytes: int = 5 * 1024 * 1024
    turn_trace_backups: int = 5
    face_match_threshold: float = 0.32
    asd_threshold: float = 0.0
    asd_hold_sec: float = 1.0
    asd_window_sec: float = 0.6
    mouth_delta_threshold: float = 0.06
    max_unpinned_identities: int = 50
    camera_index: int = 0
    camera_fps: float = 12.0
    camera_asd_enabled: bool = True


def load_settings() -> Settings:
    project_env = Path(__file__).resolve().parents[2] / ".env"
    if project_env.is_file():
        return Settings(_env_file=project_env)  # type: ignore[call-arg]
    return Settings()
