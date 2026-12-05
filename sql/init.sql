-- Ambient Talk initial schema (MySQL 8.4 + ngram FULLTEXT)
-- Note: faces deletion must NOT cascade-delete utterance_logs.
-- Note: speaker_label (S1, S2...) from Soniox is ephemeral and only consistent within a session_id.

CREATE TABLE IF NOT EXISTS faces (
    face_id VARCHAR(64) PRIMARY KEY,
    display_name VARCHAR(128) NULL,
    is_owner BOOLEAN NOT NULL DEFAULT FALSE,
    is_pinned BOOLEAN NOT NULL DEFAULT FALSE,
    embedding MEDIUMBLOB NOT NULL,
    first_seen_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    last_seen_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    INDEX idx_faces_lru (is_owner, is_pinned, last_seen_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS utterance_logs (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    timestamp DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    session_id VARCHAR(64) NOT NULL,
    raw_text TEXT NOT NULL,
    reading_kana TEXT NOT NULL,
    speaker_label VARCHAR(16) NULL,
    faces_snapshot JSON NULL,
    location VARCHAR(64) NOT NULL DEFAULT 'unknown',
    snr_db FLOAT NULL,
    jev_decision ENUM('RESPONDED', 'LOGGED_ONLY', 'IGNORED') NOT NULL,
    score_addressed FLOAT NULL,
    score_turn_complete FLOAT NULL,
    score_barge_in FLOAT NULL,
    score_meaningful_log FLOAT NULL,
    score_proactive FLOAT NULL,
    proactive_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    INDEX idx_utterance_ts (timestamp),
    INDEX idx_utterance_session_speaker (session_id, speaker_label, timestamp),
    INDEX idx_utterance_location (location, timestamp),
    INDEX idx_utterance_decision (jev_decision, timestamp),
    FULLTEXT INDEX ft_utterance_raw (raw_text) WITH PARSER ngram,
    FULLTEXT INDEX ft_utterance_kana (reading_kana) WITH PARSER ngram
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
