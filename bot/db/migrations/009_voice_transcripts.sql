-- Voice-channel transcripts (speech recognition output).
-- Voice utterances have no Discord message id, so they live in their own table
-- rather than in `messages`; history tools can opt in to searching them later.
CREATE TABLE IF NOT EXISTS voice_transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    channel_id INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    speaker_id INTEGER NOT NULL,
    speaker_display TEXT,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    replied INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_voice_transcripts_scope_time
    ON voice_transcripts(scope_id, created_at);
CREATE INDEX IF NOT EXISTS idx_voice_transcripts_session
    ON voice_transcripts(session_id);
