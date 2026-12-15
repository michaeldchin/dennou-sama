-- Persistent per-user response preferences, scoped to one server/DM.
--
-- One row per (scope_id, user_id) stores how that person wants the bot to
-- respond to them (language, tone, length, formality, bluntness, etc.). The row
-- is injected on every request until the person changes or clears it.

CREATE TABLE IF NOT EXISTS response_preferences (
    scope_id TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    preference TEXT NOT NULL,
    updated_by INTEGER,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (scope_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_response_preferences_scope
    ON response_preferences(scope_id);
