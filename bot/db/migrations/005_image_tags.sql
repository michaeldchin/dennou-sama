-- Searchable tags for image attachments, plus recall counters.
--
-- The bot has no vision, so tags are the only way to make an image findable by
-- meaning rather than by filename. Tags are scope-local and collaborative:
-- any member of the scope may add one; only its author (or the owner) may
-- remove it.

CREATE TABLE IF NOT EXISTS image_tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    attachment_id INTEGER NOT NULL,
    tag TEXT NOT NULL COLLATE NOCASE,
    created_by INTEGER,
    created_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_image_tags_unique
    ON image_tags(scope_id, attachment_id, tag);
CREATE INDEX IF NOT EXISTS idx_image_tags_tag ON image_tags(scope_id, tag);
CREATE INDEX IF NOT EXISTS idx_image_tags_attachment
    ON image_tags(attachment_id);

-- How often the bot has sent an image back. Used (together with repost counts)
-- to rank "the classics" people keep asking for.
CREATE TABLE IF NOT EXISTS image_recalls (
    scope_id TEXT NOT NULL,
    attachment_id INTEGER NOT NULL,
    recalls INTEGER NOT NULL DEFAULT 0,
    last_recalled_at TEXT,
    PRIMARY KEY (scope_id, attachment_id)
);
