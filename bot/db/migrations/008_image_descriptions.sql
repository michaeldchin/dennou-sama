-- Cached vision-model descriptions of image attachments.
--
-- Descriptions are scope-local and keyed by attachment id, with a URL index so
-- reposts of the same file reuse an existing description instead of paying for a
-- second Gemini call. ``tags`` is a JSON array of suggested keywords.

CREATE TABLE IF NOT EXISTS image_descriptions (
    scope_id TEXT NOT NULL,
    attachment_id INTEGER NOT NULL,
    url TEXT,
    description TEXT NOT NULL,
    tags TEXT,
    model TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (scope_id, attachment_id)
);

CREATE INDEX IF NOT EXISTS idx_image_descriptions_url
    ON image_descriptions(scope_id, url);
