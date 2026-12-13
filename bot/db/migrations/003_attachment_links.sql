-- Cached freshly-signed Discord CDN URLs for attachments.
-- Kept in its own table so re-crawling/re-upserting a message never discards
-- a refreshed link. Signed URLs expire (typically ~24h); the refresh service
-- re-generates them on demand.
CREATE TABLE IF NOT EXISTS attachment_links (
    attachment_id INTEGER PRIMARY KEY,
    fresh_url TEXT NOT NULL,
    refreshed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attachment_links_refreshed
    ON attachment_links(refreshed_at);
