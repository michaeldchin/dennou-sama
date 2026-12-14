-- Total reactions per message, kept in sync so "popular" look-backs are cheap.
-- Backfilled from message_reactions for rows ingested before this migration.
ALTER TABLE messages ADD COLUMN reaction_count INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_messages_scope_reactions
    ON messages(scope_id, reaction_count);

UPDATE messages SET reaction_count = (
    SELECT COALESCE(SUM(r.count), 0)
    FROM message_reactions r
    WHERE r.message_id = messages.id
);
