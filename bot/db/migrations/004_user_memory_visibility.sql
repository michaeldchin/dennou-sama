-- Per-user memories alongside the existing shared scope memories.
--
-- visibility:
--   'shared'   -> injected for everyone using this scope (previous behaviour,
--                 and therefore the default for rows that already exist)
--   'personal' -> injected only for the user in user_id, so a person's own
--                 preferences ("reply to me in simple Japanese") do not leak
--                 into other people's requests.
--
-- user_id keeps its old meaning: the person the memory is about.

ALTER TABLE memories ADD COLUMN visibility TEXT NOT NULL DEFAULT 'shared';

CREATE INDEX IF NOT EXISTS idx_memories_scope_visibility
    ON memories(scope_id, visibility, user_id);
