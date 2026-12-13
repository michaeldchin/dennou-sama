-- Initial schema for the Discord AI bot.
-- All timestamps are ISO-8601 UTC text. Discord snowflakes are INTEGER.

CREATE TABLE IF NOT EXISTS guilds (
    id INTEGER PRIMARY KEY,
    name TEXT,
    joined_at TEXT
);

CREATE TABLE IF NOT EXISTS channels (
    id INTEGER PRIMARY KEY,
    scope_id TEXT NOT NULL,
    guild_id INTEGER,
    parent_id INTEGER,
    name TEXT,
    type TEXT,
    is_archived INTEGER NOT NULL DEFAULT 0,
    backfill_before_id INTEGER,
    backfill_complete INTEGER NOT NULL DEFAULT 0,
    last_message_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_channels_scope ON channels(scope_id);
CREATE INDEX IF NOT EXISTS idx_channels_guild ON channels(guild_id);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT,
    global_name TEXT,
    is_bot INTEGER NOT NULL DEFAULT 0,
    first_seen TEXT,
    last_seen TEXT
);

CREATE TABLE IF NOT EXISTS members (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    nickname TEXT,
    joined_at TEXT,
    left_at TEXT,
    PRIMARY KEY (guild_id, user_id)
);

CREATE TABLE IF NOT EXISTS aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    alias TEXT NOT NULL COLLATE NOCASE,
    source TEXT NOT NULL,
    first_seen TEXT,
    last_seen TEXT,
    UNIQUE(scope_id, user_id, alias)
);
CREATE INDEX IF NOT EXISTS idx_aliases_scope_alias ON aliases(scope_id, alias);
CREATE INDEX IF NOT EXISTS idx_aliases_scope_user ON aliases(scope_id, user_id);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    scope_id TEXT NOT NULL,
    guild_id INTEGER,
    channel_id INTEGER NOT NULL,
    author_id INTEGER NOT NULL,
    author_display TEXT,
    content TEXT,
    created_at TEXT NOT NULL,
    edited_at TEXT,
    deleted INTEGER NOT NULL DEFAULT 0,
    reply_to_id INTEGER,
    is_bot INTEGER NOT NULL DEFAULT 0,
    is_bot_self INTEGER NOT NULL DEFAULT 0,
    attachment_count INTEGER NOT NULL DEFAULT 0,
    embed_text TEXT,
    sticker_names TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_scope_channel_time
    ON messages(scope_id, channel_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_scope_author_time
    ON messages(scope_id, author_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_scope_time ON messages(scope_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_channel_time ON messages(channel_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_reply ON messages(reply_to_id);

CREATE TABLE IF NOT EXISTS attachments (
    id INTEGER PRIMARY KEY,
    message_id INTEGER NOT NULL,
    scope_id TEXT NOT NULL,
    filename TEXT,
    content_type TEXT,
    size_bytes INTEGER,
    width INTEGER,
    height INTEGER,
    description TEXT,
    url TEXT
);
CREATE INDEX IF NOT EXISTS idx_attachments_message ON attachments(message_id);
CREATE INDEX IF NOT EXISTS idx_attachments_scope ON attachments(scope_id);

CREATE TABLE IF NOT EXISTS message_reactions (
    message_id INTEGER NOT NULL,
    scope_id TEXT NOT NULL,
    emoji TEXT NOT NULL,
    count INTEGER NOT NULL,
    PRIMARY KEY (message_id, emoji)
);
CREATE INDEX IF NOT EXISTS idx_reactions_scope ON message_reactions(scope_id);

-- FTS5 index; rowid == messages.id. Maintained by application code.
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    author_names,
    channel_name,
    attachment_text,
    tokenize = 'porter unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS user_settings (
    user_id INTEGER PRIMARY KEY,
    timezone TEXT
);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    user_id INTEGER,
    text TEXT NOT NULL,
    created_by INTEGER,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope_id);

CREATE TABLE IF NOT EXISTS calendar_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT,
    location TEXT,
    start_at TEXT NOT NULL,
    end_at TEXT,
    all_day INTEGER NOT NULL DEFAULT 0,
    timezone TEXT NOT NULL,
    rrule TEXT,
    remind_minutes_before INTEGER,
    notify_channel_id INTEGER,
    attendees TEXT,
    created_by INTEGER,
    created_at TEXT,
    cancelled INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_scope_start ON calendar_events(scope_id, start_at);

CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    due_at TEXT NOT NULL,
    rrule TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT,
    source_message_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_reminders_scope_status ON reminders(scope_id, status, due_at);
CREATE INDEX IF NOT EXISTS idx_reminders_user ON reminders(user_id, status);

CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    name TEXT,
    cron TEXT NOT NULL,
    timezone TEXT NOT NULL,
    action TEXT NOT NULL,
    payload TEXT NOT NULL,
    channel_id INTEGER NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_run_at TEXT,
    created_by INTEGER
);

CREATE TABLE IF NOT EXISTS digests (
    scope_id TEXT NOT NULL,
    channel_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    summary TEXT,
    message_count INTEGER,
    generated_at TEXT,
    PRIMARY KEY (scope_id, channel_id, day)
);

CREATE TABLE IF NOT EXISTS blocklist (
    user_id INTEGER PRIMARY KEY,
    reason TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS usage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    scope_id TEXT,
    user_id INTEGER,
    kind TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    cached_tokens INTEGER,
    completion_tokens INTEGER,
    est_cost_usd REAL,
    tool_calls INTEGER,
    latency_ms INTEGER,
    error TEXT,
    request_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_log(ts);
CREATE INDEX IF NOT EXISTS idx_usage_user_ts ON usage_log(user_id, ts);
CREATE INDEX IF NOT EXISTS idx_usage_kind_ts ON usage_log(kind, ts);

CREATE TABLE IF NOT EXISTS kv_settings (
    key TEXT PRIMARY KEY,
    value TEXT
);
