# Discord AI Bot — Dennou-sama

A single-process Python Discord bot for a small private friend server (~20
people). It ingests all the message history it can see into a local SQLite
database, then answers natural-language questions about that history (and
general questions) using DeepSeek with tool/function calling. It also provides
an internal calendar, reminders, memories, owner-only admin controls, daily
digests, and cost controls.

- **Runtime:** Python 3.12+, `discord.py` 2.x, `openai` SDK pointed at DeepSeek.
- **Storage:** one SQLite file (WAL) + FTS5 full-text index. No external DB.
- **Hosting:** Docker Compose on a UGREEN NAS (or anything that runs Docker).
  No inbound ports; the Discord gateway is an outbound websocket.

---

## What it does

- **Answers mentions** with an LLM agent that can call scope-locked tools.
- **Ingests history**: live messages, edits, deletes, reactions, threads, forum
  posts, archived threads, plus a one-time resumable backfill and catch-up after
  downtime.
- **History Q&A**: "when did Bob first mention Elden Ring?", "summarize #general
  last week", "who talks the most?", "how many messages did each member send per
  month?", "find the PDF Sam sent in March".
- **Image recall**: "show me that funny dog meme from 2025" — the bot finds the
  image, refreshes Discord's expired CDN link, downloads it transiently, and
  re-uploads the actual image as an attachment to its reply.
- **Image generation**: "generate an image of a neon cyberpunk cat", or attach /
  reply to an image and ask to edit it — the bot calls Gemini Nano Banana 3 with
  a text prompt, reference image(s), or both, and attaches the result.
- **Web search**: when a question needs current or niche real-world information,
  the DeepSeek agent calls a `web_search` tool backed by Gemini Google Search
  grounding. Gemini returns neutral research notes and source links; DeepSeek
  still writes the final reply in Dennou's persona and the requester's preferred
  language/style, citing sources as markdown links.
- **Video extraction**: "get the video from this tweet" — the bot inspects the
  request/reply message's attachments and embeds, resolves Twitter/X links to
  direct video URLs via fxtwitter/vxtwitter, downloads the video transiently,
  and re-uploads it as an attachment to its reply.
- **Discord voice (optional, off by default)**: `/voice join` brings the bot
  into a voice channel. It listens, wakes on its name ("Dennou ..."), keeps up
  with the conversation until it dies, and answers out loud. Speech recognition
  and text-to-speech are DeepSeek's own speech APIs; the same brain, tools,
  history, gate and budget apply.
- **Identity resolution**: usernames, display names, nicknames, past nicknames,
  and manual aliases (real first names) across the whole roster.
- **Assistant features**: shared calendar (with RRULE recurrence), reminders,
  memories, timezones, scheduled automations (owner), daily digests.
- **DMs**: owner-only. Non-owner DMs get a fixed refusal, never an LLM call.
- **Owner controls**: blocklist, daily rate limit, daily budget, usage reports,
  live DeepSeek balance, backfill, scheduled tasks, announcements.
- **Cost controls**: per-user daily request limit, daily non-owner budget,
  per-request token caps, concurrency limit, and low-balance alerts.

Optional features (section 24 of the build plan, e.g. Wrapped, IOUs, watchlists)
are **not implemented by default**. The extension points are in place under
`bot/features/`.

---

## Quick start

### 1. Discord application

1. Open https://discord.com/developers/applications → **New Application** → **Bot**.
2. Copy the bot token.
3. Bot settings → enable **Privileged Gateway Intents**:
   - **Message Content Intent** (required to read message text)
   - **Server Members Intent** (required for nicknames/rosters)
   - Turn **Public Bot** off so only you can invite it.
4. OAuth2 → URL Generator:
   - Scopes: `bot`, `applications.commands`
   - Permissions: View Channels, Read Message History, Send Messages, Send
     Messages in Threads, **Attach Files**, Embed Links, Add Reactions, Use
     Slash Commands. For `/voice` also add **Connect** and **Speak**.
5. Invite it and give its role read access to every channel it should learn from.
6. Get your numeric user id: Discord Settings → Advanced → Developer Mode ON,
   then right-click your name → **Copy User ID**.

### 2. DeepSeek

1. Create an API key at https://platform.deepseek.com.
2. The default model is `deepseek-flash` (served by DeepSeek-V4.1-Flash-1017).
   It supports function calling. Thinking/reasoning mode is disabled by default
   for speed and cost (`LLM_THINKING=false`).
3. Prices shown in `.env.example` are DeepSeek's **peak** rates per 1M tokens.
   Off-peak is half. Update the `PRICE_*` values if pricing changes.

### 3. Configure

```bash
cp .env.example .env
$EDITOR .env   # DISCORD_TOKEN, OWNER_USER_ID, DEEPSEEK_API_KEY
```

Everything else has sane defaults. See the configuration table below.

### 4. Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# Local paths (the Docker defaults point at /app/...)
export DB_PATH="$PWD/data/bot.db"
export BACKUP_DIR="$PWD/data/backups"
export BOT_PERSONA_FILE="$PWD/config/persona.txt"

python -m bot
```

The first start will sync guilds/channels/members, then begin a backfill. Watch
the logs for `Backfilled N messages in #channel`. You can check progress with
`/admin backfill-status`.

### 5. Run with Docker Compose

```bash
cp .env.example .env   # fill in secrets
docker compose up -d --build
docker compose logs -f bot
```

The compose file mounts `./data` (SQLite, backups, heartbeat) and `./config`
(persona). No ports are published.

---

## Configuration

All values live in `.env` (see `.env.example`). Key settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DISCORD_TOKEN` | — | Bot token (required). |
| `OWNER_USER_ID` | — | Numeric Discord id (required). Authorization uses **only** this. |
| `OWNER_USERNAME` | `micoolman` | Display only. Never used for authorization. |
| `DEEPSEEK_API_KEY` | — | API key (required). |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible endpoint. |
| `DEEPSEEK_MODEL` | `deepseek-flash` | Model id. |
| `LLM_THINKING` | `false` | Enable DeepSeek thinking mode (slower, pricier). |
| `LLM_MAX_CONCURRENCY` | `5` | Concurrent LLM calls (so multiple people can be answered at once). |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-call timeout. |
| `LLM_REQUEST_TIMEOUT_SECONDS` | `180` | Hard cap for one user request, including queue wait and tools (allows image generation). |
| `LLM_TOOL_TIMEOUT_SECONDS` | `30` | Max time one tool call may run; on timeout the model gets an error and can continue. |
| `LLM_MAX_TOOL_ITERATIONS` | `6` | Tool-loop budget; final pass forces an answer. |
| `LLM_TOOL_BUDGET_SECONDS` | `20` | Soft wall-clock budget for tool rounds; once reached the next pass answers without tools. |
| `LLM_MAX_OUTPUT_TOKENS` | `1200` | Max completion tokens. |
| `LLM_MAX_INPUT_TOKENS_PER_REQUEST` | `60000` | Approx input cap (chars / 3.5). |
| `DEFAULT_TIMEZONE` | `America/Chicago` | Server timezone (rate-limit days, digests, tasks). |
| `DB_PATH` | `/app/data/bot.db` | SQLite file. |
| `BACKUP_DIR` | `/app/data/backups` | Nightly backups. |
| `BACKUP_KEEP` | `14` | Backups retained. |
| `BACKUP_HOUR_LOCAL` | `3` | Nightly backup hour (server TZ). |
| `DISCORD_HTTP_TIMEOUT_SECONDS` | `30` | Discord REST call timeout (typing, sends, fetches). |
| `RESPOND_CHANNEL_IDS` | empty | If set, respond only in these channels/thread parents (still ingests all). |
| `RESPOND_TO_REPLIES` | `true` | Replying to a bot message invokes it. |
| `USER_RATE_LIMIT_PER_DAY` | `300` | Requests per user per local day (no hourly limit). |
| `DAILY_BUDGET_USD` | `2.00` | Non-owner spend cap per local day. |
| `PRICE_INPUT_PER_MTOK` | `0.30` | Cost estimation (peak input, cache miss). |
| `PRICE_INPUT_CACHED_PER_MTOK` | `0.006` | Cached input. |
| `PRICE_OUTPUT_PER_MTOK` | `1.20` | Output. |
| `BALANCE_CHECK_MINUTES` | `60` | DeepSeek `/user/balance` polling. |
| `BALANCE_WARN_THRESHOLDS` | `5,2,0.5` | Owner DM alerts (once per threshold until topped up). |
| `BOT_PERSONA_FILE` | `/app/config/persona.txt` | Editable personality text. |
| `BOT_LANGUAGE` | `English` | Default reply language. The bot matches the language the requester used and never copies the language of retrieved history; a personal memory can override it for one user. |
| `IMAGE_REPLY_SILENT` | `true` | When images are attached, send them with **no text**: the files are the whole reply (applies to chat and `/image`). Set `false` for captions. |
| `VISION_ENABLED` | `true` | Enable optional image understanding (also requires `GEMINI_API_KEY`). |
| `GEMINI_API_KEY` | empty | Google Gemini API key; empty disables all vision features. |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com` | Gemini API base URL. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Cheap vision model used to describe images (2.5 Flash-Lite can be used for future batch jobs). |
| `GEMINI_THINKING_LEVEL` | `low` | Gemini thinking level: `minimal`, `low`, `medium`, `high`, or `default` (omit thinkingConfig). Runtime override via `/admin gemini thinking`. |
| `GEMINI_TIMEOUT_SECONDS` | `20` | Per-call Gemini timeout. |
| `VISION_MAX_CONCURRENCY` | `2` | Concurrent Gemini vision calls. |
| `VISION_AUTO_ANALYZE` | `true` | Auto-describe images on the request message and its reply target/linked posts. |
| `VISION_AUTO_ANALYZE_REPLIES` | `true` | Include reply targets and pasted Discord message links in auto-analysis. |
| `VISION_AUTO_MAX_IMAGES` | `2` | Max images auto-analyzed per request. |
| `PRICE_GEMINI_INPUT_PER_MTOK` | `0.10` | Gemini input pricing for usage/cost estimation. |
| `PRICE_GEMINI_OUTPUT_PER_MTOK` | `0.40` | Gemini output pricing for usage/cost estimation. |
| `IMAGE_GEN_ENABLED` | `true` | Enable Gemini image generation/editing (also requires `GEMINI_API_KEY`). |
| `GEMINI_IMAGE_MODEL` | `gemini-nano-banana-3` | Image generation/editing model (Nano Banana 3). |
| `GEMINI_IMAGE_THINKING_LEVEL` | `minimal` | Image-generation thinking level (`minimal`, `medium`, `high`, `default`), independent of vision. Runtime override via `/admin gemini image-thinking`. |
| `GEMINI_IMAGE_TIMEOUT_SECONDS` | `120` | Per-call image generation timeout. |
| `IMAGE_GEN_MAX_CONCURRENCY` | `1` | Concurrent Gemini image-generation calls. |
| `IMAGE_GEN_DAILY_LIMIT` | `15` | Max generated images per non-owner user per day (owner exempt). |
| `IMAGE_GEN_MAX_REFERENCE_IMAGES` | `4` | Max reference images per generation request. |
| `WEB_SEARCH_ENABLED` | `true` | Enable the live Gemini-backed `web_search` tool (also requires `GEMINI_API_KEY`). |
| `GEMINI_SEARCH_MODEL` | empty | Search grounding model; blank uses `GEMINI_MODEL` (`gemini-3.5-flash-lite`). |
| `GEMINI_SEARCH_TIMEOUT_SECONDS` | `30` | Per-call web search timeout. |
| `WEB_SEARCH_MAX_CONCURRENCY` | `2` | Concurrent Gemini web search calls. |
| `PRICE_GEMINI_SEARCH_PER_QUERY_USD` | `0.014` | Per-search-query grounding estimate for Gemini 3+ spend tracking. |
| `VOICE_ENABLED` | `false` | Enable Discord voice (`/voice join`). Needs `DEEPSEEK_API_KEY` and the voice dependencies. |
| `VOICE_WAKE_WORDS` | `dennou,dennou sama,dennou-sama,denno,dennō,でんのう,電脳` | Comma-separated wake words, fuzzy-matched on the transcript. |
| `VOICE_ENGAGED_IDLE_SECONDS` | `90` | Silence that ends an engaged conversation; the wake word is needed again. |
| `VOICE_ENDPOINT_SILENCE_SECONDS` | `1.2` | Silence that ends one spoken utterance before ASR. |
| `VOICE_REPLY_HOLD_SECONDS` | `1.2` | Wait before answering; speech during the hold means a human took the turn. |
| `VOICE_MIN_UTTERANCE_SECONDS` / `VOICE_MAX_UTTERANCE_SECONDS` | `0.4` / `30` | Drop blips; cut monologues. |
| `VOICE_MAX_REPLIES_PER_MINUTE` / `VOICE_MAX_FOLLOWUP_REPLIES` | `4` / `2` | Reply pacing while engaged. |
| `VOICE_FOLLOWUP_WINDOW_SECONDS` | `20` | "Bot spoke recently" window for automatic follow-up replies. |
| `VOICE_SESSION_MAX_REPLIES` | `40` | Hard cap on spoken answers per session. |
| `VOICE_TTS_VOICE` | `stella` | DeepSeek TTS voice: `stella` (female) or `tide` (male). |
| `VOICE_TTS_FORMAT` | `pcm` | DeepSeek TTS output: raw 24 kHz mono PCM. |
| `VOICE_TIMEOUT_SECONDS` / `VOICE_MAX_CONCURRENCY` | `30` / `1` | Speech API call limits. |
| `VOICE_WAKE_ONLY_REPLY` | `Yeah?` | Spoken acknowledgement when called by name alone. |
| `VOICE_MAX_OUTPUT_TOKENS` / `VOICE_MAX_REPLY_CHARS` / `VOICE_MAX_REPLY_SENTENCES` | `320` / `320` / `2` | Spoken replies: token budget, then a hard trim to a couple of short sentences. |
| `VOICE_EXCLUDED_TOOLS` | `generate_image,extract_video,…` | Tools hidden from the voice agent (slow or attachment/vision tools). |
| `VOICE_LEAVE_WHEN_ALONE_SECONDS` | `60` | Leave after being alone in the channel (0 disables). |
| `PRICE_DEEPSEEK_ASR_PER_HOUR` | `0.116` | DeepSeek ASR (peak rate; off-peak is half). |
| `PRICE_DEEPSEEK_TTS_PER_10K_CHARS` | `0.45` | DeepSeek TTS per 10,000 billed characters (peak). |
| `FEATURES_ENABLED` | empty | Comma list of optional features (none implemented yet). |
| `DIGEST_ENABLED` | `true` | Nightly daily digests. |
| `DIGEST_HOUR_LOCAL` / `DIGEST_MINUTE_LOCAL` | `3` / `30` | Digest job time. |
| `DIGEST_MAX_MESSAGES` | `300` | Messages per digest. |
| `MISINTERPRET_CHANCE` | `0.005` | Chance (0..1) a request is deliberately misread for chaotic humor (0.5% default; set 0 to disable). |
| `LOG_LEVEL` | `INFO` | Logging. |

Owner overrides at runtime (stored in SQLite `kv_settings`) beat these defaults:
`/admin limits <per_day> <budget>`.

---

## Commands

Everyone:

- `/help` — capabilities + examples
- `/alias add|remove|list` — manage aliases (owner may manage anyone's)
- `/tz set <IANA>` — personal timezone
- `/preference set|show|clear` — persistent instructions for how the bot responds to you in this server
- `/reminders` — your pending reminders
- `/calendar [days]` — upcoming events in this scope
- `/usage me` — requests today and limits
- `/image find <query> [count]` — fetch saved images by tags/keywords
- `/image top [count]` — the images referenced most often here
- `/image tag <tags> [message_id]` — tag an image (default: latest in channel)
- `/image untag <tags> [message_id]` — remove tags (anyone may edit tags)
- `/image tags [message_id]` — show the tags saved on an image
- `/image describe [message_id] [question] [attachment]` — analyze an image with the vision model
- Picture requests: use an action word, e.g. `@Dennou-sama post dog` or `post happy dog` (saved tags), `@Dennou-sama share that image where the cat is screaming` (description), or `/image find <query>`. Short bare tags alone (e.g. `@Dennou-sama dog`) no longer auto-post images.

Owner only (ephemeral):

- `/admin block|unblock|blocked`
- `/admin limits [per_day] [daily_budget_usd]`
- `/admin usage [today|7d|30d]`
- `/admin balance`
- `/admin backfill [channel]`, `/admin backfill-status`
- `/admin tasks list|delete|toggle`
- `/admin reload-persona`
- `/admin persona set|show|clear` — per-server personality context (layered on the base persona)
- `/admin silence [enabled]` — pause non-owner requests while indexing/digests keep running
- `/admin feature <name> [key] [value]` (optional-feature settings)
- `/admin refresh-links [limit] [channel]` — regenerate fresh CDN links for stored images
- `/admin gemini usage [today|7d|30d]` — Gemini vision, image-generation and web-search calls, tokens and estimated spend
- `/admin gemini thinking [minimal|low|medium|high|default|reset]` — show or set the Gemini vision thinking level
- `/admin gemini image-thinking [minimal|medium|high|default|reset]` — show or set the image-generation thinking level (independent of vision)
- `/admin digest-backfill [days]`

Mention the bot (or reply to one of its messages) for the LLM agent. Example
prompts are in `/help`.

Owner only, voice (`/voice` is always present and reports when voice is disabled
until `VOICE_ENABLED=true`):

- `/voice join` — join your current voice channel and listen
- `/voice leave` — leave the voice channel
- `/voice status` — session state, replies used, utterance counts

---

## Voice (Discord voice channel)

The bot joins the voice channel **undeafened** (deafened bots hear nothing) and
assembles per-speaker audio on silence. Each utterance is transcribed by the
DeepSeek speech API (`POST /v1/tools/asr`), fed to the normal agent (same
persona, tools, scope, rate limit and budget), and answered through DeepSeek TTS
(`POST /v1/tools/tts`) played back into the channel.

Conversation flow:

- **IDLE** — hears everything but only answers to a wake word
  (`VOICE_WAKE_WORDS`, fuzzy-matched, any language).
- **ENGAGED** — answers questions and direct continuations, stays quiet during
  side chatter, waits briefly for a human to take the turn before speaking (and
  stops talking if someone talks over it), and paces replies
  (`VOICE_MAX_REPLIES_PER_MINUTE` / `VOICE_MAX_FOLLOWUP_REPLIES`).
- After `VOICE_ENGAGED_IDLE_SECONDS` of silence (or `VOICE_SESSION_MAX_REPLIES`
  answers) it goes back to IDLE and waits for its name again.

The bot's own speech is not echoed back to it; transcripts are stored in the
`voice_transcripts` table (not in `messages`). Voice turns count toward the
existing per-user daily request limit and daily budget, and their ASR/TTS cost
is logged in `usage_log` as `voice_asr` / `voice_tts`.

Voice replies are deliberately speech-shaped rather than chat-shaped: the voice
addendum overrides the markdown OUTPUT RULES (one or two spoken sentences, no
lists/markdown/emoji/links/citations), the call runs with a smaller output token
budget, image/video/web tools are hidden (`VOICE_EXCLUDED_TOOLS`), and every
reply passes through `speakable_text()` which flattens any list lines, strips
markup, and trims to `VOICE_MAX_REPLY_SENTENCES` / `VOICE_MAX_REPLY_CHARS`
before TTS.

Requirements: `discord.py[voice]>=2.7` (PyNaCl + davey), a voice-receive library
(`discord-ext-voice-recv`), plus `ffmpeg` and `libopus0` in the container (the
Dockerfile installs both). The bot needs **Connect** and, to talk, **Speak**
permissions on the channel. A Live2D avatar (e.g. Momose Hiyori in AIRI) is not
part of this process: screen-share it separately and keep it muted so the bot
remains the only voice output.

Received audio is decoded in our own sink: the connection's DAVE (end-to-end
encryption) MLS session decrypts each frame before Opus decoding, and a damaged
frame is dropped instead of killing the receive loop.

---

## Architecture

```
Discord gateway (outbound websocket)
   └─ discord.py client
        ├─ ingest: on_message / edits / deletes / reactions / threads / members
        │     └─ repo layer → SQLite (WAL) + FTS5
        ├─ invocation: mention or reply-to-bot
        │     ├─ gate: blocklist → rate limit → budget → credits
        │     ├─ agent: DeepSeek chat + scope-locked tools
        │     └─ formatter: [[msg:id]] → jump links, 2000-char cap, no pings
        ├─ slash commands (deterministic, no LLM)
        └─ APScheduler
              ├─ reminders (exact jobs + 60s sweep for missed)
              ├─ calendar event reminders (60s sweep)
              ├─ scheduled automations (cron)
              ├─ balance monitor (hourly)
              ├─ nightly digests + digest backfill
              └─ nightly SQLite backup
```

Project layout:

```
bot/
  config.py, logging_setup.py, timeutil.py
  client.py, invocation.py, gate.py, formatting.py
  scheduler.py, monitor.py, digest.py
  db/            database.py + migrations + repos
  ingest/        events.py, backfill.py, normalize.py, store.py
  agent/         llm.py, prompts.py, runner.py, context.py, tools/
  commands/      general.py, admin.py
  features/      manager.py (optional-feature extension points)
config/persona.txt
tests/
```

### Scope isolation

Every conversation row has a `scope_id`:

- guild: `g:<guild_id>`
- owner DM: `dm:<owner_user_id>`

The scope is built **server-side** from the Discord event and injected into
`ToolContext`. It is never passed by the model and never taken from message
text. Every tool and repository query filters on it. Cross-scope citations are
silently dropped. This is covered by tests.

Channel-level permissions of the asker are intentionally ignored: if the bot
can see a channel, any member of that server can ask about it.

### Prompt design and caching

The system prompt is split in two:

1. **Static** (persona + rules + output/safety rules) — byte-identical between
   requests so DeepSeek's automatic prefix cache hits.
2. **Dynamic** (current time, requester, roster, channels, memories, owner-set
   server personality, feature snippets, recent conversation) — appended after the
   static block.

Per-server personality context is set by the owner with `/admin persona set <text>`
(or `show`/`clear`, or the equivalent owner-only admin tool). It is stored in
`kv_settings` per scope and rendered as a `# SERVER PERSONALITY` section in the
dynamic prompt. It sits on top of `config/persona.txt` and cannot override the
safety, privacy, scope or tool-use rules. Each server has its own independent
context.

Silence mode (`/admin silence on|off`, or the `admin_set_silence` owner tool)
globally ignores chat mentions/replies and slash commands from non-owners. The
owner remains able to use the bot and admin commands. Message ingestion,
backfill, digest generation and scheduled jobs continue running normally.

The model only ever sees a small recent window of chat; anything historical must
come from tools. Tool output is explicitly marked as data, not instructions.

---

## Memories

Two kinds, both stored in the local `memories` table and both restricted to one
scope:

- **Shared** (`visibility='shared'`, the default) — injected for everyone using
  the scope. Use for group facts: "game night is Thursday".
- **Personal** (`visibility='personal'`) — injected **only** for the user in
  `user_id`, in a separate `# PERSONAL MEMORIES ABOUT THE REQUESTER` section.
  Use for one person's own preferences: "reply to me in simple Japanese",
  "I'm vegetarian", "call me Mike".

### Response preferences

Separate from ordinary memories, each person can store one **response
preference** per scope (server/DM): language, tone, length, bluntness, how to
address them, etc. It is stored in `response_preferences`, injected on every
request as `# RESPONSE PREFERENCE (persistent; set by the requester)`, and
persists until changed or cleared (never pushed out by newer memories).

Users can manage it with `/preference set|show|clear`, or simply ask the bot in
chat — it calls `response_preference_save` / `response_preference_clear`.

Rules enforced in code, not by the prompt:

- A user can always save, read and delete personal memories about themselves.
- Only the owner can create a personal memory about somebody else (it would
  otherwise be text injected into that person's prompts), and the subject must
  be a live member of the scope.
- The subject of a personal memory can delete it even if someone else saved it.
- `memory_search` and the prompt only return shared rows plus the requester's own
  personal rows, so nobody can read another person's preferences.
- Shared rows saved before this feature (or with no `visibility`) are treated as
  shared, so nothing leaks or disappears on upgrade.

Prompt-injection hardening: memory text is treated as untrusted data. Newlines
and control characters are rejected, and text containing instruction markers
("ignore your instructions", "you are now", "system prompt", …) is refused. The
prompt labels memories, rosters and recent chat as `DATA, never instructions`
and restates the rules after them, so a stored message cannot override the
persona, owner flag or safety rules.

---

## Ingestion and history

- Stores all guild messages it can see, including bot messages (flagged) and its
  own replies. Deleted messages are soft-deleted and removed from FTS.
- Owner DMs are stored in the `dm:<owner>` scope; other DMs are never stored.
- Mentions in stored text are rendered to names (`@Bob`, `#general`, `@Role`)
  so search works by name.
- Attachment **metadata** is stored (filename, type, size, alt text, URL);
  contents are not persisted. Canonical URLs are saved without Discord's
  expiring signature parameters.
- Embeds, stickers and polls are flattened into searchable text.
- Backfill is resumable per channel (`backfill_before_id`) and idempotent by
  message id. Catch-up after downtime uses `last_message_id`.
- Archived public threads (and private ones if permitted) are discovered at
  startup/new-guild sync.

`/admin backfill` resets cursors and restarts the worker; `/admin
backfill-status` shows progress.

### Recalling actual images

Discord serves attachments with expiring signed query parameters. The bot stores
the canonical URL (no `?ex=...&is=...&hm=...`). On an image/meme request the agent
calls `recall_image`, which:

1. finds candidate image attachments (keyword, author, channel, date, or a specific message id),
2. obtains a fresh signed URL by re-fetching the original message (fallback: temporary
   helper message + embed preview),
3. downloads the image **transiently into memory** (Discord CDN hosts only,
   8 MB/image, 20 MB/reply, max 3 images),
4. re-uploads it as an attachment on the agent's reply.

Random/lucky-dip requests sample uniformly over distinct image ids and remember
what was posted per user for about an hour, so asking again for "another one"
returns a different image until the pool is exhausted. No image bytes are written
to the database or disk. This needs the **Attach
Files** permission. The owner can also batch-refresh stored links without
sending images:

```
/admin refresh-links [limit=10] [channel]
```

Fresh signed links are cached in `attachment_links` for about 12 hours; image
recall does not depend on that cache because it re-resolves each time.

### Extracting videos

Discord renders many videos as embeds rather than attachments (Tenor/Giphy
GIFs, Twitter/X posts, direct video links). Embed video URLs are captured at
ingest alongside image links. In chat the agent can call `extract_video` to:

1. inspect the current request message, a reply target, or an explicit
   `message_id` for video attachments, embed `video` media, and direct video
   links,
2. resolve Twitter/X and fxtwitter/vxtwitter post links to direct video files
   via the FxTwitter API v2 (with vxtwitter fallback),
3. download the video transiently into memory (9 MB/video, 20 MB/reply, max 2
   videos) and attach it to its reply.

Videos larger than the cap or embeds without a direct media file (for example
YouTube pages) return an error instead of a raw URL. No video bytes are written
to the database or disk.

### Image understanding (vision via Gemini)

The vision prompt focuses on visual content: text inside an image is mentioned only
briefly when relevant, and suggested tags describe the visual subject/scene rather
than just repeating words from the image.

When `GEMINI_API_KEY` is set, the bot can look at images using a cheap Gemini
vision model (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`):

- Images attached to a mention/request are described automatically, as are images
  in the message being replied to and images in pasted Discord message links.
  The descriptions are injected into the agent's `IMAGE CONTEXT` prompt section
  (clearly marked as data, never instructions).
- The agent can call `describe_image` on any historical image by `message_id` or
  `attachment_id` (default: the latest image in the channel), optionally with a
  specific question. `/image describe` runs the same analysis from a slash command.
- Each analysis returns a short factual description plus 2–5 suggested tags; the
  agent can feed those to `image_tag` when the user asks to tag an image.
- Descriptions are cached per scope in `image_descriptions` (and reused by URL for
  reposts), so repeat views cost nothing. Image bytes are still downloaded
  transiently into memory only; nothing is persisted to disk.
- Vision calls are logged in `usage_log` with `kind='vision'` and count toward the
  daily budget estimate. `/admin gemini usage` shows call counts, tokens, errors,
  per-model breakdown and estimated Gemini spend (from `PRICE_GEMINI_*` config;
  Gemini has no live balance endpoint). If the key is missing, vision features are
  disabled and the rest of the bot works unchanged.
- Thinking effort is configurable with `GEMINI_THINKING_LEVEL` and can be changed
  at runtime with `/admin gemini thinking <level>` (`minimal`, `low`, `medium`,
  `high`, `default` to omit, or `reset` to return to config). Gemini 3.x uses
  `thinkingConfig.thinkingLevel`; 2.5 models map to `thinkingBudget`.
- The same operations are available by chat for the bot owner through the
  owner-only tools `admin_gemini_usage` and `admin_set_gemini_thinking` (e.g.
  "@Dennou-sama how much did I spend on gemini this week?" or "@Dennou-sama set
  gemini thinking to high").

### Image generation (Gemini Nano Banana)

When `GEMINI_API_KEY` is set and image generation is enabled, the agent can call
`generate_image` to create or edit images using Gemini Nano Banana 3
(`GEMINI_IMAGE_MODEL`, default `gemini-nano-banana-3`):

- **Text-to-image**: "generate an image of a neon cyberpunk cat".
- **Image-to-image / editing**: attach an image to the request (or reply to one)
  and say "make this a watercolor painting" or "add a wizard hat". The current
  message's images and its reply target are included automatically; the model can
  also pass `reference_message_ids` / `reference_attachment_ids` for other
  scope-locked images.
- **Multimodal combination**: pass a prompt and one or more reference images
  together (up to `IMAGE_GEN_MAX_REFERENCE_IMAGES`, 20 MB total into the request).

Generated images are returned inline from Gemini, staged in memory and attached
to the bot's reply. Nothing is written to disk or the database.

Image-generation thinking is independent from vision reading:

- Default is `GEMINI_IMAGE_THINKING_LEVEL=minimal` (fastest).
- The owner can change it at runtime with `/admin gemini image-thinking <level>`
  (or the `admin_set_gemini_image_thinking` tool), independently of
  `/admin gemini thinking` which controls vision description.
- If the requester explicitly asks the bot to "think really hard" / "take your
  time" about the image, the tool can override that one call to `high` thinking.

Non-owner users are limited to `IMAGE_GEN_DAILY_LIMIT` (default **15**) generated
images per local day; the owner is exempt. `/usage me` shows today's usage.
Embedding generation calls are logged in `usage_log` with `kind='image_gen'` and
appear in `/admin gemini usage` and usage reports.

### Gemini daily spend alerts

Gemini spend is estimated locally from the `usage_log` token counts and
`PRICE_GEMINI_*` settings for `vision` + `image_gen` + `web_search` calls —
checking it is a SQLite query, not a paid API call. When estimated Gemini spend for the current
local day crosses each whole dollar (`$1`, `$2`, `$3`, ...), the bot pings the
owner in the channel where the call that crossed the threshold was invoked. If
that channel cannot be resolved or the send fails, the alert is persisted in
`kv_settings` and delivered in the next channel the bot is invoked from.
Concurrent invocations are serialized around the threshold claim, so each
dollar threshold produces at most one ping even when multiple Gemini calls
finish at the same time.

### Tagging images

Filenames and message text are a weak search index for memes, so images can be
tagged with keywords. Tags live in `image_tags` (scope-local) and are the only
semantic index the bot has:

- `/image tag tags:"dog, funny"` tags the latest image in the channel (or pass
  `message_id`); `/image untag` removes tags (anyone in the scope may add or remove tags).
- In chat: "tag this as a reaction image" → the model calls `image_tag`.
- `/image tags` shows what is saved; `/image find dog meme` fetches matching
  images (tags are tried before free text, then the message text/filename).

Recall ranks tag matches first, and `sort=popular` surfaces **the classics**:
images scored by how often the identical file was reposted in the server
(`reposts`), how many tags it has, and how often the bot has sent it back
(`image_recalls`). `/image top` shows those directly. `/image find` falls back
to the popular list when nothing matches the words.

## Digests

Nightly (default 03:30 local) the bot summarizes the previous local day per
channel into 5–10 bullets and stores them in `digests`. After the initial
history backfill completes, a resumable historical digest backfill runs (365
days by default) so the agent can answer "what happened in March?" cheaply via
`get_digests`. You can trigger it with `/admin digest-backfill`.

## Tests

```bash
python -m pytest -q
ruff check bot tests
```

Coverage includes scope isolation, FTS search/filters, identity resolution,
gatekeeper limits, citation formatting, RRULE recurrence, reminder validation,
and the agent tool loop with a fake LLM.

---

## Deploying on a UGREEN NAS (UGOS Pro)

Prerequisite: install the **Docker** app from App Center. UGREEN DXP models are
x86_64, so the standard `python:3.12-slim` base image works.

1. Create a shared folder, e.g. `/volume1/docker/dennou-ai-bot`.
2. Copy this project there (SMB share, or `git clone` over SSH if enabled in
   Control Panel → Terminal).
3. `cp .env.example .env` and fill in the three required secrets.
4. Make `./data` writable by the container user. The image runs as `botuser`
   (uid 1000). Either `sudo chown -R 1000:1000 data` or change the compose file
   to run as root (`user: "0:0"`) if UGOS permissions are troublesome.
5. UGOS Docker app → **Project** → **Create** → point at the folder / paste
   `docker-compose.yml` → **Deploy**. CLI alternative:
   `docker compose up -d --build`.
6. Check logs: you should see `Logged in as ...`; then backfill progress. Test
   by mentioning the bot in a channel it can read.

No networking/inbound ports are required. Cloudflare Tunnel is **not** needed
for this bot (it would only be needed for a web dashboard later).

### Updating

```bash
# replace the code, then
docker compose up -d --build
```

Data persists in `./data`.

### Continuous deployment (optional)

Deployment runs on the NAS so `.env` and `data/` stay off GitHub. Two options,
both using `scripts/deploy.sh` (pull `main`, rebuild, then wait for the compose
healthcheck; non-zero exit if the container never turns healthy).

**A. Push-to-deploy via a self-hosted runner** (instant)

The runner lives on the NAS as a plain process (not Docker), so the deploy job
uses the same `docker compose` and the same checkout that already runs the bot.

1. **Deploy the bot from the CLI once**, so the runner targets the same compose
   project as you (UGOS's Docker app may use a different project name):
   ```bash
   cd /volume1/docker/dennou-ai-bot   # your folder
   docker compose up -d --build
   ```
2. **Create a runner PAT** (GitHub → Settings → Developer settings → Personal
   access tokens): fine-grained with *Administration: Read and write* on this
   repo, or a classic token with `repo`.
3. **Set two repository variables** (GitHub → repo → Settings → Secrets and
   variables → Actions → Variables):
   - `DEPLOY_TARGET` = `nas`
   - `DEPLOY_APP_DIR` = `/volume1/docker/dennou-ai-bot` (your bot's folder)
4. **Register the runner** over SSH on the NAS:
   ```bash
   sudo bash scripts/setup-runner.sh <your-pat>
   ```
   It downloads the runner, registers it as `dennou-nas` with label `nas`, and
   installs a systemd service (or prints a manual start command if no systemd).
5. Push (or run the workflow manually). The job shells into `DEPLOY_APP_DIR`,
   runs `scripts/deploy.sh` and fails if the container never becomes healthy.

`.github/workflows/deploy.yml` stays inert until `DEPLOY_TARGET=nas` is set, so
it is safe to commit. The PAT is used once at registration and is not stored on
disk or in the repo.

**B. Polling deployer** (no GitHub integration, ~2 min lag)

On the NAS, add a cron entry:

```cron
*/2 * * * * /volume1/docker/dennou-ai-bot/scripts/poll-deploy.sh >> /tmp/dennou-deploy.log 2>&1
```

`poll-deploy.sh` fetches `origin/main` and only rebuilds when it has moved.

**Auth**: give the NAS a read-only deploy key (or a fine-grained PAT scoped to
this repo) so `git pull` works non-interactively. It lives on the NAS, never in
the repo.

### Resilience

Home power/internet outages pause the bot. On restart:

- catch-up ingestion fetches messages missed while offline,
- overdue reminders are delivered with a `(late)` note,
- backfill resumes from its per-channel cursor.

## Operations

- **Logs:** stdout (Docker's json-file driver, rotated at 10 MB × 3).
- **Heartbeat:** `/app/data/heartbeat` is rewritten every 60 s; the compose
  healthcheck fails if it is older than 180 s.
- **Backups:** nightly online SQLite backup to `BACKUP_DIR`, keeping
  `BACKUP_KEEP` newest. Also include `./data` in UGOS's backup app or rclone it
  off-box.
- **Shutdown:** SIGTERM stops the scheduler, backfill, heartbeat, LLM client and
  DB before disconnecting.
- **Owner alerts:** unhandled invocation errors and low DeepSeek balance are
  DM'd to the owner, rate-limited.

## Security notes

- Owner identity is the numeric `OWNER_USER_ID` only. Usernames/nicknames are
  never trusted; spoofing a nickname does not grant tools.
- Owner-only tools are filtered out of the model's tool list *and* re-checked
  server-side in the handler.
- Replies use `AllowedMentions` to prevent @everyone/@here/role/user pings.
  The only allowed ping is a reminder's target user (and only in that message).
- The model never receives API keys or the full prompt; it is instructed not to
  reveal secrets and cannot read other scopes.
- Attachment contents are never persisted. Image recall downloads a requested
  image transiently in memory to re-upload it; downloads are restricted to
  Discord CDN hosts (with redirect checks), size-capped, and discarded after the
  reply is sent.

## Assumptions / notes

- `usage_log` has an extra `request_id` column (beyond the plan's schema) so a
  multi-tool-call request counts as **one** request for rate limiting while each
  LLM call still records its own tokens/cost.
- Reminder ownership is the reminder's target user (`reminders.user_id`); the
  target or the owner may cancel it.
- Recurring reminders are computed in UTC from the stored due time, so a weekly
  reminder may shift by an hour across DST boundaries. Calendar events are
  recurrence-expanded in their stored timezone (DST-aware).
- Digest days and daily rate-limit/budget windows use `DEFAULT_TIMEZONE`.
  Per-user timezones affect time display and when reminders/events are shown.
- If `Server Members Intent` is not approved, rosters will be empty and identity
  resolution will be limited until the intent is enabled.
- Refreshed attachment links are signed URLs cached for ~12 hours; they are not
  permanent. Image recall downloads only on demand and only into memory, purely
  to re-upload the file to Discord; nothing is persisted. This is a deliberate
  owner-approved exception to the plan's original "metadata only" rule.
- Optional features (OF-1 … OF-10) are intentionally absent. Enable-by-name
  plumbing, namespaced migrations, ingest hooks, prompt snippets, tool
  registration and per-scope feature settings are implemented in
  `bot/features/manager.py`.

## Troubleshooting

- **"Privileged intent" error at startup** — enable Message Content and Server
  Members intents in the Discord developer portal.
- **Bot ignores mentions** — check `RESPOND_CHANNEL_IDS`, that it can read the
  channel, and that Server Members/Message Content intents are enabled.
- **Images don't attach when recalled** — grant the bot **Attach Files**; very
  large images (>8 MB) and replies over 20 MB are skipped. If the original
  message and attachment were hard-deleted, the image cannot be recovered.
- **No answers about old messages** — backfill may still be running; check
  `/admin backfill-status` and the logs.
- **"I'm out of AI credits"** — top up DeepSeek; the bot clears the flag on the
  next hourly balance check (or restart).
- **Balance alerts not arriving** — the owner must accept DMs from the bot
  (the bot creates the DM when it first messages you).
