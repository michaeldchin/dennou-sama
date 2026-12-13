"""Normalize Discord messages into storage/search-friendly rows.

Mentions are rendered to names so the text is searchable ("when did Bob say X"),
while ids are kept for anything that needs them.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import discord

USER_MENTION_RE = re.compile(r"<@!?(\d+)>")
CHANNEL_MENTION_RE = re.compile(r"<#(\d+)>")
ROLE_MENTION_RE = re.compile(r"<@&(\d+)>")


def strip_url_query(url: str | None) -> str | None:
    """Remove a URL query string, keeping scheme/netloc/path/fragment.

    Discord CDN attachment URLs carry expiring signature parameters
    (``?ex=...&is=...&hm=...``); storing them is noisy and the signature is
    useless later, so we persist the canonical URL instead.
    """
    if not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if not parts.query:
        return url
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", parts.fragment))


def display_name(user: Any, guild: discord.Guild | None = None) -> str:
    """Best display name for a user in a guild (nickname > global > username)."""
    if guild is not None:
        member = guild.get_member(user.id)
        if member is not None and member.nick:
            return member.nick
    return getattr(user, "global_name", None) or getattr(user, "display_name", None) or getattr(
        user, "name", None
    ) or str(user.id)


def render_mentions(content: str, message: discord.Message | None = None) -> str:
    """Replace <@id>, <#id> and <@&id> with human-readable names."""
    if not content:
        return ""
    guild = getattr(message, "guild", None)
    cached_mentions: dict[str, str] = {}
    if message is not None:
        for user in message.mentions:
            cached_mentions[str(user.id)] = display_name(user, guild)

    def user_sub(match: re.Match[str]) -> str:
        user_id = match.group(1)
        name = cached_mentions.get(user_id)
        if name:
            return f"@{name}"
        if guild is not None:
            member = guild.get_member(int(user_id))
            if member is not None:
                return f"@{display_name(member, guild)}"
        return f"@user:{user_id}"

    def channel_sub(match: re.Match[str]) -> str:
        channel_id = int(match.group(1))
        channel = guild.get_channel(channel_id) if guild is not None else None
        if channel is not None and getattr(channel, "name", None):
            return f"#{channel.name}"
        return f"#channel:{channel_id}"

    def role_sub(match: re.Match[str]) -> str:
        role_id = int(match.group(1))
        role = guild.get_role(role_id) if guild is not None else None
        if role is not None:
            return f"@{role.name}"
        return f"@role:{role_id}"

    content = USER_MENTION_RE.sub(user_sub, content)
    content = CHANNEL_MENTION_RE.sub(channel_sub, content)
    content = ROLE_MENTION_RE.sub(role_sub, content)
    return content


def collect_embed_text(embeds: list[Any]) -> str:
    parts: list[str] = []
    for embed in embeds:
        for value in (embed.title, embed.description, embed.url):
            if value:
                parts.append(str(value))
        for field in getattr(embed, "fields", []) or []:
            name = getattr(field, "name", None)
            value = getattr(field, "value", None)
            if name:
                parts.append(f"{name}: {value or ''}")
    return "\n".join(parts)


def collect_sticker_names(stickers: list[Any]) -> str | None:
    names = [getattr(s, "name", None) for s in stickers or []]
    names = [n for n in names if n]
    return ", ".join(names) if names else None


def collect_poll_text(poll: Any) -> str | None:
    """Flatten a poll question/answers into text (discord.py 2.4+)."""
    if poll is None:
        return None
    question = getattr(poll, "question", None)
    answers = getattr(poll, "answers", None) or []
    texts = [getattr(a, "text", None) for a in answers]
    texts = [t for t in texts if t]
    if not question and not texts:
        return None
    if not texts:
        return f"Poll: {question}"
    return f"Poll: {question} -- " + " | ".join(texts)


def attachment_rows(message: discord.Message, scope_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for att in message.attachments:
        rows.append(
            {
                "id": att.id,
                "message_id": message.id,
                "scope_id": scope_id,
                "filename": att.filename,
                "content_type": att.content_type,
                "size_bytes": att.size,
                "width": getattr(att, "width", None),
                "height": getattr(att, "height", None),
                "description": getattr(att, "description", None),
                "url": strip_url_query(att.url),
            }
        )
    return rows


def build_attachment_fts_text(attachments: list[dict[str, Any]], extra_text: str | None) -> str:
    parts: list[str] = []
    for att in attachments:
        bits = [att.get("filename") or ""]
        meta = ", ".join(
            str(v)
            for v in (att.get("content_type"), att.get("size_bytes"))
            if v is not None
        )
        line = f"[attachment: {bits[0]}{f' ({meta})' if meta else ''}]"
        if att.get("description"):
            line += f" {att['description']}"
        parts.append(line)
    if extra_text:
        parts.append(extra_text)
    return "\n".join(parts)


def reaction_counts(message: discord.Message) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reaction in message.reactions:
        emoji = reaction.emoji
        key = str(emoji) if not isinstance(emoji, discord.Emoji) else f"<:{emoji.name}:{emoji.id}>"
        counts[key] = int(reaction.count)
    return counts


def build_author_names(message: discord.Message, aliases: list[str] | None = None) -> str:
    author = message.author
    names = [
        display_name(author, getattr(message, "guild", None)),
        getattr(author, "name", None),
        getattr(author, "global_name", None),
    ]
    if aliases:
        names.extend(aliases)
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(str(name))
    return " ".join(out)


def message_content(message: discord.Message) -> str:
    content = getattr(message, "content", "") or ""
    system_content = getattr(message, "system_content", None)
    if not content and system_content:
        content = system_content
    return content
