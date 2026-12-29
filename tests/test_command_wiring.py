"""Slash-command wiring regression tests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest


class _Response:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send_message(self, content: str, **_kwargs) -> None:
        self.messages.append(content)

    def is_done(self) -> bool:
        return True


@pytest.mark.asyncio
async def test_global_interaction_check_is_installed(settings, tmp_path):
    from bot.client import BotApp

    app = BotApp(settings.model_copy(update={"DB_PATH": str(tmp_path / "wire.db")}))
    await app.setup_hook()
    try:
        # Must be a plain function, not an un-awaited coroutine (regression).
        assert not asyncio.iscoroutine(app.tree.interaction_check)

        dm_response = _Response()
        dm_user = SimpleNamespace(guild_id=None, user=SimpleNamespace(id=2), response=dm_response)
        assert await app.tree.interaction_check(dm_user) is False
        assert dm_response.messages

        owner_response = _Response()
        owner = SimpleNamespace(guild_id=None, user=SimpleNamespace(id=1), response=owner_response)
        assert await app.tree.interaction_check(owner) is True

        guild_response = _Response()
        guild = SimpleNamespace(guild_id=100, user=SimpleNamespace(id=2), response=guild_response)
        assert await app.tree.interaction_check(guild) is True
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_mentions_are_not_parsed_as_prefix_commands(settings, tmp_path):
    from bot.client import BotApp

    app = BotApp(settings.model_copy(update={"DB_PATH": str(tmp_path / "prefix.db")}))
    try:
        # A bot mention followed by natural language must not be treated as a
        # prefix command (which would raise CommandNotFound).
        assert await app.get_prefix(SimpleNamespace(content="<@1> who is this?")) == []
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_global_interaction_check_honors_silence_mode(settings, tmp_path):
    from bot.client import BotApp
    from bot.db import repo_settings

    app = BotApp(settings.model_copy(update={"DB_PATH": str(tmp_path / "silence.db")}))
    await app.setup_hook()
    try:
        async with app.db.atomic() as tx:
            await repo_settings.set_silenced(tx, True)

        response = _Response()
        interaction = SimpleNamespace(
            guild_id=100, user=SimpleNamespace(id=2), response=response
        )
        assert await app.tree.interaction_check(interaction) is False
        assert response.messages

        owner_response = _Response()
        owner = SimpleNamespace(
            guild_id=100, user=SimpleNamespace(id=1), response=owner_response
        )
        assert await app.tree.interaction_check(owner) is True
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_interactive_gate_tracks_active_chats(settings, tmp_path):
    from bot.client import BotApp

    app = BotApp(settings.model_copy(update={"DB_PATH": str(tmp_path / "gate.db")}))
    try:
        assert app._interactive_idle.is_set()
        app.begin_interactive()
        assert not app._interactive_idle.is_set()
        waiter = asyncio.create_task(app.wait_for_interactive_idle())
        await asyncio.sleep(0)
        assert not waiter.done()
        app.end_interactive()
        await waiter
        assert app._interactive_idle.is_set()
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_refresh_links_command_registered(settings, tmp_path):
    from bot.client import BotApp

    app = BotApp(settings.model_copy(update={"DB_PATH": str(tmp_path / "cmds.db")}))
    await app.setup_hook()
    try:
        admin = app.tree.get_command("admin")
        assert admin is not None
        assert any(command.name == "refresh-links" for command in admin.commands)
        assert any(command.name == "silence" for command in admin.commands)
        persona = next(command for command in admin.commands if command.name == "persona")
        assert {command.name for command in persona.commands} == {"set", "show", "clear"}
        assert app.registry.get("admin_set_persona") is not None
        assert app.registry.get("admin_set_silence") is not None
        assert app.registry.get("response_preference_save") is not None
        assert app.registry.get("response_preference_clear") is not None
        assert app.registry.get("admin_refresh_links") is not None
        preference = app.tree.get_command("preference")
        assert preference is not None
        assert {command.name for command in preference.commands} == {"set", "show", "clear"}
        gemini = next(command for command in admin.commands if command.name == "gemini")
        assert {command.name for command in gemini.commands} == {
            "usage",
            "thinking",
            "image-thinking",
        }
        assert app.registry.get("admin_gemini_usage") is not None
        assert app.registry.get("admin_set_gemini_thinking") is not None
        assert app.registry.get("admin_set_gemini_image_thinking") is not None
        assert app.registry.get("generate_image") is not None
        assert app.registry.get("extract_video") is not None
        assert app.registry.get("web_search") is not None
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_all_command_descriptions_fit_discord_limits(settings, tmp_path):
    """Discord rejects the whole sync if any description exceeds 100 chars."""
    from bot.client import BotApp

    app = BotApp(settings.model_copy(update={"DB_PATH": str(tmp_path / "desc.db")}))
    await app.setup_hook()
    try:
        too_long: list[tuple[str, int]] = []
        for command in app.tree.walk_commands():
            description = command.description or ""
            if len(description) > 100:
                too_long.append((command.qualified_name, len(description)))
            if len(command.name) > 32:
                too_long.append((command.qualified_name, len(command.name)))
            for param in getattr(command, "parameters", []) or []:
                param_description = param.description or ""
                if len(param_description) > 100:
                    too_long.append(
                        (f"{command.qualified_name}:{param.name}", len(param_description))
                    )
                if len(param.name) > 32:
                    too_long.append(
                        (f"{command.qualified_name}:{param.name}", len(param.name))
                    )
        assert too_long == []
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_voice_commands_always_registered(settings, tmp_path):
    from bot.client import BotApp

    app = BotApp(settings.model_copy(update={"DB_PATH": str(tmp_path / "voice-off.db")}))
    await app.setup_hook()
    try:
        # /voice is always registered so it is discoverable; it reports disabled.
        assert app.voice.enabled is False
        group = app.tree.get_command("voice")
        assert group is not None
        assert {command.name for command in group.commands} == {"join", "leave", "status"}
        assert "disabled" in (await app.voice.status()).lower()
    finally:
        await app.close()

    enabled = settings.model_copy(
        update={"DB_PATH": str(tmp_path / "voice-on.db"), "VOICE_ENABLED": True}
    )
    app = BotApp(enabled)
    await app.setup_hook()
    try:
        assert app.voice.enabled is True
        assert app.tree.get_command("voice") is not None
        assert "Not connected" in await app.voice.status()
    finally:
        await app.close()
