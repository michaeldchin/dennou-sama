"""Image tagging: tags are the search index; popularity surfaces the classics."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from bot.agent.tools import images as images_tool
from bot.db import repo_images


def _attachment(att_id: int, filename: str, url: str, content_type: str = "image/png") -> dict:
    return {
        "id": att_id,
        "filename": filename,
        "content_type": content_type,
        "size_bytes": 100,
        "width": 10,
        "height": 10,
        "description": None,
        "url": url,
    }


async def _seed_image(
    seed_message: Any,
    *,
    message_id: int,
    att_id: int,
    filename: str,
    url: str,
    created_at: str = "2026-03-03T20:00:00+00:00",
    channel_id: int = 200,
) -> None:
    await seed_message(
        message_id=message_id,
        content=f"look {filename}",
        created_at=created_at,
        channel_id=channel_id,
        attachment_count=1,
        attachments=[_attachment(att_id, filename, url)],
        attachment_text=filename,
    )


class _Resolver:
    async def resolve_url(self, row, _channel=None, *, use_cache=True):
        return f"https://cdn.discordapp.com/media/{row['id']}.png", None


def _fake_bot() -> SimpleNamespace:
    return SimpleNamespace(
        link_refresher=_Resolver(),
        get_channel=lambda _cid: SimpleNamespace(id=200),
        fetch_channel=None,
    )


def test_normalise_tags():
    assert repo_images.normalise_tags("  Dog, funny  #cat ") == ["dog", "funny", "cat"]
    assert repo_images.normalise_tags(["Big Dog", "dog"]) == ["big", "dog"]
    assert repo_images.normalise_tags("") == []
    assert len(repo_images.normalise_tags("x" * 100)[0]) == repo_images.MAX_TAG_LEN


@pytest.mark.asyncio
async def test_tag_makes_image_searchable(ctx, seed_message):
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="dog.png",
        url="https://cdn.discordapp.com/a/dog.png",
    )
    await _seed_image(
        seed_message, message_id=2, att_id=102, filename="cat.png",
        url="https://cdn.discordapp.com/a/cat.png",
    )

    result = await images_tool.image_tag(ctx, tags="dog, cute", message_id=1)
    assert result["ok"] is True
    assert result["attachment_id"] == 101
    assert set(result["tags"]) == {"dog", "cute"}

    found = await repo_images.search_tagged(ctx.db, "g:100", ["dog"])
    assert [int(row["id"]) for row in found] == [101]

    # Tags never leak across scopes.
    other_scope = await repo_images.search_tagged(ctx.db, "g:200", ["dog"])
    assert other_scope == []


@pytest.mark.asyncio
async def test_image_tag_defaults_to_latest_image_in_channel(ctx, seed_message):
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="old.png",
        url="https://cdn.discordapp.com/a/old.png", created_at="2026-03-01T10:00:00+00:00",
    )
    await _seed_image(
        seed_message, message_id=2, att_id=102, filename="new.png",
        url="https://cdn.discordapp.com/a/new.png", created_at="2026-03-02T10:00:00+00:00",
    )

    result = await images_tool.image_tag(ctx, tags="meme")
    assert result["attachment_id"] == 102
    assert result["tags"] == ["meme"]


@pytest.mark.asyncio
async def test_anyone_can_untag(ctx, seed_message):
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="dog.png",
        url="https://cdn.discordapp.com/a/dog.png",
    )
    await images_tool.image_tag(ctx, tags="dog")

    stranger = replace(ctx, requester_id=3)
    removed = await images_tool.image_untag(stranger, tags="dog")
    assert removed["ok"] is True
    assert removed["removed"] == ["dog"]
    assert removed["tags"] == []

    missing = await images_tool.image_untag(ctx, tags="dog")
    assert "error" in missing


@pytest.mark.asyncio
async def test_image_tags_info_reports_saved_tags(ctx, seed_message):
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="dog.png",
        url="https://cdn.discordapp.com/a/dog.png",
    )
    await images_tool.image_tag(ctx, tags="dog, funny")

    info = await images_tool.image_tags_info(ctx, message_id=1)
    assert info["ok"] is True
    assert info["tags"] == ["dog", "funny"]


@pytest.mark.asyncio
async def test_popular_ranks_reposted_images_first(ctx, seed_message):
    shared = "https://cdn.discordapp.com/a/meme.png"
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="meme.png", url=shared,
        created_at="2026-03-01T10:00:00+00:00",
    )
    await _seed_image(
        seed_message, message_id=2, att_id=102, filename="meme.png", url=shared,
        created_at="2026-03-02T10:00:00+00:00",
    )
    await _seed_image(
        seed_message, message_id=3, att_id=103, filename="other.png",
        url="https://cdn.discordapp.com/a/other.png",
        created_at="2026-03-03T10:00:00+00:00",
    )

    rows = await repo_images.popular_images(ctx.db, "g:100", limit=5)
    assert int(rows[0]["reposts"]) == 2
    assert int(rows[0]["id"]) == 102  # newest copy represents the reposted image


@pytest.mark.asyncio
async def test_recall_by_tag_attaches_the_image(ctx, seed_message, monkeypatch):
    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="dog.png",
        url="https://cdn.discordapp.com/a/dog.png",
    )
    await images_tool.image_tag(ctx, tags="dog, cute")

    ctx.bot = _fake_bot()
    result = await images_tool.recall_image(ctx, tags=["dog"])
    assert result["ok"] is True
    assert result["attached"][0]["attachment_id"] == 101
    assert result["attached"][0]["tags"] == ["cute", "dog"]
    assert ctx.pending_files


@pytest.mark.asyncio
async def test_recall_popular_returns_classics(ctx, seed_message, monkeypatch):
    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    shared = "https://cdn.discordapp.com/a/meme.png"
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="meme.png", url=shared,
        created_at="2026-03-01T10:00:00+00:00",
    )
    await _seed_image(
        seed_message, message_id=2, att_id=102, filename="meme.png", url=shared,
        created_at="2026-03-02T10:00:00+00:00",
    )

    ctx.bot = _fake_bot()
    result = await images_tool.recall_image(ctx, sort="popular")
    assert result["ok"] is True
    assert result["sort"] == "popular"
    assert result["attached"][0]["attachment_id"] == 102


@pytest.mark.asyncio
async def test_second_recall_in_one_reply_does_not_add_another_image(
    ctx, seed_message, monkeypatch
):
    """The model calling recall_image twice must not send two images."""

    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    for message_id, att_id, filename in (
        (1, 101, "one.png"),
        (2, 102, "two.png"),
        (3, 103, "three.png"),
    ):
        await _seed_image(
            seed_message, message_id=message_id, att_id=att_id, filename=filename,
            url=f"https://cdn.discordapp.com/a/{filename}",
            created_at=f"2026-03-0{message_id}T10:00:00+00:00",
        )

    ctx.bot = _fake_bot()
    first = await images_tool.recall_image(ctx, sort="random")
    assert first["ok"] is True
    assert len(ctx.pending_files) == 1

    second = await images_tool.recall_image(ctx, sort="random")
    assert second["attached"] == []
    assert "already attached" in second["note"].lower()
    assert len(ctx.pending_files) == 1  # still just one image


@pytest.mark.asyncio
async def test_search_tagged_require_all_and_popularity_metrics(ctx, seed_message):
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="both.png",
        url="https://cdn.discordapp.com/a/both.png",
    )
    await _seed_image(
        seed_message, message_id=2, att_id=102, filename="one.png",
        url="https://cdn.discordapp.com/a/one.png",
    )
    await images_tool.image_tag(ctx, tags="happy, dog", message_id=1)
    await images_tool.image_tag(ctx, tags="happy", message_id=2)

    any_rows = await repo_images.search_tagged(ctx.db, "g:100", ["happy", "dog"])
    assert {int(row["id"]) for row in any_rows} == {101, 102}

    all_rows = await repo_images.search_tagged(
        ctx.db, "g:100", ["happy", "dog"], require_all=True
    )
    assert [int(row["id"]) for row in all_rows] == [101]  # more tag matches first
    row = all_rows[0]
    assert row["tag_matches"] == 2
    assert row["tag_count"] == 2
    assert row["reposts"] == 1
    assert row["recalls"] == 0


@pytest.mark.asyncio
async def test_weighted_tag_recall_uses_popularity_weights(
    ctx, seed_message, monkeypatch
):
    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="low.png",
        url="https://cdn.discordapp.com/a/low.png",
    )
    await _seed_image(
        seed_message, message_id=2, att_id=102, filename="high.png",
        url="https://cdn.discordapp.com/a/high.png",
    )
    await images_tool.image_tag(ctx, tags="dog", message_id=1)
    await images_tool.image_tag(ctx, tags="dog", message_id=2)
    async with ctx.db.atomic() as tx:
        await repo_images.record_recalls(tx, "g:100", [102, 102])

    captured: dict[str, Any] = {}

    def fake_choices(population, weights, k):
        captured["weights"] = {
            int(row["id"]): weight
            for row, weight in zip(population, weights, strict=True)
        }
        return [population[0]]

    monkeypatch.setattr(images_tool.random, "choices", fake_choices)
    ctx.bot = _fake_bot()

    result = await images_tool.recall_image(ctx, tags=["dog"], sort="weighted")

    assert result["ok"] is True
    assert captured["weights"][102] > captured["weights"][101]


@pytest.mark.asyncio
async def test_picture_request_parser_requires_explicit_request(
    ctx, seed_message, monkeypatch
):
    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="happy-dog.png",
        url="https://cdn.discordapp.com/a/happy-dog.png",
    )
    await _seed_image(
        seed_message, message_id=2, att_id=102, filename="happy.png",
        url="https://cdn.discordapp.com/a/happy.png",
    )
    await images_tool.image_tag(ctx, tags="happy, dog", message_id=1)
    await images_tool.image_tag(ctx, tags="happy", message_id=2)

    # A bare tag/phrase no longer triggers image sending.
    assert await images_tool.parse_picture_request(ctx, "happy dog") is None
    assert await images_tool.parse_picture_request(ctx, "dog") is None

    # "post <tags>" matches only when all tag terms exist.
    assert await images_tool.parse_picture_request(ctx, "post happy dog") == {
        "tags": ["happy", "dog"]
    }
    assert await images_tool.parse_picture_request(ctx, "post no-such-tag") is None

    # "share that image where <details>" becomes a search query.
    assert await images_tool.parse_picture_request(
        ctx, "share that image where the dog is wearing a hat"
    ) == {"query": "dog wearing hat"}
    assert await images_tool.parse_picture_request(
        ctx, "show me a picture of a cat"
    ) == {"query": "cat"}

    # Generic image requests with no useful terms ask for a random image.
    assert await images_tool.parse_picture_request(ctx, "post a picture") == {
        "sort": "random"
    }
    # Non-image "post" requests fall through to normal chat.
    assert await images_tool.parse_picture_request(ctx, "post the meeting notes") is None
    assert await images_tool.parse_picture_request(ctx, "send me a message") is None


@pytest.mark.asyncio
async def test_invocation_answers_explicit_picture_request_with_image_reply(
    ctx, settings, seed_message, monkeypatch
):
    from types import SimpleNamespace

    from bot.invocation import InvocationHandler

    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="dog.png",
        url="https://cdn.discordapp.com/a/dog.png",
    )
    await images_tool.image_tag(ctx, tags="dog", message_id=1)

    class _Gate:
        async def check_guild_request(self, *, user_id):
            return SimpleNamespace(allowed=True, reason="ok", message="")

    class _Message:
        id = 999
        content = "<@99> post dog"
        mentions: list[Any] = []
        attachments: list[Any] = []
        reference = None

        def __init__(self) -> None:
            self.guild = SimpleNamespace(id=100, name="Test Server")
            self.channel = SimpleNamespace(id=200)
            self.author = SimpleNamespace(
                id=2, name="bob", global_name="Bob", bot=False
            )
            self.replies: list[tuple[Any, dict[str, Any]]] = []

        async def reply(self, content=None, **kwargs) -> None:
            self.replies.append((content, kwargs))

    bot = SimpleNamespace(
        settings=settings,
        db=ctx.db,
        user=SimpleNamespace(id=99),
        gate=_Gate(),
        link_refresher=_Resolver(),
        get_channel=lambda _cid: SimpleNamespace(id=200),
        fetch_channel=None,
    )
    handler = InvocationHandler(bot)
    message = _Message()

    await handler._handle_inner(message, scope_id="g:100", is_dm=False)

    assert len(message.replies) == 1
    content, kwargs = message.replies[0]
    assert content is None
    assert len(kwargs["files"]) == 1


@pytest.mark.asyncio
async def test_relevance_selection_is_random_with_relevance_weighting(
    ctx, seed_message, monkeypatch
):
    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    for message_id, att_id, filename in (
        (1, 101, "one.png"),
        (2, 102, "two.png"),
        (3, 103, "three.png"),
    ):
        await _seed_image(
            seed_message,
            message_id=message_id,
            att_id=att_id,
            filename=filename,
            url=f"https://cdn.discordapp.com/a/{filename}",
            created_at=f"2026-03-0{message_id}T10:00:00+00:00",
        )
    await images_tool.image_tag(ctx, tags="dog, cute", message_id=1)
    await images_tool.image_tag(ctx, tags="dog", message_id=2)
    await images_tool.image_tag(ctx, tags="dog", message_id=3)

    captured: dict[str, Any] = {}

    def fake_choices(population, weights, k):
        captured["weights"] = list(weights)
        return [population[-1]]  # pick the least relevant candidate to prove it is random

    monkeypatch.setattr(images_tool.random, "choices", fake_choices)
    ctx.bot = _fake_bot()

    result = await images_tool.recall_image(ctx, query="dog cute")

    assert result["ok"] is True
    assert len(captured["weights"]) >= 2
    assert captured["weights"][0] > captured["weights"][-1]


@pytest.mark.asyncio
async def test_short_bare_tag_goes_to_chat_not_direct_image(
    ctx, settings, seed_message, monkeypatch
):
    from bot.agent.prompts import PromptBuilder
    from bot.agent.runner import RunResult
    from bot.invocation import InvocationHandler

    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    await _seed_image(
        seed_message, message_id=1, att_id=101, filename="dog.png",
        url="https://cdn.discordapp.com/a/dog.png",
    )
    await images_tool.image_tag(ctx, tags="dog", message_id=1)

    class _Gate:
        async def check_guild_request(self, *, user_id):
            return SimpleNamespace(allowed=True, reason="ok", message="")

    class _AsyncNull:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    class _Channel:
        id = 200

        def typing(self):
            return _AsyncNull()

    class _Message:
        id = 999
        content = "<@99> dog"
        mentions: list[Any] = []
        attachments: list[Any] = []
        reference = None

        def __init__(self) -> None:
            self.guild = SimpleNamespace(id=100, name="Test Server")
            self.channel = _Channel()
            self.author = SimpleNamespace(
                id=2, name="bob", global_name="Bob", bot=False
            )
            self.replies: list[tuple[Any, dict[str, Any]]] = []

        async def reply(self, content=None, **kwargs) -> None:
            self.replies.append((content, kwargs))

    class _Runner:
        def __init__(self) -> None:
            self.called = False

        async def run(
            self, ctx, *, dynamic_system, request_text, conversation, kind, busy_notifier
        ):
            self.called = True
            return RunResult(text="Not sure what image you mean.")

    runner = _Runner()
    bot = SimpleNamespace(
        settings=settings,
        db=ctx.db,
        user=SimpleNamespace(id=99),
        gate=_Gate(),
        link_refresher=_Resolver(),
        get_channel=lambda _cid: SimpleNamespace(id=200),
        fetch_channel=None,
        features=SimpleNamespace(prompt_snippets=list),
        prompts=PromptBuilder(settings),
        runner=runner,
    )
    handler = InvocationHandler(bot)
    message = _Message()

    await handler._handle_inner(message, scope_id="g:100", is_dm=False)

    assert runner.called is True
    assert len(message.replies) == 1
    content, kwargs = message.replies[0]
    assert content == "Not sure what image you mean."
    assert not kwargs.get("files")


@pytest.mark.asyncio
async def test_count_still_allows_multiple_images_in_one_call(
    ctx, seed_message, monkeypatch
):
    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    for message_id, att_id, filename in ((1, 101, "a.png"), (2, 102, "b.png")):
        await _seed_image(
            seed_message, message_id=message_id, att_id=att_id, filename=filename,
            url=f"https://cdn.discordapp.com/a/{filename}",
            created_at=f"2026-03-0{message_id}T10:00:00+00:00",
        )

    ctx.bot = _fake_bot()
    result = await images_tool.recall_image(ctx, sort="random", count=2)
    assert len(result["attached"]) == 2
    assert len(ctx.pending_files) == 2
