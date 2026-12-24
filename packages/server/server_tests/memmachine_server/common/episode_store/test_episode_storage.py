from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest
import pytest_asyncio
from pydantic import JsonValue

from memmachine_server.common.episode_store import (
    EpisodeEntry,
    EpisodeStorage,
    EpisodeType,
)
from memmachine_server.common.episode_store.episode_sqlalchemy_store import (
    Episode,
    SqlAlchemyEpisodeStore,
)
from memmachine_server.common.errors import InvalidArgumentError
from memmachine_server.common.filter.filter_parser import FilterExpr, parse_filter

DEFAULT_HISTORY_ARGS = {
    "session_key": "session-default",
    "producer_id": "producer-default",
    "producer_role": "user",
}


async def create_history_entry(
    episode_storage: EpisodeStorage,
    *,
    content: str = "content",
    session_key: str | None = None,
    producer_id: str | None = None,
    producer_role: str | None = None,
    produced_for_id: str | None = None,
    metadata: dict[str, JsonValue] | None = None,
    created_at: datetime | None = None,
    episode_type: EpisodeType | None = None,
) -> UUID:
    params = {
        "producer_id": producer_id or DEFAULT_HISTORY_ARGS["producer_id"],
        "producer_role": producer_role or DEFAULT_HISTORY_ARGS["producer_role"],
    }

    episode = await episode_storage.add_episodes(
        episodes=[
            EpisodeEntry(
                content=content,
                episode_type=episode_type,
                produced_for_id=produced_for_id,
                metadata=metadata,
                created_at=created_at,
                **params,
            ),
        ],
        session_key=session_key or DEFAULT_HISTORY_ARGS["session_key"],
    )

    return episode[0].uid


@pytest_asyncio.fixture
async def timestamped_history(episode_storage: EpisodeStorage):
    created_at = datetime.now(tz=UTC) - timedelta(days=1)
    before = created_at - timedelta(minutes=1)
    after = created_at + timedelta(minutes=1)

    history_id = await create_history_entry(
        episode_storage,
        content="first",
        metadata={"source": "chat"},
        created_at=created_at,
    )

    message = await episode_storage.get_episode(history_id)
    assert message is not None

    yield (message, before, after)

    await episode_storage.delete_episodes([history_id])


@pytest.mark.asyncio
async def test_add_and_get_history(episode_storage: EpisodeStorage):
    history_id = await create_history_entry(
        episode_storage,
        content="hello",
        metadata={"role": "user"},
        session_key="chat-session",
        producer_id="user-123",
        producer_role="assistant",
        produced_for_id="agent-456",
        episode_type=EpisodeType.MESSAGE,
    )

    assert isinstance(history_id, UUID)

    history = await episode_storage.get_episode(history_id)
    assert history is not None
    assert history.uid == history_id
    assert history.metadata == {"role": "user"}
    assert history.content == "hello"
    assert history.session_key == "chat-session"
    assert history.producer_id == "user-123"
    assert history.producer_role == "assistant"
    assert history.produced_for_id == "agent-456"
    assert history.episode_type == EpisodeType.MESSAGE


@pytest.mark.asyncio
async def test_get_episodes_batch(episode_storage: EpisodeStorage):
    first = await create_history_entry(episode_storage, content="first")
    second = await create_history_entry(episode_storage, content="second")
    third = await create_history_entry(episode_storage, content="third")

    try:
        # All present; duplicates are deduped; missing IDs are absent.
        fetched = await episode_storage.get_episodes(
            [first, third, first, UUID("550e8400-e29b-41d4-a716-446655449999")]
        )
        by_uid = {ep.uid: ep for ep in fetched}
        assert set(by_uid.keys()) == {first, third}
        assert by_uid[first].content == "first"
        assert by_uid[third].content == "third"

        # Empty input returns empty list without hitting the DB.
        assert await episode_storage.get_episodes([]) == []
    finally:
        await episode_storage.delete_episodes([first, second, third])


@pytest.mark.asyncio
async def test_add_multiple_episodes_returns_models(
    episode_storage: EpisodeStorage,
):
    created_at = datetime.now(tz=UTC)
    entries = [
        EpisodeEntry(
            content="first",
            producer_id="p-1",
            producer_role="role-1",
            produced_for_id="consumer-1",
            metadata={"key": "value"},
            created_at=created_at,
        ),
        EpisodeEntry(
            content="second",
            producer_id="p-2",
            producer_role="role-2",
            episode_type=EpisodeType.MESSAGE,
        ),
    ]

    episodes = await episode_storage.add_episodes("batch-session", entries)

    try:
        assert [e.content for e in episodes] == ["first", "second"]
        assert all(e.uid.version == 4 for e in episodes)
        assert episodes[0].uid != episodes[1].uid
        assert [episode.uid for episode in episodes] == [entry.uid for entry in entries]
        assert all(e.session_key == "batch-session" for e in episodes)
        assert episodes[0].created_at == created_at
        assert episodes[0].metadata == {"key": "value"}
        assert episodes[0].produced_for_id == "consumer-1"
        assert episodes[1].episode_type == EpisodeType.MESSAGE
    finally:
        await episode_storage.delete_episodes([e.uid for e in episodes])

    assert await episode_storage.get_episode_messages() == []


@pytest.mark.asyncio
async def test_add_episodes_preserves_ids(
    episode_storage: EpisodeStorage,
):
    entries = [
        EpisodeEntry(
            content=f"message-{index}", producer_id="user", producer_role="user"
        )
        for index in range(2)
    ]
    stored = await episode_storage.add_episodes("sequence-session", entries)

    try:
        assert [episode.uid for episode in stored] == [entry.uid for entry in entries]
        retrieved = await episode_storage.get_episode(entries[0].uid)
        assert retrieved is not None
        assert retrieved.uid == stored[0].uid
    finally:
        await episode_storage.delete_episodes([entry.uid for entry in entries])


@pytest.mark.asyncio
async def test_equal_timestamp_batches_paginate_in_uuid_order(
    episode_storage: EpisodeStorage,
):
    created_at = datetime(2025, 1, 1, tzinfo=UTC)
    entries = [
        EpisodeEntry(
            uid=UUID(f"{prefix}0000000-0000-4000-8000-000000000000"),
            content=f"message-{index}",
            producer_id="user",
            producer_role="user",
            created_at=created_at,
        )
        for index, prefix in enumerate("fed")
    ]
    await episode_storage.add_episodes("sequence-session", entries[2:])
    await episode_storage.add_episodes("sequence-session", entries[:2])
    expected = [entry.uid for entry in reversed(entries)]

    try:
        assert [
            episode.uid for episode in await episode_storage.get_episode_messages()
        ] == expected
        assert [
            episode.uid
            for episode in await episode_storage.get_episode_messages(
                page_size=2, page_num=0
            )
        ] == expected[:2]
        assert [
            episode.uid
            for episode in await episode_storage.get_episode_messages(
                page_size=2, page_num=1
            )
        ] == expected[2:]
        assert await episode_storage.get_episode_ids(page_size=3) == expected
    finally:
        await episode_storage.delete_episodes([entry.uid for entry in entries])


@pytest.mark.asyncio
async def test_add_multiple_episodes_preserves_input_order_when_rows_reordered():
    entries = [
        EpisodeEntry(
            uid="550e8400-e29b-41d4-a716-446655440000",
            content="first",
            producer_id="p-1",
            producer_role="role-1",
        ),
        EpisodeEntry(
            uid="550e8400-e29b-41d4-a716-446655440001",
            content="second",
            producer_id="p-2",
            producer_role="role-2",
        ),
    ]
    created_at = datetime.now(tz=UTC)
    returned_rows = [
        Episode(
            uid=entry.uid,
            content=entry.content,
            session_key="batch-session",
            producer_id=entry.producer_id,
            producer_role=entry.producer_role,
            episode_type=EpisodeType.MESSAGE,
            created_at=created_at,
        )
        for entry in reversed(entries)
    ]

    class ReorderedResult:
        def scalars(self):
            return self

        def all(self):
            return returned_rows

    class ReorderedSession:
        async def connection(self, **_kwargs):
            pass

        async def execute(self, *_args):
            return ReorderedResult()

        def begin(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    store = SqlAlchemyEpisodeStore(MagicMock())
    reordered_session = ReorderedSession()
    with patch.object(store, "_session_factory", return_value=reordered_session):
        episodes = await store.add_episodes("batch-session", entries)

    assert [episode.uid for episode in episodes] == [entry.uid for entry in entries]
    assert [episode.content for episode in episodes] == [
        entry.content for entry in entries
    ]


@pytest.mark.asyncio
async def test_history_identity_filters(episode_storage: EpisodeStorage):
    user_message = await create_history_entry(
        episode_storage,
        content="user message",
        session_key="session-user",
        producer_id="user-id",
        producer_role="user",
        produced_for_id="agent-id",
        episode_type=EpisodeType.MESSAGE,
    )
    assistant_message = await create_history_entry(
        episode_storage,
        content="assistant message",
        session_key="session-assistant",
        producer_id="assistant-id",
        producer_role="assistant",
        produced_for_id="user-id",
        episode_type=EpisodeType.MESSAGE,
    )
    system_message = await create_history_entry(
        episode_storage,
        content="system message",
        session_key="session-system",
        producer_id="system-id",
        producer_role="system",
        produced_for_id="group-id",
        episode_type=EpisodeType.MESSAGE,
    )

    try:
        by_session = await episode_storage.get_episode_messages(
            filter_expr=_filter("session_key = 'session-assistant'"),
        )
        assert [m.uid for m in by_session] == [assistant_message]

        by_producer_id = await episode_storage.get_episode_messages(
            filter_expr=_filter("producer_id = 'system-id'"),
        )
        assert [m.uid for m in by_producer_id] == [system_message]

        by_producer_role = await episode_storage.get_episode_messages(
            filter_expr=_filter("producer_role = 'user'"),
        )
        assert [m.uid for m in by_producer_role] == [user_message]

        by_produced_for = await episode_storage.get_episode_messages(
            filter_expr=_filter("produced_for_id = 'user-id'"),
        )
        assert [m.uid for m in by_produced_for] == [assistant_message]

    finally:
        await episode_storage.delete_episodes(
            [user_message, assistant_message, system_message],
        )


@pytest.mark.asyncio
async def test_history_identifier_filters(episode_storage: EpisodeStorage):
    first = await create_history_entry(episode_storage, content="first")
    second = await create_history_entry(episode_storage, content="second")
    third = await create_history_entry(episode_storage, content="third")

    try:
        exact = await episode_storage.get_episode_messages(
            filter_expr=_filter(f"uid = '{second}'"),
        )
        excluding_second = await episode_storage.get_episode_messages(
            filter_expr=_filter(f"id != '{second}'"),
        )
        assert [entry.uid for entry in exact] == [second]
        assert {entry.uid for entry in excluding_second} == {first, third}
    finally:
        await episode_storage.delete_episodes([first, second, third])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_key", "end_key", "expected_count"),
    [
        ("before", None, 1),
        (None, "before", 0),
        ("after", None, 0),
        (None, "after", 1),
        ("before", "after", 1),
        ("at", None, 1),
        (None, "at", 1),
        ("at", "at", 1),
    ],
)
async def test_history_time_filters(
    episode_storage: EpisodeStorage,
    timestamped_history,
    start_key,
    end_key,
    expected_count,
):
    message, before, after = timestamped_history
    created_at = message.created_at
    reference = {
        "before": before,
        "after": after,
        "at": created_at,
        None: None,
    }

    window = await episode_storage.get_episode_messages(
        start_time=reference[start_key],
        end_time=reference[end_key],
    )

    assert len(window) == expected_count
    if expected_count:
        assert window[0].uid == message.uid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec",
    [
        "created_at > '2026-01-01T00:00:00Z'",
        "created_at = '2026-01-01T00:00:00Z'",
        "created_at > 5",
    ],
)
async def test_created_at_filter_rejects_non_datetime_value(
    episode_storage: EpisodeStorage,
    timestamped_history,
    spec,
):
    """created_at compares only with a date() literal; another value type
    is refused as an invalid argument instead of reaching the database."""
    with pytest.raises(ValueError, match="expected date"):
        await episode_storage.get_episode_messages(filter_expr=_filter(spec))
    with pytest.raises(ValueError, match="expected date"):
        await episode_storage.get_episode_messages_count(filter_expr=_filter(spec))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec",
    [
        "producer_id = 123",
        "content > 5",
        "session_key IN (1, 2)",
        "episode_type = true",
    ],
)
async def test_string_field_filter_rejects_non_string_value(
    episode_storage: EpisodeStorage,
    timestamped_history,
    spec,
):
    """A string field compares only with a quoted value; a number or a
    boolean is refused as an invalid argument instead of reaching the
    database."""
    with pytest.raises(ValueError, match="expected a quoted string"):
        await episode_storage.get_episode_messages(filter_expr=_filter(spec))
    with pytest.raises(ValueError, match="expected a quoted string"):
        await episode_storage.get_episode_messages_count(filter_expr=_filter(spec))


@pytest.mark.asyncio
async def test_metadata_filter_rejects_date_value(
    episode_storage: EpisodeStorage,
    timestamped_history,
):
    """Episode metadata is raw JSON, which has no datetime type, so a date()
    literal there is refused as an invalid argument."""
    spec = "metadata.due > date('2026-01-01T00:00:00Z')"
    with pytest.raises(
        ValueError, match="expected a quoted string, number, or boolean"
    ):
        await episode_storage.get_episode_messages(filter_expr=_filter(spec))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tz",
    [
        timezone(timedelta(hours=-8)),
        timezone(timedelta(hours=5, minutes=30)),
    ],
)
async def test_created_at_roundtrips_non_utc_timezone(
    episode_storage: EpisodeStorage,
    tz,
):
    """A non-UTC created_at round-trips to the same instant and is filterable.

    SQLite's DateTime(timezone=True) discards tzinfo, so an app-supplied
    created_at must be normalized to UTC before writing or it comes back shifted
    by its offset. Time-range bounds are likewise normalized so comparisons stay
    consistent with the stored UTC instant.
    """
    created_at = datetime(2024, 1, 1, 13, 30, 45, tzinfo=tz)
    history_id = await create_history_entry(
        episode_storage,
        content="tz",
        created_at=created_at,
    )

    try:
        stored = await episode_storage.get_episode(history_id)
        assert stored is not None
        # Aware-datetime equality compares absolute instants.
        assert stored.created_at == created_at

        # A window straddling the instant (bounds in the same offset) matches.
        in_window = await episode_storage.get_episode_messages(
            start_time=created_at - timedelta(minutes=1),
            end_time=created_at + timedelta(minutes=1),
        )
        assert history_id in [m.uid for m in in_window]

        # A window entirely after the instant excludes it.
        after_only = await episode_storage.get_episode_messages(
            start_time=created_at + timedelta(minutes=1),
        )
        assert history_id not in [m.uid for m in after_only]
    finally:
        await episode_storage.delete_episodes([history_id])


@pytest.mark.asyncio
async def test_history_metadata_filter(episode_storage: EpisodeStorage):
    first = await create_history_entry(
        episode_storage,
        content="alpha",
        metadata={"scope": "a"},
    )
    second = await create_history_entry(
        episode_storage,
        content="beta",
        metadata={"scope": "b"},
    )

    results = await episode_storage.get_episode_messages(
        filter_expr=_filter("metadata.scope = 'b'"),
    )
    assert [entry.uid for entry in results] == [second]

    await episode_storage.delete_episodes([first, second])


@pytest.mark.asyncio
async def test_history_numeric_metadata_filter_skips_values_that_are_not_numbers(
    episode_storage: EpisodeStorage,
):
    # #1917: one text value for the key failed the whole query on
    # PostgreSQL, and SQLite ordered text above every number.
    sizes: dict[str, JsonValue] = {
        "large": "large",
        "five": 5,
        "two": 2,
        "five_text": "5",
        "three_and_a_half_text": "3.5",
    }
    ids = [
        await create_history_entry(
            episode_storage, content=content, metadata={"size": size}
        )
        for content, size in sizes.items()
    ]
    try:
        above = await episode_storage.get_episode_messages(
            filter_expr=_filter("m.size > 3"),
        )
        assert {entry.content for entry in above} == {
            "five",
            "five_text",
            "three_and_a_half_text",
        }

        below = await episode_storage.get_episode_messages(
            filter_expr=_filter("m.size < 3"),
        )
        assert {entry.content for entry in below} == {"two"}
    finally:
        await episode_storage.delete_episodes(ids)


@pytest.mark.asyncio
async def test_history_pagination_with_page_offset(
    episode_storage: EpisodeStorage,
):
    base_time = datetime.now(tz=UTC)
    episode_ids = []

    for idx in range(5):
        created_at = base_time + timedelta(minutes=idx)
        episode_ids.append(
            await create_history_entry(
                episode_storage,
                content=f"message-{idx}",
                created_at=created_at,
            )
        )

    try:
        first_page = await episode_storage.get_episode_messages(page_size=2, page_num=0)
        second_page = await episode_storage.get_episode_messages(
            page_size=2, page_num=1
        )
        third_page = await episode_storage.get_episode_messages(page_size=2, page_num=2)

        assert [entry.uid for entry in first_page] == episode_ids[:2]
        assert [entry.uid for entry in second_page] == episode_ids[2:4]
        assert [entry.uid for entry in third_page] == episode_ids[4:5]
    finally:
        await episode_storage.delete_episodes(episode_ids)


@pytest.mark.asyncio
async def test_history_pagination_offset_without_limit_raises(
    episode_storage: EpisodeStorage,
):
    with pytest.raises(InvalidArgumentError):
        await episode_storage.get_episode_messages(page_num=1)


@pytest.mark.asyncio
async def test_delete_history(episode_storage: EpisodeStorage):
    history_id = await create_history_entry(episode_storage, content="to delete")
    await episode_storage.delete_episodes([history_id])

    history = await episode_storage.get_episode(history_id)

    assert history is None


@pytest.mark.asyncio
async def test_store_preserves_preassigned_episode_uuid(episode_storage):
    supplied_id = UUID("550e8400-e29b-41d4-a716-446655440000")
    stored = await episode_storage.add_episodes(
        "uuid-session",
        [
            EpisodeEntry(
                uid=supplied_id,
                content="hello",
                producer_id="user",
                producer_role="user",
            )
        ],
    )

    try:
        loaded = await episode_storage.get_episode(supplied_id)
        assert stored[0].uid == supplied_id
        assert loaded is not None
        assert loaded.uid == supplied_id
        assert supplied_id in await episode_storage.get_episode_ids(page_size=100)
    finally:
        await episode_storage.delete_episodes([supplied_id])


@pytest.mark.asyncio
async def test_unknown_uuid_episode_ids_are_no_match(episode_storage):
    missing_id = UUID("550e8400-e29b-41d4-a716-446655449999")
    assert await episode_storage.get_episode(missing_id) is None
    assert await episode_storage.get_episodes([missing_id]) == []
    await episode_storage.delete_episodes([missing_id])


@pytest.mark.asyncio
async def test_delete_history_messages_by_range(episode_storage: EpisodeStorage):
    _ = await create_history_entry(
        episode_storage,
        content="old",
        created_at=datetime.now(UTC) - timedelta(days=2),
    )
    newer = await create_history_entry(episode_storage, content="new")

    cutoff = datetime.now(UTC) - timedelta(days=1)
    await episode_storage.delete_episode_messages(end_time=cutoff)

    remaining = await episode_storage.get_episode_messages()
    assert [entry.uid for entry in remaining] == [newer]

    await episode_storage.delete_episodes([newer])


@pytest.mark.asyncio
async def test_delete_history_messages_with_identity_filters(
    episode_storage: EpisodeStorage,
):
    keep_history = await create_history_entry(
        episode_storage,
        content="keep",
        producer_role="user",
    )
    await create_history_entry(
        episode_storage,
        content="drop",
        producer_role="assistant",
    )

    await episode_storage.delete_episode_messages(
        filter_expr=_filter("producer_role = 'assistant'"),
    )

    remaining = await episode_storage.get_episode_messages()
    assert [entry.uid for entry in remaining] == [keep_history]

    await episode_storage.delete_episodes([keep_history])


@pytest.mark.asyncio
async def test_history_time_window_workflow(episode_storage: EpisodeStorage):
    first = await create_history_entry(
        episode_storage,
        content="first",
        metadata={"rank": "low"},
    )
    await asyncio.sleep(0)
    second = await create_history_entry(
        episode_storage,
        content="second",
        metadata={"rank": "mid"},
    )
    cutoff = datetime.now(UTC)
    await asyncio.sleep(1)
    third = await create_history_entry(
        episode_storage,
        content="third",
        metadata={"rank": "high"},
    )

    before_third = await episode_storage.get_episode_messages(end_time=cutoff)
    assert {m.uid for m in before_third} == {first, second}

    await episode_storage.delete_episode_messages(end_time=cutoff)
    remaining = await episode_storage.get_episode_messages()
    assert [m.uid for m in remaining] == [third]

    await episode_storage.delete_episode_messages()
    assert await episode_storage.get_episode_messages() == []


@pytest.mark.asyncio
async def test_number_of_messages_in_empty(episode_storage: EpisodeStorage):
    total_count = await episode_storage.get_episode_messages_count()
    assert total_count == 0


@pytest.mark.asyncio
async def test_number_no_filter_returns_all(episode_storage: EpisodeStorage):
    await create_history_entry(episode_storage, session_key="first", content="first")
    await create_history_entry(episode_storage, session_key="second", content="second")

    first_count = await episode_storage.get_episode_messages_count(
        filter_expr=_filter("session_key = 'first'"),
    )
    assert first_count == 1

    second_count = await episode_storage.get_episode_messages_count(
        filter_expr=_filter("session_key = 'second'"),
    )
    assert second_count == 1

    total_count = await episode_storage.get_episode_messages_count()
    assert total_count == 2


def _filter(spec: str) -> FilterExpr:
    expr = parse_filter(spec)
    assert expr is not None
    return expr


@pytest.mark.asyncio
async def test_large_episode_id_lists(sql_db_episode_storage: EpisodeStorage):
    store = sql_db_episode_storage
    first = await create_history_entry(store, content="first")
    keep = await create_history_entry(store, content="keep")
    last = await create_history_entry(store, content="last")
    ids = [first, *(UUID(int=i) for i in range(32_767)), last, first]

    fetched = await store.get_episodes(iter(ids))
    assert sorted(ep.uid for ep in fetched) == sorted([first, last])

    await store.delete_episodes(ids)
    remaining = await store.get_episodes([first, keep, last])
    assert [ep.uid for ep in remaining] == [keep]
