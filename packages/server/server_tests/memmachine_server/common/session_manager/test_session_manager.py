import asyncio
import contextlib
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from pydantic import JsonValue
from sqlalchemy import delete, insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from memmachine_server.common.configuration.episodic_config import (
    DeclarativeLongTermMemoryConf,
    EpisodicMemoryConf,
    ShortTermMemoryConf,
)
from memmachine_server.common.errors import (
    SessionAlreadyExistsError,
    SessionNotFoundError,
)
from memmachine_server.common.metrics_factory import MetricsFactory
from memmachine_server.common.session_manager.session_data_manager import (
    SessionDataManager,
)
from memmachine_server.common.session_manager.session_data_manager_sql_impl import (
    SessionDataManagerSQL,
)


@pytest.fixture
def mock_metrics_factory():
    """Fixture for a mocked MetricsFactory."""

    class MockMetricsFactory(MetricsFactory):
        def __init__(self):
            self.counters = MagicMock()
            self.gauge = MagicMock()
            self.histogram = MagicMock()
            self.summaries = MagicMock()

        def get_counter(self, name, description, label_names=...):
            return self.counters

        def get_summary(self, name, description, label_names=...):
            return self.summaries

        def get_gauge(self, name, description, label_names=..., *, additive=False):
            return self.gauge

        def get_histogram(self, name, description, label_names=...):
            return self.histogram

        def __getstate__(self):
            return {}

        def __setstate__(self, state):
            pass

    factory = MockMetricsFactory()
    return factory


@pytest.fixture
def episodic_memory_conf():
    """Fixture for a dummy EpisodicMemoryConf object."""
    return EpisodicMemoryConf(
        session_key="test_session",
        long_term_memory=DeclarativeLongTermMemoryConf(
            session_id="test_session",
            vector_graph_store="test_store",
            embedder="test_embedder",
            reranker="test_reranker",
        ),
        short_term_memory=ShortTermMemoryConf(
            session_key="test_session",
            llm_model="test_model",
            summary_prompt_system="test_system",
            summary_prompt_user="test_user",
        ),
        long_term_memory_enabled=True,
        short_term_memory_enabled=True,
        enabled=True,
    )


@pytest_asyncio.fixture
async def session_manager(sqlalchemy_engine: AsyncEngine):
    """Fixture for SessionDataManagerImpl, with tables created."""
    manager = SessionDataManagerSQL(engine=sqlalchemy_engine)
    await manager.prepare()
    yield manager
    await manager.drop_tables()
    await manager.close()


@pytest.mark.asyncio
async def test_prepare(sqlalchemy_engine: AsyncEngine):
    """Test that prepare creates the expected tables."""
    manager = SessionDataManagerSQL(engine=sqlalchemy_engine)
    await manager.prepare()


@pytest.mark.asyncio
async def test_create_or_validate_session(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test creating a new session successfully."""
    session_key = "session1"
    config: dict[str, JsonValue] = {"key": "value"}
    description = "A test session"
    metadata: dict[str, JsonValue] = {"user": "tester"}

    await session_manager.create_or_validate_session(
        session_key,
        config,
        episodic_memory_conf,
        description,
        metadata,
    )

    session_info = await session_manager.get_session_info(session_key)

    assert session_info is not None
    assert session_info.configuration == config
    assert session_info.description == description
    assert session_info.user_metadata == metadata
    assert (
        session_info.episode_memory_conf.session_key == episodic_memory_conf.session_key
    )


@pytest.mark.asyncio
async def test_create_or_validate_existing_session_with_matching_data_succeeds(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """A matching retry leaves the original session intact."""
    session_key = "session1"
    await session_manager.create_or_validate_session(
        session_key,
        {"setting": "value"},
        episodic_memory_conf,
        "original description",
        {"owner": "tester"},
    )

    await session_manager.create_or_validate_session(
        session_key,
        {"setting": "value"},
        episodic_memory_conf,
        "original description",
        {"owner": "tester"},
    )

    session_info = await session_manager.get_session_info(session_key)
    assert session_info is not None
    assert session_info.description == "original description"
    assert session_info.configuration == {"setting": "value"}
    assert session_info.user_metadata == {"owner": "tester"}


@pytest.mark.asyncio
@pytest.mark.parametrize("description", ["new description", ""])
async def test_create_or_validate_existing_session_with_another_description_fails(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
    description: str,
):
    """A retry asking for another description is a conflict, not a success."""
    session_key = "session1"
    await session_manager.create_or_validate_session(
        session_key,
        {"setting": "value"},
        episodic_memory_conf,
        "original description",
        {"owner": "tester"},
    )

    with pytest.raises(SessionAlreadyExistsError):
        await session_manager.create_or_validate_session(
            session_key,
            {"setting": "value"},
            episodic_memory_conf,
            description,
            {"owner": "tester"},
        )

    session_info = await session_manager.get_session_info(session_key)
    assert session_info is not None
    assert session_info.description == "original description"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed_field", [None, "configuration", "param", "metadata", "description"]
)
async def test_concurrent_creation_validates_the_committed_session(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
    monkeypatch: pytest.MonkeyPatch,
    changed_field: str | None,
) -> None:
    """Workers racing for one key get the normal validation result.

    Each worker's first read waits for the other's, or for a second, so the
    workers both read before either writes wherever the database lets them.
    On SQLite, where creation's transaction holds the write lock from BEGIN,
    the second worker reads only once the first commits.
    """
    both_read = asyncio.Event()
    original_execute = AsyncSession.execute
    select_count = 0

    async def synchronized_select(db_session: AsyncSession, statement, *args, **kwargs):
        nonlocal select_count
        result = await original_execute(db_session, statement, *args, **kwargs)
        if statement.is_select and select_count < 2:
            select_count += 1
            if select_count == 2:
                both_read.set()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(both_read.wait(), 1)
        return result

    monkeypatch.setattr(AsyncSession, "execute", synchronized_select)
    configurations: list[dict[str, JsonValue]] = [
        {"owner": "first"},
        {"owner": "second" if changed_field == "configuration" else "first"},
    ]
    params = [episodic_memory_conf, episodic_memory_conf.model_copy(deep=True)]
    if changed_field == "param":
        params[1].enabled = not params[1].enabled
    metadata: list[dict[str, JsonValue]] = [
        {"source": "first"},
        {"source": "second" if changed_field == "metadata" else "first"},
    ]

    descriptions = ["", "second" if changed_field == "description" else ""]

    async def create_session(index: int) -> None:
        await session_manager.create_or_validate_session(
            "shared-session",
            configurations[index],
            params[index],
            descriptions[index],
            metadata[index],
        )

    results = await asyncio.gather(
        *(create_session(index) for index in range(2)),
        return_exceptions=True,
    )

    if changed_field is not None:
        assert sum(result is None for result in results) == 1
        assert (
            sum(isinstance(result, SessionAlreadyExistsError) for result in results)
            == 1
        )
    else:
        assert results == [None, None]

    session_info = await session_manager.get_session_info("shared-session")
    assert session_info is not None
    assert session_info.configuration in configurations
    assert session_info.user_metadata in metadata
    assert session_info.episode_memory_conf in params


@pytest.mark.asyncio
async def test_create_retries_when_conflicting_session_disappears(
    session_manager: SessionDataManagerSQL,
    episodic_memory_conf: EpisodicMemoryConf,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deleted conflict winner lets the pending creator insert its row."""
    original_execute = AsyncSession.execute
    insert_count = 0
    select_count = 0
    session_key = "disappearing-session"

    async def interleaved_execute(db_session: AsyncSession, statement, *args, **kwargs):
        nonlocal insert_count, select_count
        if statement.is_insert:
            insert_count += 1
            if insert_count == 1:
                await original_execute(
                    db_session,
                    insert(session_manager.SessionConfig).values(
                        session_key=session_key,
                        timestamp=0,
                        configuration={"owner": "other"},
                        param_data=episodic_memory_conf.model_dump(mode="json"),
                        description="",
                        user_metadata={},
                    ),
                )
        elif statement.is_select:
            select_count += 1
            if select_count == 2:
                await original_execute(
                    db_session,
                    delete(session_manager.SessionConfig).where(
                        session_manager.SessionConfig.session_key == session_key
                    ),
                )
        return await original_execute(db_session, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, "execute", interleaved_execute)
    await session_manager.create_or_validate_session(
        session_key, {"owner": "request"}, episodic_memory_conf, "", {}
    )
    session_info = await session_manager.get_session_info(session_key)
    assert session_info is not None
    assert session_info.configuration == {"owner": "request"}


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_field", ["configuration", "param", "metadata"])
async def test_create_or_validate_existing_session_with_conflicting_data_raises_error(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
    changed_field: str,
):
    """A reused key cannot silently keep a different configuration or metadata."""
    session_key = "session1"
    await session_manager.create_or_validate_session(
        session_key, {}, episodic_memory_conf, "", {}
    )
    config: dict[str, JsonValue] = (
        {"different": True} if changed_field == "configuration" else {}
    )
    metadata: dict[str, JsonValue] = (
        {"different": True} if changed_field == "metadata" else {}
    )
    param = episodic_memory_conf.model_copy(deep=True)
    if changed_field == "param":
        param.enabled = not param.enabled

    with pytest.raises(
        SessionAlreadyExistsError, match=f"Session '{session_key}' already exists"
    ):
        await session_manager.create_or_validate_session(
            session_key, config, param, "", metadata
        )


@pytest.mark.asyncio
async def test_delete_session(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test deleting an existing session."""
    session_key = "session_to_delete"
    await session_manager.create_or_validate_session(
        session_key,
        {},
        episodic_memory_conf,
        "",
        {},
    )

    # Verify it exists
    session_info = await session_manager.get_session_info(session_key)
    assert session_info is not None

    # Delete it
    await session_manager.delete_session(session_key)

    # Verify it's gone
    session_info = await session_manager.get_session_info(session_key)
    assert session_info is None


@pytest.mark.asyncio
async def test_delete_nonexistent_session_raises_error(
    session_manager: SessionDataManager,
):
    """Test that deleting a non-existent session raises a ValueError."""
    session_key = "nonexistent_session"
    with pytest.raises(
        SessionNotFoundError, match=f"Session '{session_key}' does not exist"
    ):
        await session_manager.delete_session(session_key)


@pytest.mark.asyncio
async def test_get_session_info_nonexistent_raises_error(
    session_manager: SessionDataManager,
):
    """Test that getting info for a non-existent session returns None."""
    session_key = "nonexistent_session"
    session_info = await session_manager.get_session_info(session_key)
    assert session_info is None


@pytest.mark.asyncio
async def test_get_sessions(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test retrieving session keys with and without filters."""
    # Create some sessions
    await session_manager.create_or_validate_session(
        "session1",
        {},
        episodic_memory_conf,
        "",
        {"tag": "A", "user": "1"},
    )
    await session_manager.create_or_validate_session(
        "session2",
        {},
        episodic_memory_conf,
        "",
        {"tag": "B", "user": "1"},
    )
    await session_manager.create_or_validate_session(
        "session3",
        {},
        episodic_memory_conf,
        "",
        {"tag": "A", "user": "2"},
    )

    # Get all sessions
    all_sessions = await session_manager.get_sessions()
    assert sorted(all_sessions) == ["session1", "session2", "session3"]

    # Filter by tag 'A'
    sessions_a = await session_manager.get_sessions(filters={"tag": "A"})
    assert sorted(sessions_a) == ["session1", "session3"]

    # Filter by user '1'
    sessions_user1 = await session_manager.get_sessions(filters={"user": "1"})
    assert sorted(sessions_user1) == ["session1", "session2"]

    # Filter by tag 'B' and user '1'
    sessions_b_user1 = await session_manager.get_sessions(
        filters={"tag": "B", "user": "1"},
    )
    assert sessions_b_user1 == ["session2"]

    # Filter with no matches
    no_match = await session_manager.get_sessions(filters={"tag": "C"})
    assert no_match == []


@pytest.mark.asyncio
async def test_get_sessions_filters_by_status(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test that a status filter excludes sessions in other states."""
    for session_key, tag in (("live", "A"), ("deleted", "A"), ("other", "B")):
        await session_manager.create_or_validate_session(
            session_key,
            {},
            episodic_memory_conf,
            "",
            {"tag": tag},
        )
    await session_manager.update_session_status(
        "deleted", SessionDataManager.SessionStatus.Deleted
    )

    active = await session_manager.get_sessions(
        status=SessionDataManager.SessionStatus.Active
    )
    assert sorted(active) == ["live", "other"]

    active_a = await session_manager.get_sessions(
        filters={"tag": "A"}, status=SessionDataManager.SessionStatus.Active
    )
    assert active_a == ["live"]

    all_sessions = await session_manager.get_sessions()
    assert sorted(all_sessions) == ["deleted", "live", "other"]


@pytest.mark.asyncio
async def test_get_sessions_empty(session_manager: SessionDataManager):
    """Test retrieving sessions when none exist."""
    sessions = await session_manager.get_sessions()
    assert sessions == []


@pytest.mark.asyncio
async def test_save_short_term_memory_new(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test saving short-term memory for a session for the first time."""
    session_key = "stm_session_1"
    await session_manager.create_or_validate_session(
        session_key,
        {},
        episodic_memory_conf,
        "",
        {},
    )

    summary = "This is a summary."
    last_seq = 10
    episode_num = 5

    await session_manager.save_short_term_memory(
        session_key,
        summary,
        last_seq,
        episode_num,
    )

    ret_summary, ret_ep_num, ret_last_seq = await session_manager.get_short_term_memory(
        session_key,
    )

    assert ret_summary == summary
    assert ret_last_seq == last_seq
    assert ret_ep_num == episode_num


@pytest.mark.asyncio
async def test_save_short_term_memory_update(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test updating existing short-term memory for a session."""
    session_key = "stm_session_2"
    await session_manager.create_or_validate_session(
        session_key,
        {},
        episodic_memory_conf,
        "",
        {},
    )

    # First save
    await session_manager.save_short_term_memory(session_key, "summary1", 1, 1)

    # Second save (update)
    summary = "This is an updated summary."
    last_seq = 20
    episode_num = 10
    await session_manager.save_short_term_memory(
        session_key,
        summary,
        last_seq,
        episode_num,
    )

    ret_summary, ret_ep_num, ret_last_seq = await session_manager.get_short_term_memory(
        session_key,
    )

    assert ret_summary == summary
    assert ret_last_seq == last_seq
    assert ret_ep_num == episode_num


@pytest.mark.asyncio
async def test_save_short_term_memory_for_nonexistent_session(
    session_manager: SessionDataManager,
):
    """Test that saving STM for a non-existent session raises a ValueError."""
    session_key = "nonexistent_session"
    with pytest.raises(
        SessionNotFoundError, match=f"Session '{session_key}' does not exist"
    ):
        await session_manager.save_short_term_memory(session_key, "summary", 1, 1)


@pytest.mark.asyncio
async def test_get_short_term_memory_nonexistent(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test that getting STM for which none has been saved raises a ValueError."""
    session_key = "session_no_stm"
    await session_manager.create_or_validate_session(
        session_key,
        {},
        episodic_memory_conf,
        "",
        {},
    )

    with pytest.raises(
        ValueError,
        match=f"session {session_key} does not have short term memory",
    ):
        await session_manager.get_short_term_memory(session_key)


@pytest.mark.asyncio
async def test_delete_session_cascades_to_short_term_memory(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test that deleting a session also deletes its associated short-term memory data."""
    session_key = "cascade_delete_session"
    await session_manager.create_or_validate_session(
        session_key,
        {},
        episodic_memory_conf,
        "",
        {},
    )
    await session_manager.save_short_term_memory(session_key, "summary", 1, 1)

    # Verify STM exists
    await session_manager.get_short_term_memory(session_key)

    # Delete the parent session
    await session_manager.delete_session(session_key)

    # Verify STM is also gone
    with pytest.raises(
        ValueError,
        match=f"session {session_key} does not have short term memory",
    ):
        await session_manager.get_short_term_memory(session_key)


@pytest.mark.asyncio
async def test_concurrent_episodic_config_updates_both_land(
    session_manager: SessionDataManagerSQL,
    episodic_memory_conf: EpisodicMemoryConf,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Two updates of different flags on one session both land.

    The first update to read the session is held there until the second
    reads it too, or for a second. An update that read the session without
    locking it would overwrite the other's flag with the value it read.
    """
    await session_manager.create_or_validate_session(
        "flags", {}, episodic_memory_conf, "", {}
    )
    held = asyncio.Event()
    second_read = asyncio.Event()
    original_execute = AsyncSession.execute

    async def interleaved_execute(db_session: AsyncSession, statement, *args, **kwargs):
        result = await original_execute(db_session, statement, *args, **kwargs)
        if statement.is_select:
            if not held.is_set():
                held.set()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(second_read.wait(), 1)
            else:
                second_read.set()
        return result

    monkeypatch.setattr(AsyncSession, "execute", interleaved_execute)
    await asyncio.wait_for(
        asyncio.gather(
            session_manager.update_session_episodic_config(
                "flags", long_term_memory_enabled=False
            ),
            session_manager.update_session_episodic_config(
                "flags", short_term_memory_enabled=False
            ),
        ),
        30,
    )
    monkeypatch.setattr(AsyncSession, "execute", original_execute)

    session_info = await session_manager.get_session_info("flags")
    assert session_info is not None
    assert not session_info.episode_memory_conf.long_term_memory_enabled
    assert not session_info.episode_memory_conf.short_term_memory_enabled


@pytest.mark.asyncio
async def test_update_and_get_session_status(
    session_manager: SessionDataManager,
    episodic_memory_conf: EpisodicMemoryConf,
):
    """Test updating session status and retrieving by status."""
    # Create sessions
    await session_manager.create_or_validate_session(
        "session_active_1", {}, episodic_memory_conf, "", {}
    )
    await session_manager.create_or_validate_session(
        "session_active_2", {}, episodic_memory_conf, "", {}
    )
    await session_manager.create_or_validate_session(
        "session_to_delete", {}, episodic_memory_conf, "", {}
    )

    # Verify default status is active
    active_sessions = await session_manager.get_sessions_by_status("active")
    assert len(active_sessions) == 3
    assert "session_active_1" in active_sessions
    assert "session_active_2" in active_sessions
    assert "session_to_delete" in active_sessions

    # Update status
    await session_manager.update_session_status("session_to_delete", "delete")

    # Verify status update
    session_info = await session_manager.get_session_info(
        "session_to_delete", status=SessionDataManager.SessionStatus.Deleted
    )
    assert session_info is not None
    assert session_info.status == "delete"

    # Verify filtering by status
    active_sessions = await session_manager.get_sessions_by_status("active")
    assert len(active_sessions) == 2
    assert "session_active_1" in active_sessions
    assert "session_active_2" in active_sessions
    assert "session_to_delete" not in active_sessions

    delete_sessions = await session_manager.get_sessions_by_status("delete")
    assert len(delete_sessions) == 1
    assert "session_to_delete" in delete_sessions
