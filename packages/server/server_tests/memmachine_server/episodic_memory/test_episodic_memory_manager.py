"""Tests for the EpisodicMemoryManager class."""

import asyncio
import gc
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest
import pytest_asyncio
from pydantic import JsonValue
from sqlalchemy.ext.asyncio import create_async_engine

from memmachine_server.common.configuration import Configuration
from memmachine_server.common.configuration.episodic_config import (
    EpisodicMemoryConf,
    EpisodicMemoryConfPartial,
    EventLongTermMemoryConf,
    LongTermMemoryConfPartial,
)
from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.errors import (
    EpisodicMemoryManagerClosedError,
    SessionDeletedError,
    SessionInUseError,
)
from memmachine_server.common.language_model import LanguageModel
from memmachine_server.common.metrics_factory import MetricsFactory
from memmachine_server.common.partition_registry import PartitionRegistry
from memmachine_server.common.resource_manager import CommonResourceManager
from memmachine_server.common.session_manager.session_data_manager_sql_impl import (
    SessionDataManagerSQL,
)
from memmachine_server.common.sql import enable_sqlite_explicit_begin
from memmachine_server.common.vector_store import VectorStore, VectorStoreSchema
from memmachine_server.episodic_memory.episodic_memory import (
    EpisodicMemory,
    EpisodicMemoryParams,
)
from memmachine_server.episodic_memory.episodic_memory_manager import (
    EpisodicMemoryManager,
    EpisodicMemoryManagerParams,
)
from memmachine_server.episodic_memory.event_memory.segment_store import SegmentStore
from memmachine_server.episodic_memory.long_term_memory.service_locator import (
    event_backend_indexed_properties,
)


@pytest_asyncio.fixture
async def db_engine():
    """Fixture for an in-memory SQLite async engine."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    enable_sqlite_explicit_begin(engine)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def mock_session_storage(db_engine):
    """Fixture for a mocked SessionDataManager."""
    storage = SessionDataManagerSQL(engine=db_engine)
    await storage.prepare()
    return storage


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

        def reset(self):
            pass

        def __getstate__(self):
            return {}

        def __setstate__(self, state):
            pass

    factory = MockMetricsFactory()
    return factory


@pytest.fixture
def mock_resource_manager(mock_metrics_factory):
    """Fixture for a mocked ResourceManager."""
    resource_manager = MagicMock(spec=CommonResourceManager)
    resource_manager.get_language_model.return_value = AsyncMock(spec=LanguageModel)
    resource_manager.get_metrics_factory.return_value = mock_metrics_factory
    return resource_manager


@pytest.fixture
def mock_episodic_memory_instance():
    """Fixture for a mocked EpisodicMemory instance."""
    mock_instance = AsyncMock(spec=EpisodicMemory)
    mock_instance.close = AsyncMock()
    mock_instance.delete_data = AsyncMock()
    return mock_instance


@pytest.fixture
def mock_episodic_memory_conf():
    """Fixture for a dummy EpisodicMemoryParams object."""
    return EpisodicMemoryConf(session_key="test_session", enabled=False)


@pytest.fixture
def mock_episodic_memory_manager_param(mock_session_storage, mock_resource_manager):
    """Fixture for EpisodicMemoryManagerParam."""
    return EpisodicMemoryManagerParams(
        instance_cache_size=10,
        max_life_time=3600,
        resource_manager=mock_resource_manager,
        session_data_manager=mock_session_storage,
    )


@pytest_asyncio.fixture
async def manager(mock_episodic_memory_manager_param):
    """Fixture for an EpisodicMemoryManager instance."""
    return EpisodicMemoryManager(params=mock_episodic_memory_manager_param)


@pytest.mark.asyncio
async def test_default_cache_shares_only_while_requests_are_active(
    mock_session_storage, mock_resource_manager, mock_episodic_memory_conf
):
    """The default zero capacity closes an instance after its last user exits."""
    params = EpisodicMemoryManagerParams(
        resource_manager=mock_resource_manager,
        session_data_manager=mock_session_storage,
    )
    manager = EpisodicMemoryManager(params)
    memories = [AsyncMock(spec=EpisodicMemory) for _ in range(2)]

    with (
        patch(
            "memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory",
            side_effect=memories,
        ),
        patch(
            "memmachine_server.episodic_memory.episodic_memory_manager.episodic_memory_params_from_config",
            new_callable=AsyncMock,
            return_value=MagicMock(spec=EpisodicMemoryParams),
        ),
    ):
        async with manager.create_episodic_memory(
            "session", mock_episodic_memory_conf, "", {}
        ) as first:
            async with manager.open_episodic_memory("session") as shared:
                assert shared is first
            memories[0].close.assert_not_awaited()
        memories[0].close.assert_awaited_once()

        async with manager.open_episodic_memory("session") as reopened:
            assert reopened is memories[1]
        memories[1].close.assert_awaited_once()

    await manager.close()


@pytest.mark.asyncio
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_create_episodic_memory_success(
    mock_episodic_memory_cls,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Test successfully creating a new episodic memory instance."""
    session_key = "new_session"
    description = "A new test session"
    metadata: dict[str, JsonValue] = {"owner": "tester"}
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    # Patch the service locator function
    with patch(
        "memmachine_server.episodic_memory.episodic_memory_manager.episodic_memory_params_from_config",
        new_callable=AsyncMock,
    ) as mock_params_from_config:
        mock_params_from_config.return_value = MagicMock(spec=EpisodicMemoryParams)

        async with manager.create_episodic_memory(
            session_key,
            mock_episodic_memory_conf,
            description,
            metadata,
        ) as instance:
            assert instance is mock_episodic_memory_instance
            mock_params_from_config.assert_awaited_once_with(
                mock_episodic_memory_conf,
                manager._resource_manager,
            )
            mock_episodic_memory_cls.assert_called_once_with(
                mock_params_from_config.return_value,
            )
            assert (
                await manager._instance_cache.get_ref_count(session_key) == 1
            )  # 1 from add

    assert (
        await manager._instance_cache.get_ref_count(session_key) == 0
    )  # put is called


@pytest.mark.asyncio
async def test_create_episodic_memory_matching_session_succeeds(
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
):
    """Creating an episodic memory twice accepts matching session data."""
    session_key = "existing_session"
    async with (
        manager.create_episodic_memory(
            session_key,
            mock_episodic_memory_conf,
            "",
            {},
        ) as original,
        manager.create_episodic_memory(
            session_key,
            mock_episodic_memory_conf,
            "",
            {},
        ) as repeated,
    ):
        assert repeated is original
        assert await manager.get_session_info(session_key) is not None


@pytest.mark.asyncio
async def test_create_or_open_episodic_memory_success(
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
):
    """Test successfully creating or opening an episodic memory instance."""
    session_key = "create_or_open_session"
    description = "A test session"
    metadata: dict[str, JsonValue] = {"owner": "tester"}

    # Create a new session
    async with manager.open_or_create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        description,
        metadata,
    ) as instance:
        assert instance is not None
        assert (
            await manager._instance_cache.get_ref_count(session_key) == 1
        )  # 1 from add

    # Open the same session again
    async with manager.open_or_create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        description,
        metadata,
    ) as instance:
        assert instance is not None
        assert (
            await manager._instance_cache.get_ref_count(session_key) == 1
        )  # 1 from open

    assert (
        await manager._instance_cache.get_ref_count(session_key) == 0
    )  # put is called
    await manager.close_session(session_key)

    # Open the same session again, should load from storage
    async with manager.open_or_create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        description,
        metadata,
    ) as instance:
        assert instance is not None
        assert (
            await manager._instance_cache.get_ref_count(session_key) == 1
        )  # 1 from add


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [False, True])
async def test_open_or_create_handles_session_created_during_insert(
    manager: EpisodicMemoryManager,
    mock_session_storage: SessionDataManagerSQL,
    monkeypatch: pytest.MonkeyPatch,
    deleted: bool,
) -> None:
    """A concurrent creator's stored configuration and status win."""
    session_key = "racing-session"
    requested_conf = EpisodicMemoryConf(session_key=session_key, enabled=False)
    stored_conf = EpisodicMemoryConf(session_key=session_key, enabled=True)
    original_create = mock_session_storage.create_or_validate_session

    async def create_after_other_worker(
        key: str,
        configuration: dict[str, JsonValue],
        param: EpisodicMemoryConf,
        description: str,
        metadata: dict[str, JsonValue],
    ) -> None:
        await original_create(key, {"source": "other"}, stored_conf, "", {})
        if deleted:
            await mock_session_storage.update_session_status(key, "delete")
        await original_create(key, configuration, param, description, metadata)

    monkeypatch.setattr(
        mock_session_storage, "create_or_validate_session", create_after_other_worker
    )
    with (
        patch(
            "memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory"
        ) as memory_class,
        patch(
            "memmachine_server.episodic_memory.episodic_memory_manager.episodic_memory_params_from_config",
            new_callable=AsyncMock,
        ) as params_from_config,
    ):
        if deleted:
            with pytest.raises(SessionDeletedError):
                async with manager.open_or_create_episodic_memory(
                    session_key, requested_conf, "", {}
                ):
                    pass
            memory_class.assert_not_called()
        else:
            async with manager.open_or_create_episodic_memory(
                session_key, requested_conf, "", {}
            ) as memory:
                assert memory is memory_class.return_value
            params_from_config.assert_awaited_once_with(
                stored_conf, manager._resource_manager
            )


@pytest.mark.asyncio
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.episodic_memory_params_from_config",
    new_callable=AsyncMock,
)
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_open_episodic_memory_new_instance(
    mock_episodic_memory_cls,
    mock_params_from_config,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Test opening a session for the first time, loading it from storage."""
    session_key = "session_to_open"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance
    mock_params = MagicMock(spec=EpisodicMemoryParams)
    mock_params_from_config.return_value = mock_params

    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ) as instance:
        assert instance is mock_episodic_memory_instance
    await manager.close_session(session_key)

    # Reset mocks to test the 'open' logic in isolation
    mock_episodic_memory_cls.reset_mock()
    mock_params_from_config.reset_mock()

    async with manager.open_episodic_memory(session_key) as instance:
        assert instance is mock_episodic_memory_instance
        mock_params_from_config.assert_awaited_once()
        mock_episodic_memory_cls.assert_called_once_with(mock_params)
        assert await manager._instance_cache.get_ref_count(session_key) == 1

    assert await manager._instance_cache.get_ref_count(session_key) == 0


@pytest.mark.asyncio
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.episodic_memory_params_from_config",
    new_callable=AsyncMock,
)
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_concurrent_first_opens_of_a_session_build_one_instance_and_free_its_lock(
    mock_episodic_memory_cls,
    mock_params_from_config,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Two opens of a session that no request holds share the session's lock,
    so one builds the instance and the other gets it from the cache; once
    both end, the manager keeps no lock for the session."""
    session_key = "session_to_open"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance
    async with manager.create_episodic_memory(
        session_key, mock_episodic_memory_conf, "", {}
    ):
        pass
    await manager.close_session(session_key)
    mock_episodic_memory_cls.reset_mock()
    building = asyncio.Event()
    release = asyncio.Event()

    async def slow_params(*args, **kwargs) -> MagicMock:
        building.set()
        await release.wait()
        return MagicMock(spec=EpisodicMemoryParams)

    mock_params_from_config.side_effect = slow_params

    async def open_once() -> object:
        async with manager.open_episodic_memory(session_key) as instance:
            return instance

    first = asyncio.create_task(open_once())
    await building.wait()
    second = asyncio.create_task(open_once())
    await asyncio.sleep(0)
    release.set()

    assert await first is mock_episodic_memory_instance
    assert await second is mock_episodic_memory_instance
    mock_episodic_memory_cls.assert_called_once()
    gc.collect()
    assert session_key not in manager._session_locks


@pytest.mark.asyncio
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_open_episodic_memory_cached_instance(
    mock_episodic_memory_cls,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Test opening a session that is already in the cache."""
    session_key = "cached_session"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    # Pre-populate the cache
    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ):
        pass

    mock_episodic_memory_cls.assert_called_once()
    mock_episodic_memory_cls.reset_mock()

    # Open it again
    async with manager.open_episodic_memory(session_key) as instance:
        assert instance is mock_episodic_memory_instance
        # Should not call storage or create again
        mock_episodic_memory_cls.assert_not_called()
        assert await manager._instance_cache.get_ref_count(session_key) == 1

    assert await manager._instance_cache.get_ref_count(session_key) == 0


@pytest.mark.asyncio
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.delete_long_term_memory_storage"
)
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_delete_episodic_session_not_in_use(
    mock_episodic_memory_cls,
    mock_delete_storage,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Test deleting a session that is not currently in use."""
    session_key = "session_to_delete"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    # Create and release the session so it's in cache but not in use
    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ):
        pass

    assert await manager._instance_cache.get_ref_count(session_key) == 0

    await manager.delete_episodic_session(session_key)

    # The idle instance is closed; the session configures no long-term
    # memory, so there is no storage to delete.
    assert await manager._instance_cache.get(session_key) is None
    mock_episodic_memory_instance.close.assert_awaited_once()
    mock_delete_storage.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("instance_cache_size", [0, 100])
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.delete_long_term_memory_storage"
)
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_delete_episodic_session_in_use_raises_error(
    mock_episodic_memory_cls,
    mock_delete_storage,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
    instance_cache_size: int,
):
    """Refused deletes preserve references and can be retried after release."""
    session_key = "session_to_delete"
    manager._instance_cache.capacity = instance_cache_size
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    # Create and release the session so it's in cache but not in use
    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ):
        assert await manager._instance_cache.get_ref_count(session_key) == 1
        with pytest.raises(
            SessionInUseError,
            match=f"Session '{session_key}' is in use",
        ):
            await manager.delete_episodic_session(session_key)
        assert await manager._instance_cache.get_ref_count(session_key) == 1
        mock_delete_storage.assert_not_awaited()

    expected_ref_count = 0 if instance_cache_size else -1
    assert (
        await manager._instance_cache.get_ref_count(session_key) == expected_ref_count
    )

    await manager.delete_episodic_session(session_key)
    assert await manager._instance_cache.get(session_key) is None


@pytest.mark.asyncio
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.delete_long_term_memory_storage"
)
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_delete_episodic_session_not_in_cache(
    mock_episodic_memory_cls,
    mock_delete_storage,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Test deleting a session that exists in storage but not in the cache."""
    session_key = "not_in_cache_session"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ):
        pass
    await manager.close_session(session_key)

    mock_episodic_memory_cls.assert_called_once()
    mock_episodic_memory_instance.close.assert_awaited_once()
    mock_episodic_memory_cls.reset_mock()
    mock_episodic_memory_instance.reset_mock()

    await manager.delete_episodic_session(session_key)

    # Deleting builds no memory; the session configures no long-term memory,
    # so there is no storage to delete.
    mock_episodic_memory_cls.assert_not_called()
    mock_episodic_memory_instance.close.assert_not_awaited()
    mock_delete_storage.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("long_term_memory_enabled", [True, False])
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.delete_long_term_memory_storage"
)
async def test_deleting_a_session_deletes_the_long_term_storage_its_configuration_names(
    mock_delete_storage,
    manager: EpisodicMemoryManager,
    mock_session_storage,
    mock_resource_manager,
    long_term_memory_enabled: bool,
):
    """The long-term storage the stored configuration names is deleted, even after long-term memory was disabled.

    A session can write long-term memory and then have it disabled, so its
    storage may hold data whatever the flag says now.
    """
    session_key = "configured_session"
    long_term_memory = EventLongTermMemoryConf(session_id=session_key)
    await mock_session_storage.create_or_validate_session(
        session_key,
        {},
        EpisodicMemoryConf(
            session_key=session_key,
            long_term_memory=long_term_memory,
            long_term_memory_enabled=long_term_memory_enabled,
        ),
        "",
        {},
    )

    await manager.delete_episodic_session(session_key)

    mock_delete_storage.assert_awaited_once_with(
        long_term_memory, mock_resource_manager
    )


@pytest.mark.asyncio
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.delete_long_term_memory_storage"
)
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
@patch(
    "memmachine_server.episodic_memory.episodic_memory_manager.episodic_memory_params_from_config"
)
async def test_deleting_a_cached_idle_session_closes_it_and_deletes_its_long_term_storage(
    mock_params_from_config,
    mock_episodic_memory_cls,
    mock_delete_storage,
    manager: EpisodicMemoryManager,
    mock_resource_manager,
    mock_episodic_memory_instance,
):
    """A cached idle instance is closed, and the long-term storage its stored configuration names is deleted."""
    session_key = "cached_session"
    long_term_memory = EventLongTermMemoryConf(session_id=session_key)
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance
    async with manager.create_episodic_memory(
        session_key,
        EpisodicMemoryConf(session_key=session_key, long_term_memory=long_term_memory),
        "",
        {},
    ):
        pass
    assert await manager._instance_cache.get_ref_count(session_key) == 0

    await manager.delete_episodic_session(session_key)

    assert await manager._instance_cache.get(session_key) is None
    mock_episodic_memory_instance.close.assert_awaited_once()
    mock_delete_storage.assert_awaited_once_with(
        long_term_memory, mock_resource_manager
    )


@pytest.mark.asyncio
async def test_deleting_an_event_session_creates_none_of_its_partitions(
    manager: EpisodicMemoryManager,
    mock_session_storage,
    mock_resource_manager,
):
    """A session with no open instance has its partition deleted by name, without getting or creating it."""
    session_key = "event_session"
    mock_resource_manager.config = create_autospec(Configuration, instance=True)
    mock_resource_manager.config.episodic_memory = EpisodicMemoryConfPartial(
        long_term_memory=LongTermMemoryConfPartial(
            backend="event",
            vector_store="vs",
            segment_store="ss",
            partition_registry="pr",
            embedder="e",
        )
    )
    vector_store = create_autospec(VectorStore, instance=True)
    vector_store.store_schema = VectorStoreSchema(
        vector_dimensions=3,
        similarity_metric=SimilarityMetric.COSINE,
        indexed_properties=event_backend_indexed_properties(),
    )
    segment_store = create_autospec(SegmentStore, instance=True)
    embedder = create_autospec(Embedder, instance=True)
    embedder.dimensions = 3
    embedder.similarity_metric = SimilarityMetric.COSINE
    mock_resource_manager.get_vector_store.return_value = vector_store
    mock_resource_manager.get_segment_store.return_value = segment_store
    partition_registry = create_autospec(PartitionRegistry, instance=True)
    mock_resource_manager.get_partition_registry.return_value = partition_registry
    mock_resource_manager.get_embedder.return_value = embedder
    await mock_session_storage.create_or_validate_session(
        session_key,
        {},
        EpisodicMemoryConf(
            session_key=session_key,
            long_term_memory=EventLongTermMemoryConf(session_id=session_key),
        ),
        "",
        {},
    )

    await manager.delete_episodic_session(session_key)

    partition_registry.unregister.assert_awaited_once_with(session_key)
    partition_registry.resolve.assert_not_awaited()
    partition_registry.reserve.assert_not_awaited()
    vector_store.create_partition.assert_not_awaited()
    segment_store.create_partition.assert_not_awaited()
    segment_store.get_partition.assert_not_awaited()


@pytest.mark.asyncio
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_close_session_not_in_use(
    mock_episodic_memory_cls,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Test closing a session that is cached but not in use."""
    session_key = "session_to_close"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ):
        pass  # Enters and exits context, ref_count becomes 0

    await manager.close_session(session_key)

    mock_episodic_memory_instance.close.assert_awaited_once()
    assert await manager._instance_cache.get(session_key) is None


@pytest.mark.asyncio
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_close_session_in_use_raises_error(
    mock_episodic_memory_cls,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
):
    """Test closing a session in use raise a RuntimeError."""
    session_key = "session_to_close"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ):
        with pytest.raises(
            SessionInUseError, match=f"Session '{session_key}' is in use"
        ):
            await manager.close_session(session_key)


@pytest.mark.asyncio
async def test_manager_close(manager: EpisodicMemoryManager, mock_episodic_memory_conf):
    """Test the main close method of the manager."""
    session_key1 = "s1"
    session_key2 = "s2"
    mock_instance1 = AsyncMock(spec=EpisodicMemory, name="instance1")
    mock_instance2 = AsyncMock(spec=EpisodicMemory, name="instance2")

    with patch(
        "memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory",
        side_effect=[mock_instance1, mock_instance2],
    ):
        # Create two sessions and leave them in the cache
        async with manager.create_episodic_memory(
            session_key1,
            mock_episodic_memory_conf,
            "",
            {},
        ):
            pass
        async with manager.create_episodic_memory(
            session_key2,
            mock_episodic_memory_conf,
            "",
            {},
        ):
            pass

    await manager.close()

    # Verify instances were closed and removed from cache
    mock_instance1.close.assert_awaited_once()
    mock_instance2.close.assert_awaited_once()
    assert await manager._instance_cache.get(session_key1) is None
    assert await manager._instance_cache.get(session_key2) is None

    # Verify manager is in a closed state
    with pytest.raises(
        EpisodicMemoryManagerClosedError, match="The EpisodicMemoryManager is closed"
    ):
        async with manager.open_episodic_memory("any_session"):
            pass


@pytest.mark.asyncio
async def test_manager_methods_after_close_raise_error(manager: EpisodicMemoryManager):
    """Test that all public methods raise RuntimeError after the manager is closed."""
    await manager.close()

    close_err_msg = "The EpisodicMemoryManager is closed"

    with pytest.raises(EpisodicMemoryManagerClosedError, match=close_err_msg):
        async with manager.create_episodic_memory("s", MagicMock(), "", {}):
            pass

    with pytest.raises(EpisodicMemoryManagerClosedError, match=close_err_msg):
        async with manager.open_episodic_memory("s"):
            pass

    with pytest.raises(EpisodicMemoryManagerClosedError, match=close_err_msg):
        await manager.delete_episodic_session("s")

    with pytest.raises(EpisodicMemoryManagerClosedError, match=close_err_msg):
        await manager.close_session("s")


@pytest.mark.asyncio
@patch("memmachine_server.episodic_memory.episodic_memory_manager.EpisodicMemory")
async def test_open_deleted_session_raises_error(
    mock_episodic_memory_cls,
    manager: EpisodicMemoryManager,
    mock_episodic_memory_conf,
    mock_episodic_memory_instance,
    mock_session_storage,
):
    """Test that opening a deleted session raises SessionDeletedError."""
    session_key = "deleted_session"
    mock_episodic_memory_cls.return_value = mock_episodic_memory_instance

    # Create session
    async with manager.create_episodic_memory(
        session_key,
        mock_episodic_memory_conf,
        "",
        {},
    ):
        pass

    # Close session to ensure it is removed from cache
    await manager.close_session(session_key)

    # Mark session as deleted
    await mock_session_storage.update_session_status(session_key, "delete")

    # Try to open via open_episodic_memory
    with pytest.raises(
        SessionDeletedError, match=f"Session '{session_key}' has been deleted"
    ):
        async with manager.open_episodic_memory(session_key):
            pass

    # Try to open via open_or_create_episodic_memory
    with pytest.raises(
        SessionDeletedError, match=f"Session '{session_key}' has been deleted"
    ):
        async with manager.open_or_create_episodic_memory(
            session_key,
            mock_episodic_memory_conf,
            "",
            {},
        ):
            pass
