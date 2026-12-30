"""Unit tests for service_locator helpers."""

from datetime import UTC, datetime
from unittest.mock import NonCallableMagicMock, create_autospec, sentinel
from uuid import uuid4

import pytest

from memmachine_server.common.configuration import Configuration
from memmachine_server.common.configuration.episodic_config import (
    DeclarativeLongTermMemoryConf,
    EpisodicMemoryConfPartial,
    EventLongTermMemoryConf,
    LongTermMemoryConfPartial,
)
from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.episode_store import EpisodeStorage
from memmachine_server.common.errors import ConfigurationError
from memmachine_server.common.partition_registry import (
    PartitionAlreadyExistsError,
    PartitionCreateAttemptsExhaustedError,
    PartitionDeletedError,
    PartitionPendingError,
    PartitionRegistry,
    Registration,
    validate_partition_name,
)
from memmachine_server.common.reranker import Reranker
from memmachine_server.common.resource_manager import CommonResourceManager
from memmachine_server.common.vector_graph_store import VectorGraphStore
from memmachine_server.common.vector_store import (
    VectorStore,
    VectorStorePartition,
    VectorStoreSchema,
)
from memmachine_server.episodic_memory.declarative_memory.data_types import (
    Episode as DeclarativeMemoryEpisode,
)
from memmachine_server.episodic_memory.event_memory.event_memory import (
    EventMemory,
    EventMemoryPartition,
)
from memmachine_server.episodic_memory.event_memory.segment_store import (
    SegmentStore,
    SegmentStorePartition,
)
from memmachine_server.episodic_memory.long_term_memory import service_locator
from memmachine_server.episodic_memory.long_term_memory.service_locator import (
    create_event_memory_storage,
    delete_event_memory_storage,
    delete_long_term_memory_storage,
    event_backend_indexed_properties,
    event_backend_vector_store,
    long_term_memory_from_config,
    partition_name_for_session,
)


def test_a_session_id_the_name_rule_accepts_is_the_partition_name():
    for session_id in ("abc_123", "Session-Mixed-Case-123", "org/project", "日本語"):
        assert partition_name_for_session(session_id) == session_id


@pytest.mark.parametrize(
    "session_id", ["", "nul\x00", "a" * 256], ids=["empty", "nul", "too_long"]
)
def test_a_session_id_the_name_rule_refuses_is_hashed(session_id: str):
    name = partition_name_for_session(session_id)

    assert name != session_id
    validate_partition_name(name)
    assert partition_name_for_session(session_id) == name


def test_distinct_hashed_session_ids_name_distinct_partitions():
    assert partition_name_for_session("a" * 256) != partition_name_for_session(
        "b" * 256
    )


@pytest.mark.asyncio
async def test_every_backend_and_embedder_name_the_one_event_store():
    """The event store's name is fixed, whatever the backend and embedder."""
    names = set()
    for vector_store, embedder_id in (("vs_a", "e"), ("vs_b", "e"), ("vs_a", "f")):
        resource_manager = _deployment_resource_manager(
            LongTermMemoryConfPartial(
                backend="event",
                vector_store=vector_store,
                segment_store="ss",
                partition_registry="pr",
                embedder=embedder_id,
            )
        )
        await event_backend_vector_store(resource_manager)
        names.add(
            resource_manager.get_vector_store.await_args.kwargs["vector_store_name"]
        )

    assert names == {"event_memory"}


def _deployment_resource_manager(
    deployment: LongTermMemoryConfPartial | None,
) -> NonCallableMagicMock:
    """A resource manager whose deployment configures `deployment`, whose registry resolves every name, and whose stores answer autospec handles."""
    vector_store = create_autospec(VectorStore, instance=True)
    vector_store.store_schema = VectorStoreSchema(
        vector_dimensions=3,
        similarity_metric=SimilarityMetric.COSINE,
        indexed_properties=event_backend_indexed_properties(),
    )
    embedder = create_autospec(Embedder, instance=True)
    embedder.dimensions = 3
    embedder.similarity_metric = SimilarityMetric.COSINE
    resource_manager = create_autospec(CommonResourceManager, instance=True)
    resource_manager.config = create_autospec(Configuration, instance=True)
    resource_manager.config.episodic_memory = EpisodicMemoryConfPartial(
        long_term_memory=deployment
    )
    resource_manager.config.event_memory_ids.side_effect = lambda: (
        Configuration.event_memory_ids(resource_manager.config)
    )
    vector_store.get_partition.return_value = create_autospec(
        VectorStorePartition, instance=True
    )
    vector_store.purge_partition.return_value = False
    resource_manager.get_vector_store.return_value = vector_store
    segment_store = create_autospec(SegmentStore, instance=True)
    segment_store.get_partition.return_value = create_autospec(
        SegmentStorePartition, instance=True
    )
    segment_store.purge_partition.return_value = False
    resource_manager.get_segment_store.return_value = segment_store
    registration = create_autospec(Registration, instance=True)
    registration.partition_uuid = uuid4()
    partition_registry = create_autospec(PartitionRegistry, instance=True)
    partition_registry.resolve.return_value = registration
    resource_manager.get_partition_registry.return_value = partition_registry
    resource_manager.get_embedder.return_value = embedder
    resource_manager.get_episode_storage.return_value = create_autospec(
        EpisodeStorage, instance=True
    )
    resource_manager.get_metrics_factory.return_value = None
    return resource_manager


_DEPLOYMENT = LongTermMemoryConfPartial(
    backend="event",
    vector_store="vs",
    segment_store="ss",
    partition_registry="pr",
    embedder="e",
)


@pytest.mark.asyncio
async def test_event_params_get_the_session_partition_from_the_event_store():
    """Event memory resolves the session's partition in the deployment's registry and gets its handles from the deployment's segment and vector stores."""
    resource_manager = _deployment_resource_manager(_DEPLOYMENT)
    config = EventLongTermMemoryConf(session_id="raced")

    long_term_memory = await long_term_memory_from_config(config, resource_manager)

    segment_store = resource_manager.get_segment_store.return_value
    vector_store = resource_manager.get_vector_store.return_value
    partition = long_term_memory._memory
    assert isinstance(partition, EventMemoryPartition)
    assert partition.similarity_metric is SimilarityMetric.COSINE
    partition_registry = resource_manager.get_partition_registry.return_value
    partition_registry.resolve.assert_awaited_once_with("raced")
    partition_uuid = partition_registry.resolve.return_value.partition_uuid
    segment_store.get_partition.assert_awaited_once_with(partition_uuid)
    vector_store.get_partition.assert_awaited_once_with(partition_uuid)
    assert partition._segment_store_partition is (
        segment_store.get_partition.return_value
    )
    assert partition._vector_store_partition is vector_store.get_partition.return_value
    registry_call = resource_manager.get_partition_registry.await_args
    assert registry_call is not None
    assert registry_call.args == ("pr",)
    assert registry_call.kwargs["partition_namespace"] == "event_memory"
    assert registry_call.kwargs["tombstone_retention_seconds"] == 86400
    # The namespace's purge rounds run over the stores the partition is in.
    assert registry_call.kwargs["partitioned_stores"] == [segment_store, vector_store]
    resource_manager.get_vector_store.assert_awaited_once_with(
        "vs",
        vector_store_name="event_memory",
        store_schema=VectorStoreSchema(
            vector_dimensions=3,
            similarity_metric=SimilarityMetric.COSINE,
            indexed_properties=event_backend_indexed_properties(),
        ),
    )


@pytest.mark.asyncio
async def test_event_params_uses_the_deployments_stores_whatever_a_saved_session_names():
    """A session saved with its own stores and embedder is served from the deployment's."""
    resource_manager = _deployment_resource_manager(_DEPLOYMENT)
    config = EventLongTermMemoryConf.model_validate(
        {
            "session_id": "s",
            "vector_store": "other_vs",
            "segment_store": "other_ss",
            "embedder": "other_e",
        }
    )

    await long_term_memory_from_config(config, resource_manager)

    assert resource_manager.get_vector_store.await_args.args == ("vs",)
    resource_manager.get_segment_store.assert_awaited_once_with("ss")
    assert {call.args[0] for call in resource_manager.get_embedder.await_args_list} == {
        "e"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        None,
        LongTermMemoryConfPartial(
            backend="declarative", vector_graph_store="g", embedder="e"
        ),
    ],
    ids=["no_long_term_memory", "declarative_memory"],
)
async def test_event_params_refuses_a_session_of_a_deployment_without_event_memory(
    deployment: LongTermMemoryConfPartial | None,
):
    resource_manager = _deployment_resource_manager(deployment)
    config = EventLongTermMemoryConf(session_id="s")

    with pytest.raises(ConfigurationError, match="no event memory"):
        await long_term_memory_from_config(config, resource_manager)

    resource_manager.get_vector_store.assert_not_awaited()
    resource_manager.get_segment_store.assert_not_awaited()


@pytest.mark.asyncio
async def test_deleting_an_event_sessions_storage_deletes_its_partition_without_getting_or_creating_it():
    """A session's partition is deleted by name, without getting or creating it."""
    resource_manager = _deployment_resource_manager(_DEPLOYMENT)
    config = EventLongTermMemoryConf(session_id="s")

    await delete_long_term_memory_storage(config, resource_manager)

    partition_registry = resource_manager.get_partition_registry.return_value
    vector_store = resource_manager.get_vector_store.return_value
    segment_store = resource_manager.get_segment_store.return_value
    partition_registry.unregister.assert_awaited_once_with("s")
    partition_registry.resolve.assert_not_awaited()
    partition_registry.reserve.assert_not_awaited()
    vector_store.create_partition.assert_not_awaited()
    segment_store.create_partition.assert_not_awaited()
    # Purge rounds reclaim the records; the delete path purges nothing.
    vector_store.purge_partition.assert_not_awaited()
    segment_store.purge_partition.assert_not_awaited()


@pytest.mark.asyncio
async def test_creating_a_sessions_event_memory_storage_creates_its_partition_in_both_stores():
    resource_manager = _deployment_resource_manager(_DEPLOYMENT)
    partition_registry = resource_manager.get_partition_registry.return_value
    reservation = partition_registry.reserve.return_value
    reservation.partition_uuid = uuid4()

    await create_event_memory_storage("s", resource_manager)

    partition_registry.reserve.assert_awaited_once_with("s")
    resource_manager.get_vector_store.return_value.create_partition.assert_awaited_once_with(
        reservation.partition_uuid
    )
    resource_manager.get_segment_store.return_value.create_partition.assert_awaited_once()
    reservation.confirm.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_deleting_a_sessions_event_memory_storage_deletes_its_partition_by_name():
    resource_manager = _deployment_resource_manager(_DEPLOYMENT)

    await delete_event_memory_storage("s", resource_manager)

    partition_registry = resource_manager.get_partition_registry.return_value
    partition_registry.unregister.assert_awaited_once_with("s")
    partition_registry.reserve.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [None, _DEPLOYMENT.model_copy(update={"partition_registry": None})],
    ids=["no_long_term_memory", "no_partition_registry"],
)
async def test_a_deployment_without_event_memory_has_no_event_memory_storage(
    deployment,
):
    resource_manager = _deployment_resource_manager(deployment)

    await create_event_memory_storage("s", resource_manager)
    await delete_event_memory_storage("s", resource_manager)

    resource_manager.get_partition_registry.assert_not_awaited()
    resource_manager.get_segment_store.assert_not_awaited()
    resource_manager.get_vector_store.assert_not_awaited()


@pytest.mark.asyncio
async def test_event_memory_without_a_registry_database_is_refused():
    resource_manager = _deployment_resource_manager(
        _DEPLOYMENT.model_copy(update={"partition_registry": None})
    )
    config = EventLongTermMemoryConf(session_id="s")

    with pytest.raises(ConfigurationError, match="no event memory"):
        await long_term_memory_from_config(config, resource_manager)


@pytest.mark.asyncio
async def test_deleting_a_declarative_sessions_storage_deletes_its_episodes(
    monkeypatch: pytest.MonkeyPatch,
):
    """The declarative backend deletes the episodes its memory of the session matches."""
    declarative_memory_cls = create_autospec(service_locator.DeclarativeMemory)
    monkeypatch.setattr(service_locator, "DeclarativeMemory", declarative_memory_cls)
    declarative_memory = declarative_memory_cls.return_value
    episodes = [
        create_autospec(DeclarativeMemoryEpisode, instance=True, uid=uid)
        for uid in ("a", "b")
    ]
    declarative_memory.get_matching_episodes.return_value = episodes
    resource_manager = create_autospec(CommonResourceManager, instance=True)
    resource_manager.get_vector_graph_store.return_value = create_autospec(
        VectorGraphStore, instance=True
    )
    resource_manager.get_embedder.return_value = create_autospec(
        Embedder, instance=True
    )
    resource_manager.get_reranker.return_value = create_autospec(
        Reranker, instance=True
    )
    config = DeclarativeLongTermMemoryConf(
        session_id="s", vector_graph_store="g", embedder="e", reranker="r"
    )

    await delete_long_term_memory_storage(config, resource_manager)

    (params,) = declarative_memory_cls.call_args.args
    assert params.session_id == "s"
    assert (
        params.vector_graph_store
        is resource_manager.get_vector_graph_store.return_value
    )
    declarative_memory.get_matching_episodes.assert_awaited_once_with()
    (deleted,) = declarative_memory.delete_episodes.await_args.args
    assert list(deleted) == ["a", "b"]


@pytest.fixture
def no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_locator, "_GET_OR_CREATE_RETRY_DELAY_SECONDS", 0)


def _event_memory() -> NonCallableMagicMock:
    """An event memory where no partition holds a name until the first creation, and every creation succeeds."""
    event_memory = create_autospec(EventMemory, instance=True)
    created = False

    async def get_partition(partition_name: str) -> object:
        return sentinel.created if created else None

    async def create_partition(partition_name: str) -> None:
        nonlocal created
        created = True

    event_memory.get_partition.side_effect = get_partition
    event_memory.create_partition.side_effect = create_partition
    return event_memory


def _pending() -> PartitionPendingError:
    return PartitionPendingError("event_memory", "p", uuid4(), datetime.now(UTC), 0)


@pytest.mark.asyncio
async def test_get_or_create_answers_a_live_partition_without_creating():
    event_memory = _event_memory()
    event_memory.get_partition.side_effect = [sentinel.live]

    partition = await service_locator._get_or_create_event_memory_partition(
        event_memory, "p"
    )

    assert partition is sentinel.live
    event_memory.create_partition.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_creates_the_partition_when_no_partition_holds_the_name():
    event_memory = _event_memory()

    partition = await service_locator._get_or_create_event_memory_partition(
        event_memory, "p"
    )

    assert partition is sentinel.created
    event_memory.create_partition.assert_awaited_once_with("p")
    assert event_memory.get_partition.await_count == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_retry_delay")
async def test_get_or_create_waits_for_a_pending_partition():
    event_memory = _event_memory()
    event_memory.get_partition.side_effect = [_pending(), _pending(), sentinel.live]

    partition = await service_locator._get_or_create_event_memory_partition(
        event_memory, "p"
    )

    assert partition is sentinel.live
    assert event_memory.get_partition.await_count == 3
    event_memory.create_partition.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_retry_delay")
async def test_get_or_create_reports_a_partition_that_stays_pending():
    event_memory = _event_memory()
    pending = _pending()
    event_memory.get_partition.side_effect = pending

    with pytest.raises(PartitionPendingError) as still_pending:
        await service_locator._get_or_create_event_memory_partition(event_memory, "p")

    assert still_pending.value is pending
    assert (
        event_memory.get_partition.await_count
        == service_locator._MAX_GET_OR_CREATE_ATTEMPTS
    )
    event_memory.create_partition.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_retry_delay")
async def test_get_or_create_creates_again_after_a_deletion_during_creation():
    event_memory = _event_memory()
    create_partition = event_memory.create_partition.side_effect
    attempts = 0

    async def deleted_once(partition_name: str) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PartitionDeletedError("event_memory", "p", uuid4())
        await create_partition(partition_name)

    event_memory.create_partition.side_effect = deleted_once

    partition = await service_locator._get_or_create_event_memory_partition(
        event_memory, "p"
    )

    assert partition is sentinel.created
    assert event_memory.create_partition.await_count == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_retry_delay")
async def test_get_or_create_gives_up_from_the_race_it_last_lost():
    event_memory = _event_memory()
    lost = PartitionAlreadyExistsError("event_memory", "p")
    event_memory.create_partition.side_effect = lost

    with pytest.raises(
        PartitionCreateAttemptsExhaustedError, match="no progress"
    ) as gave_up:
        await service_locator._get_or_create_event_memory_partition(event_memory, "p")

    assert gave_up.value.__cause__ is lost


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_retry_delay")
async def test_get_or_create_answers_the_partition_of_the_creator_that_took_the_name():
    event_memory = _event_memory()
    event_memory.get_partition.side_effect = [None, sentinel.winner]
    event_memory.create_partition.side_effect = PartitionAlreadyExistsError(
        "event_memory", "p"
    )

    partition = await service_locator._get_or_create_event_memory_partition(
        event_memory, "p"
    )

    assert partition is sentinel.winner
    event_memory.create_partition.assert_awaited_once_with("p")


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_retry_delay")
@pytest.mark.parametrize(
    "creation_error",
    [
        ConnectionError("the store is down"),
        PartitionCreateAttemptsExhaustedError("the registry gave up on the name"),
    ],
    ids=["store_error", "registry_gave_up"],
)
async def test_get_or_create_raises_a_store_or_registry_failure_of_the_creation_without_retrying(
    creation_error: Exception,
):
    """A creation that fails other than by finding the name taken or the partition deleted raises its error at once."""
    event_memory = _event_memory()
    event_memory.create_partition.side_effect = creation_error

    with pytest.raises(type(creation_error)) as raised:
        await service_locator._get_or_create_event_memory_partition(event_memory, "p")

    assert raised.value is creation_error
    event_memory.create_partition.assert_awaited_once_with("p")


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_retry_delay")
async def test_get_or_create_creates_again_when_its_partition_is_gone_before_it_is_read():
    """A partition deleted and dropped between its creation and the read after it."""
    event_memory = _event_memory()
    event_memory.get_partition.side_effect = [None, None, None, sentinel.created]

    partition = await service_locator._get_or_create_event_memory_partition(
        event_memory, "p"
    )

    assert partition is sentinel.created
    assert event_memory.create_partition.await_count == 2
