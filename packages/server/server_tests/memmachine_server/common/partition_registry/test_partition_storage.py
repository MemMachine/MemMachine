"""Partitions that are live once registered, their storage created when it is first needed, and purges that wait for a missing store."""

import asyncio
from unittest.mock import NonCallableMagicMock, create_autospec
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import create_async_engine

from memmachine_server.common.metrics_factory import OperationTracker
from memmachine_server.common.partition_registry import (
    MissingStoresGuard,
    PartitionAlreadyExistsError,
    PartitionDeletedError,
    PartitionedStore,
    PartitionManager,
    PartitionPendingError,
    StoresMissingError,
)
from memmachine_server.common.partition_registry.sqlalchemy_partition_registry import (
    PurgeQueueRow,
    SQLAlchemyPartitionRegistry,
    SQLAlchemyPartitionRegistryParams,
)
from memmachine_server.common.sql import enable_sqlite_explicit_begin
from memmachine_server.episodic_memory.event_memory.segment_store.sqlalchemy_segment_store import (
    SQLAlchemySegmentStore,
    SQLAlchemySegmentStoreParams,
)

NAME = "p"


@pytest_asyncio.fixture
async def registry(sqlalchemy_engine):
    registry = SQLAlchemyPartitionRegistry(
        SQLAlchemyPartitionRegistryParams(
            engine=sqlalchemy_engine,
            partition_namespace=f"test_{uuid4().hex[:12]}",
            tombstone_retention_seconds=0,
        )
    )
    await registry.prepare()
    return registry


def _store() -> NonCallableMagicMock:
    store = create_autospec(PartitionedStore, instance=True)
    store.purge_partition.return_value = False
    return store


def _manager(
    registry: SQLAlchemyPartitionRegistry, *stores: PartitionedStore
) -> PartitionManager:
    return PartitionManager(
        registry, stores, tracker=OperationTracker(None, prefix="storage")
    )


async def _tombstone_count(registry: SQLAlchemyPartitionRegistry) -> int:
    async with registry._engine.connect() as connection:
        return (
            await connection.execute(
                select(func.count())
                .select_from(PurgeQueueRow)
                .where(
                    PurgeQueueRow.partition_namespace == registry._partition_namespace
                )
            )
        ).scalar_one()


async def _end_backoffs(registry: SQLAlchemyPartitionRegistry) -> None:
    """Make every tombstone claimable, as if its backoff had passed."""
    async with registry._engine.begin() as connection:
        await connection.execute(update(PurgeQueueRow).values(claimable_at=None))


@pytest.mark.asyncio
async def test_a_registered_partition_is_live_at_once_with_storage_in_no_store(
    registry,
):
    store = _store()
    manager = _manager(registry, store)

    registration = await manager.register_partition(NAME)

    assert await manager.resolve_partition(NAME) == registration
    await registration.require_current()
    [listed] = await manager.list_partitions(limit=10)
    assert (listed.partition_uuid, listed.live) == (registration.partition_uuid, True)
    store.create_partition.assert_not_awaited()


@pytest.mark.asyncio
async def test_registering_a_taken_name_raises_and_leaves_its_partition(registry):
    manager = _manager(registry)
    registration = await manager.register_partition(NAME)

    with pytest.raises(PartitionAlreadyExistsError):
        await manager.register_partition(NAME)

    assert await manager.resolve_partition(NAME) == registration
    assert await _tombstone_count(registry) == 0


@pytest.mark.asyncio
async def test_racing_registrations_of_a_name_have_one_winner(
    registry, sqlalchemy_engine
):
    engines = [create_async_engine(sqlalchemy_engine.url) for _ in range(8)]
    for engine in engines:
        enable_sqlite_explicit_begin(engine)
    registries = [
        SQLAlchemyPartitionRegistry(
            SQLAlchemyPartitionRegistryParams(
                engine=engine,
                partition_namespace=registry._partition_namespace,
                tombstone_retention_seconds=0,
            )
        )
        for engine in engines
    ]
    try:
        results = await asyncio.gather(
            *(racing.register(NAME) for racing in registries), return_exceptions=True
        )
    finally:
        for engine in engines:
            await engine.dispose()

    [winner] = [result for result in results if not isinstance(result, BaseException)]
    assert (
        sum(isinstance(result, PartitionAlreadyExistsError) for result in results) == 7
    )
    resolved = await registry.resolve(NAME)
    assert resolved is not None
    assert resolved.partition_uuid == winner.partition_uuid


@pytest.mark.asyncio
async def test_a_name_registered_again_after_its_deletion_is_another_partition(
    registry,
):
    manager = _manager(registry)
    deleted = await manager.register_partition(NAME)
    await manager.delete_partition_uuid(deleted.partition_uuid)

    registered_again = await manager.register_partition(NAME)

    assert registered_again.partition_uuid != deleted.partition_uuid
    with pytest.raises(PartitionDeletedError):
        await deleted.require_current()


@pytest.mark.asyncio
async def test_storage_is_created_in_the_given_stores_alone_however_often(registry):
    store, other_store = _store(), _store()
    manager = _manager(registry, store, other_store)
    registration = await manager.register_partition(NAME)

    for _ in range(2):
        assert (
            await manager.create_partition_storage(registration.partition_uuid, [store])
            == registration
        )

    assert [call.args for call in store.create_partition.await_args_list] == [
        (registration.partition_uuid,)
    ] * 2
    other_store.create_partition.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_partition_without_storage_is_told_from_a_deleted_one(registry):
    """The store finds nothing in both cases, and only the registry knows
    which it is."""
    segment_store = SQLAlchemySegmentStore(
        SQLAlchemySegmentStoreParams(engine=registry._engine)
    )
    await segment_store.prepare()
    manager = _manager(registry, segment_store)
    live = await manager.register_partition("live")
    deleted = await manager.register_partition("deleted")
    await manager.delete_partition_uuid(deleted.partition_uuid)
    for registration in (live, deleted):
        assert await segment_store.get_partition(registration.partition_uuid) is None

    assert (
        await manager.create_partition_storage(live.partition_uuid, [segment_store])
        == live
    )
    assert (
        await manager.create_partition_storage(deleted.partition_uuid, [segment_store])
        is None
    )

    assert await segment_store.get_partition(live.partition_uuid) is not None
    assert await segment_store.get_partition(deleted.partition_uuid) is None


@pytest.mark.asyncio
async def test_storage_of_a_pending_partition_is_not_created(registry):
    store = _store()
    reservation = await registry.reserve(NAME)

    with pytest.raises(PartitionPendingError):
        await _manager(registry, store).create_partition_storage(
            reservation.partition_uuid, [store]
        )

    store.create_partition.assert_not_awaited()


@pytest.mark.asyncio
async def test_storage_is_refused_in_a_store_that_the_manager_would_not_purge(
    registry,
):
    unknown_store = _store()
    manager = _manager(registry, _store())
    registration = await manager.register_partition(NAME)

    with pytest.raises(ValueError, match="not one of the partition manager's stores"):
        await manager.create_partition_storage(
            registration.partition_uuid, [unknown_store]
        )

    unknown_store.create_partition.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_creation_of_storage_raises_and_a_later_one_completes_it(
    registry,
):
    store = _store()
    store.create_partition.side_effect = ConnectionError("the store is down")
    manager = _manager(registry, store)
    registration = await manager.register_partition(NAME)

    with pytest.raises(ConnectionError):
        await manager.create_partition_storage(registration.partition_uuid, [store])
    await registration.require_current()
    store.create_partition.side_effect = None

    assert (
        await manager.create_partition_storage(registration.partition_uuid, [store])
        == registration
    )


@pytest.mark.asyncio
async def test_storage_created_after_the_deletion_is_purged(registry):
    segment_store = SQLAlchemySegmentStore(
        SQLAlchemySegmentStoreParams(engine=registry._engine)
    )
    await segment_store.prepare()
    creating, deleted = asyncio.Event(), asyncio.Event()

    async def create_after_the_deletion(partition_uuid: UUID) -> None:
        creating.set()
        await deleted.wait()
        await segment_store.create_partition(partition_uuid)

    late_store = _store()
    late_store.create_partition.side_effect = create_after_the_deletion
    late_store.purge_partition.side_effect = segment_store.purge_partition
    late_store.drop_partition.side_effect = segment_store.drop_partition
    manager = _manager(registry, late_store)
    partition_uuid = (await manager.register_partition(NAME)).partition_uuid
    creation = asyncio.create_task(
        manager.create_partition_storage(partition_uuid, [late_store])
    )
    await asyncio.wait_for(creating.wait(), 30)
    await manager.delete_partition_uuid(partition_uuid)
    deleted.set()
    await creation
    assert await segment_store.get_partition(partition_uuid) is not None

    assert await manager.run_purge_round() is True

    assert await segment_store.get_partition(partition_uuid) is None
    assert await _tombstone_count(registry) == 0


@pytest.mark.asyncio
async def test_a_purge_empties_its_stores_and_ends_only_once_no_store_is_missing(
    registry,
):
    missing_names = {"later_memory"}
    batches_left = 3

    async def purge_batch(_partition_uuid: UUID) -> bool:
        nonlocal batches_left
        found = batches_left > 0
        batches_left -= found
        return found

    async def find_missing_names() -> set[str]:
        return missing_names

    store = _store()
    store.purge_partition.side_effect = purge_batch
    manager = _manager(registry, store, MissingStoresGuard(find_missing_names))
    partition_uuid = (await manager.register_partition(NAME)).partition_uuid
    await manager.delete_partition_uuid(partition_uuid)

    for _ in range(3):
        assert await manager.run_purge_round() is True
    with pytest.raises(StoresMissingError, match="later_memory"):
        await manager.run_purge_round()

    assert batches_left == 0
    store.drop_partition.assert_awaited_once_with(partition_uuid)
    assert await _tombstone_count(registry) == 1
    # The tombstone backs off, so no round repeats at once.
    assert await manager.run_purge_round() is False

    missing_names.clear()
    await _end_backoffs(registry)

    assert await manager.run_purge_round() is True
    assert await _tombstone_count(registry) == 0


@pytest.mark.asyncio
async def test_a_process_with_every_store_ends_the_purge_that_another_could_not(
    registry,
):
    async def one_missing() -> list[str]:
        return ["later_memory"]

    async def none_missing() -> list[str]:
        return []

    store, later_store = _store(), _store()
    old = _manager(registry, store, MissingStoresGuard(one_missing))
    new = _manager(registry, store, later_store, MissingStoresGuard(none_missing))
    partition_uuid = (await new.register_partition(NAME)).partition_uuid
    await new.delete_partition_uuid(partition_uuid)
    with pytest.raises(StoresMissingError):
        await old.run_purge_round()
    later_store.drop_partition.assert_not_awaited()

    await _end_backoffs(registry)
    assert await new.run_purge_round() is True

    later_store.drop_partition.assert_awaited_once_with(partition_uuid)
    assert await _tombstone_count(registry) == 0
