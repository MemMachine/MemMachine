"""Creation jobs: a registered partition is created in every store by whichever process claims it, or deleted, on PostgreSQL and SQLite."""

import asyncio
import contextlib
import random
from collections import Counter
from collections.abc import Iterable
from datetime import timedelta
from unittest.mock import NonCallableMagicMock, create_autospec
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from memmachine_server.common.metrics_factory import OperationTracker
from memmachine_server.common.partition_registry import (
    PartitionAlreadyExistsError,
    PartitionDeletedError,
    PartitionedStore,
    PartitionManager,
    PartitionPendingError,
)
from memmachine_server.common.partition_registry.partition_registry import (
    CreationClaim,
)
from memmachine_server.common.partition_registry.sqlalchemy_partition_registry import (
    PartitionRow,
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
LEASE_SECONDS = 60
_UNTIMED = OperationTracker(None, prefix="creation")


@pytest.fixture
def partition_namespace() -> str:
    """A partition namespace no other test (or earlier run on a shared server) used."""
    return f"test_{uuid4().hex[:12]}"


def _registry(
    engine: AsyncEngine,
    partition_namespace: str,
    *,
    creation_lease_seconds: int = LEASE_SECONDS,
    base_creation_retry_backoff_seconds: int = 1,
    max_creation_retry_backoff_seconds: int = 300,
) -> SQLAlchemyPartitionRegistry:
    return SQLAlchemyPartitionRegistry(
        SQLAlchemyPartitionRegistryParams(
            engine=engine,
            partition_namespace=partition_namespace,
            tombstone_retention_seconds=0,
            creation_lease_seconds=creation_lease_seconds,
            base_creation_retry_backoff_seconds=base_creation_retry_backoff_seconds,
            max_creation_retry_backoff_seconds=max_creation_retry_backoff_seconds,
        )
    )


@pytest_asyncio.fixture
async def registry(sqlalchemy_engine, partition_namespace):
    registry = _registry(sqlalchemy_engine, partition_namespace)
    await registry.prepare()
    return registry


def _store() -> NonCallableMagicMock:
    store = create_autospec(PartitionedStore, instance=True)
    store.purge_partition.return_value = False
    return store


def _manager(
    registry: SQLAlchemyPartitionRegistry, *stores: PartitionedStore
) -> PartitionManager:
    return PartitionManager(registry, stores, tracker=_UNTIMED)


async def _claimed(registry: SQLAlchemyPartitionRegistry) -> CreationClaim:
    claim = await registry.claim_creation()
    assert claim is not None
    return claim


async def _make_due(
    registry: SQLAlchemyPartitionRegistry, partition_uuid: UUID, seconds: int
) -> None:
    """Move the time the job is claimable back by `seconds`, as if that much more time had passed."""
    if registry._engine.dialect.name == "sqlite":
        earlier = func.datetime(
            PartitionRow.creation_claimable_at, f"-{seconds} seconds"
        )
    else:
        earlier = PartitionRow.creation_claimable_at - timedelta(seconds=seconds)
    async with registry._engine.begin() as connection:
        await connection.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(creation_claimable_at=earlier)
        )


async def _seconds_until_due(
    registry: SQLAlchemyPartitionRegistry, partition_uuid: UUID
) -> float | None:
    """Seconds until the job is claimable, on the database clock, or None when the partition has no job."""
    async with registry._engine.connect() as connection:
        claimable_at, now = (
            await connection.execute(
                select(PartitionRow.creation_claimable_at, func.now()).where(
                    PartitionRow.partition_uuid == partition_uuid
                )
            )
        ).one()
    if claimable_at is None:
        return None
    return (
        claimable_at.replace(tzinfo=None) - now.replace(tzinfo=None)
    ).total_seconds()


async def _tombstones(registry: SQLAlchemyPartitionRegistry) -> list[UUID]:
    async with registry._engine.connect() as connection:
        return list(
            (
                await connection.execute(
                    select(PurgeQueueRow.partition_uuid).where(
                        PurgeQueueRow.partition_namespace
                        == registry._partition_namespace
                    )
                )
            ).scalars()
        )


async def _attempts(registry: SQLAlchemyPartitionRegistry) -> int:
    """The creation attempts that a lookup of the pending partition reports."""
    with pytest.raises(PartitionPendingError) as pending:
        await registry.resolve(NAME)
    return pending.value.creation_attempts


@pytest.mark.asyncio
async def test_a_registered_partition_is_pending_until_a_claim_confirms_it(registry):
    partition_uuid = await registry.register(NAME)

    assert await _attempts(registry) == 0
    claim = await _claimed(registry)
    assert (claim.partition_name, claim.partition_uuid) == (NAME, partition_uuid)
    assert await _attempts(registry) == 1
    [listed] = await registry.list_partitions(limit=10)
    assert (listed.live, listed.creation_attempts) == (False, 1)
    assert listed.registered_at.tzinfo is not None

    await claim.confirm()

    registration = await registry.resolve(NAME)
    assert registration is not None
    assert registration.partition_uuid == partition_uuid
    assert await registry.claim_creation() is None
    assert await _seconds_until_due(registry, partition_uuid) is None


@pytest.mark.asyncio
async def test_registering_a_taken_name_raises_and_adds_no_job(registry):
    await registry.register(NAME)

    with pytest.raises(PartitionAlreadyExistsError):
        await registry.register(NAME)
    with pytest.raises(PartitionAlreadyExistsError):
        await registry.reserve(NAME)

    await _claimed(registry)
    assert await registry.claim_creation() is None


@pytest.mark.asyncio
async def test_a_reserved_partition_has_no_creation_job(registry):
    reservation = await registry.reserve(NAME)

    assert await registry.claim_creation() is None
    await reservation.confirm()
    assert await registry.claim_creation() is None


@pytest.mark.asyncio
async def test_a_job_is_claimed_only_by_its_own_namespace(
    registry, sqlalchemy_engine, partition_namespace
):
    await registry.register(NAME)
    other = _registry(sqlalchemy_engine, f"{partition_namespace}_o")

    assert await other.claim_creation() is None
    await _claimed(registry)


@pytest.mark.asyncio
async def test_jobs_are_claimed_in_the_order_they_came_due(registry):
    uuids = [await registry.register(name) for name in ("a", "b", "c")]
    for partition_uuid, seconds in zip(uuids, (10, 30, 20), strict=True):
        await _make_due(registry, partition_uuid, seconds)

    claimed = [(await _claimed(registry)).partition_uuid for _ in uuids]

    assert claimed == [uuids[1], uuids[2], uuids[0]]


@pytest.mark.asyncio
async def test_a_lost_attempt_is_repeated_once_its_lease_and_backoff_pass(registry):
    partition_uuid = await registry.register(NAME)
    await _claimed(registry)

    assert await registry.claim_creation() is None
    remaining = await _seconds_until_due(registry, partition_uuid)
    assert remaining is not None
    assert LEASE_SECONDS - 10 < remaining <= LEASE_SECONDS + 1

    await _make_due(registry, partition_uuid, LEASE_SECONDS + 1)
    await _claimed(registry)
    assert await _attempts(registry) == 2


@pytest.mark.asyncio
async def test_the_backoff_after_a_failed_attempt_doubles_up_to_its_maximum(
    sqlalchemy_engine, partition_namespace
):
    registry = _registry(
        sqlalchemy_engine,
        partition_namespace,
        base_creation_retry_backoff_seconds=100,
        max_creation_retry_backoff_seconds=300,
    )
    await registry.prepare()
    partition_uuid = await registry.register(NAME)

    for backoff_seconds in (100, 200, 300, 300):
        claim = await _claimed(registry)
        error = ConnectionError("the store is down")
        await claim.fail(error)

        remaining = await _seconds_until_due(registry, partition_uuid)
        assert remaining is not None
        assert backoff_seconds - 30 < remaining <= backoff_seconds
        assert str(partition_uuid) in error.__notes__[0]
        assert await registry.claim_creation() is None
        await _make_due(registry, partition_uuid, backoff_seconds)


@pytest.mark.asyncio
async def test_a_late_failure_leaves_the_later_attempts_lease(registry):
    partition_uuid = await registry.register(NAME)
    late = await _claimed(registry)
    await _make_due(registry, partition_uuid, LEASE_SECONDS + 1)
    await _claimed(registry)

    await late.fail(TimeoutError())

    remaining = await _seconds_until_due(registry, partition_uuid)
    assert remaining is not None
    assert remaining > LEASE_SECONDS - 10
    assert await registry.claim_creation() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("first_to_confirm", ["late", "latest"])
async def test_overlapping_attempts_may_both_confirm(registry, first_to_confirm):
    partition_uuid = await registry.register(NAME)
    late = await _claimed(registry)
    await _make_due(registry, partition_uuid, LEASE_SECONDS + 1)
    latest = await _claimed(registry)
    claims = [late, latest] if first_to_confirm == "late" else [latest, late]

    for claim in claims:
        await claim.confirm()
        assert await registry.resolve(NAME) is not None

    # As after a confirmation whose reply was lost.
    await latest.fail(ConnectionError("the reply was lost"))
    assert await registry.resolve(NAME) is not None
    assert await registry.claim_creation() is None


@pytest.mark.asyncio
async def test_a_partition_deleted_during_its_attempt_stays_deleted(registry):
    partition_uuid = await registry.register(NAME)
    claim = await _claimed(registry)
    await registry.unregister_uuid(partition_uuid)

    with pytest.raises(PartitionDeletedError):
        await claim.confirm()
    await claim.fail(ConnectionError("the store is down"))

    assert await registry.resolve(NAME) is None
    assert await registry.claim_creation() is None
    assert await _tombstones(registry) == [partition_uuid]
    # The claim reaches no partition registered under the name since.
    await registry.register(NAME)
    with pytest.raises(PartitionDeletedError):
        await claim.confirm()
    assert await _attempts(registry) == 0


def _engines(engine: AsyncEngine, count: int) -> list[AsyncEngine]:
    """Further engines on the same database, each standing for a process of its own."""
    engines = [create_async_engine(engine.url) for _ in range(count)]
    for other in engines:
        enable_sqlite_explicit_begin(other)
    return engines


async def _dispose(engines: Iterable[AsyncEngine]) -> None:
    for engine in engines:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_processes_claim_each_job_once(
    registry, sqlalchemy_engine, partition_namespace
):
    registered = {await registry.register(f"p{number}") for number in range(40)}
    engines = _engines(sqlalchemy_engine, 4)

    async def claim_until_none(engine: AsyncEngine) -> list[UUID]:
        claiming = _registry(engine, partition_namespace)
        claimed: list[UUID] = []
        while (claim := await claiming.claim_creation()) is not None:
            claimed.append(claim.partition_uuid)
        return claimed

    try:
        claimed = await asyncio.gather(*map(claim_until_none, engines))
        # A claim skips a job that another claim has locked, so it can find
        # none while the other commits.
        rest = await claim_until_none(engines[0])
    finally:
        await _dispose(engines)

    counts = Counter([*rest, *(uuid for uuids in claimed for uuid in uuids)])
    assert set(counts) == registered
    assert set(counts.values()) == {1}


@pytest.mark.asyncio
async def test_a_creation_round_creates_the_partition_in_every_store(registry):
    stores = [_store(), _store()]
    manager = _manager(registry, *stores)
    partition_uuid = await manager.register_partition(NAME)
    for store in stores:
        store.create_partition.assert_not_awaited()

    assert await manager.run_creation_round() is True

    for store in stores:
        store.create_partition.assert_awaited_once_with(partition_uuid)
    assert await manager.resolve_partition(NAME) is not None
    assert await manager.run_creation_round() is False


@pytest.mark.asyncio
async def test_a_store_that_fails_is_asked_again_until_it_succeeds(registry):
    failing, working = _store(), _store()
    failing.create_partition.side_effect = ConnectionError("the store is down")
    manager = _manager(registry, failing, working)
    partition_uuid = await manager.register_partition(NAME)

    for attempt in (1, 2, 3):
        with pytest.raises(ConnectionError):
            await manager.run_creation_round()
        assert await _attempts(registry) == attempt
        await _make_due(registry, partition_uuid, LEASE_SECONDS)
    failing.create_partition.side_effect = None

    assert await manager.run_creation_round() is True
    assert await manager.resolve_partition(NAME) is not None
    assert working.create_partition.await_count == 4


@pytest.mark.asyncio
async def test_a_store_that_never_answers_fails_the_attempt_after_its_lease(
    registry, sqlalchemy_engine, partition_namespace
):
    async def hang(_partition_uuid: UUID) -> None:
        await asyncio.Event().wait()

    store = _store()
    store.create_partition.side_effect = hang
    hurried = _registry(
        sqlalchemy_engine, partition_namespace, creation_lease_seconds=1
    )
    manager = _manager(hurried, store)
    await manager.register_partition(NAME)

    attempt = asyncio.create_task(manager.run_creation_round())
    # Unlike `wait_for`, raises no TimeoutError of its own.
    await asyncio.wait([attempt], timeout=30)

    assert attempt.done()
    with pytest.raises(TimeoutError):
        await attempt
    assert await _attempts(registry) == 1


@pytest.mark.asyncio
async def test_another_process_finishes_the_creation_of_one_that_stopped(
    registry, sqlalchemy_engine, partition_namespace
):
    started = asyncio.Event()

    async def hang(_partition_uuid: UUID) -> None:
        started.set()
        await asyncio.Event().wait()

    store = _store()
    store.create_partition.side_effect = hang
    manager = _manager(registry, store)
    partition_uuid = await manager.register_partition(NAME)
    # A canceled round writes nothing after its claim, as when its process stops.
    stopping = asyncio.create_task(manager.run_creation_round())
    await asyncio.wait_for(started.wait(), 30)
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    store.create_partition.side_effect = None
    [engine] = _engines(sqlalchemy_engine, 1)
    other = _manager(_registry(engine, partition_namespace), store)

    try:
        assert await other.run_creation_round() is False
        await _make_due(registry, partition_uuid, LEASE_SECONDS + 1)
        assert await other.run_creation_round() is True
    finally:
        await engine.dispose()

    registration = await registry.resolve(NAME)
    assert registration is not None
    assert registration.partition_uuid == partition_uuid


@pytest.mark.asyncio
async def test_deleting_a_partition_during_its_attempt_leaves_nothing_behind(
    registry, sqlalchemy_engine
):
    """The segment store, with rows of its own for a partition, creates the
    partition after its deletion, and the purge removes it."""
    segment_store = SQLAlchemySegmentStore(
        SQLAlchemySegmentStoreParams(engine=sqlalchemy_engine)
    )
    await segment_store.prepare()
    creating = asyncio.Event()
    deleted = asyncio.Event()

    async def create_after_the_deletion(_partition_uuid: UUID) -> None:
        creating.set()
        await deleted.wait()
        await segment_store.create_partition(_partition_uuid)

    late_store = _store()
    late_store.create_partition.side_effect = create_after_the_deletion
    late_store.purge_partition.side_effect = segment_store.purge_partition
    late_store.drop_partition.side_effect = segment_store.drop_partition
    manager = _manager(registry, late_store)
    partition_uuid = await manager.register_partition(NAME)
    attempt = asyncio.create_task(manager.run_creation_round())
    await asyncio.wait_for(creating.wait(), 30)

    await manager.delete_partition_uuid(partition_uuid)
    deleted.set()

    assert await attempt is True
    assert await manager.resolve_partition(NAME) is None
    assert await segment_store.get_partition(partition_uuid) is not None
    assert await manager.run_creation_round() is False
    assert await manager.run_purge_round() is True
    assert await segment_store.get_partition(partition_uuid) is None
    assert await _tombstones(registry) == []


class _RecordingStore(PartitionedStore):
    """A store that sometimes fails, or stops the round that calls it, and records which partitions it holds."""

    def __init__(self, seed: int) -> None:
        self.held: set[UUID] = set()
        self._random = random.Random(seed)

    async def create_partition(self, partition_uuid: UUID) -> None:
        await asyncio.sleep(0)
        if self._random.random() < 0.1:
            # The round ends no claim, as when its process stops.
            raise asyncio.CancelledError
        # Failing after the creation is a reply that was lost.
        fails_before, fails_after = (self._random.random() < 0.2 for _ in range(2))
        if fails_before:
            raise ConnectionError("the store refused")
        self.held.add(partition_uuid)
        if fails_after:
            raise ConnectionError("the reply was lost")

    async def purge_partition(self, partition_uuid: UUID) -> bool:
        return False

    async def drop_partition(self, partition_uuid: UUID) -> None:
        self.held.discard(partition_uuid)


async def _churn(manager: PartitionManager, seed: int) -> None:
    """A seeded run of registrations, creation rounds, and deletions over a few names."""
    rng = random.Random(seed)
    for _ in range(30):
        name = rng.choice(["a", "b", "c"])
        choice = rng.random()
        try:
            if choice < 0.3:
                await manager.register_partition(name)
            elif choice < 0.8:
                await manager.run_creation_round()
            else:
                await manager.delete_partition(name)
        except (
            ConnectionError,
            PartitionAlreadyExistsError,
            asyncio.CancelledError,
        ):
            pass


@pytest.mark.asyncio
async def test_racing_creations_and_deletions_end_with_each_partition_live_or_gone(
    registry, sqlalchemy_engine, partition_namespace
):
    """Several processes register, create, stop, and delete at once, over
    stores that sometimes fail. Every partition that is left then becomes live
    and is held by every store, and the stores hold nothing else."""
    stores = [_RecordingStore(seed) for seed in (1, 2)]
    engines = _engines(sqlalchemy_engine, 4)
    managers = [
        _manager(_registry(engine, partition_namespace), *stores) for engine in engines
    ]
    try:
        await asyncio.wait_for(
            asyncio.gather(
                *(_churn(manager, seed) for seed, manager in enumerate(managers))
            ),
            120,
        )
    finally:
        await _dispose(engines)

    manager = _manager(registry, *stores)
    for _ in range(200):
        pending = [
            partition
            for partition in await manager.list_partitions(limit=10)
            if not partition.live
        ]
        if not pending:
            break
        for partition in pending:
            await _make_due(registry, partition.partition_uuid, 1000)
            with contextlib.suppress(ConnectionError, asyncio.CancelledError):
                await manager.run_creation_round()
    while await manager.run_purge_round():
        pass

    listed = await manager.list_partitions(limit=10)
    assert all(partition.live for partition in listed)
    for store in stores:
        assert store.held == {partition.partition_uuid for partition in listed}
    assert await _tombstones(registry) == []
