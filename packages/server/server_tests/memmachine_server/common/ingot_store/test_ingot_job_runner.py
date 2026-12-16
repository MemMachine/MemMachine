"""The ingot job runner: a consumer's jobs claimed in batches, run by the consumer, and ended."""

from collections.abc import Awaitable, Callable, Sequence
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from memmachine_server.common.ingot_store import (
    DeleteJob,
    Ingot,
    IngotConsumer,
    IngotJobRunner,
    IngotRecord,
)
from memmachine_server.common.ingot_store.sqlalchemy_ingot_store import (
    ChangeRow,
    FailureRow,
    PositionRow,
    SQLAlchemyIngotStore,
    SQLAlchemyIngotStoreParams,
    SQLAlchemyIngotStorePartition,
)
from memmachine_server.common.metrics_factory import OperationTracker

PAST_ANY_LEASE = timedelta(days=30)


class _Consumer(IngotConsumer):
    """
    Records each call that returns.

    While `error` is set, every call raises it; while `add_error` or
    `delete_error` is set, every call of that method. A call holding an
    incarnation in `failing` raises. `during_add` runs inside each add,
    before the renewal.
    """

    def __init__(self) -> None:
        self.added: list[tuple[UUID, list[UUID], set[UUID]]] = []
        self.deleted: list[tuple[UUID, list[tuple[UUID, bool]]]] = []
        self.error: Exception | None = None
        self.add_error: Exception | None = None
        self.delete_error: Exception | None = None
        self.failing: set[UUID] = set()
        self.during_add: Callable[[Sequence[IngotRecord]], Awaitable[None]] | None = (
            None
        )

    async def add(
        self,
        partition_uuid: UUID,
        records: Sequence[IngotRecord],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> None:
        self._raise_for(self.add_error, [record.incarnation_uuid for record in records])
        if self.during_add is not None:
            await self.during_add(records)
        held = await renew()
        self.added.append(
            (partition_uuid, [record.incarnation_uuid for record in records], held)
        )

    async def delete(self, partition_uuid: UUID, jobs: Sequence[DeleteJob]) -> None:
        self._raise_for(self.delete_error, [job.incarnation_uuid for job in jobs])
        self.deleted.append(
            (partition_uuid, [(job.incarnation_uuid, job.second_pass) for job in jobs])
        )

    def _raise_for(
        self, method_error: Exception | None, incarnation_uuids: list[UUID]
    ) -> None:
        for error in (self.error, method_error):
            if error is not None:
                raise error
        if self.failing.intersection(incarnation_uuids):
            raise RuntimeError("the call holds a change that fails")


async def _setup(
    engine: AsyncEngine,
) -> tuple[
    SQLAlchemyIngotStore, SQLAlchemyIngotStorePartition, _Consumer, IngotJobRunner
]:
    store = SQLAlchemyIngotStore(
        SQLAlchemyIngotStoreParams(
            engine=engine,
            second_pass_delay_seconds=int(timedelta(days=1).total_seconds()),
        )
    )
    await store.prepare()
    await store.startup()
    await store.register_consumer("memory")
    partition_uuid = uuid4()
    await store.create_partition(partition_uuid)
    partition = await store.get_partition(partition_uuid)
    assert partition is not None
    consumer = _Consumer()
    runner = IngotJobRunner(
        store,
        "memory",
        consumer,
        batch_size=10,
        lease_seconds=300,
        tracker=OperationTracker(None, prefix="test"),
    )
    return store, partition, consumer, runner


def _ingot() -> Ingot:
    return Ingot(ingot_uuid=uuid4(), content_kind="test/v1", content=b"content")


def _earlier(engine: AsyncEngine, column):
    """`column`'s time moved back past any lease, wait, or delay."""
    if engine.dialect.name == "sqlite":
        return func.datetime(column, f"-{int(PAST_ANY_LEASE.total_seconds())} seconds")
    return column - PAST_ANY_LEASE


async def _make_claimable(
    store: SQLAlchemyIngotStore, *, second_passes: bool = False
) -> None:
    """
    Move every lease and wait back past their ends, so open claims have run out and failures are due.

    With `second_passes`, the changes' times move back too, past the
    second-pass delay.
    """
    engine = store._engine
    async with engine.begin() as connection:
        await connection.execute(
            update(PositionRow).values(
                claimable_at=_earlier(engine, PositionRow.claimable_at),
                held_until=_earlier(engine, PositionRow.held_until),
            )
        )
        await connection.execute(
            update(FailureRow).values(
                claimable_at=_earlier(engine, FailureRow.claimable_at)
            )
        )
        if second_passes:
            await connection.execute(
                update(ChangeRow).values(
                    changed_at=_earlier(engine, ChangeRow.changed_at)
                )
            )


async def _count(store: SQLAlchemyIngotStore, table, *where) -> int:
    """How many rows of `table` match `where`."""
    async with store._engine.connect() as connection:
        return (
            await connection.execute(
                select(func.count()).select_from(table).where(*where)
            )
        ).scalar_one()


async def _tombstones(store: SQLAlchemyIngotStore) -> int:
    return await _count(store, ChangeRow, ChangeRow.kind == "delete")


async def _slowed(store: SQLAlchemyIngotStore) -> bool:
    """Whether the one position is slowed."""
    return (
        await _count(store, PositionRow, PositionRow.retry_wait_seconds.is_not(None))
        == 1
    )


@pytest.mark.asyncio
async def test_a_batch_of_add_jobs_runs_once_and_is_completed(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    records = await partition.add([_ingot(), _ingot()])
    incarnation_uuids = {record.incarnation_uuid for record in records}

    assert await runner.run_jobs()
    assert not await runner.run_jobs()

    [(partition_uuid, added, held)] = consumer.added
    assert partition_uuid == partition._partition_uuid
    assert set(added) == incarnation_uuids
    assert held == incarnation_uuids
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_a_call_that_raises_sets_its_records_aside_each_retried_by_itself(
    sqlalchemy_engine,
):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [failing, good] = await partition.add([_ingot(), _ingot()])
    consumer.failing = {failing.incarnation_uuid}

    with pytest.raises(RuntimeError, match="a change that fails"):
        await runner.run_jobs()

    # Both records are set aside, and the partition is past them.
    assert await _count(store, FailureRow) == 2
    assert await _count(store, PositionRow, PositionRow.first_seq == 2) == 1
    # Each is retried at once, by itself: the one that fails holds no other.
    with pytest.raises(RuntimeError, match="a change that fails"):
        await runner.run_jobs()
    assert await runner.run_jobs()
    assert consumer.added == [
        (partition._partition_uuid, [good.incarnation_uuid], {good.incarnation_uuid})
    ]
    # The failing record waits before its next retry.
    assert await _count(store, FailureRow) == 1
    assert not await runner.run_jobs()
    consumer.failing = set()
    await _make_claimable(store)
    assert await runner.run_jobs()
    assert consumer.added[-1][1] == [failing.incarnation_uuid]
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_a_partition_whose_calls_raise_runs_one_change_at_a_time(
    sqlalchemy_engine,
):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    await partition.add([_ingot() for _ in range(4)])
    # The changes have been due longer than a retry that comes due now.
    async with store._engine.begin() as connection:
        await connection.execute(
            update(ChangeRow).values(
                changed_at=_earlier(store._engine, ChangeRow.changed_at)
            )
        )
    runner = IngotJobRunner(
        store,
        "memory",
        consumer,
        batch_size=2,
        lease_seconds=300,
        tracker=OperationTracker(None, prefix="test"),
    )
    consumer.error = RuntimeError("the embedder is down")

    # The first call holds a batch; the next holds one change, and the
    # partition then waits.
    for _ in range(2):
        with pytest.raises(RuntimeError, match="the embedder is down"):
            await runner.run_jobs()
    assert await _count(store, FailureRow) == 3
    assert not await runner.run_jobs()
    # A call that returns ends the slow-down.
    consumer.error = None
    await _make_claimable(store)
    ran = 0
    while await runner.run_jobs():
        ran += 1
    assert ran == 4
    assert await _count(store, FailureRow) == 0
    assert sorted(len(added) for _, added, _ in consumer.added) == [1, 1, 1, 1]


@pytest.mark.asyncio
async def test_a_deletion_during_a_batch_drops_its_ingot_from_the_renewal(
    sqlalchemy_engine,
):
    _, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])

    async def delete_one(records: Sequence[IngotRecord]) -> None:
        await partition.delete([deleted.ingot.ingot_uuid])

    consumer.during_add = delete_one

    assert await runner.run_jobs()

    [(_, _, held)] = consumer.added
    assert held == {kept.incarnation_uuid}
    # The deletion's first pass reaches the consumer in the next run.
    consumer.during_add = None
    assert await runner.run_jobs()
    assert consumer.deleted == [
        (partition._partition_uuid, [(deleted.incarnation_uuid, False)])
    ]


@pytest.mark.asyncio
async def test_a_batch_of_delete_jobs_runs_its_two_passes(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    records = await partition.add([_ingot(), _ingot()])
    await partition.delete([record.ingot.ingot_uuid for record in records])

    assert await runner.run_jobs()
    assert not await runner.run_jobs()
    await _make_claimable(store, second_passes=True)
    assert await runner.run_jobs()

    incarnation_uuids = {record.incarnation_uuid for record in records}
    [(_, first_pass), (_, second_pass)] = consumer.deleted
    assert {(i, False) for i in incarnation_uuids} == set(first_pass)
    assert {(i, True) for i in incarnation_uuids} == set(second_pass)
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_a_delete_call_that_raises_sets_its_jobs_aside(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    consumer.error = RuntimeError("the vector store is down")

    with pytest.raises(RuntimeError, match="the vector store is down"):
        await runner.run_jobs()
    assert await _count(store, FailureRow) == 1

    # The first pass is retried at once.
    consumer.error = None
    assert await runner.run_jobs()
    assert consumer.deleted == [
        (partition._partition_uuid, [(record.incarnation_uuid, False)])
    ]
    assert await _count(store, FailureRow) == 0
    assert await _tombstones(store) == 1


@pytest.mark.asyncio
async def test_a_batch_runs_its_adds_and_its_deletions(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])

    assert await runner.run_jobs()
    assert not await runner.run_jobs()

    assert [added for _, added, _ in consumer.added] == [[kept.incarnation_uuid]]
    assert consumer.deleted == [
        (partition._partition_uuid, [(deleted.incarnation_uuid, False)])
    ]
    # The add is done; the deletion awaits its second pass.
    assert await _count(store, PositionRow, PositionRow.first_seq == 3) == 1
    assert await _tombstones(store) == 1


@pytest.mark.asyncio
async def test_a_batch_whose_deletions_raise_still_runs_its_adds(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])
    consumer.delete_error = RuntimeError("the vector store refused")

    with pytest.raises(RuntimeError, match="the vector store refused"):
        await runner.run_jobs()

    assert [added for _, added, _ in consumer.added] == [[kept.incarnation_uuid]]
    # The deletion's first pass is set aside, and the claim counts as failed:
    # the add's success does not end the slow-down.
    assert await _count(store, FailureRow) == 1
    assert await _slowed(store)
    consumer.delete_error = None
    assert await runner.run_jobs()
    assert consumer.deleted == [
        (partition._partition_uuid, [(deleted.incarnation_uuid, False)])
    ]
    assert not await _slowed(store)


@pytest.mark.asyncio
async def test_a_batch_whose_adds_raise_still_runs_its_deletions(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])
    consumer.add_error = RuntimeError("the embedder refused")

    with pytest.raises(RuntimeError, match="the embedder refused"):
        await runner.run_jobs()

    assert consumer.deleted == [
        (partition._partition_uuid, [(deleted.incarnation_uuid, False)])
    ]
    assert await _count(store, FailureRow) == 1
    assert await _slowed(store)
    consumer.add_error = None
    assert await runner.run_jobs()
    assert consumer.added[-1][1] == [kept.incarnation_uuid]
    assert not await _slowed(store)
