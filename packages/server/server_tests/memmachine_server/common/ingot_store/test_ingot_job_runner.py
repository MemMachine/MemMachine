"""The ingot job runner: a consumer's jobs claimed in batches, run by the consumer, and ended."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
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
    Records each call.

    While `error` is set, every call raises it, and while `delete_error` is
    set, every delete call. `failing` names the incarnations whose jobs it
    reports as failed. `during_add` runs inside each add, before the
    renewal.
    """

    def __init__(self) -> None:
        self.added: list[tuple[UUID, list[UUID], set[UUID]]] = []
        self.deleted: list[tuple[UUID, list[tuple[UUID, bool]]]] = []
        self.error: Exception | None = None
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
    ) -> Mapping[UUID, Exception]:
        if self.error is not None:
            raise self.error
        if self.during_add is not None:
            await self.during_add(records)
        held = await renew()
        self.added.append(
            (partition_uuid, [record.incarnation_uuid for record in records], held)
        )
        return {
            record.incarnation_uuid: RuntimeError("this record failed")
            for record in records
            if record.incarnation_uuid in self.failing
        }

    async def delete(
        self, partition_uuid: UUID, jobs: Sequence[DeleteJob]
    ) -> Mapping[UUID, Exception]:
        if self.error is not None:
            raise self.error
        if self.delete_error is not None:
            raise self.delete_error
        self.deleted.append(
            (partition_uuid, [(job.incarnation_uuid, job.second_pass) for job in jobs])
        )
        return {
            job.incarnation_uuid: RuntimeError("this job failed")
            for job in jobs
            if job.incarnation_uuid in self.failing
        }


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
    """`column`'s time moved back past any lease, backoff, or delay."""
    if engine.dialect.name == "sqlite":
        return func.datetime(column, f"-{int(PAST_ANY_LEASE.total_seconds())} seconds")
    return column - PAST_ANY_LEASE


async def _make_claimable(
    store: SQLAlchemyIngotStore, *, second_passes: bool = False
) -> None:
    """
    Move every lease and backoff back past their ends, so abandoned claims and failures are claimable again.

    With `second_passes`, the changes' times move back too, past the
    second-pass delay.
    """
    engine = store._engine
    async with engine.begin() as connection:
        await connection.execute(
            update(PositionRow).values(
                claimable_at=_earlier(engine, PositionRow.claimable_at)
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
async def test_the_records_a_consumer_reports_failed_are_retried(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [failing, processed] = await partition.add([_ingot(), _ingot()])
    consumer.failing = {failing.incarnation_uuid}

    assert await runner.run_jobs()

    # The processed record is done, and the failed one waits out its backoff.
    assert await _count(store, FailureRow) == 1
    assert not await runner.run_jobs()
    consumer.failing = set()
    await _make_claimable(store)
    assert await runner.run_jobs()
    assert consumer.added[-1][1] == [failing.incarnation_uuid]
    assert processed.incarnation_uuid not in consumer.added[-1][1]
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_a_batch_whose_call_raises_is_left_unfinished(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    records = await partition.add([_ingot(), _ingot()])
    consumer.error = RuntimeError("the embedder is down")

    with pytest.raises(RuntimeError, match="the embedder is down"):
        await runner.run_jobs()

    # Nothing is set aside, and the batch stays claimed.
    assert await _count(store, FailureRow) == 0
    assert not await runner.run_jobs()

    # Once its lease and backoff have passed, its records run again, one at
    # first.
    consumer.error = None
    await _make_claimable(store)
    assert await runner.run_jobs()
    assert consumer.added[-1][1] == [records[0].incarnation_uuid]
    assert await runner.run_jobs()
    assert consumer.added[-1][1] == [records[1].incarnation_uuid]


@pytest.mark.asyncio
async def test_a_batch_whose_every_record_is_named_failed_sets_each_aside(
    sqlalchemy_engine,
):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    records = await partition.add([_ingot(), _ingot()])
    consumer.failing = {record.incarnation_uuid for record in records}

    assert await runner.run_jobs()

    # Each record waits out its backoff, and the partition goes on past them.
    assert await _count(store, FailureRow) == 2
    [later] = await partition.add([_ingot()])
    consumer.failing = set()
    assert await runner.run_jobs()
    assert consumer.added[-1][1] == [later.incarnation_uuid]
    assert not await runner.run_jobs()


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
async def test_a_batch_of_delete_jobs_whose_call_raises_is_left_unfinished(
    sqlalchemy_engine,
):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    consumer.error = RuntimeError("the vector store is down")

    with pytest.raises(RuntimeError, match="the vector store is down"):
        await runner.run_jobs()
    assert await _count(store, FailureRow) == 0
    assert not await runner.run_jobs()

    consumer.error = None
    await _make_claimable(store)
    assert await runner.run_jobs()
    assert consumer.deleted == [
        (partition._partition_uuid, [(record.incarnation_uuid, False)])
    ]
    assert await _tombstones(store) == 1


@pytest.mark.asyncio
async def test_a_batch_whose_every_delete_job_is_named_failed_sets_each_aside(
    sqlalchemy_engine,
):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    consumer.failing = {record.incarnation_uuid}

    assert await runner.run_jobs()

    # The first pass waits out its backoff, and the partition goes on past it.
    assert await _count(store, FailureRow) == 1
    [later] = await partition.add([_ingot()])
    consumer.failing = set()
    assert await runner.run_jobs()
    assert consumer.added[-1][1] == [later.incarnation_uuid]
    assert not await runner.run_jobs()
    await _make_claimable(store)
    assert await runner.run_jobs()
    assert consumer.deleted[-1] == (
        partition._partition_uuid,
        [(record.incarnation_uuid, False)],
    )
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
    # The deletion's first pass is set aside nowhere, and stays claimed.
    assert await _count(store, FailureRow) == 0
    assert not await runner.run_jobs()
    consumer.delete_error = None
    await _make_claimable(store)
    assert await runner.run_jobs()
    assert consumer.deleted == [
        (partition._partition_uuid, [(deleted.incarnation_uuid, False)])
    ]
