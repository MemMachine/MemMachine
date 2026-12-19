"""The ingot job runner: a consumer's jobs claimed, run by the consumer, and ended by each call's outcome."""

import asyncio
import logging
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

    While `add_error` or `delete_error` is set, every call of that method
    raises it. A call holding an incarnation in `failing` raises. `during_add`
    runs inside each add, before the renewal.
    """

    def __init__(self) -> None:
        self.added: list[tuple[UUID, list[UUID], set[UUID]]] = []
        self.deleted: list[tuple[UUID, list[tuple[UUID, bool]]]] = []
        self.held_for_deletion: list[set[UUID]] = []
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

    async def delete(
        self,
        partition_uuid: UUID,
        jobs: Sequence[DeleteJob],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> None:
        self._raise_for(self.delete_error, [job.incarnation_uuid for job in jobs])
        self.held_for_deletion.append(await renew())
        self.deleted.append(
            (partition_uuid, [(job.incarnation_uuid, job.second_pass) for job in jobs])
        )

    def _raise_for(
        self, method_error: Exception | None, incarnation_uuids: list[UUID]
    ) -> None:
        if method_error is not None:
            raise method_error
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
            # So high that a few halvings leave no wait a test would notice.
            highest_calls_per_minute=1_000_000_000,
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
                leased_until=_earlier(engine, PositionRow.leased_until),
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

    assert not await runner.run_delete_jobs()
    assert await runner.run_add_jobs()
    assert not await runner.run_add_jobs()

    [(partition_uuid, added, held)] = consumer.added
    assert partition_uuid == partition._partition_uuid
    assert set(added) == incarnation_uuids
    assert held == incarnation_uuids
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_each_record_of_a_call_that_raises_is_retried_by_itself(
    sqlalchemy_engine,
):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [failing, good] = await partition.add([_ingot(), _ingot()])
    consumer.failing = {failing.incarnation_uuid}

    with pytest.raises(RuntimeError, match="a change that fails"):
        await runner.run_add_jobs()

    # Both records are set aside, and the partition is past them.
    assert await _count(store, FailureRow) == 2
    assert await _count(store, PositionRow, PositionRow.first_pass_through == 2) == 1
    # Each is retried at once, by itself: the one that fails holds no other.
    with pytest.raises(RuntimeError, match="a change that fails"):
        await runner.run_add_jobs()
    assert await runner.run_add_jobs()
    assert consumer.added == [
        (partition._partition_uuid, [good.incarnation_uuid], {good.incarnation_uuid})
    ]
    # The failing record waits before its next retry.
    assert await _count(store, FailureRow) == 1
    assert not await runner.run_add_jobs()
    consumer.failing = set()
    await _make_claimable(store)
    assert await runner.run_add_jobs()
    assert consumer.added[-1][1] == [failing.incarnation_uuid]
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_a_failed_call_is_logged_by_its_jobs_and_not_their_content(
    sqlalchemy_engine, caplog
):
    _, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [failing, _] = await partition.add([_ingot(), _ingot()])
    consumer.failing = {failing.incarnation_uuid}

    with pytest.raises(RuntimeError), caplog.at_level(logging.WARNING):
        await runner.run_add_jobs()
    assert "A call for 2 add jobs failed for consumer 'memory'" in caplog.text
    caplog.clear()

    # A job retried by itself is named, with its attempt.
    with pytest.raises(RuntimeError), caplog.at_level(logging.WARNING):
        await runner.run_add_jobs()
    assert (
        f"Attempt 2 of the add job of incarnation {failing.incarnation_uuid} failed"
        in caplog.text
    )
    assert str(partition._partition_uuid) in caplog.text
    assert "content" not in caplog.text


@pytest.mark.asyncio
async def test_a_deletion_during_a_batch_drops_its_ingot_from_the_renewal(
    sqlalchemy_engine,
):
    _, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])

    async def delete_one(records: Sequence[IngotRecord]) -> None:
        await partition.delete([deleted.ingot.ingot_uuid])
        # The deletion's first pass may run while the add does.
        assert await runner.run_delete_jobs()

    consumer.during_add = delete_one

    assert await runner.run_add_jobs()

    [(_, _, held)] = consumer.added
    assert held == {kept.incarnation_uuid}
    assert consumer.deleted == [
        (partition._partition_uuid, [(deleted.incarnation_uuid, False)])
    ]


@pytest.mark.asyncio
async def test_a_batch_of_delete_jobs_runs_its_two_passes(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    records = await partition.add([_ingot(), _ingot()])
    await partition.delete([record.ingot.ingot_uuid for record in records])

    assert not await runner.run_add_jobs()
    assert await runner.run_delete_jobs()
    assert not await runner.run_delete_jobs()
    await _make_claimable(store, second_passes=True)
    assert await runner.run_delete_jobs()

    incarnation_uuids = {record.incarnation_uuid for record in records}
    [(_, first_pass), (_, second_pass)] = consumer.deleted
    assert {(i, False) for i in incarnation_uuids} == set(first_pass)
    assert {(i, True) for i in incarnation_uuids} == set(second_pass)
    assert consumer.held_for_deletion == [incarnation_uuids, incarnation_uuids]
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_a_failing_kind_of_job_leaves_the_other_running(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])
    consumer.add_error = RuntimeError("the embedder is down")

    with pytest.raises(RuntimeError, match="the embedder is down"):
        await runner.run_add_jobs()
    assert await runner.run_delete_jobs()

    assert consumer.deleted == [
        (partition._partition_uuid, [(deleted.incarnation_uuid, False)])
    ]
    assert await _count(store, FailureRow, FailureRow.kind == "add") == 1
    assert await _count(store, FailureRow, FailureRow.kind == "delete") == 0

    consumer.add_error = None
    consumer.delete_error = RuntimeError("the vector store is down")
    await partition.delete([kept.ingot.ingot_uuid])
    [later] = await partition.add([_ingot()])
    with pytest.raises(RuntimeError, match="the vector store is down"):
        await runner.run_delete_jobs()
    assert await runner.run_add_jobs()
    assert consumer.added[-1][1] == [later.incarnation_uuid]
    # The failed first pass is retried at once.
    consumer.delete_error = None
    assert await runner.run_delete_jobs()
    assert consumer.deleted[-1][1] == [(kept.incarnation_uuid, False)]
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_a_runner_is_built_with_a_valid_name_batch_size_and_lease(
    sqlalchemy_engine,
):
    store, _, consumer, _ = await _setup(sqlalchemy_engine)
    tracker = OperationTracker(None, prefix="test")

    with pytest.raises(ValueError, match="Consumer name"):
        IngotJobRunner(
            store, "", consumer, batch_size=10, lease_seconds=300, tracker=tracker
        )
    with pytest.raises(ValueError, match="at least 1"):
        IngotJobRunner(
            store, "memory", consumer, batch_size=0, lease_seconds=300, tracker=tracker
        )
    with pytest.raises(ValueError, match="at least 1"):
        IngotJobRunner(
            store, "memory", consumer, batch_size=10, lease_seconds=0, tracker=tracker
        )


@pytest.mark.asyncio
async def test_a_runner_may_have_many_runs_at_once(sqlalchemy_engine):
    store, partition, consumer, runner = await _setup(sqlalchemy_engine)
    records = await partition.add([_ingot() for _ in range(30)])
    consumer.failing = {record.incarnation_uuid for record in records[:3]}

    async def work() -> None:
        while True:
            try:
                if not await runner.run_add_jobs():
                    return
            except RuntimeError:
                pass

    await asyncio.gather(*(work() for _ in range(8)))

    # Every record that succeeds was added once, whichever run held it.
    added = [i for _, batch, _ in consumer.added for i in batch]
    assert sorted(added) == sorted(r.incarnation_uuid for r in records[3:])
    assert await _count(store, FailureRow) == 3
