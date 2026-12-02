"""The ingot job runner: each of a consumer's jobs claimed, run by the consumer, and ended."""

from collections.abc import Awaitable, Callable
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from memmachine_server.common.ingot_store import (
    Ingot,
    IngotConsumer,
    IngotJobRunner,
    IngotRecord,
)
from memmachine_server.common.ingot_store.sqlalchemy_ingot_store import (
    AddJobRow,
    DeleteJobRow,
    SQLAlchemyIngotStore,
    SQLAlchemyIngotStoreParams,
)
from memmachine_server.common.metrics_factory import OperationTracker

PAST_ANY_LEASE = timedelta(days=30)


class _Consumer(IngotConsumer):
    """Records each call; raises `error` from every call while it is set, and runs `during_add` inside each add before renewing."""

    def __init__(self) -> None:
        self.added: list[tuple[UUID, IngotRecord, bool]] = []
        self.deleted: list[tuple[UUID, UUID]] = []
        self.error: Exception | None = None
        self.during_add: Callable[[IngotRecord], Awaitable[None]] | None = None

    async def add(
        self,
        partition_uuid: UUID,
        record: IngotRecord,
        renew: Callable[[], Awaitable[bool]],
    ) -> None:
        if self.error is not None:
            raise self.error
        if self.during_add is not None:
            await self.during_add(record)
        self.added.append((partition_uuid, record, await renew()))

    async def delete(self, partition_uuid: UUID, incarnation_uuid: UUID) -> None:
        if self.error is not None:
            raise self.error
        self.deleted.append((partition_uuid, incarnation_uuid))


async def _setup(
    engine: AsyncEngine,
) -> tuple[SQLAlchemyIngotStore, UUID, _Consumer, IngotJobRunner]:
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
    consumer = _Consumer()
    runner = IngotJobRunner(
        store,
        "memory",
        consumer,
        lease_seconds=300,
        tracker=OperationTracker(None, prefix="test"),
    )
    return store, partition_uuid, consumer, runner


def _ingot() -> Ingot:
    return Ingot(ingot_uuid=uuid4(), content_kind="test/v1", content=b"content")


async def _make_claimable(
    store: SQLAlchemyIngotStore, table: type[AddJobRow] | type[DeleteJobRow]
) -> None:
    """Move every job's claimable time back past any lease, backoff, or second-pass delay."""
    engine = store._engine
    if engine.dialect.name == "sqlite":
        earlier = func.datetime(
            table.claimable_at, f"-{int(PAST_ANY_LEASE.total_seconds())} seconds"
        )
    else:
        earlier = table.claimable_at - PAST_ANY_LEASE
    async with engine.begin() as connection:
        await connection.execute(update(table).values(claimable_at=earlier))


async def _count(store: SQLAlchemyIngotStore, table: type) -> int:
    async with store._engine.connect() as connection:
        return (
            await connection.execute(select(func.count()).select_from(table))
        ).scalar_one()


@pytest.mark.asyncio
async def test_each_add_job_runs_once_and_is_completed(sqlalchemy_engine):
    store, partition_uuid, consumer, runner = await _setup(sqlalchemy_engine)
    partition = await store.get_partition(partition_uuid)
    assert partition is not None
    records = await partition.add([_ingot(), _ingot()])

    assert await runner.run_add_job()
    assert await runner.run_add_job()
    assert not await runner.run_add_job()

    assert sorted(
        (added_partition, record.incarnation_uuid, renewed)
        for added_partition, record, renewed in consumer.added
    ) == sorted((partition_uuid, record.incarnation_uuid, True) for record in records)
    assert await _count(store, AddJobRow) == 0


@pytest.mark.asyncio
async def test_an_add_job_whose_consumer_raises_is_failed_and_retried(
    sqlalchemy_engine,
):
    store, partition_uuid, consumer, runner = await _setup(sqlalchemy_engine)
    partition = await store.get_partition(partition_uuid)
    assert partition is not None
    [record] = await partition.add([_ingot()])
    consumer.error = RuntimeError("the embedder refused")

    with pytest.raises(RuntimeError, match="the embedder refused") as raised:
        await runner.run_add_job()
    assert "attempt 1" in raised.value.__notes__[0]
    assert not await runner.run_add_job()

    consumer.error = None
    await _make_claimable(store, AddJobRow)
    assert await runner.run_add_job()
    assert [added.incarnation_uuid for _, added, _ in consumer.added] == [
        record.incarnation_uuid
    ]


@pytest.mark.asyncio
async def test_a_deletion_while_the_consumer_adds_fails_its_renewal(
    sqlalchemy_engine,
):
    store, partition_uuid, consumer, runner = await _setup(sqlalchemy_engine)
    partition = await store.get_partition(partition_uuid)
    assert partition is not None
    await partition.add([_ingot()])

    async def delete_the_ingot(record: IngotRecord) -> None:
        await partition.delete([record.ingot.ingot_uuid])

    consumer.during_add = delete_the_ingot

    assert await runner.run_add_job()

    [(_, _, renewed)] = consumer.added
    assert not renewed
    assert await _count(store, AddJobRow) == 0


@pytest.mark.asyncio
async def test_a_delete_job_runs_its_two_passes(sqlalchemy_engine):
    store, partition_uuid, consumer, runner = await _setup(sqlalchemy_engine)
    partition = await store.get_partition(partition_uuid)
    assert partition is not None
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])

    assert await runner.run_delete_job()
    assert not await runner.run_delete_job()
    await _make_claimable(store, DeleteJobRow)
    assert await runner.run_delete_job()

    assert consumer.deleted == [(partition_uuid, record.incarnation_uuid)] * 2
    assert await _count(store, DeleteJobRow) == 0


@pytest.mark.asyncio
async def test_a_delete_job_whose_consumer_raises_is_failed(sqlalchemy_engine):
    store, partition_uuid, consumer, runner = await _setup(sqlalchemy_engine)
    partition = await store.get_partition(partition_uuid)
    assert partition is not None
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    consumer.error = RuntimeError("the vector store refused")

    with pytest.raises(RuntimeError, match="the vector store refused") as raised:
        await runner.run_delete_job()
    assert "First pass" in raised.value.__notes__[0]
    assert not await runner.run_delete_job()

    consumer.error = None
    await _make_claimable(store, DeleteJobRow)
    assert await runner.run_delete_job()
    assert consumer.deleted == [(partition_uuid, record.incarnation_uuid)]
    assert await _count(store, DeleteJobRow) == 1
