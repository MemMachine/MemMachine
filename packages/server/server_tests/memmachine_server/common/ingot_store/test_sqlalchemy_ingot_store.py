"""The SQLAlchemy ingot store: ingots accepted and deleted in one transaction each, and delivered to every registered consumer through its positions in each partition's log."""

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine

from memmachine_server.common.data_types import PropertyValue
from memmachine_server.common.ingot_store import (
    AddJobBatch,
    DeleteJob,
    DeleteJobBatch,
    Ingot,
    IngotAlreadyExistsError,
    IngotRecord,
    IngotTooLargeError,
    JobClaimStaleError,
    PartitionDroppedError,
    RequestTooLargeError,
)
from memmachine_server.common.ingot_store.sqlalchemy_ingot_store import (
    ChangeRow,
    FailureRow,
    PartitionRow,
    PositionRow,
    SQLAlchemyIngotStore,
    SQLAlchemyIngotStoreParams,
    SQLAlchemyIngotStorePartition,
)
from memmachine_server.common.sql import write_connection

SECOND_PASS_DELAY = timedelta(days=1)
LEASE_SECONDS = 300
# Passes a lease, every wait the tests reach, and the second-pass delay.
PAST_ANY_LEASE = timedelta(days=30)
# So high that a few halvings leave no wait a test would notice.
HIGHEST_RATE = 1_000_000_000


async def _store(engine: AsyncEngine, **params: float) -> SQLAlchemyIngotStore:
    store = SQLAlchemyIngotStore(
        SQLAlchemyIngotStoreParams(
            engine=engine,
            second_pass_delay_seconds=int(SECOND_PASS_DELAY.total_seconds()),
            **{"highest_calls_per_minute": HIGHEST_RATE, **params},
        )
    )
    await store.prepare()
    await store.startup()
    return store


async def _partition(
    store: SQLAlchemyIngotStore,
) -> tuple[UUID, SQLAlchemyIngotStorePartition]:
    partition_uuid = uuid4()
    await store.create_partition(partition_uuid)
    partition = await store.get_partition(partition_uuid)
    assert partition is not None
    return partition_uuid, partition


def _ingot(content: bytes = b"content", **properties: PropertyValue) -> Ingot:
    return Ingot(
        ingot_uuid=uuid4(),
        content_kind="test/v1",
        content=content,
        properties=properties,
    )


def _earlier(engine: AsyncEngine, column):
    """`column`'s time moved back past any lease, wait, or delay."""
    if engine.dialect.name == "sqlite":
        return func.datetime(column, f"-{int(PAST_ANY_LEASE.total_seconds())} seconds")
    return column - PAST_ANY_LEASE


async def _move_back(store: SQLAlchemyIngotStore, table, *columns) -> None:
    """Move the columns' times back past any lease, wait, or delay."""
    engine = store._engine
    async with engine.begin() as connection:
        await connection.execute(
            update(table).values(
                {column.key: _earlier(engine, column) for column in columns}
            )
        )


async def _make_claimable(
    store: SQLAlchemyIngotStore, *, second_passes: bool = False
) -> None:
    """
    Pass every lease, wait, and interval between calls, so open claims have run out and failures are due.

    With `second_passes`, the second-pass delay has passed too.
    """
    await _move_back(
        store,
        FailureRow,
        FailureRow.claimable_at,
        FailureRow.leased_until,
    )
    await _move_back(
        store,
        PositionRow,
        PositionRow.claimable_at,
        PositionRow.called_at,
        PositionRow.retried_at,
        PositionRow.leased_until,
    )
    if second_passes:
        await _move_back(store, ChangeRow, ChangeRow.changed_at)


async def _age_lines(store: SQLAlchemyIngotStore) -> None:
    """Pass the interval between calls, and nothing else."""
    await _move_back(
        store,
        PositionRow,
        PositionRow.claimable_at,
        PositionRow.called_at,
        PositionRow.retried_at,
    )


async def _pass_an_hour(store: SQLAlchemyIngotStore) -> None:
    """Move the times the lines' last claims began back an hour."""
    engine = store._engine
    async with engine.begin() as connection:
        await connection.execute(
            update(PositionRow).values(
                {
                    column.key: func.datetime(column, "-1 hours")
                    if engine.dialect.name == "sqlite"
                    else column - timedelta(hours=1)
                    for column in (PositionRow.called_at, PositionRow.retried_at)
                }
            )
        )


async def _set_position_times(store: SQLAlchemyIngotStore, seconds_ago: dict) -> None:
    """Set times of every position to the seconds ago given."""
    engine = store._engine
    async with engine.begin() as connection:
        await connection.execute(
            update(PositionRow).values(
                {
                    column.key: func.datetime("now", f"-{ago} seconds")
                    if engine.dialect.name == "sqlite"
                    else func.now() - timedelta(seconds=ago)
                    for column, ago in seconds_ago.items()
                }
            )
        )


async def _end_leases(store: SQLAlchemyIngotStore) -> None:
    """Pass every lease, leaving the waits of the failures that claims hold."""
    await _move_back(store, FailureRow, FailureRow.leased_until)
    await _move_back(
        store, PositionRow, PositionRow.claimable_at, PositionRow.leased_until
    )


async def _due_hours_ago(store: SQLAlchemyIngotStore, hours: dict[UUID, int]) -> None:
    """Make each partition's positions due the hours ago given."""
    engine = store._engine
    async with engine.begin() as connection:
        for partition_uuid, ago in hours.items():
            await connection.execute(
                update(PositionRow)
                .where(PositionRow.partition_uuid == partition_uuid)
                .values(
                    claimable_at=func.datetime("now", f"-{ago} hours")
                    if engine.dialect.name == "sqlite"
                    else func.now() - timedelta(hours=ago)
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


async def _position(
    store: SQLAlchemyIngotStore, consumer_name: str, kind: str = "add"
) -> tuple:
    """The consumer's one position of the kind: its first and second passes' numbers, and its open claim's number."""
    async with store._engine.connect() as connection:
        return tuple(
            (
                await connection.execute(
                    select(
                        PositionRow.first_pass_through,
                        PositionRow.second_pass_through,
                        PositionRow.claim_number,
                    ).where(
                        PositionRow.consumer_name == consumer_name,
                        PositionRow.kind == kind,
                    )
                )
            ).one()
        )


async def _rate(
    store: SQLAlchemyIngotStore, consumer_name: str, kind: str = "add"
) -> int:
    """The calls per minute of the consumer's one position of the kind."""
    async with store._engine.connect() as connection:
        return (
            await connection.execute(
                select(PositionRow.calls_per_minute).where(
                    PositionRow.consumer_name == consumer_name,
                    PositionRow.kind == kind,
                )
            )
        ).scalar_one()


async def _retry_wait(store: SQLAlchemyIngotStore) -> int:
    """The one failure's wait in seconds."""
    async with store._engine.connect() as connection:
        return (
            await connection.execute(select(FailureRow.retry_wait_seconds))
        ).scalar_one()


async def _adds(
    store: SQLAlchemyIngotStore, consumer_name: str, limit: int = 100
) -> AddJobBatch | None:
    return await store.claim_add_jobs(
        consumer_name, limit=limit, lease_seconds=LEASE_SECONDS
    )


async def _deletes(
    store: SQLAlchemyIngotStore, consumer_name: str, limit: int = 100
) -> DeleteJobBatch | None:
    return await store.claim_delete_jobs(
        consumer_name, limit=limit, lease_seconds=LEASE_SECONDS
    )


async def _claim_adds(
    store: SQLAlchemyIngotStore, consumer_name: str, limit: int = 100
) -> AddJobBatch:
    batch = await _adds(store, consumer_name, limit)
    assert batch is not None
    return batch


async def _claim_deletes(
    store: SQLAlchemyIngotStore, consumer_name: str, limit: int = 100
) -> DeleteJobBatch:
    batch = await _deletes(store, consumer_name, limit)
    assert batch is not None
    return batch


async def _claim_all_adds(
    store: SQLAlchemyIngotStore, consumer_name: str
) -> list[IngotRecord]:
    """Claim and complete every claimable add of the consumer, batch by batch, and return the records."""
    records: list[IngotRecord] = []
    batches = 0
    while (batch := await _adds(store, consumer_name)) is not None:
        records += batch.records
        await batch.complete(batch.attempts)
        batches += 1
        assert batches <= 100, "the claims never ran out"
    return records


async def _claim_all_deletes(
    store: SQLAlchemyIngotStore, consumer_name: str
) -> list[DeleteJob]:
    """Claim and complete every claimable deletion of the consumer, batch by batch, and return the jobs."""
    jobs: list[DeleteJob] = []
    batches = 0
    while (batch := await _deletes(store, consumer_name)) is not None:
        jobs += batch.jobs
        await batch.complete([job.incarnation_uuid for job in batch.jobs])
        batches += 1
        assert batches <= 100, "the claims never ran out"
    return jobs


# Adding and reading


@pytest.mark.asyncio
async def test_added_ingots_are_read_by_incarnation(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    stamped = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=-5)))
    ingots = [
        _ingot(b"first", role="user", turn=1, stamped=stamped),
        _ingot(b"second"),
    ]

    records = await partition.add(ingots)

    assert [record.ingot for record in records] == ingots
    assert len({record.incarnation_uuid for record in records}) == 2
    unknown = uuid4()
    read = await partition.get_by_incarnation(
        [record.incarnation_uuid for record in records] + [unknown]
    )
    assert read == {record.incarnation_uuid: record for record in records}
    assert read[records[0].incarnation_uuid].ingot.properties["stamped"] == stamped
    assert await partition.get_live_incarnations(
        [record.incarnation_uuid for record in records] + [unknown]
    ) == {record.incarnation_uuid for record in records}
    assert await partition.get_live_incarnations([]) == set()


@pytest.mark.asyncio
async def test_partitions_hold_their_own_ingots(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("consumer")
    _, first = await _partition(store)
    _, second = await _partition(store)
    ingot = _ingot()

    [in_first] = await first.add([ingot])
    [in_second] = await second.add([ingot])

    assert await second.get_by_incarnation([in_first.incarnation_uuid]) == {}
    assert await second.get_live_incarnations([in_first.incarnation_uuid]) == set()
    await first.delete([ingot.ingot_uuid])
    assert await second.get_by_incarnation([in_second.incarnation_uuid]) == {
        in_second.incarnation_uuid: in_second
    }
    records = await _claim_all_adds(store, "consumer")
    delete_jobs = await _claim_all_deletes(store, "consumer")
    assert [record.incarnation_uuid for record in records] == [
        in_second.incarnation_uuid
    ]
    assert [job.incarnation_uuid for job in delete_jobs] == [in_first.incarnation_uuid]


@pytest.mark.asyncio
async def test_an_add_under_a_live_uuid_is_refused_whole(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    existing = _ingot()
    [record] = await partition.add([existing])
    other = _ingot()

    with pytest.raises(IngotAlreadyExistsError) as raised:
        await partition.add([other, existing])

    assert raised.value.ingot_uuids == {existing.ingot_uuid}
    assert await _count(store, ChangeRow) == 1
    assert await _claim_all_adds(store, "memory") == [record]
    # The refused add took no number.
    [later] = await partition.add([other])
    async with store._engine.connect() as connection:
        assert (
            await connection.execute(
                select(ChangeRow.seq).where(
                    ChangeRow.incarnation_uuid == later.incarnation_uuid
                )
            )
        ).scalar_one() == 2


@pytest.mark.asyncio
async def test_an_add_is_decided_on_its_ingots_alone(sqlalchemy_engine):
    store = await _store(
        sqlalchemy_engine,
        max_ingots_per_request=3,
        max_ingot_bytes=100,
        max_request_bytes=250,
    )
    _, partition = await _partition(store)
    small = _ingot(b"x")

    with pytest.raises(RequestTooLargeError) as too_many:
        await partition.add([_ingot() for _ in range(4)])
    assert (too_many.value.unit, too_many.value.requested) == ("ingots", 4)

    large = _ingot(b"x" * 101)
    with pytest.raises(IngotTooLargeError) as too_large:
        await partition.add([small, large])
    assert too_large.value.ingot_uuids == {large.ingot_uuid}

    # Properties count toward an ingot's size.
    with pytest.raises(IngotTooLargeError):
        await partition.add([_ingot(b"x" * 60, note="y" * 40)])

    # No properties encode as two bytes, `{}`.
    with pytest.raises(RequestTooLargeError) as too_many_bytes:
        await partition.add([_ingot(b"x" * 90) for _ in range(3)])
    assert (too_many_bytes.value.unit, too_many_bytes.value.requested) == (
        "bytes",
        3 * (90 + 2),
    )

    with pytest.raises(ValueError, match="two ingots under one UUID"):
        await partition.add([small, small])
    with pytest.raises(ValueError, match="Content kind"):
        await partition.add([Ingot(ingot_uuid=uuid4(), content_kind="", content=b"x")])

    assert await _count(store, ChangeRow) == 0
    assert await partition.add([]) == []


# Deleting


@pytest.mark.asyncio
async def test_a_deleted_ingot_leaves_reads_and_its_uuid_names_a_new_incarnation(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    ingot = _ingot(b"before")
    [before] = await partition.add([ingot])

    await partition.delete([ingot.ingot_uuid, uuid4()])

    assert await partition.get_by_incarnation([before.incarnation_uuid]) == {}
    assert await partition.get_live_incarnations([before.incarnation_uuid]) == set()
    [after] = await partition.add(
        [Ingot(ingot_uuid=ingot.ingot_uuid, content_kind="test/v1", content=b"after")]
    )
    assert after.incarnation_uuid != before.incarnation_uuid
    assert await partition.get_by_incarnation(
        [before.incarnation_uuid, after.incarnation_uuid]
    ) == {after.incarnation_uuid: after}


@pytest.mark.asyncio
async def test_a_deletion_holding_too_many_uuids_is_refused(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine, max_ingots_per_request=2)
    _, partition = await _partition(store)
    records = await partition.add([_ingot(), _ingot()])

    with pytest.raises(RequestTooLargeError):
        await partition.delete([uuid4() for _ in range(3)])

    assert (
        len(
            await partition.get_by_incarnation(
                [record.incarnation_uuid for record in records]
            )
        )
        == 2
    )


@pytest.mark.asyncio
async def test_a_partitions_changes_take_its_numbers_in_turn(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    _, other = await _partition(store)
    records = await partition.add([_ingot(), _ingot(), _ingot()])
    await other.add([_ingot()])
    await partition.delete([records[1].ingot.ingot_uuid])
    [later] = await partition.add([_ingot()])

    async with store._engine.connect() as connection:
        changes = (
            await connection.execute(
                select(
                    ChangeRow.seq,
                    ChangeRow.kind,
                    ChangeRow.incarnation_uuid,
                    ChangeRow.changed_at,
                )
                .where(ChangeRow.partition_uuid == partition_uuid)
                .order_by(ChangeRow.seq)
            )
        ).all()
    # The deletion took the next number for its tombstone, and its add's row
    # is gone.
    assert [tuple(change)[:3] for change in changes] == [
        (1, "add", records[0].incarnation_uuid),
        (3, "add", records[2].incarnation_uuid),
        (4, "delete", records[1].incarnation_uuid),
        (5, "add", later.incarnation_uuid),
    ]
    # The changes' times follow their numbers.
    times = [change.changed_at for change in changes]
    assert times == sorted(times)


# Delivery


@pytest.mark.asyncio
async def test_each_registered_consumer_gets_each_ingot(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("first")
    await store.register_consumer("second")
    partition_uuid, partition = await _partition(store)
    records = await partition.add([_ingot(b"a"), _ingot(b"b")])

    for consumer_name in ("first", "second"):
        batch = await _claim_adds(store, consumer_name)
        assert batch.partition_uuid == partition_uuid
        assert batch.records == records
        assert set(batch.attempts.values()) == {1}
        await batch.complete(batch.attempts)

    assert await _adds(store, "first") is None
    assert await _position(store, "first") == (2, None, None)


@pytest.mark.asyncio
async def test_each_kind_of_change_reaches_a_consumer_in_number_order(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(4)])
    for deleted in (records[2], records[0]):
        await partition.delete([deleted.ingot.ingot_uuid])
    later = await partition.add([_ingot() for _ in range(2)])

    # One change a batch, so each batch's place in the order is its change's.
    added: list[IngotRecord] = []
    while (batch := await _adds(store, "memory", limit=1)) is not None:
        added += batch.records
        await batch.complete(batch.attempts)
        assert len(added) <= 10, "the claims never ran out"
    deleted_uuids: list[UUID] = []
    while (deletions := await _deletes(store, "memory", limit=1)) is not None:
        [job] = deletions.jobs
        deleted_uuids.append(job.incarnation_uuid)
        await deletions.complete([job.incarnation_uuid])
        assert len(deleted_uuids) <= 10, "the claims never ran out"

    assert added == [records[1], records[3], *later]
    assert deleted_uuids == [records[2].incarnation_uuid, records[0].incarnation_uuid]


@pytest.mark.asyncio
async def test_add_jobs_and_delete_jobs_are_claimed_apart(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])

    # Each is claimed while the other is held.
    adds = await _claim_adds(store, "memory")
    deletes = await _claim_deletes(store, "memory")

    assert adds.partition_uuid == deletes.partition_uuid == partition_uuid
    assert adds.records == [kept]
    assert deletes.jobs == [
        DeleteJob(
            incarnation_uuid=deleted.incarnation_uuid, second_pass=False, attempt=1
        )
    ]
    # Neither holds the other's jobs.
    with pytest.raises(JobClaimStaleError):
        await adds.complete([deleted.incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await deletes.complete([kept.incarnation_uuid])

    # A failed call for one kind leaves the other's rate and jobs alone.
    await adds.fail([kept.incarnation_uuid])
    assert await _rate(store, "memory", "add") == HIGHEST_RATE // 2
    assert await _rate(store, "memory", "delete") == HIGHEST_RATE
    await deletes.complete([deleted.incarnation_uuid])
    assert await _rate(store, "memory", "add") == HIGHEST_RATE // 2
    assert await _count(store, FailureRow) == 1


@pytest.mark.asyncio
async def test_a_claim_takes_up_to_its_limit_of_the_partition_that_came_due_first(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    older_uuid, older = await _partition(store)
    newer_uuid, newer = await _partition(store)
    older_records = await older.add([_ingot() for _ in range(3)])
    newer_records = await newer.add([_ingot() for _ in range(2)])
    await _due_hours_ago(store, {older_uuid: 1})

    first = await _claim_adds(store, "memory", limit=2)
    # One claim at a time holds a partition's next changes.
    second = await _claim_adds(store, "memory", limit=10)
    assert await _adds(store, "memory") is None
    await first.complete(first.attempts)
    await second.complete(second.attempts)
    third = await _claim_adds(store, "memory", limit=10)

    assert first.partition_uuid == older_uuid
    assert first.records == older_records[:2]
    assert second.partition_uuid == newer_uuid
    assert second.records == newer_records
    assert third.partition_uuid == older_uuid
    assert third.records == older_records[2:]
    with pytest.raises(ValueError, match="at least 1"):
        await third.renew(lease_seconds=0)
    await third.complete(third.attempts)
    assert await _adds(store, "memory") is None
    for claim in (store.claim_add_jobs, store.claim_delete_jobs):
        with pytest.raises(ValueError, match="at least 1"):
            await claim("memory", limit=0, lease_seconds=LEASE_SECONDS)
        with pytest.raises(ValueError, match="at least 1"):
            await claim("memory", limit=1, lease_seconds=0)
        with pytest.raises(ValueError, match="Consumer name"):
            await claim("\x00", limit=1, lease_seconds=LEASE_SECONDS)


@pytest.mark.asyncio
async def test_a_store_without_consumers_keeps_no_positions_or_tombstones(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])

    await partition.delete([record.ingot.ingot_uuid])

    assert await _count(store, PositionRow) == 0
    # A tombstone stays only while a consumer owes it a pass.
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_a_deletion_during_a_batch_drops_its_ingot_from_the_renewal(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    batch = await _claim_adds(store, "memory")
    both = {deleted.incarnation_uuid, kept.incarnation_uuid}
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == both

    await partition.delete([deleted.ingot.ingot_uuid])

    assert await batch.renew(lease_seconds=LEASE_SECONDS) == {kept.incarnation_uuid}
    await batch.complete(both)
    assert await _claim_all_deletes(store, "memory") == [
        DeleteJob(
            incarnation_uuid=deleted.incarnation_uuid, second_pass=False, attempt=1
        )
    ]


@pytest.mark.asyncio
async def test_a_batch_holds_its_lease(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    first = await _claim_adds(store, "memory")

    assert await _adds(store, "memory") is None

    # A claim that never ended fails once its lease has passed: its change
    # is set aside and retried, and the claim no longer holds it.
    await _make_claimable(store)
    second = await _claim_adds(store, "memory")
    assert second.attempts == {incarnation_uuid: 2}
    assert await first.renew(lease_seconds=LEASE_SECONDS) == set()
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}

    # The first claim's completion raises and changes nothing; the latest
    # claim's ends the change.
    with pytest.raises(JobClaimStaleError):
        await first.complete([incarnation_uuid])
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}
    await second.complete([incarnation_uuid])
    assert await _position(store, "memory") == (1, None, None)
    assert await _count(store, FailureRow) == 0
    # An end after the batch's last raises, and a renewal holds nothing.
    with pytest.raises(JobClaimStaleError):
        await second.complete([incarnation_uuid])
    [later] = await partition.add([_ingot()])
    assert await second.renew(lease_seconds=LEASE_SECONDS) == set()
    assert await _claim_all_adds(store, "memory") == [later]


@pytest.mark.asyncio
async def test_a_renewal_holds_a_batch_past_its_first_lease(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])

    # A batch of next changes, and then a retry.
    for attempt in (1, 2):
        batch = await _claim_adds(store, "memory")
        assert batch.attempts == {record.incarnation_uuid: attempt}
        await _make_claimable(store)
        assert await batch.renew(lease_seconds=LEASE_SECONDS) == set(batch.attempts)
        assert await _adds(store, "memory") is None
        await batch.fail(batch.attempts)
        await _make_claimable(store)


@pytest.mark.asyncio
async def test_an_add_during_a_batch_leaves_its_line_held(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [first] = await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")

    [later] = await partition.add([_ingot()])

    assert await _adds(store, "memory") is None
    await batch.complete([first.incarnation_uuid])
    assert await _claim_all_adds(store, "memory") == [later]


@pytest.mark.asyncio
async def test_a_batch_ended_in_parts_moves_its_position_past_each_ended_prefix(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    batch = await _claim_adds(store, "memory")

    await batch.complete([records[0].incarnation_uuid, records[2].incarnation_uuid])
    # The second change is still held.
    assert (await _position(store, "memory"))[0] == 1
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == {
        records[1].incarnation_uuid
    }
    await batch.complete([records[1].incarnation_uuid])
    assert (await _position(store, "memory"))[0] == 3
    assert await _adds(store, "memory") is None


# Failed calls


@pytest.mark.asyncio
async def test_each_change_of_a_failed_call_is_retried_by_itself(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)

    # The position is past the changes, and the next change runs beside their
    # retries, which run at once.
    assert (await _position(store, "memory"))[0] == 3
    [later] = await partition.add([_ingot()])
    batches = [await _claim_adds(store, "memory") for _ in range(4)]
    assert await _adds(store, "memory") is None

    claimed = {
        record.incarnation_uuid: batch for batch in batches for record in batch.records
    }
    assert [len(batch.records) for batch in batches] == [1] * 4
    assert claimed[later.incarnation_uuid].attempts == {later.incarnation_uuid: 1}
    for record in records:
        retry = claimed[record.incarnation_uuid]
        assert retry.attempts == {record.incarnation_uuid: 2}
        assert await retry.renew(lease_seconds=LEASE_SECONDS) == set(retry.attempts)
        await retry.complete(retry.attempts)
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_claims_hold_so_many_of_a_positions_retries_at_once(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine, max_retries_in_flight=2)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(4)])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)

    first = await _claim_adds(store, "memory")
    await _claim_adds(store, "memory")
    assert await _adds(store, "memory") is None
    # A retry that ends makes room for the next.
    await first.complete(first.attempts)
    await _claim_adds(store, "memory")
    assert await _adds(store, "memory") is None

    # So does a lease that ends, though the retry it held waits longer.
    await _end_leases(store)
    last = await _claim_adds(store, "memory")
    assert set(last.attempts.values()) == {2}


@pytest.mark.asyncio
async def test_next_changes_are_claimed_while_the_retries_are_at_their_limit(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine, max_retries_in_flight=1)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(2)])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)
    retry = await _claim_adds(store, "memory")
    # The other retry has been due for longer than the new change.
    async with store._engine.begin() as connection:
        await connection.execute(
            update(FailureRow)
            .where(FailureRow.claim_number.is_(None))
            .values(claimable_at=_earlier(store._engine, FailureRow.claimable_at))
        )
    [later] = await partition.add([_ingot()])

    batch = await _claim_adds(store, "memory")

    assert batch.records == [later]
    assert await _adds(store, "memory") is None
    await retry.complete(retry.attempts)
    assert set((await _claim_adds(store, "memory")).attempts.values()) == {2}


@pytest.mark.asyncio
async def test_a_retry_waits_longer_after_each_failure(sqlalchemy_engine):
    store = await _store(
        sqlalchemy_engine, first_retry_wait_seconds=5, retry_wait_growth=2.0
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)

    waits = []
    for attempt in (2, 3, 4):
        retry = await _claim_adds(store, "memory")
        assert retry.attempts == {record.incarnation_uuid: attempt}
        await retry.fail(retry.attempts)
        # It is claimable only once its wait has passed.
        assert await _adds(store, "memory") is None
        waits.append(await _retry_wait(store))
        await _make_claimable(store)

    assert waits == [5, 10, 20]


@pytest.mark.asyncio
async def test_a_retry_is_due_within_as_long_again_as_its_change_has_failed(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [failing, _] = await partition.add([_ingot(), _ingot()])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)

    waits = [0]
    for attempt in range(2, 14):
        # Every other call of the position succeeds, and changes nothing.
        await partition.add([_ingot()])
        await _make_claimable(store)
        while (batch := await _adds(store, "memory")) is not None:
            if failing.incarnation_uuid in batch.attempts:
                assert batch.attempts == {failing.incarnation_uuid: attempt}
                await batch.fail(batch.attempts)
            else:
                await batch.complete(batch.attempts)
        waits.append(await _retry_wait(store))
    # With the default growth, each wait is twice the last: as long as the
    # waits before it together, and the first wait.
    assert waits[1:] == [30 * 2**retry for retry in range(12)]
    assert all(wait == sum(waits[:i]) + 30 for i, wait in enumerate(waits) if i)


@pytest.mark.asyncio
async def test_retry_now_makes_failed_jobs_claimable_and_keeps_their_waits(
    sqlalchemy_engine,
):
    store = await _store(
        sqlalchemy_engine, first_retry_wait_seconds=5, retry_wait_growth=2.0
    )
    for consumer_name in ("memory", "other"):
        await store.register_consumer(consumer_name)
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    [deleted] = await partition.add([_ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])

    async def wait_of(consumer_name: str, kind: str) -> int:
        async with store._engine.connect() as connection:
            return (
                await connection.execute(
                    select(FailureRow.retry_wait_seconds).where(
                        FailureRow.consumer_name == consumer_name,
                        FailureRow.kind == kind,
                    )
                )
            ).scalar_one()

    # Each consumer's add fails three times, and its deletion twice.
    for consumer_name in ("memory", "other"):
        for _ in range(3):
            batch = await _claim_adds(store, consumer_name)
            await batch.fail(batch.attempts)
            await _make_claimable(store)
        for _ in range(2):
            deletions = await _claim_deletes(store, consumer_name)
            await deletions.fail([deleted.incarnation_uuid])
            await _make_claimable(store)
    for consumer_name in ("memory", "other"):
        retry = await _claim_adds(store, consumer_name)
        await retry.fail(retry.attempts)
        deletions = await _claim_deletes(store, consumer_name)
        await deletions.fail([deleted.incarnation_uuid])
    assert await wait_of("memory", "add") == 20
    assert await wait_of("memory", "delete") == 10
    assert await _adds(store, "memory") is None
    assert await _deletes(store, "memory") is None

    assert await store.retry_now("memory") == 2

    # The consumer's jobs of both kinds are claimable, and no other's.
    assert await _adds(store, "other") is None
    assert await _deletes(store, "other") is None
    deletions = await _claim_deletes(store, "memory")
    assert [job.attempt for job in deletions.jobs] == [4]
    await deletions.complete([deleted.incarnation_uuid])
    retry = await _claim_adds(store, "memory")
    assert retry.attempts == {record.incarnation_uuid: 5}
    # A job that fails again waits as long as it would have.
    await retry.fail(retry.attempts)
    assert await wait_of("memory", "add") == 40
    assert await _adds(store, "memory") is None
    # A job that is due already is left as it is.
    await store.retry_now("memory")
    assert await store.retry_now("memory") == 0
    assert await wait_of("other", "add") == 20


@pytest.mark.asyncio
async def test_retry_now_leaves_a_running_retry_to_its_claim_and_starts_its_waits_over(
    sqlalchemy_engine,
):
    store = await _store(
        sqlalchemy_engine, first_retry_wait_seconds=5, retry_wait_growth=2.0
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    for _ in range(3):
        batch = await _claim_adds(store, "memory")
        await batch.fail(batch.attempts)
        await _make_claimable(store)
    running = await _claim_adds(store, "memory")
    assert running.attempts == {record.incarnation_uuid: 4}

    assert await store.retry_now("memory") == 1
    # A second call finds it as the first left it.
    assert await store.retry_now("memory") == 0

    # The claim still holds the job.
    assert await _adds(store, "memory") is None
    assert await running.renew(lease_seconds=LEASE_SECONDS) == {record.incarnation_uuid}
    # Its failure leaves the job claimable at once, and the next wait is the
    # first.
    await running.fail(running.attempts)
    retry = await _claim_adds(store, "memory")
    assert retry.attempts == {record.incarnation_uuid: 5}
    await retry.fail(retry.attempts)
    assert await _retry_wait(store) == 5
    assert await _adds(store, "memory") is None


@pytest.mark.asyncio
async def test_retry_now_keeps_the_wait_of_a_retry_whose_lease_has_passed(
    sqlalchemy_engine,
):
    store = await _store(
        sqlalchemy_engine, first_retry_wait_seconds=5, retry_wait_growth=2.0
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)
    # A retry whose worker died: its lease has passed, and its wait has not.
    await _claim_adds(store, "memory")
    await _end_leases(store)
    assert await _adds(store, "memory") is None

    assert await store.retry_now("memory") == 1
    assert await _retry_wait(store) == 5
    assert await store.retry_now("memory") == 0

    # The retry that follows lengthens the wait it kept.
    retry = await _claim_adds(store, "memory")
    assert retry.attempts == {record.incarnation_uuid: 3}
    assert await _retry_wait(store) == 10


@pytest.mark.asyncio
async def test_retry_now_leaves_a_failure_that_is_due_as_it_is(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)
    # A retry whose worker died, with its lease and its wait both passed.
    await _claim_adds(store, "memory")
    await _make_claimable(store)

    async def due_times() -> tuple:
        async with store._engine.connect() as connection:
            return (
                (
                    await connection.execute(select(FailureRow.claimable_at))
                ).scalar_one(),
                (
                    await connection.execute(select(PositionRow.claimable_at))
                ).scalar_one(),
            )

    before = await due_times()
    assert await store.retry_now("memory") == 0
    # Neither the failure nor its position loses its place among those due.
    assert await due_times() == before


@pytest.mark.asyncio
async def test_retry_now_visits_each_partitions_failed_jobs_in_steps(
    sqlalchemy_engine, monkeypatch
):
    # Two partitions a page, and two jobs a transaction.
    monkeypatch.setattr(
        "memmachine_server.common.ingot_store.sqlalchemy_ingot_store"
        "._KEYS_PER_STATEMENT",
        2,
    )
    store = await _store(
        sqlalchemy_engine, first_retry_wait_seconds=5, retry_now_max_rows=2
    )
    await store.register_consumer("memory")
    partitions = [await _partition(store) for _ in range(4)]
    for _, partition in partitions:
        await partition.add([_ingot() for _ in range(5)])
    for _ in partitions:
        batch = await _claim_adds(store, "memory")
        await batch.fail(batch.attempts)
    # Each job's first retry fails, and it waits.
    while (retry := await _adds(store, "memory")) is not None:
        await retry.fail(retry.attempts)
    assert await _count(store, FailureRow) == 20

    # One partition's jobs, and then every partition's.
    first_uuid = partitions[0][0]
    assert await store.retry_partition_now("memory", first_uuid) == 5
    claimed = []
    while (retry := await _adds(store, "memory")) is not None:
        claimed.append(retry.partition_uuid)
        await retry.complete(retry.attempts)
    assert claimed == [first_uuid] * 5
    assert await store.retry_partition_now("memory", uuid4()) == 0

    # The three partitions left hold failures: two pages of partitions.
    assert await store.retry_now("memory") == 15
    assert len(await _claim_all_adds(store, "memory")) == 15
    assert await _count(store, FailureRow) == 0
    with pytest.raises(ValueError, match="Consumer name"):
        await store.retry_now("")


@pytest.mark.asyncio
async def test_a_retry_that_never_ended_is_claimed_again_after_its_wait(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)
    abandoned = await _claim_adds(store, "memory")

    # The end of its lease alone leaves it waiting.
    await _end_leases(store)
    assert await _adds(store, "memory") is None
    await _make_claimable(store)
    latest = await _claim_adds(store, "memory")

    assert latest.attempts == {record.incarnation_uuid: 3}
    with pytest.raises(JobClaimStaleError):
        await abandoned.complete(abandoned.attempts)
    with pytest.raises(JobClaimStaleError):
        await abandoned.fail(abandoned.attempts)
    assert await abandoned.renew(lease_seconds=LEASE_SECONDS) == set()
    await latest.complete(latest.attempts)
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_failing_a_change_deleted_during_its_batch_sets_nothing_aside(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    batch = await _claim_adds(store, "memory")
    await partition.delete([deleted.ingot.ingot_uuid])

    await batch.fail([deleted.incarnation_uuid])
    await batch.complete([kept.incarnation_uuid])

    assert await _count(store, FailureRow) == 0
    assert await _claim_all_adds(store, "memory") == []


@pytest.mark.asyncio
async def test_a_deletion_ends_its_adds_retries(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(2)])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)
    in_flight = await _claim_adds(store, "memory")

    await partition.delete([record.ingot.ingot_uuid for record in records])

    assert await in_flight.renew(lease_seconds=LEASE_SECONDS) == set()
    with pytest.raises(JobClaimStaleError):
        await in_flight.complete(in_flight.attempts)
    assert await _count(store, FailureRow) == 0
    assert await _adds(store, "memory") is None
    assert len(await _claim_all_deletes(store, "memory")) == 2


@pytest.mark.asyncio
async def test_a_claim_that_never_ended_has_its_changes_set_aside(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])

    # A claim that never ends, as when a change brings the consumer down.
    abandoned = await _claim_adds(store, "memory")
    assert abandoned.records == records
    await _make_claimable(store)

    # Each of its changes is retried by itself, so one that brings the
    # consumer down again holds no other.
    for record in records:
        alone = await _claim_adds(store, "memory")
        assert alone.attempts == {record.incarnation_uuid: 2}
        await alone.complete(alone.attempts)
    assert await _adds(store, "memory") is None
    assert await _count(store, FailureRow) == 0
    assert await _position(store, "memory") == (3, None, None)
    # It counts as one failed call, and each retry as one that succeeded.
    assert await _rate(store, "memory") == HIGHEST_RATE // 2 + 3
    with pytest.raises(JobClaimStaleError):
        await abandoned.complete([records[0].incarnation_uuid])


@pytest.mark.asyncio
async def test_a_change_a_claim_failed_keeps_its_retry_when_the_claim_never_ends(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    held, failed = await partition.add([_ingot() for _ in range(2)])
    abandoned = await _claim_adds(store, "memory")
    await abandoned.fail([failed.incarnation_uuid])
    retry = await _claim_adds(store, "memory")
    assert retry.attempts == {failed.incarnation_uuid: 2}

    # The claim's lease passes with the first change still held.
    await _move_back(
        store, PositionRow, PositionRow.claimable_at, PositionRow.leased_until
    )
    alone = await _claim_adds(store, "memory")
    assert alone.attempts == {held.incarnation_uuid: 2}
    await alone.complete(alone.attempts)

    await retry.complete(retry.attempts)
    assert await _count(store, FailureRow) == 0
    assert await _adds(store, "memory") is None


@pytest.mark.asyncio
async def test_a_batch_of_an_earlier_registration_ends_nothing(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    earlier = await _claim_adds(store, "memory", limit=1)
    await earlier.complete(earlier.attempts)
    earlier = await _claim_adds(store, "memory")
    assert earlier.records == records[1:]

    # The consumer is registered anew while the batch runs, and claims from
    # the start of the log.
    await store.unregister_consumer("memory")
    await store.register_consumer("memory")
    for _ in range(2):
        latest = await _claim_adds(store, "memory", limit=1)
        with pytest.raises(JobClaimStaleError):
            await earlier.complete(earlier.attempts)
        assert await earlier.renew(lease_seconds=LEASE_SECONDS) == set()
        await latest.complete(latest.attempts)

    assert (await _position(store, "memory"))[0] == 2
    assert await _claim_all_adds(store, "memory") == records[2:]


@pytest.mark.asyncio
async def test_a_released_position_comes_due_no_earlier_than_its_release(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    busy_uuid, busy = await _partition(store)
    other_uuid, other = await _partition(store)
    await busy.add([_ingot() for _ in range(3)])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)
    await other.add([_ingot()])
    # The busy partition's retries have been due far longer than the other
    # partition's change, and its position came due first.
    await _make_claimable(store)
    await _due_hours_ago(store, {busy_uuid: 2, other_uuid: 1})

    claimed = []
    for _ in range(3):
        batch = await _claim_adds(store, "memory")
        claimed.append(batch.partition_uuid)
        await batch.complete(batch.attempts)

    # Once released, the busy partition waits behind the other, though it
    # still holds retries that came due long ago.
    assert claimed == [busy_uuid, other_uuid, busy_uuid]


@pytest.mark.asyncio
async def test_a_positions_two_lines_are_claimed_by_how_long_each_has_waited(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(6)])
    batch = await _claim_adds(store, "memory", limit=2)
    await batch.fail(batch.attempts)
    # Both lines' work came due long ago.
    await _move_back(store, ChangeRow, ChangeRow.changed_at)
    await _move_back(store, FailureRow, FailureRow.claimable_at)

    attempts = []
    for _ in range(4):
        await _pass_an_hour(store)
        batch = await _claim_adds(store, "memory", limit=1)
        attempts += batch.attempts.values()
        await batch.complete(batch.attempts)

    # Each claim takes the line whose last claim began longer ago.
    assert attempts == [2, 1, 2, 1]


# The rate


@pytest.mark.asyncio
async def test_a_failed_call_halves_the_rate_and_one_that_succeeds_raises_it(
    sqlalchemy_engine,
):
    store = await _store(
        sqlalchemy_engine,
        lowest_calls_per_minute=2,
        highest_calls_per_minute=20,
        calls_per_minute_per_success=3,
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(40)])

    async def end_next(*, succeeded: bool, retry: bool) -> int:
        """End the next batch of next changes, or the next retry, and return the rate."""
        await _make_claimable(store)
        held = []
        while (batch := await _claim_adds(store, "memory", limit=2)) and (
            max(batch.attempts.values()) > 1
        ) is not retry:
            held.append(batch)
        await (batch.complete if succeeded else batch.fail)(batch.attempts)
        return await _rate(store, "memory")

    assert await _rate(store, "memory") == 20
    rates = [await end_next(succeeded=False, retry=False) for _ in range(5)]
    assert rates == [10, 5, 2, 2, 2]
    # A retry that fails leaves the rate, and one that succeeds raises it.
    assert await end_next(succeeded=False, retry=True) == 2
    assert await end_next(succeeded=True, retry=True) == 5
    rates = [await end_next(succeeded=True, retry=False) for _ in range(6)]
    assert rates == [8, 11, 14, 17, 20, 20]


@pytest.mark.asyncio
async def test_a_batch_ended_in_parts_changes_the_rate_once_for_each_outcome(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine, highest_calls_per_minute=100)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(4)])
    batch = await _claim_adds(store, "memory")
    first, second, third, fourth = batch.attempts

    await batch.fail([first])
    await batch.fail([second])
    assert await _rate(store, "memory") == 50
    await batch.complete([third])
    await batch.complete([fourth])
    assert await _rate(store, "memory") == 51


@pytest.mark.asyncio
async def test_at_the_lowest_rate_a_claim_takes_one_next_change(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine, highest_calls_per_minute=4)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(20)])

    async def next_changes() -> AddJobBatch:
        await _make_claimable(store)
        while True:
            batch = await _claim_adds(store, "memory", limit=3)
            if max(batch.attempts.values()) == 1:
                return batch

    sizes = []
    for _ in range(4):
        batch = await next_changes()
        sizes.append(len(batch.records))
        await batch.fail(batch.attempts)
    assert sizes == [3, 3, 1, 1]
    # A call that succeeds puts the position back to full batches.
    batch = await next_changes()
    await batch.complete(batch.attempts)
    assert len((await next_changes()).records) == 3


@pytest.mark.asyncio
async def test_a_line_starts_calls_no_faster_than_its_rate(sqlalchemy_engine):
    # The interval is long enough that the test's own time cannot pass it.
    store = await _store(
        sqlalchemy_engine, lowest_calls_per_minute=1, highest_calls_per_minute=2
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(4)])
    batch = await _claim_adds(store, "memory", limit=2)
    await batch.fail(batch.attempts)

    # The line of next changes began a call just now; the line of retries has
    # not begun one, and then has.
    retry = await _claim_adds(store, "memory")
    assert set(retry.attempts.values()) == {2}
    await retry.complete(retry.attempts)
    assert await _adds(store, "memory") is None
    # Changes that arrive do not hasten either.
    await partition.add([_ingot()])
    assert await _adds(store, "memory") is None
    # Each starts its next call once the interval has passed.
    await _age_lines(store)
    claimed = [await _claim_adds(store, "memory") for _ in range(2)]
    assert sorted(max(batch.attempts.values()) for batch in claimed) == [1, 2]
    assert await _adds(store, "memory") is None


@pytest.mark.asyncio
async def test_with_every_retry_slot_taken_a_position_is_due_when_a_failure_is(
    sqlalchemy_engine,
):
    store = await _store(
        sqlalchemy_engine, max_retries_in_flight=1, first_retry_wait_seconds=1000
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(2)])
    batch = await _claim_adds(store, "memory")
    await batch.fail(batch.attempts)
    # One failure waits out its first wait, and the retry of the other holds
    # the one slot under a lease that ends before that wait.
    waiting = await _claim_adds(store, "memory")
    await waiting.fail(waiting.attempts)
    await _claim_adds(store, "memory")

    async with store._engine.connect() as connection:
        due = (await connection.execute(select(PositionRow.claimable_at))).scalar_one()
        next_failure = (
            await connection.execute(select(func.min(FailureRow.claimable_at)))
        ).scalar_one()
    assert due == next_failure


@pytest.mark.asyncio
async def test_a_lines_interval_counts_fractions_of_a_second(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine, highest_calls_per_minute=7)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(2)])
    batch = await _claim_adds(store, "memory", limit=1)
    await batch.complete(batch.attempts)

    # The line of next changes may start its next call a seventh of a minute
    # after its last.
    async with store._engine.connect() as connection:
        called_at, claimable_at = (
            await connection.execute(
                select(PositionRow.called_at, PositionRow.claimable_at)
            )
        ).one()
    assert (claimable_at - called_at).total_seconds() == pytest.approx(
        60 / 7, abs=0.002
    )


@pytest.mark.asyncio
async def test_a_line_that_may_not_start_a_call_gives_way_to_the_other(
    sqlalchemy_engine,
):
    store = await _store(
        sqlalchemy_engine, lowest_calls_per_minute=1, highest_calls_per_minute=2
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot() for _ in range(6)])
    batch = await _claim_adds(store, "memory", limit=2)
    await batch.fail(batch.attempts)

    # The next changes have waited since their line's last call, seconds ago,
    # and the retries came due just now.
    await _move_back(store, ChangeRow, ChangeRow.changed_at)
    await _set_position_times(
        store, {PositionRow.called_at: 10, PositionRow.claimable_at: 1}
    )
    retry = await _claim_adds(store, "memory")
    assert set(retry.attempts.values()) == {2}
    assert await _adds(store, "memory") is None
    await retry.fail(retry.attempts)

    # The other way round.
    await _move_back(store, FailureRow, FailureRow.claimable_at)
    async with store._engine.begin() as connection:
        await connection.execute(
            update(ChangeRow).values(changed_at=func.current_timestamp())
        )
    await _set_position_times(
        store,
        {
            PositionRow.retried_at: 10,
            PositionRow.called_at: 3600,
            PositionRow.claimable_at: 1,
        },
    )
    batch = await _claim_adds(store, "memory")
    assert set(batch.attempts.values()) == {1}
    assert await _adds(store, "memory") is None


def test_the_lowest_rate_must_be_less_than_the_highest(sqlalchemy_engine):
    with pytest.raises(ValueError, match="lowest_calls_per_minute"):
        SQLAlchemyIngotStoreParams(
            engine=sqlalchemy_engine,
            second_pass_delay_seconds=1,
            lowest_calls_per_minute=600,
        )


# Deletion passes


@pytest.mark.asyncio
async def test_a_deletion_runs_two_passes_a_delay_apart(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])

    first_pass = await _claim_deletes(store, "memory")
    assert [(job.second_pass, job.attempt) for job in first_pass.jobs] == [(False, 1)]
    await first_pass.complete([record.incarnation_uuid])
    assert await _position(store, "memory", "delete") == (2, 1, None)
    assert await _deletes(store, "memory") is None
    assert await _tombstones(store) == 1

    await _make_claimable(store, second_passes=True)
    second_pass = await _claim_deletes(store, "memory")
    assert [(job.second_pass, job.attempt) for job in second_pass.jobs] == [(True, 1)]
    await second_pass.complete([record.incarnation_uuid])
    assert await _position(store, "memory", "delete") == (2, 2, None)
    assert await _tombstones(store) == 0
    assert await _deletes(store, "memory") is None


@pytest.mark.asyncio
async def test_a_renewal_holds_a_batch_of_delete_jobs_past_its_first_lease(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot(), _ingot()])
    incarnation_uuids = {record.incarnation_uuid for record in records}
    await partition.delete([record.ingot.ingot_uuid for record in records])

    batch = await _claim_deletes(store, "memory")
    await _make_claimable(store)
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == incarnation_uuids
    assert await _deletes(store, "memory") is None
    # A renewal returns the jobs the batch has not ended.
    [first, second] = [job.incarnation_uuid for job in batch.jobs]
    await batch.complete([first])
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == {second}

    # Once another claim has taken its jobs, it holds none.
    await _make_claimable(store)
    latest = await _claim_deletes(store, "memory")
    assert [job.attempt for job in latest.jobs] == [2]
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == set()


@pytest.mark.asyncio
async def test_a_second_pass_comes_due_a_delay_after_the_deletion(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    # The deletion was accepted longer ago than the delay, and its first
    # pass has not run.
    async with store._engine.begin() as connection:
        await connection.execute(
            update(ChangeRow).values(
                changed_at=_earlier(store._engine, ChangeRow.changed_at)
            )
        )

    first_pass = await _claim_deletes(store, "memory")
    assert [job.second_pass for job in first_pass.jobs] == [False]
    await first_pass.complete([record.incarnation_uuid])
    # Due at once: the delay runs from the deletion, not from the first pass.
    second_pass = await _claim_deletes(store, "memory")
    assert [job.second_pass for job in second_pass.jobs] == [True]


@pytest.mark.asyncio
async def test_a_claim_of_second_passes_takes_the_ones_that_are_due(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    earlier, later = await partition.add([_ingot(), _ingot()])
    await partition.delete([earlier.ingot.ingot_uuid])
    # The earlier deletion's delay has passed, and the later one's has not.
    await _move_back(store, ChangeRow, ChangeRow.changed_at)
    await partition.delete([later.ingot.ingot_uuid])
    first_passes = await _claim_deletes(store, "memory")
    assert [job.second_pass for job in first_passes.jobs] == [False, False]
    await first_passes.complete([job.incarnation_uuid for job in first_passes.jobs])

    second_pass = await _claim_deletes(store, "memory")

    assert [(job.incarnation_uuid, job.second_pass) for job in second_pass.jobs] == [
        (earlier.incarnation_uuid, True)
    ]
    await second_pass.complete([earlier.incarnation_uuid])
    assert await _deletes(store, "memory") is None
    assert await _tombstones(store) == 1


@pytest.mark.asyncio
async def test_a_second_pass_covers_a_first_pass_that_failed(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    await partition.delete([record.ingot.ingot_uuid])
    first_pass = await _claim_deletes(store, "memory")
    await first_pass.fail([incarnation_uuid])
    # Its retry is in flight when the second pass comes due and is done.
    retry = await _claim_deletes(store, "memory")
    assert [(j.second_pass, j.attempt) for j in retry.jobs] == [(False, 2)]
    async with store._engine.begin() as connection:
        await connection.execute(
            update(ChangeRow).values(
                changed_at=_earlier(store._engine, ChangeRow.changed_at)
            )
        )
        await connection.execute(
            update(PositionRow).values(
                claimable_at=_earlier(store._engine, PositionRow.claimable_at)
            )
        )
    second_pass = await _claim_deletes(store, "memory")
    assert [(j.second_pass, j.attempt) for j in second_pass.jobs] == [(True, 1)]
    await second_pass.complete([incarnation_uuid])

    assert await _count(store, FailureRow) == 0
    assert await _tombstones(store) == 0
    with pytest.raises(JobClaimStaleError):
        await retry.complete([incarnation_uuid])


@pytest.mark.asyncio
async def test_a_second_pass_that_failed_replaces_its_first_passs_retry(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    await partition.delete([record.ingot.ingot_uuid])
    first_pass = await _claim_deletes(store, "memory")
    await first_pass.fail([incarnation_uuid])
    retry = await _claim_deletes(store, "memory")
    wait = await _retry_wait(store)
    await _move_back(store, ChangeRow, ChangeRow.changed_at)
    await _move_back(store, PositionRow, PositionRow.claimable_at)
    second_pass = await _claim_deletes(store, "memory")
    await second_pass.fail([incarnation_uuid])

    # The retry of the first pass ends nothing: the deletion now owes its
    # second.
    with pytest.raises(JobClaimStaleError):
        await retry.complete([incarnation_uuid])
    # The failure keeps its wait and its three attempts, and its retry is due
    # at once.
    assert await _retry_wait(store) == wait
    latest = await _claim_deletes(store, "memory")
    assert [(job.second_pass, job.attempt) for job in latest.jobs] == [(True, 4)]
    await latest.complete([incarnation_uuid])
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_second_passes_ended_in_any_order_delete_each_tombstone(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    await partition.delete([record.ingot.ingot_uuid for record in records])
    first_passes = await _claim_deletes(store, "memory")
    await first_passes.complete([record.incarnation_uuid for record in records])
    await _make_claimable(store, second_passes=True)

    second_passes = await _claim_deletes(store, "memory")
    assert [job.second_pass for job in second_passes.jobs] == [True] * 3
    first, second, third = (job.incarnation_uuid for job in second_passes.jobs)
    # The position stays before the first deletion until its pass ends, so
    # the passes ended before it leave their tombstones until then.
    await second_passes.complete([third])
    await second_passes.complete([second])
    assert await _tombstones(store) == 3
    await second_passes.complete([first])
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_second_passes_that_never_ended_are_set_aside(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(2)])
    incarnation_uuids = [record.incarnation_uuid for record in records]
    await partition.delete([record.ingot.ingot_uuid for record in records])
    first_passes = await _claim_deletes(store, "memory")
    await first_passes.complete(incarnation_uuids[:1])
    await first_passes.fail(incarnation_uuids[1:])
    await _make_claimable(store, second_passes=True)

    # The retry of the first pass that failed is claimed too, and neither
    # claim ends.
    claims = [await _claim_deletes(store, "memory") for _ in range(2)]
    assert sorted([job.second_pass for job in claim.jobs] for claim in claims) == [
        [False],
        [True, True],
    ]
    await _make_claimable(store)

    # Each is retried as a second pass. The one whose first pass had failed
    # goes on from that failure's two attempts.
    attempts = {}
    for _ in records:
        alone = await _claim_deletes(store, "memory")
        [job] = alone.jobs
        assert job.second_pass
        attempts[job.incarnation_uuid] = job.attempt
        await alone.complete([job.incarnation_uuid])
    assert attempts == dict(zip(incarnation_uuids, (2, 4), strict=True))
    assert await _tombstones(store) == 0
    assert await _deletes(store, "memory") is None


@pytest.mark.asyncio
async def test_a_tombstone_stays_while_a_failed_second_pass_owes_it(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("failing")
    await store.register_consumer("passing")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    await partition.delete([record.ingot.ingot_uuid])
    for consumer_name in ("failing", "passing"):
        first_pass = await _claim_deletes(store, consumer_name)
        await first_pass.complete([incarnation_uuid])
    await _make_claimable(store, second_passes=True)

    failed = await _claim_deletes(store, "failing")
    await failed.fail([incarnation_uuid])
    passed = await _claim_deletes(store, "passing")
    await passed.complete([incarnation_uuid])

    # Both positions' second passes are past it; the failure still owes it.
    assert await _tombstones(store) == 1
    retried = await _claim_deletes(store, "failing")
    assert [(job.second_pass, job.attempt) for job in retried.jobs] == [(True, 2)]
    await retried.complete([incarnation_uuid])
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_only_the_latest_claim_ends_a_deletion(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    await partition.delete([record.ingot.ingot_uuid])

    abandoned = await _claim_deletes(store, "memory")
    await _make_claimable(store)
    latest = await _claim_deletes(store, "memory")
    assert latest.jobs[0].attempt == 2

    # The abandoned claim's ends raise and change nothing.
    before = await _position(store, "memory", "delete")
    with pytest.raises(JobClaimStaleError):
        await abandoned.fail([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await abandoned.complete([incarnation_uuid])
    assert await _position(store, "memory", "delete") == before

    # An end ends the job.
    await latest.complete([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await latest.fail([incarnation_uuid])
    assert await _count(store, FailureRow) == 0


# Consumers


@pytest.mark.asyncio
async def test_a_consumer_registered_later_gets_each_live_ingot_from_the_first(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    earlier = await partition.add([_ingot() for _ in range(5)])
    await store.register_consumer("late")
    await store.register_consumer("late")
    [later] = await partition.add([_ingot()])
    await partition.delete([earlier[2].ingot.ingot_uuid])

    assert await _claim_all_adds(store, "late") == [*earlier[:2], *earlier[3:], later]
    # The deletion reaches the consumer too, though it never got the ingot.
    deleted = await _claim_all_deletes(store, "late")
    assert [job.incarnation_uuid for job in deleted] == [earlier[2].incarnation_uuid]


@pytest.mark.asyncio
async def test_a_claim_reads_on_past_numbers_whose_changes_are_gone(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    gone = await partition.add([_ingot() for _ in range(30)])
    await partition.delete(record.ingot.ingot_uuid for record in gone)
    [live] = await partition.add([_ingot()])
    await store.register_consumer("late")

    batch = await _claim_adds(store, "late", limit=5)

    assert batch.records == [live]
    await batch.complete([live.incarnation_uuid])
    assert await _adds(store, "late", limit=5) is None


@pytest.mark.asyncio
async def test_a_position_with_nothing_to_deliver_is_released(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    [gone] = await partition.add([_ingot()])
    await partition.delete([gone.ingot.ingot_uuid])
    # The position starts due, and the partition's log holds nothing.
    await store.register_consumer("late")
    assert await _adds(store, "late") is None

    # The claim released the position, so the next change is due at once.
    [later] = await partition.add([_ingot()])
    assert await _claim_all_adds(store, "late") == [later]


@pytest.mark.asyncio
async def test_tombstones_from_before_a_registration_need_no_passes_from_it(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("early")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    await partition.delete([records[0].ingot.ingot_uuid])

    await store.register_consumer("late")

    assert await _claim_all_adds(store, "late") == records[1:]
    assert await _deletes(store, "late") is None
    # A later deletion reaches it, and the earlier one still does not.
    await partition.delete([records[1].ingot.ingot_uuid])
    for second_passes in (False, True):
        assert [
            (job.incarnation_uuid, job.second_pass)
            for job in await _claim_all_deletes(store, "late")
        ] == [(records[1].incarnation_uuid, second_passes)]
        await _claim_all_deletes(store, "early")
        await _make_claimable(store, second_passes=True)
    # The earlier tombstone waited on the consumer that owed it passes alone.
    await _claim_all_deletes(store, "early")
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_consumers_that_caught_up_stand_at_the_partitions_latest_add(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("early")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(2)])
    await partition.delete([records[0].ingot.ingot_uuid])
    await store.register_consumer("late")

    # The latest add holds the partition's second number and the deletion its
    # third, whenever a consumer registered.
    for consumer_name in ("early", "late"):
        assert await _claim_all_adds(store, consumer_name) == records[1:]
        assert await _position(store, consumer_name) == (2, None, None)


@pytest.mark.asyncio
async def test_a_consumer_registered_before_any_ingot_gets_each_one(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot()])

    assert await _claim_all_adds(store, "memory") == records
    with pytest.raises(ValueError, match="Consumer name"):
        await store.register_consumer("")


@pytest.mark.asyncio
async def test_unregistering_a_consumer_frees_the_tombstones_it_kept(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("kept")
    await store.register_consumer("dropped")
    _, partition = await _partition(store)
    [record, _] = await partition.add([_ingot(), _ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    failing = await _claim_adds(store, "dropped")
    await failing.fail(failing.attempts)

    await store.unregister_consumer("dropped")
    await store.unregister_consumer("never registered")

    assert await _adds(store, "dropped") is None
    assert await _deletes(store, "dropped") is None
    assert await _count(store, PositionRow, PositionRow.consumer_name == "dropped") == 0
    assert await _count(store, FailureRow) == 0
    assert len(await _claim_all_adds(store, "kept")) == 1
    assert len(await _claim_all_deletes(store, "kept")) == 1
    assert await _tombstones(store) == 1

    # Unregistering the consumer that still owed the tombstone its second
    # pass deletes it.
    await store.unregister_consumer("kept")
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_unregistering_a_consumer_frees_its_tombstones_in_every_partition(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("kept")
    await store.register_consumer("dropped")
    for _ in range(3):
        _, partition = await _partition(store)
        [record] = await partition.add([_ingot()])
        await partition.delete([record.ingot.ingot_uuid])
    # The consumer that stays has its second pass done in one partition,
    # failed in another, and still to come in the third.
    assert len(await _claim_all_deletes(store, "kept")) == 3
    await _make_claimable(store, second_passes=True)
    done = await _claim_deletes(store, "kept")
    await done.complete([job.incarnation_uuid for job in done.jobs])
    failed = await _claim_deletes(store, "kept")
    await failed.fail([job.incarnation_uuid for job in failed.jobs])
    assert await _tombstones(store) == 3

    await store.unregister_consumer("dropped")

    # Only the tombstone that the other consumer was done with is deleted.
    async with store._engine.connect() as connection:
        left = set(
            (
                await connection.execute(
                    select(ChangeRow.partition_uuid).where(ChangeRow.kind == "delete")
                )
            ).scalars()
        )
    assert len(left) == 2
    assert done.partition_uuid not in left
    assert failed.partition_uuid in left


# Partitions


@pytest.mark.asyncio
async def test_a_purge_deletes_the_partitions_changes(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine, purge_max_rows=2)
    await store.register_consumer("first")
    await store.register_consumer("second")
    purged_uuid, purged = await _partition(store)
    kept_uuid, kept = await _partition(store)
    records = await purged.add([_ingot() for _ in range(5)])
    await purged.delete([record.ingot.ingot_uuid for record in records[:2]])
    failing = await _claim_adds(store, "first")
    await failing.fail(failing.attempts)
    [kept_record] = await kept.add([_ingot()])

    calls = 1
    while await store.purge_partition(purged_uuid):
        calls += 1
    assert calls > 2

    for table in (ChangeRow, FailureRow):
        assert await _count(store, table, table.partition_uuid == purged_uuid) == 0
    assert await kept.get_by_incarnation([kept_record.incarnation_uuid])
    assert [r.incarnation_uuid for r in await _claim_all_adds(store, "second")] == [
        kept_record.incarnation_uuid
    ]

    await store.drop_partition(purged_uuid)
    assert (
        await _count(store, PositionRow, PositionRow.partition_uuid == purged_uuid) == 0
    )
    assert await store.get_partition(purged_uuid) is None
    assert not await store.purge_partition(purged_uuid)
    assert await store.get_partition(kept_uuid) is not None


@pytest.mark.asyncio
async def test_creating_a_partition_again_succeeds(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    partition_uuid = uuid4()

    assert await store.get_partition(partition_uuid) is None
    await store.create_partition(partition_uuid)
    await store.create_partition(partition_uuid)

    assert await store.get_partition(partition_uuid) is not None


@pytest.mark.asyncio
async def test_an_add_to_a_dropped_partition_is_refused(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    while await store.purge_partition(partition_uuid):
        pass
    await store.drop_partition(partition_uuid)

    with pytest.raises(PartitionDroppedError) as dropped:
        await partition.add([_ingot()])

    assert dropped.value.partition_uuid == partition_uuid
    # A deletion finds nothing to delete.
    await partition.delete([record.ingot.ingot_uuid])
    assert await _count(store, ChangeRow) == 0


# Concurrency on PostgreSQL, where writers lock rows


async def _blocked_or_done(engine: AsyncEngine, task: asyncio.Task) -> str:
    """Wait until `task` finishes ("done") or another backend waits on a lock ("blocked")."""
    deadline = asyncio.get_running_loop().time() + 30
    while not task.done():
        async with engine.connect() as connection:
            blocked = (
                await connection.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE wait_event_type = 'Lock' "
                        "AND datname = current_database() "
                        "AND pid != pg_backend_pid()"
                    )
                )
            ).scalar_one()
        if blocked:
            return "blocked"
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError("the task neither blocked on a lock nor finished")
        await asyncio.sleep(0.01)
    return "done"


async def _until_waiting(engine: AsyncEngine, count: int) -> None:
    """Wait until `count` other backends wait on locks."""
    deadline = asyncio.get_running_loop().time() + 30
    while True:
        async with engine.connect() as connection:
            waiting = (
                await connection.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE wait_event_type = 'Lock' "
                        "AND datname = current_database() "
                        "AND pid != pg_backend_pid()"
                    )
                )
            ).scalar_one()
        if waiting == count:
            return
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError(f"{waiting} backends wait on locks, not {count}")
        await asyncio.sleep(0.01)


async def _retried_failure(
    store: SQLAlchemyIngotStore, partition: SQLAlchemyIngotStorePartition
) -> IngotRecord:
    """Add an ingot whose add fails once for consumer "memory", which leaves its retry due."""
    [record] = await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")
    await batch.fail([record.incarnation_uuid])
    return record


@pytest.mark.asyncio
async def test_an_end_of_a_retry_takes_its_turn_after_a_deletion_of_its_ingot(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    record = await _retried_failure(store, partition)
    retry = await _claim_adds(store, "memory")
    assert retry.records == [record]

    async with sqlalchemy_engine.connect() as hold:
        # Holds the deletion in its turn, after it deleted the add and its
        # failure: its read of the consumers waits on this lock.
        await hold.execute(text("LOCK TABLE ingot_store_cs IN ACCESS EXCLUSIVE MODE"))
        deletion = asyncio.create_task(partition.delete([record.ingot.ingot_uuid]))
        await _until_waiting(sqlalchemy_engine, 1)
        end = asyncio.create_task(retry.complete([record.incarnation_uuid]))
        await _until_waiting(sqlalchemy_engine, 2)
        await hold.rollback()
    await deletion
    # The deletion ended the job.
    with pytest.raises(JobClaimStaleError):
        await end

    assert await _count(store, FailureRow) == 0
    [job] = (await _claim_deletes(store, "memory")).jobs
    assert job.incarnation_uuid == record.incarnation_uuid


@pytest.mark.asyncio
async def test_a_claim_passes_over_a_partition_whose_deletion_is_in_flight(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    record = await _retried_failure(store, partition)

    async with sqlalchemy_engine.connect() as hold:
        # Holds the deletion in its turn, after it deleted the add and its
        # failure: its read of the consumers waits on this lock.
        await hold.execute(text("LOCK TABLE ingot_store_cs IN ACCESS EXCLUSIVE MODE"))
        deletion = asyncio.create_task(partition.delete([record.ingot.ingot_uuid]))
        await _until_waiting(sqlalchemy_engine, 1)
        # A claim that waited for the turn would wait on the deletion, which
        # this hold outlives.
        assert await asyncio.wait_for(_adds(store, "memory"), 30) is None
        await hold.rollback()
    await deletion

    # The failure was deleted with its add, so the next claim delivers the
    # deletion alone.
    assert await _adds(store, "memory") is None
    batch = await _claim_deletes(store, "memory")
    assert [job.incarnation_uuid for job in batch.jobs] == [record.incarnation_uuid]
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_a_renewal_and_a_batch_end_wait_for_their_partitions_turn(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")

    async with write_connection(sqlalchemy_engine) as turn:
        # A turn's first statement.
        await turn.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_add_seq=PartitionRow.last_add_seq)
        )
        renewal = asyncio.create_task(batch.renew(lease_seconds=LEASE_SECONDS))
        assert await _blocked_or_done(sqlalchemy_engine, renewal) == "blocked"
    assert await renewal == {record.incarnation_uuid}

    async with write_connection(sqlalchemy_engine) as turn:
        await turn.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_add_seq=PartitionRow.last_add_seq)
        )
        end = asyncio.create_task(batch.complete([record.incarnation_uuid]))
        assert await _blocked_or_done(sqlalchemy_engine, end) == "blocked"
    await end
    assert (await _position(store, "memory"))[0] == 1


@pytest.mark.asyncio
async def test_an_unregistration_waits_for_a_turn_in_flight(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    first_pass = await _claim_deletes(store, "memory")
    await first_pass.fail([record.incarnation_uuid])
    # The second pass has been due for longer than the first one's retry.
    await _move_back(store, ChangeRow, ChangeRow.changed_at)
    await _move_back(store, PositionRow, PositionRow.claimable_at)
    second_pass = await _claim_deletes(store, "memory")
    assert [job.second_pass for job in second_pass.jobs] == [True]

    async with sqlalchemy_engine.connect() as hold:
        # Holds the end in its turn, after it moved its position: its
        # deletion of the failure the second pass covers waits on this lock.
        await hold.execute(select(FailureRow.seq).with_for_update())
        end = asyncio.create_task(second_pass.complete([record.incarnation_uuid]))
        await _until_waiting(sqlalchemy_engine, 1)
        unregistration = asyncio.create_task(store.unregister_consumer("memory"))
        await _until_waiting(sqlalchemy_engine, 2)
        await hold.rollback()
    await end
    await unregistration

    assert await _count(store, PositionRow) == 0
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_adds_of_overlapping_uuids_in_any_order_do_not_deadlock(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)

    for _ in range(5):
        ingots = [_ingot() for _ in range(200)]
        results = await asyncio.gather(
            partition.add(ingots),
            partition.add(list(reversed(ingots))),
            return_exceptions=True,
        )
        assert sorted(type(result).__name__ for result in results) == [
            "IngotAlreadyExistsError",
            "list",
        ]


@pytest.mark.asyncio
async def test_deletions_of_overlapping_uuids_do_not_deadlock(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)

    for _ in range(10):
        records = await partition.add([_ingot() for _ in range(1000)])
        ingot_uuids = [record.ingot.ingot_uuid for record in records]
        # Overlapping requests of different sizes, so their UUIDs come in
        # different orders.
        await asyncio.gather(
            partition.delete(ingot_uuids[:700]),
            partition.delete(ingot_uuids[300:]),
            partition.delete(ingot_uuids[100:900:3]),
            partition.delete(ingot_uuids[::7]),
        )
        assert (
            await partition.get_by_incarnation(
                [record.incarnation_uuid for record in records]
            )
            == {}
        )

    # Each ingot was deleted once.
    assert await _tombstones(store) == 10 * 1000


@pytest.mark.asyncio
async def test_a_deletion_waits_for_a_purge_of_its_partition(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])

    async with write_connection(sqlalchemy_engine) as purge:
        # The purge's first statement, taking the partition's turn.
        await purge.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_add_seq=PartitionRow.last_add_seq)
        )
        deletion = asyncio.create_task(partition.delete([record.ingot.ingot_uuid]))
        assert await _blocked_or_done(sqlalchemy_engine, deletion) == "blocked"
    await deletion


@pytest.mark.asyncio
async def test_a_purge_waits_for_a_deletion_of_its_partition(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    records = await partition.add([_ingot(), _ingot()])

    async with sqlalchemy_engine.connect() as hold:
        # Holds the deletion in its turn: its read of the consumers waits on
        # this lock.
        await hold.execute(text("LOCK TABLE ingot_store_cs IN ACCESS EXCLUSIVE MODE"))
        deletion = asyncio.create_task(partition.delete([records[0].ingot.ingot_uuid]))
        await _until_waiting(sqlalchemy_engine, 1)
        purge = asyncio.create_task(store.purge_partition(partition_uuid))
        await _until_waiting(sqlalchemy_engine, 2)
        await hold.rollback()
    await deletion

    # The purge found the deletion's tombstone with the add it left.
    assert await purge is True
    assert await _count(store, ChangeRow) == 0


@pytest.mark.asyncio
async def test_an_add_waits_for_a_batch_end_of_its_partition(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    [first] = await partition.add([_ingot()])
    batch = await _claim_adds(store, "memory")

    async with write_connection(sqlalchemy_engine) as end:
        # A batch end's first statement, taking the partition's turn.
        await end.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_add_seq=PartitionRow.last_add_seq)
        )
        add = asyncio.create_task(partition.add([_ingot()]))
        assert await _blocked_or_done(sqlalchemy_engine, add) == "blocked"
    [later] = await add

    # The end that releases the position reads the head the add set.
    await batch.complete([first.incarnation_uuid])
    assert await _claim_all_adds(store, "memory") == [later]


@pytest.mark.asyncio
async def test_claimers_running_at_once_claim_different_positions(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    records = []
    for _ in range(10):
        _, partition = await _partition(store)
        records += await partition.add([_ingot() for _ in range(3)])

    batches = await asyncio.gather(
        *(_adds(store, "memory", limit=3) for _ in range(10))
    )

    claimed = [r.incarnation_uuid for batch in batches if batch for r in batch.records]
    assert sorted(claimed) == sorted(record.incarnation_uuid for record in records)


@pytest.mark.asyncio
async def test_a_registration_waits_for_an_add_in_flight(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    partition_uuid, partition = await _partition(store)
    [earlier] = await partition.add([_ingot()])

    async with write_connection(sqlalchemy_engine) as add:
        # An add's first statement, taking the partition's next number.
        await add.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_add_seq=PartitionRow.last_add_seq + 1)
        )
        registration = asyncio.create_task(store.register_consumer("late"))
        assert await _blocked_or_done(sqlalchemy_engine, registration) == "blocked"
    await registration

    claimed = await _claim_all_adds(store, "late")
    assert [record.incarnation_uuid for record in claimed] == [earlier.incarnation_uuid]


@pytest.mark.asyncio
async def test_a_claim_passes_over_a_partition_whose_turn_is_taken(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    held_uuid, held = await _partition(store)
    _, free = await _partition(store)
    [held_record] = await held.add([_ingot()])
    [free_record] = await free.add([_ingot()])

    async with write_connection(sqlalchemy_engine) as turn:
        # A turn's first statement, in the partition whose position came due
        # first.
        await turn.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == held_uuid)
            .values(last_add_seq=PartitionRow.last_add_seq)
        )
        # A claim that waited for the turn would wait on this transaction,
        # which outlives it.
        batch = await asyncio.wait_for(_adds(store, "memory"), 30)
        assert batch is not None
        assert batch.records == [free_record]
        await batch.complete([free_record.incarnation_uuid])
        assert await asyncio.wait_for(_adds(store, "memory"), 30) is None
    assert await _claim_all_adds(store, "memory") == [held_record]
