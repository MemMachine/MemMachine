"""The SQLAlchemy ingot store: ingots accepted and deleted in one transaction each, and delivered to every registered consumer through its positions in each partition's log."""

import asyncio
import itertools
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine

from memmachine_server.common.data_types import PropertyValue
from memmachine_server.common.ingot_store import (
    DeleteJob,
    Ingot,
    IngotAlreadyExistsError,
    IngotRecord,
    IngotTooLargeError,
    JobBatch,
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


async def _store(engine: AsyncEngine, **params: float) -> SQLAlchemyIngotStore:
    store = SQLAlchemyIngotStore(
        SQLAlchemyIngotStoreParams(
            engine=engine,
            second_pass_delay_seconds=int(SECOND_PASS_DELAY.total_seconds()),
            **params,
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


async def _make_claimable(
    store: SQLAlchemyIngotStore, *, second_passes: bool = False
) -> None:
    """
    Move every lease and wait back past their ends, so open claims have run out and failures are due.

    With `second_passes`, the changes' times move back too, past the
    second-pass delay.
    """
    engine = store._engine
    await _end_holds(store)
    async with engine.begin() as connection:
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


async def _age_changes(store: SQLAlchemyIngotStore) -> None:
    """Move the changes' times back an hour, so they have been due longer than a retry that comes due now."""
    engine = store._engine
    earlier = (
        func.datetime(ChangeRow.changed_at, "-1 hours")
        if engine.dialect.name == "sqlite"
        else ChangeRow.changed_at - timedelta(hours=1)
    )
    async with engine.begin() as connection:
        await connection.execute(update(ChangeRow).values(changed_at=earlier))


async def _end_holds(store: SQLAlchemyIngotStore) -> None:
    """Move every position's lease or wait back past its end, leaving the failures' due times."""
    engine = store._engine
    async with engine.begin() as connection:
        await connection.execute(
            update(PositionRow).values(
                claimable_at=_earlier(engine, PositionRow.claimable_at),
                held_until=_earlier(engine, PositionRow.held_until),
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


async def _position(store: SQLAlchemyIngotStore, consumer_name: str) -> tuple:
    """The consumer's one position: its first and second passes' numbers, its wait, and its open claim's number."""
    async with store._engine.connect() as connection:
        return tuple(
            (
                await connection.execute(
                    select(
                        PositionRow.first_seq,
                        PositionRow.second_seq,
                        PositionRow.retry_wait_seconds,
                        PositionRow.claim_number,
                    ).where(PositionRow.consumer_name == consumer_name)
                )
            ).one()
        )


async def _due_times(store: SQLAlchemyIngotStore) -> tuple:
    """When the one position and its one failure come due."""
    async with store._engine.connect() as connection:
        return (
            (await connection.execute(select(PositionRow.claimable_at))).scalar_one(),
            (await connection.execute(select(FailureRow.claimable_at))).scalar_one(),
        )


async def _claim(
    store: SQLAlchemyIngotStore, consumer_name: str, limit: int = 100
) -> JobBatch | None:
    return await store.claim_jobs(
        consumer_name, limit=limit, lease_seconds=LEASE_SECONDS
    )


async def _claim_all(
    store: SQLAlchemyIngotStore, consumer_name: str
) -> tuple[list[IngotRecord], list[DeleteJob]]:
    """Claim and complete every claimable change of the consumer, batch by batch, and return the records and the deletions; positions move on, so the claims run out."""
    records: list[IngotRecord] = []
    delete_jobs: list[DeleteJob] = []
    batches = 0
    while (batch := await _claim(store, consumer_name)) is not None:
        records += batch.records
        delete_jobs += batch.delete_jobs
        await batch.progress(
            j.incarnation_uuid for j in batch.delete_jobs if not j.second_pass
        )
        await batch.complete(
            [r.incarnation_uuid for r in batch.records]
            + [j.incarnation_uuid for j in batch.delete_jobs if j.second_pass]
        )
        batches += 1
        assert batches <= 100, "the claims never ran out"
    return records, delete_jobs


async def _claimed_add_records(
    store: SQLAlchemyIngotStore, consumer_name: str
) -> list[IngotRecord]:
    """The records of every claimable add of the consumer."""
    records, _ = await _claim_all(store, consumer_name)
    return records


async def _claim_some(
    store: SQLAlchemyIngotStore, consumer_name: str, limit: int = 100
) -> JobBatch:
    batch = await _claim(store, consumer_name, limit)
    assert batch is not None
    return batch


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
    records, delete_jobs = await _claim_all(store, "consumer")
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
    assert await _claimed_add_records(store, "memory") == [record]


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
        batch = await _claim_some(store, consumer_name)
        assert batch.partition_uuid == partition_uuid
        assert batch.records == records
        assert set(batch.attempts.values()) == {1}
        await batch.complete(batch.attempts)

    assert await _claim(store, "first") is None
    assert await _position(store, "first") == (2, 0, None, None)


@pytest.mark.asyncio
async def test_changes_reach_a_consumer_in_number_order(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(4)])
    await partition.delete([records[1].ingot.ingot_uuid])
    later = await partition.add([_ingot() for _ in range(2)])

    # One change a batch, so each batch's place in the order is its change's.
    delivered: list[UUID] = []
    while (batch := await _claim(store, "memory", limit=1)) is not None:
        assert len(batch.records) + len(batch.delete_jobs) == 1
        delivered += [r.incarnation_uuid for r in batch.records]
        delivered += [j.incarnation_uuid for j in batch.delete_jobs]
        await batch.progress(j.incarnation_uuid for j in batch.delete_jobs)
        await batch.complete(r.incarnation_uuid for r in batch.records)
        assert len(delivered) <= 10, "the claims never ran out"

    # Numbers 1 to 7: the deleted ingot's add is gone, and its tombstone took
    # number 5.
    assert delivered == [
        records[0].incarnation_uuid,
        records[2].incarnation_uuid,
        records[3].incarnation_uuid,
        records[1].incarnation_uuid,
        later[0].incarnation_uuid,
        later[1].incarnation_uuid,
    ]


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
    # The older partition's position came due first.
    async with store._engine.begin() as connection:
        earlier = (
            func.datetime(PositionRow.claimable_at, "-1 hours")
            if store._engine.dialect.name == "sqlite"
            else PositionRow.claimable_at - timedelta(hours=1)
        )
        await connection.execute(
            update(PositionRow)
            .where(PositionRow.partition_uuid == older_uuid)
            .values(claimable_at=earlier)
        )

    first = await _claim_some(store, "memory", limit=2)
    # A held position is not claimed again.
    second = await _claim_some(store, "memory", limit=10)
    assert await _claim(store, "memory") is None
    await first.complete(first.attempts)
    await second.complete(second.attempts)
    # The older partition came due again when the first batch ended, after
    # the newer one.
    third = await _claim_some(store, "memory", limit=10)

    assert first.partition_uuid == older_uuid
    assert first.records == older_records[:2]
    assert second.partition_uuid == newer_uuid
    assert second.records == newer_records
    assert third.partition_uuid == older_uuid
    assert third.records == older_records[2:]
    await third.complete(third.attempts)
    assert await _claim(store, "memory") is None
    with pytest.raises(ValueError, match="at least 1"):
        await _claim(store, "memory", limit=0)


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
    batch = await _claim_some(store, "memory")
    both = {deleted.incarnation_uuid, kept.incarnation_uuid}
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == both

    await partition.delete([deleted.ingot.ingot_uuid])

    assert await batch.renew(lease_seconds=LEASE_SECONDS) == {kept.incarnation_uuid}
    await batch.complete(both)
    # The deletion reaches the consumer after the batch.
    _, delete_jobs = await _claim_all(store, "memory")
    assert delete_jobs == [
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
    first = await _claim_some(store, "memory")

    assert await _claim(store, "memory") is None

    # A claim that never ended fails once its lease has passed: its change
    # is set aside and retried, and the claim no longer holds it.
    await _make_claimable(store)
    second = await _claim_some(store, "memory")
    assert second.attempts == {incarnation_uuid: 2}
    assert await first.renew(lease_seconds=LEASE_SECONDS) == set()
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}

    # The first claim's completion raises and changes nothing; the latest
    # claim's ends the change.
    with pytest.raises(JobClaimStaleError):
        await first.complete([incarnation_uuid])
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}
    await second.complete([incarnation_uuid])
    assert await _position(store, "memory") == (1, 1, None, None)
    assert await _count(store, FailureRow) == 0
    # An end after the batch's last raises, and a renewal holds nothing.
    with pytest.raises(JobClaimStaleError):
        await second.complete([incarnation_uuid])
    [later] = await partition.add([_ingot()])
    assert await second.renew(lease_seconds=LEASE_SECONDS) == set()
    assert await _claimed_add_records(store, "memory") == [later]


@pytest.mark.asyncio
async def test_an_add_during_a_batch_leaves_its_position_held(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [first] = await partition.add([_ingot()])
    batch = await _claim_some(store, "memory")

    [later] = await partition.add([_ingot()])

    assert await _claim(store, "memory") is None
    await batch.complete([first.incarnation_uuid])
    assert await _claimed_add_records(store, "memory") == [later]


@pytest.mark.asyncio
async def test_a_batch_ended_in_parts_moves_its_position_past_each_ended_prefix(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    batch = await _claim_some(store, "memory")

    await batch.complete([records[0].incarnation_uuid, records[2].incarnation_uuid])
    # The second change is still held.
    assert (await _position(store, "memory"))[0] == 1
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == {
        records[1].incarnation_uuid
    }
    await batch.complete([records[1].incarnation_uuid])
    assert (await _position(store, "memory"))[0] == 3
    assert await _claim(store, "memory") is None


@pytest.mark.asyncio
async def test_a_failed_change_is_set_aside_and_retried_by_itself(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [failing, *others] = await partition.add([_ingot() for _ in range(3)])
    incarnation_uuid = failing.incarnation_uuid

    first = await _claim_some(store, "memory")
    await first.fail([incarnation_uuid])
    await first.complete(r.incarnation_uuid for r in others)
    assert await first.renew(lease_seconds=LEASE_SECONDS) == set()
    # The position is past all three, and the failure's first retry is due
    # at once, by itself.
    assert (await _position(store, "memory"))[0] == 3
    second = await _claim_some(store, "memory")
    assert second.records == [failing]
    assert second.attempts == {incarnation_uuid: 2}

    # After its second failed call the change waits, and its position comes
    # due when it does.
    await second.fail([incarnation_uuid])
    position_due, failure_due = await _due_times(store)
    assert position_due == failure_due
    assert await _claim(store, "memory") is None
    # A later change is delivered meanwhile, which ends the slow-down.
    [later] = await partition.add([_ingot()])
    assert await _claimed_add_records(store, "memory") == [later]
    assert (await _position(store, "memory"))[2] is None

    # A retry that fails slows nothing but itself.
    await _make_claimable(store)
    third = await _claim_some(store, "memory")
    assert third.attempts == {incarnation_uuid: 3}
    await third.fail([incarnation_uuid])
    assert (await _position(store, "memory"))[2] is None
    await _make_claimable(store)
    fourth = await _claim_some(store, "memory")
    assert fourth.attempts == {incarnation_uuid: 4}
    await fourth.complete([incarnation_uuid])
    assert await _count(store, FailureRow) == 0
    assert await _claim(store, "memory") is None


@pytest.mark.asyncio
async def test_a_change_set_aside_waits_longer_after_each_failed_retry(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    batch = await _claim_some(store, "memory")
    await batch.fail([incarnation_uuid])

    waits = []
    for _ in range(40):
        await _make_claimable(store)
        retry = await _claim_some(store, "memory")
        await retry.fail([incarnation_uuid])
        async with store._engine.connect() as connection:
            waits.append(
                (
                    await connection.execute(select(FailureRow.retry_wait_seconds))
                ).scalar_one()
            )

    # No wait after the first failed call, the first wait after the second,
    # then each longer than the last, without end.
    assert waits[:5] == [30, 33, 36, 39, 42]
    assert all(later > earlier for earlier, later in itertools.pairwise(waits))
    assert await _count(store, FailureRow, FailureRow.attempts == 41) == 1


@pytest.mark.asyncio
async def test_a_slowed_partitions_wait_is_set_by_the_stores_parameter(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine, slowed_wait_seconds=10)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(4)])
    await _age_changes(store)

    waits = []
    for record in records:
        batch = await _claim_some(store, "memory", limit=1)
        assert batch.records == [record]
        await batch.fail([record.incarnation_uuid])
        waits.append((await _position(store, "memory"))[2])
        await _end_holds(store)

    # No wait after the failed call that slows it, then the same wait after
    # each.
    assert waits == [0, 10, 10, 10]


@pytest.mark.asyncio
async def test_a_set_aside_changes_waits_are_set_by_the_stores_parameters(
    sqlalchemy_engine,
):
    store = await _store(
        sqlalchemy_engine, first_retry_wait_seconds=5, retry_wait_growth=2.0
    )
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    batch = await _claim_some(store, "memory")
    await batch.fail(batch.attempts)

    waits = []
    for _ in range(3):
        await _make_claimable(store)
        retry = await _claim_some(store, "memory")
        assert retry.records == [record]
        await retry.fail(retry.attempts)
        async with store._engine.connect() as connection:
            waits.append(
                (
                    await connection.execute(select(FailureRow.retry_wait_seconds))
                ).scalar_one()
            )

    assert waits == [5, 10, 20]


@pytest.mark.asyncio
async def test_failing_a_change_deleted_during_its_batch_sets_nothing_aside(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    batch = await _claim_some(store, "memory")
    await partition.delete([deleted.ingot.ingot_uuid])

    await batch.fail([deleted.incarnation_uuid])
    await batch.complete([kept.incarnation_uuid])

    assert await _count(store, FailureRow) == 0
    # The position is past both adds, and delivers the deletion.
    records, delete_jobs = await _claim_all(store, "memory")
    assert records == []
    assert [job.incarnation_uuid for job in delete_jobs] == [deleted.incarnation_uuid]


@pytest.mark.asyncio
async def test_a_claim_that_never_ended_has_its_changes_set_aside(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [first, second, third] = await partition.add([_ingot() for _ in range(3)])

    # A claim that never ends, as when a change brings the consumer down.
    abandoned = await _claim_some(store, "memory")
    assert abandoned.records == [first, second, third]
    await _make_claimable(store)

    # Each of its changes is retried by itself, so one that brings the
    # consumer down again holds no other.
    for record in (first, second, third):
        alone = await _claim_some(store, "memory")
        assert alone.records == [record]
        assert alone.attempts == {record.incarnation_uuid: 2}
        await alone.complete([record.incarnation_uuid])
    assert await _claim(store, "memory") is None
    assert await _count(store, FailureRow) == 0
    assert await _position(store, "memory") == (3, 3, None, None)
    with pytest.raises(JobClaimStaleError):
        await abandoned.complete([first.incarnation_uuid])


@pytest.mark.asyncio
async def test_a_partition_whose_new_changes_fail_takes_one_at_a_time_and_waits_between(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(6)])
    await _age_changes(store)

    async def slowed() -> tuple:
        """The position's first passes' number and its wait."""
        first_seq, _, wait, _ = await _position(store, "memory")
        return first_seq, wait

    # A failed call of new changes sets them aside and slows the partition,
    # with no wait yet.
    first = await _claim_some(store, "memory", limit=2)
    assert first.records == records[:2]
    await first.fail(first.attempts)
    assert await slowed() == (2, 0)
    # Each claim then takes one change. The next new change has been due
    # longer than the retries of the two set aside.
    second = await _claim_some(store, "memory", limit=2)
    assert second.records == [records[2]]
    await second.fail(second.attempts)
    # The partition waits after its second failed call in a row, though the
    # retries of the changes set aside are due.
    assert await slowed() == (3, 60)
    assert await _claim(store, "memory") is None
    await _end_holds(store)
    third = await _claim_some(store, "memory", limit=2)
    assert third.records == [records[3]]
    await third.fail(third.attempts)
    assert await slowed() == (4, 60)
    assert await _claim(store, "memory") is None

    # A call that succeeds ends the slow-down: the next claim takes a batch.
    await _end_holds(store)
    fourth = await _claim_some(store, "memory", limit=2)
    assert fourth.records == [records[4]]
    await fourth.complete(fourth.attempts)
    assert await slowed() == (5, None)
    [later] = await partition.add([_ingot()])
    fifth = await _claim_some(store, "memory", limit=2)
    assert fifth.records == [records[5], later]
    await fifth.complete(fifth.attempts)
    # The four changes set aside are retried one claim each.
    retried = []
    for _ in range(4):
        retry = await _claim_some(store, "memory", limit=2)
        retried += retry.records
        await retry.complete(retry.attempts)
    assert retried == records[:4]
    assert await _claim(store, "memory") is None


@pytest.mark.asyncio
async def test_a_failed_retry_affects_no_wait_but_its_own(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(2)])
    await _age_changes(store)
    for record in records:
        batch = await _claim_some(store, "memory", limit=1)
        await batch.fail([record.incarnation_uuid])
    assert (await _position(store, "memory"))[2] == 60

    # With no new change waiting, the claim retries a change set aside. Its
    # failure leaves the partition's wait as it was, and the partition is
    # not held: the next claim takes the other change set aside at once.
    await _end_holds(store)
    retry = await _claim_some(store, "memory")
    assert retry.attempts == {records[0].incarnation_uuid: 2}
    await retry.fail(retry.attempts)
    assert (await _position(store, "memory"))[2] == 60
    retry = await _claim_some(store, "memory")
    assert retry.attempts == {records[1].incarnation_uuid: 2}

    # A retry that succeeds ends the slow-down.
    await retry.complete(retry.attempts)
    assert (await _position(store, "memory"))[2] is None


@pytest.mark.asyncio
async def test_a_claim_of_second_passes_that_never_ended_has_them_set_aside(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    first_pass = await _claim_some(store, "memory")
    await first_pass.progress([record.incarnation_uuid])

    await _make_claimable(store, second_passes=True)
    abandoned = await _claim_some(store, "memory")
    assert [job.second_pass for job in abandoned.delete_jobs] == [True]
    await _make_claimable(store)
    retry = await _claim_some(store, "memory")

    assert [(job.second_pass, job.attempt) for job in retry.delete_jobs] == [(True, 2)]
    # The position's second passes are past the tombstone, which stays while
    # the failure owes it a pass.
    assert (await _position(store, "memory"))[1] == 2
    assert await _count(store, FailureRow, FailureRow.second_pass.is_(True)) == 1
    assert await _tombstones(store) == 1
    await retry.complete([record.incarnation_uuid])
    assert await _count(store, FailureRow) == 0
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_a_position_held_by_a_claim_or_a_wait_is_not_claimed_when_changes_arrive(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(2)])
    await _age_changes(store)
    for record in records:
        batch = await _claim_some(store, "memory", limit=1)
        await batch.fail([record.incarnation_uuid])

    # The partition waits after its second failed call in a row: an add and
    # a deletion during the wait do not make it claimable.
    [later] = await partition.add([_ingot()])
    await partition.delete([later.ingot.ingot_uuid])
    assert await _claim(store, "memory") is None

    # A claim of a change set aside holds the position for its lease, too.
    await _end_holds(store)
    retry = await _claim_some(store, "memory")
    assert retry.attempts == {records[0].incarnation_uuid: 2}
    await partition.add([_ingot()])
    assert await _claim(store, "memory") is None
    assert await retry.renew(lease_seconds=LEASE_SECONDS) == set(retry.attempts)
    await retry.complete(retry.attempts)


@pytest.mark.asyncio
async def test_a_claim_of_one_kind_of_work_leaves_the_other_kinds_where_they_are(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [deleted, failing] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])
    first = await _claim_some(store, "memory")
    await first.progress([deleted.incarnation_uuid])
    await first.fail([failing.incarnation_uuid])
    [later] = await partition.add([_ingot()])
    # The retry has been due the longest, then the second pass, then the add.
    await _make_claimable(store, second_passes=True)
    async with store._engine.begin() as connection:
        await connection.execute(
            update(ChangeRow)
            .where(ChangeRow.incarnation_uuid == later.incarnation_uuid)
            .values(changed_at=func.current_timestamp())
        )

    retry = await _claim_some(store, "memory")
    assert (retry.records, retry.delete_jobs) == ([failing], [])
    assert retry.attempts == {failing.incarnation_uuid: 2}
    # The claim left the second passes where they were.
    assert (await _position(store, "memory"))[1] == 0
    await retry.complete(retry.attempts)
    second_pass = await _claim_some(store, "memory")
    assert (second_pass.records, len(second_pass.delete_jobs)) == ([], 1)
    assert second_pass.delete_jobs[0].second_pass
    await second_pass.complete([deleted.incarnation_uuid])
    rest = await _claim_some(store, "memory")
    assert (rest.records, rest.delete_jobs) == ([later], [])
    await rest.complete(rest.attempts)
    assert await _claim(store, "memory") is None


@pytest.mark.asyncio
async def test_a_second_pass_that_never_ended_is_set_aside_over_its_failed_first_pass(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    await partition.delete([record.ingot.ingot_uuid])
    first_pass = await _claim_some(store, "memory")
    await first_pass.fail([incarnation_uuid])
    assert await _count(store, FailureRow, FailureRow.second_pass.is_(False)) == 1

    # The second pass comes due and its claim never ends.
    await _make_claimable(store, second_passes=True)
    abandoned = await _claim_some(store, "memory")
    assert [job.second_pass for job in abandoned.delete_jobs] == [True]
    # The claim fails once its lease has passed. It is the partition's
    # second failed call in a row, so the partition waits.
    await _make_claimable(store)
    assert await _claim(store, "memory") is None
    assert await _count(store, FailureRow, FailureRow.second_pass.is_(True)) == 1
    await _end_holds(store)
    retry = await _claim_some(store, "memory")

    assert [(job.second_pass, job.attempt) for job in retry.delete_jobs] == [(True, 2)]
    assert await _count(store, FailureRow) == 1
    assert await _tombstones(store) == 1
    await retry.complete([incarnation_uuid])
    assert await _count(store, FailureRow) == 0
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_a_batch_of_an_earlier_registration_ends_nothing(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    earlier = await _claim_some(store, "memory", limit=1)
    await earlier.complete(earlier.attempts)
    earlier = await _claim_some(store, "memory")
    assert earlier.records == records[1:]

    # The consumer is registered anew while the batch runs, and claims from
    # the start of the log.
    await store.unregister_consumer("memory")
    await store.register_consumer("memory")
    for _ in range(2):
        latest = await _claim_some(store, "memory", limit=1)
        with pytest.raises(JobClaimStaleError):
            await earlier.complete(earlier.attempts)
        assert await earlier.renew(lease_seconds=LEASE_SECONDS) == set()
        await latest.complete(latest.attempts)

    assert (await _position(store, "memory"))[0] == 2
    assert await _claimed_add_records(store, "memory") == records[2:]


@pytest.mark.asyncio
async def test_a_released_position_comes_due_no_earlier_than_its_release(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    busy_uuid, busy = await _partition(store)
    other_uuid, other = await _partition(store)
    await busy.add([_ingot() for _ in range(3)])
    batch = await _claim_some(store, "memory")
    await batch.fail(batch.attempts)
    await other.add([_ingot()])
    # The busy partition's retries have been due far longer than the other
    # partition's change, and its position came due first.
    await _make_claimable(store)
    engine = store._engine
    async with engine.begin() as connection:
        for partition_uuid, hours in ((busy_uuid, 2), (other_uuid, 1)):
            earlier = (
                func.datetime("now", f"-{hours} hours")
                if engine.dialect.name == "sqlite"
                else func.now() - timedelta(hours=hours)
            )
            await connection.execute(
                update(PositionRow)
                .where(PositionRow.partition_uuid == partition_uuid)
                .values(claimable_at=earlier, held_until=None)
            )

    claimed = []
    for _ in range(3):
        batch = await _claim_some(store, "memory")
        claimed.append(batch.partition_uuid)
        await batch.complete(batch.attempts)

    # Once released, the busy partition waits its turn behind the other,
    # though it still holds retries that came due long ago.
    assert claimed == [busy_uuid, other_uuid, busy_uuid]


# Deletion passes


@pytest.mark.asyncio
async def test_a_deletion_runs_two_passes_a_delay_apart(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("first")
    await store.register_consumer("second")
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid

    await partition.delete([record.ingot.ingot_uuid])

    for consumer_name in ("first", "second"):
        first_pass = await _claim_some(store, consumer_name)
        assert first_pass.partition_uuid == partition_uuid
        assert first_pass.records == []
        assert first_pass.delete_jobs == [
            DeleteJob(
                incarnation_uuid=incarnation_uuid,
                second_pass=False,
                attempt=1,
            )
        ]
        await first_pass.progress([incarnation_uuid])
    assert await _claim(store, "first") is None

    await _make_claimable(store, second_passes=True)
    second_pass = await _claim_some(store, "first")
    assert [(job.second_pass, job.attempt) for job in second_pass.delete_jobs] == [
        (True, 1)
    ]
    await second_pass.complete([incarnation_uuid])

    assert await _claim(store, "first") is None
    # The tombstone stays until the other consumer's second passes are past
    # it, and goes then.
    assert await _tombstones(store) == 1
    last = await _claim_some(store, "second")
    await last.complete([incarnation_uuid])
    assert await _tombstones(store) == 0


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

    first_pass = await _claim_some(store, "memory")
    await first_pass.progress([record.incarnation_uuid])
    # Due at once: the delay runs from the deletion, not from the first pass.
    second_pass = await _claim_some(store, "memory")
    assert [job.second_pass for job in second_pass.delete_jobs] == [True]


@pytest.mark.asyncio
async def test_a_first_pass_that_failed_is_covered_by_the_second(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    await partition.delete([record.ingot.ingot_uuid])

    first_pass = await _claim_some(store, "memory")
    await first_pass.fail([incarnation_uuid])
    assert await _count(store, FailureRow) == 1

    # Before the delay, the failure is retried as a first pass.
    retried = await _claim_some(store, "memory")
    assert [(j.second_pass, j.attempt) for j in retried.delete_jobs] == [(False, 2)]
    await retried.fail([incarnation_uuid])

    # After the delay, the second pass takes the deletion, and the failure
    # with it.
    await _make_claimable(store, second_passes=True)
    second_pass = await _claim_some(store, "memory")
    assert [(j.second_pass, j.attempt) for j in second_pass.delete_jobs] == [(True, 1)]
    await second_pass.complete([incarnation_uuid])
    assert await _count(store, FailureRow) == 0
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
    first_passes = await _claim_some(store, "memory")
    await first_passes.progress([record.incarnation_uuid for record in records])
    await _make_claimable(store, second_passes=True)

    second_passes = await _claim_some(store, "memory")
    assert [job.second_pass for job in second_passes.delete_jobs] == [True] * 3
    first, second, third = (job.incarnation_uuid for job in second_passes.delete_jobs)
    # The position stays before the first deletion until its pass ends, so
    # the passes ended before it leave their tombstones until then.
    await second_passes.complete([third])
    await second_passes.complete([second])
    assert await _tombstones(store) == 3
    await second_passes.complete([first])
    assert await _tombstones(store) == 0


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
        first_pass = await _claim_some(store, consumer_name)
        await first_pass.progress([incarnation_uuid])
    await _make_claimable(store, second_passes=True)

    failed = await _claim_some(store, "failing")
    await failed.fail([incarnation_uuid])
    passed = await _claim_some(store, "passing")
    await passed.complete([incarnation_uuid])

    # Both positions' second passes are past it; the failure still owes it.
    assert await _tombstones(store) == 1
    await _make_claimable(store)
    retried = await _claim_some(store, "failing")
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

    abandoned = await _claim_some(store, "memory")
    await _make_claimable(store)
    latest = await _claim_some(store, "memory")
    assert latest.delete_jobs[0].attempt == 2

    # The abandoned claim's ends raise and change nothing.
    before = await _position(store, "memory")
    with pytest.raises(JobClaimStaleError):
        await abandoned.progress([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await abandoned.fail([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await abandoned.complete([incarnation_uuid])
    assert await _position(store, "memory") == before

    # An end ends the item.
    await latest.progress([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await latest.fail([incarnation_uuid])
    await _make_claimable(store, second_passes=True)
    second_pass = await _claim_some(store, "memory")
    assert [(job.second_pass, job.attempt) for job in second_pass.delete_jobs] == [
        (True, 1)
    ]

    await second_pass.fail([incarnation_uuid])
    # The end that set the failure aside released the position, due when
    # the failure is.
    position_due, failure_due = await _due_times(store)
    assert position_due == failure_due
    retried = await _claim_some(store, "memory")
    assert [(job.second_pass, job.attempt) for job in retried.delete_jobs] == [
        (True, 2)
    ]
    await retried.complete([incarnation_uuid])
    assert await _count(store, FailureRow) == 0
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_a_claim_takes_a_partitions_adds_and_deletions(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])

    batch = await _claim_some(store, "memory")

    assert batch.partition_uuid == partition_uuid
    assert batch.records == [kept]
    assert batch.delete_jobs == [
        DeleteJob(
            incarnation_uuid=deleted.incarnation_uuid, second_pass=False, attempt=1
        )
    ]
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == {
        deleted.incarnation_uuid,
        kept.incarnation_uuid,
    }
    # A first pass is recorded only for a deletion.
    with pytest.raises(JobClaimStaleError):
        await batch.progress([kept.incarnation_uuid])
    await batch.progress([deleted.incarnation_uuid])
    await batch.complete([kept.incarnation_uuid])
    assert await _position(store, "memory") == (3, 0, None, None)
    assert await _tombstones(store) == 1


# Consumers


@pytest.mark.asyncio
async def test_a_consumer_registered_later_walks_each_partition_from_its_start(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    earlier = await partition.add([_ingot() for _ in range(5)])
    await store.register_consumer("late")
    await store.register_consumer("late")
    [later] = await partition.add([_ingot()])
    await partition.delete([earlier[2].ingot.ingot_uuid])

    claimed, deleted = await _claim_all(store, "late")

    live = [*earlier[:2], *earlier[3:], later]
    assert [record.incarnation_uuid for record in claimed] == [
        record.incarnation_uuid for record in live
    ]
    # The deletion reached the consumer too, though it never got the ingot.
    assert [job.incarnation_uuid for job in deleted] == [earlier[2].incarnation_uuid]


@pytest.mark.asyncio
async def test_a_claim_reads_on_past_numbers_whose_changes_are_gone(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    gone = await partition.add([_ingot() for _ in range(30)])
    await partition.delete(record.ingot.ingot_uuid for record in gone)
    [live] = await partition.add([_ingot()])
    await store.register_consumer("late")

    batch = await _claim_some(store, "late", limit=5)

    assert batch.records == [live]
    await batch.complete([live.incarnation_uuid])
    assert await _claim(store, "late", limit=5) is None


@pytest.mark.asyncio
async def test_a_position_with_nothing_to_deliver_is_released(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    [gone] = await partition.add([_ingot()])
    await partition.delete([gone.ingot.ingot_uuid])
    # The position starts due, and the partition's log holds nothing.
    await store.register_consumer("late")
    assert await _claim(store, "late") is None

    # The claim released the position, so the next change is due at once.
    [later] = await partition.add([_ingot()])
    assert await _claimed_add_records(store, "late") == [later]


@pytest.mark.asyncio
async def test_tombstones_from_before_a_registration_need_no_passes_from_it(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("early")
    _, partition = await _partition(store)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    await partition.delete([deleted.ingot.ingot_uuid])

    await store.register_consumer("late")

    records, delete_jobs = await _claim_all(store, "late")
    assert (records, delete_jobs) == ([kept], [])
    # The tombstone waits on the consumer that owes it passes alone.
    await _claim_all(store, "early")
    await _make_claimable(store, second_passes=True)
    await _claim_all(store, "early")
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_a_consumer_registered_before_any_ingot_gets_each_one(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot()])

    assert len(await _claimed_add_records(store, "memory")) == 1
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

    await store.unregister_consumer("dropped")
    await store.unregister_consumer("never registered")

    assert await _claim(store, "dropped") is None
    assert await _count(store, PositionRow, PositionRow.consumer_name == "dropped") == 0
    records, deleted = await _claim_all(store, "kept")
    assert (len(records), len(deleted)) == (1, 1)
    assert await _tombstones(store) == 1

    # Unregistering the consumer that still owed the tombstone its second
    # pass deletes it.
    await store.unregister_consumer("kept")
    assert await _tombstones(store) == 0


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
    failing = await _claim_some(store, "first")
    await failing.fail(failing.attempts)
    [kept_record] = await kept.add([_ingot()])

    calls = 1
    while await store.purge_partition(purged_uuid):
        calls += 1
    assert calls > 2

    for table in (ChangeRow, FailureRow):
        assert await _count(store, table, table.partition_uuid == purged_uuid) == 0
    assert await kept.get_by_incarnation([kept_record.incarnation_uuid])
    assert [
        r.incarnation_uuid for r in await _claimed_add_records(store, "second")
    ] == [kept_record.incarnation_uuid]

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
    batch = await _claim_some(store, "memory")
    await batch.fail([record.incarnation_uuid])
    return record


@pytest.mark.asyncio
async def test_an_end_that_clears_a_failure_takes_its_turn_after_a_deletion(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    record = await _retried_failure(store, partition)
    retry = await _claim_some(store, "memory")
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
    await end

    assert await _count(store, FailureRow) == 0
    [job] = (await _claim_some(store, "memory")).delete_jobs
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
        assert await asyncio.wait_for(_claim(store, "memory"), 30) is None
        await hold.rollback()
    await deletion

    # The failure was deleted with its add, so the next claim delivers the
    # deletion alone.
    batch = await _claim_some(store, "memory")
    assert batch.records == []
    assert [job.incarnation_uuid for job in batch.delete_jobs] == [
        record.incarnation_uuid
    ]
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
    batch = await _claim_some(store, "memory")

    async with write_connection(sqlalchemy_engine) as turn:
        # A turn's first statement.
        await turn.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_seq=PartitionRow.last_seq)
        )
        renewal = asyncio.create_task(batch.renew(lease_seconds=LEASE_SECONDS))
        assert await _blocked_or_done(sqlalchemy_engine, renewal) == "blocked"
    assert await renewal == {record.incarnation_uuid}

    async with write_connection(sqlalchemy_engine) as turn:
        await turn.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_seq=PartitionRow.last_seq)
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
    first_pass = await _claim_some(store, "memory")
    await first_pass.fail([record.incarnation_uuid])
    await _make_claimable(store, second_passes=True)
    second_pass = await _claim_some(store, "memory")
    assert [job.second_pass for job in second_pass.delete_jobs] == [True]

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
            .values(last_seq=PartitionRow.last_seq)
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
    batch = await _claim_some(store, "memory")

    async with write_connection(sqlalchemy_engine) as end:
        # A batch end's first statement, taking the partition's turn.
        await end.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_seq=PartitionRow.last_seq)
        )
        add = asyncio.create_task(partition.add([_ingot()]))
        assert await _blocked_or_done(sqlalchemy_engine, add) == "blocked"
    [later] = await add

    # The end that releases the position reads the head the add set.
    await batch.complete([first.incarnation_uuid])
    assert await _claimed_add_records(store, "memory") == [later]


@pytest.mark.asyncio
async def test_claimers_running_at_once_claim_different_positions(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    records = []
    for _ in range(10):
        _, partition = await _partition(store)
        records += await partition.add([_ingot() for _ in range(3)])

    batches = await asyncio.gather(
        *(_claim(store, "memory", limit=3) for _ in range(10))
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
            .values(last_seq=PartitionRow.last_seq + 1)
        )
        registration = asyncio.create_task(store.register_consumer("late"))
        assert await _blocked_or_done(sqlalchemy_engine, registration) == "blocked"
    await registration

    # The registration's position covers the number the add took.
    async with store._engine.connect() as connection:
        assert (
            await connection.execute(select(PositionRow.head_seq))
        ).scalar_one() == 2
    claimed = await _claimed_add_records(store, "late")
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
            .values(last_seq=PartitionRow.last_seq)
        )
        # A claim that waited for the turn would wait on this transaction,
        # which outlives it.
        batch = await asyncio.wait_for(_claim(store, "memory"), 30)
        assert batch is not None
        assert batch.records == [free_record]
        await batch.complete([free_record.incarnation_uuid])
        assert await asyncio.wait_for(_claim(store, "memory"), 30) is None
    assert await _claimed_add_records(store, "memory") == [held_record]
