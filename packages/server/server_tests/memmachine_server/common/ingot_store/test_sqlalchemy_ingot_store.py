"""The SQLAlchemy ingot store: ingots accepted and deleted in one transaction each, and delivered to every registered consumer through its positions in each partition's log."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta, timezone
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
# Passes a lease, every backoff the tests reach, and the second-pass delay.
PAST_ANY_LEASE = timedelta(days=30)


async def _store(engine: AsyncEngine, **params: int) -> SQLAlchemyIngotStore:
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


async def _position(store: SQLAlchemyIngotStore, consumer_name: str) -> tuple:
    """The consumer's one position: its first and second passes' numbers, its attempts, and its claim generation."""
    async with store._engine.connect() as connection:
        return tuple(
            (
                await connection.execute(
                    select(
                        PositionRow.first_seq,
                        PositionRow.second_seq,
                        PositionRow.attempts_without_progress,
                        PositionRow.claim_generation,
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
    for record in records:
        assert record.added_at.tzinfo is not None
        assert abs(record.added_at - datetime.now(UTC)) < timedelta(minutes=5)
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
    assert await _position(store, "first") == (2, 0, 0, 2)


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

    # An abandoned claim's position is claimable again after its lease and
    # backoff, and the abandoned claim no longer holds it.
    await _make_claimable(store)
    second = await _claim_some(store, "memory")
    assert second.attempts == {incarnation_uuid: 2}
    assert await first.renew(lease_seconds=LEASE_SECONDS) == set()
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}

    # The abandoned claim's completion raises and changes nothing; the latest
    # claim's moves the position.
    with pytest.raises(JobClaimStaleError):
        await first.complete([incarnation_uuid])
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}
    await second.complete([incarnation_uuid])
    assert await _position(store, "memory") == (1, 0, 0, 3)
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
async def test_a_failed_change_lets_its_position_move_on_and_is_retried(
    sqlalchemy_engine, caplog
):
    store = await _store(sqlalchemy_engine, max_claim_attempts=2)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [failing, *others] = await partition.add([_ingot() for _ in range(3)])
    incarnation_uuid = failing.incarnation_uuid

    first = await _claim_some(store, "memory")
    error = RuntimeError("the embedder refused")
    await first.fail({incarnation_uuid: error})
    assert "attempt 1" in error.__notes__[0]
    await first.complete(r.incarnation_uuid for r in others)
    assert await first.renew(lease_seconds=LEASE_SECONDS) == set()
    # The position is past all three; the failure waits out its backoff,
    # even when a later change brings a claim to its position. The position
    # comes due when the failure does.
    assert (await _position(store, "memory"))[0] == 3
    position_due, failure_due = await _due_times(store)
    assert position_due == failure_due
    assert await _claim(store, "memory") is None
    [later] = await partition.add([_ingot()])
    assert await _claimed_add_records(store, "memory") == [later]

    await _make_claimable(store)
    with caplog.at_level(logging.ERROR):
        second = await _claim_some(store, "memory")
    assert second.records == [failing]
    assert second.attempts == {incarnation_uuid: 2}
    # Reported at the claim, for a claim that is abandoned.
    assert "took the last attempt, 2" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        await second.fail(
            {incarnation_uuid: RuntimeError("the embedder refused again")}
        )
    assert "no longer claimed after 2 attempts" in caplog.text

    await _make_claimable(store)
    assert await _claim(store, "memory") is None
    assert await _count(store, FailureRow, FailureRow.attempts == 2) == 1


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

    await batch.fail({deleted.incarnation_uuid: RuntimeError("the embedder refused")})
    await batch.complete([kept.incarnation_uuid])

    assert await _count(store, FailureRow) == 0
    # The position is past both adds, and delivers the deletion.
    records, delete_jobs = await _claim_all(store, "memory")
    assert records == []
    assert [job.incarnation_uuid for job in delete_jobs] == [deleted.incarnation_uuid]


@pytest.mark.asyncio
async def test_a_claim_after_one_that_never_ended_takes_one_change(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [first, second, third] = await partition.add([_ingot() for _ in range(3)])

    # A claim that never ends, as when a change brings the consumer down.
    abandoned = await _claim_some(store, "memory")
    assert abandoned.records == [first, second, third]
    await _make_claimable(store)

    alone = await _claim_some(store, "memory")
    assert alone.records == [first]
    assert alone.attempts == {first.incarnation_uuid: 2}
    await alone.complete([first.incarnation_uuid])

    # The batch released the position, so the next claim takes up to its
    # limit.
    rest = await _claim_some(store, "memory")
    assert rest.records == [second, third]
    assert rest.attempts == {second.incarnation_uuid: 1, third.incarnation_uuid: 1}


@pytest.mark.asyncio
async def test_a_position_whose_claims_never_end_sets_aside_the_change_they_took_alone(
    sqlalchemy_engine, caplog
):
    store = await _store(sqlalchemy_engine, max_claim_attempts=2)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [stuck, after] = await partition.add([_ingot(), _ingot()])

    # Two claims that never end, as when a change brings the consumer down:
    # the second takes the first change alone.
    await _claim_some(store, "memory")
    await _make_claimable(store)
    alone = await _claim_some(store, "memory")
    assert alone.records == [stuck]
    await _make_claimable(store)
    with caplog.at_level(logging.ERROR):
        batch = await _claim_some(store, "memory")

    assert "change 1 is set aside" in caplog.text
    assert batch.records == [after]
    await batch.complete([after.incarnation_uuid])
    assert await _count(store, FailureRow, FailureRow.attempts == 2) == 1
    await _make_claimable(store)
    assert await _claim(store, "memory") is None
    assert stuck.incarnation_uuid not in batch.attempts


@pytest.mark.asyncio
async def test_a_position_stuck_on_a_second_pass_sets_the_pass_aside(
    sqlalchemy_engine, caplog
):
    store = await _store(sqlalchemy_engine, max_claim_attempts=2)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    first_pass = await _claim_some(store, "memory")
    await first_pass.progress([record.incarnation_uuid])

    # Two claims of the second pass that never end.
    for _ in range(2):
        await _make_claimable(store, second_passes=True)
        second_pass = await _claim_some(store, "memory")
        assert [job.second_pass for job in second_pass.delete_jobs] == [True]
    await _make_claimable(store, second_passes=True)
    with caplog.at_level(logging.ERROR):
        assert await _claim(store, "memory") is None

    assert "change 2 is set aside" in caplog.text
    assert (
        await _count(
            store,
            FailureRow,
            FailureRow.second_pass.is_(True),
            FailureRow.attempts == 2,
        )
        == 1
    )
    # The position's second passes are past the tombstone, which stays while
    # the failure owes it a pass.
    assert (await _position(store, "memory"))[1] == 2
    assert await _tombstones(store) == 1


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
    await first_pass.fail({incarnation_uuid: RuntimeError("the vector store refused")})
    assert await _count(store, FailureRow) == 1

    # Before the delay, the failure is retried as a first pass.
    await _make_claimable(store)
    retried = await _claim_some(store, "memory")
    assert [(j.second_pass, j.attempt) for j in retried.delete_jobs] == [(False, 2)]
    await retried.fail({incarnation_uuid: RuntimeError("refused again")})

    # After the delay, the second pass takes the deletion, and the failure
    # with it.
    await _make_claimable(store, second_passes=True)
    second_pass = await _claim_some(store, "memory")
    assert [(j.second_pass, j.attempt) for j in second_pass.delete_jobs] == [(True, 1)]
    await second_pass.complete([incarnation_uuid])
    assert await _count(store, FailureRow) == 0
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
    await failed.fail({incarnation_uuid: RuntimeError("the vector store refused")})
    passed = await _claim_some(store, "passing")
    await passed.complete([incarnation_uuid])

    # Both positions' second passes are past it; the failure still owes it.
    assert await _tombstones(store) == 1
    await _make_claimable(store)
    retried = await _claim_some(store, "failing")
    await retried.complete([incarnation_uuid])
    assert await _tombstones(store) == 0


@pytest.mark.asyncio
async def test_only_the_latest_claim_ends_a_deletion(sqlalchemy_engine, caplog):
    store = await _store(sqlalchemy_engine, max_claim_attempts=3)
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
        await abandoned.fail({incarnation_uuid: RuntimeError("late")})
    with pytest.raises(JobClaimStaleError):
        await abandoned.complete([incarnation_uuid])
    assert await _position(store, "memory") == before

    # An end ends the item.
    await latest.progress([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await latest.fail({incarnation_uuid: RuntimeError("after its end")})
    await _make_claimable(store, second_passes=True)
    second_pass = await _claim_some(store, "memory")
    assert [(job.second_pass, job.attempt) for job in second_pass.delete_jobs] == [
        (True, 1)
    ]

    with caplog.at_level(logging.ERROR):
        await second_pass.fail(
            {incarnation_uuid: RuntimeError("the vector store refused")}
        )
    assert "no longer claimed" not in caplog.text
    # The end that set the failure aside released the position, due when
    # the failure is.
    position_due, failure_due = await _due_times(store)
    assert position_due == failure_due
    await _make_claimable(store)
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
    assert await _position(store, "memory") == (3, 0, 0, 2)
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
    await failing.fail(
        {r.incarnation_uuid: RuntimeError("refused") for r in failing.records}
    )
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
    """Add an ingot whose add fails once for consumer "memory", and make the failure claimable."""
    [record] = await partition.add([_ingot()])
    batch = await _claim_some(store, "memory")
    await batch.fail({record.incarnation_uuid: RuntimeError("the embedder refused")})
    await _make_claimable(store)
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
async def test_a_claim_counts_its_failures_attempts_in_its_turn_after_a_deletion(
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
        claim = asyncio.create_task(_claim(store, "memory"))
        await _until_waiting(sqlalchemy_engine, 2)
        await hold.rollback()
    await deletion
    batch = await claim

    # The failure was deleted with its add, so the claim delivers the
    # deletion alone.
    assert batch is not None
    assert batch.records == []
    assert [job.incarnation_uuid for job in batch.delete_jobs] == [
        record.incarnation_uuid
    ]
    assert await _count(store, FailureRow) == 0


@pytest.mark.asyncio
async def test_a_claim_with_nothing_to_deliver_locks_its_position_alone(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])
    # The position starts due, and the partition's log holds nothing.
    await store.register_consumer("late")

    async with write_connection(sqlalchemy_engine) as drop:
        # The lock a drop's first statement takes on the partition's row.
        await drop.execute(
            select(PartitionRow.partition_uuid)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .with_for_update()
        )
        claim = asyncio.create_task(_claim(store, "late"))
        assert await _blocked_or_done(sqlalchemy_engine, claim) == "done"
    assert await claim is None
    assert (await _position(store, "late"))[0] == 2


@pytest.mark.asyncio
async def test_a_renewal_and_an_end_that_moves_its_position_lock_it_alone(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    batch = await _claim_some(store, "memory")

    async with write_connection(sqlalchemy_engine) as drop:
        # The lock a drop's first statement takes on the partition's row.
        await drop.execute(
            select(PartitionRow.partition_uuid)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .with_for_update()
        )
        renewal = asyncio.create_task(batch.renew(lease_seconds=LEASE_SECONDS))
        assert await _blocked_or_done(sqlalchemy_engine, renewal) == "done"
        end = asyncio.create_task(batch.complete([record.incarnation_uuid]))
        assert await _blocked_or_done(sqlalchemy_engine, end) == "done"
    assert await renewal == {record.incarnation_uuid}
    await end
    assert (await _position(store, "memory"))[0] == 1


@pytest.mark.asyncio
async def test_a_claim_that_retries_a_failure_waits_for_its_partitions_turn(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    record = await _retried_failure(store, partition)

    async with write_connection(sqlalchemy_engine) as turn:
        # A turn's first statement.
        await turn.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_seq=PartitionRow.last_seq)
        )
        claim = asyncio.create_task(_claim(store, "memory"))
        assert await _blocked_or_done(sqlalchemy_engine, claim) == "blocked"
    batch = await claim

    assert batch is not None
    assert batch.records == [record]
    assert batch.attempts == {record.incarnation_uuid: 2}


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
    await first_pass.fail(
        {record.incarnation_uuid: RuntimeError("the vector store refused")}
    )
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
async def test_an_add_waits_for_a_claim_of_its_partitions_position(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    partition_uuid, partition = await _partition(store)
    [first] = await partition.add([_ingot()])
    batch = await _claim_some(store, "memory")

    async with write_connection(sqlalchemy_engine) as end:
        # A batch end's first statement, holding the position.
        await end.execute(
            select(PositionRow.first_seq)
            .where(PositionRow.partition_uuid == partition_uuid)
            .with_for_update()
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
async def test_a_claim_passes_over_a_position_another_claim_holds(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    held_uuid, held = await _partition(store)
    _, free = await _partition(store)
    await held.add([_ingot()])
    [free_record] = await free.add([_ingot()])

    async with write_connection(sqlalchemy_engine) as other_claim:
        # Another claim's first statement, holding the first partition's
        # position.
        await other_claim.execute(
            select(PositionRow.partition_uuid)
            .where(PositionRow.partition_uuid == held_uuid)
            .with_for_update()
        )
        # A claim that waited on the held position would wait on this
        # transaction, which outlives it.
        batch = await asyncio.wait_for(_claim(store, "memory"), 30)
        assert batch is not None
        assert batch.records == [free_record]
