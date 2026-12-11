"""The SQLAlchemy ingot store: ingots accepted and deleted in one transaction each, and delivered to every registered consumer through claimed jobs."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta, timezone
from itertools import pairwise
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, func, select, text, update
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
    BackfillRow,
    ChangeRow,
    JobRow,
    PartitionRow,
    SQLAlchemyIngotStore,
    SQLAlchemyIngotStoreParams,
    SQLAlchemyIngotStorePartition,
)
from memmachine_server.common.sql import write_connection

SECOND_PASS_DELAY = timedelta(days=1)
LEASE_SECONDS = 300
# Passes a lease and every backoff the tests reach.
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


async def _make_claimable(store: SQLAlchemyIngotStore) -> None:
    """Move every job's claimable time back past any lease, backoff, or second-pass delay."""
    engine = store._engine
    if engine.dialect.name == "sqlite":
        earlier = func.datetime(
            JobRow.claimable_at, f"-{int(PAST_ANY_LEASE.total_seconds())} seconds"
        )
    else:
        earlier = JobRow.claimable_at - PAST_ANY_LEASE
    async with engine.begin() as connection:
        await connection.execute(update(JobRow).values(claimable_at=earlier))


async def _count(
    store: SQLAlchemyIngotStore, table: type[ChangeRow] | type[JobRow], kind: str
) -> int:
    """How many rows of `table`, changes or jobs, are of `kind`."""
    async with store._engine.connect() as connection:
        return (
            await connection.execute(
                select(func.count()).select_from(table).where(table.kind == kind)
            )
        ).scalar_one()


async def _delete_job_state(
    store: SQLAlchemyIngotStore,
) -> tuple[int, int, int]:
    """The one delete job's passes completed, attempts since its last pass, and claim generation."""
    async with store._engine.connect() as connection:
        return tuple(
            (
                await connection.execute(
                    select(
                        JobRow.passes_completed,
                        JobRow.attempts_without_progress,
                        JobRow.claim_generation,
                    ).where(JobRow.kind == "delete")
                )
            ).one()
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
    """Claim every claimable job of the consumer, batch by batch, and return the add jobs' records and the delete jobs; claims never take a job twice, so the jobs run out."""
    records: list[IngotRecord] = []
    delete_jobs: list[DeleteJob] = []
    batches = 0
    while (batch := await _claim(store, consumer_name)) is not None:
        records += batch.records
        delete_jobs += batch.delete_jobs
        batches += 1
        assert batches <= 100, "claims took a job twice"
    return records, delete_jobs


async def _claimed_add_records(
    store: SQLAlchemyIngotStore, consumer_name: str
) -> list[IngotRecord]:
    """The records of every claimable add job of the consumer."""
    records, _ = await _claim_all(store, consumer_name)
    return records


async def _backfill_all(store: SQLAlchemyIngotStore, consumer_name: str) -> None:
    """Backfill the consumer until the store reports every walk ended; a walk that never ends fails the test."""
    calls = 0
    while await store.backfill(consumer_name, limit=10):
        calls += 1
        assert calls <= 100, "the backfill never ended"


async def _claim_some(store: SQLAlchemyIngotStore, consumer_name: str) -> JobBatch:
    batch = await _claim(store, consumer_name)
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
    read = await partition.get_by_incarnation(
        [record.incarnation_uuid for record in records] + [uuid4()]
    )
    assert read == {record.incarnation_uuid: record for record in records}
    assert read[records[0].incarnation_uuid].ingot.properties["stamped"] == stamped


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
    await partition.add([existing])
    other = _ingot()

    with pytest.raises(IngotAlreadyExistsError) as raised:
        await partition.add([other, existing])

    assert raised.value.ingot_uuids == {existing.ingot_uuid}
    assert await _count(store, ChangeRow, "add") == 1
    assert await _count(store, JobRow, "add") == 1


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

    assert await _count(store, ChangeRow, "add") == 0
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
                select(ChangeRow.seq, ChangeRow.kind, ChangeRow.incarnation_uuid)
                .where(ChangeRow.partition_uuid == partition_uuid)
                .order_by(ChangeRow.seq)
            )
        ).all()
    # The deletion took the next number for its tombstone, and its add's row
    # is gone.
    assert [tuple(change) for change in changes] == [
        (1, "add", records[0].incarnation_uuid),
        (3, "add", records[2].incarnation_uuid),
        (4, "delete", records[1].incarnation_uuid),
        (5, "add", later.incarnation_uuid),
    ]


# Add jobs


@pytest.mark.asyncio
async def test_each_registered_consumer_gets_an_add_job_per_ingot(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("first")
    await store.register_consumer("second")
    partition_uuid, partition = await _partition(store)
    records = await partition.add([_ingot(b"a"), _ingot(b"b")])

    for consumer_name in ("first", "second"):
        batch = await _claim(store, consumer_name)
        assert batch is not None
        assert batch.partition_uuid == partition_uuid
        assert {r.incarnation_uuid: r for r in batch.records} == {
            r.incarnation_uuid: r for r in records
        }
        assert set(batch.attempts.values()) == {1}
        await batch.complete(batch.attempts)

    assert await _count(store, JobRow, "add") == 0
    assert await _claim(store, "first") is None


@pytest.mark.asyncio
async def test_a_claim_takes_up_to_its_limit_of_one_partitions_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    older_uuid, older = await _partition(store)
    newer_uuid, newer = await _partition(store)
    older_records = await older.add([_ingot() for _ in range(3)])
    newer_records = await newer.add([_ingot() for _ in range(2)])
    # The older partition's jobs came due first.
    async with store._engine.begin() as connection:
        earlier = (
            func.datetime(JobRow.claimable_at, "-1 hours")
            if store._engine.dialect.name == "sqlite"
            else JobRow.claimable_at - timedelta(hours=1)
        )
        await connection.execute(
            update(JobRow)
            .where(JobRow.partition_uuid == older_uuid)
            .values(claimable_at=earlier)
        )

    first = await _claim(store, "memory", limit=2)
    second = await _claim(store, "memory", limit=10)
    third = await _claim(store, "memory", limit=10)

    assert first is not None
    assert second is not None
    assert third is not None
    assert (first.partition_uuid, len(first.records)) == (older_uuid, 2)
    assert (second.partition_uuid, len(second.records)) == (older_uuid, 1)
    assert {r.incarnation_uuid for r in first.records + second.records} == {
        r.incarnation_uuid for r in older_records
    }
    assert third.partition_uuid == newer_uuid
    assert {r.incarnation_uuid for r in third.records} == {
        r.incarnation_uuid for r in newer_records
    }
    assert await _claim(store, "memory") is None
    with pytest.raises(ValueError, match="at least 1"):
        await _claim(store, "memory", limit=0)


@pytest.mark.asyncio
async def test_a_store_without_consumers_writes_no_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])

    await partition.delete([record.ingot.ingot_uuid])

    assert await _count(store, JobRow, "add") == 0
    assert await _count(store, JobRow, "delete") == 0
    # A tombstone is kept only while a job references it.
    assert await _count(store, ChangeRow, "delete") == 0


@pytest.mark.asyncio
async def test_a_deletion_ends_its_ingots_add_jobs_in_a_batch(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [deleted, kept] = await partition.add([_ingot(), _ingot()])
    batch = await _claim(store, "memory")
    assert batch is not None
    both = {deleted.incarnation_uuid, kept.incarnation_uuid}
    assert await batch.renew(lease_seconds=LEASE_SECONDS) == both

    await partition.delete([deleted.ingot.ingot_uuid])

    assert await batch.renew(lease_seconds=LEASE_SECONDS) == {kept.incarnation_uuid}
    # The held job is completed, and the error names the other.
    with pytest.raises(JobClaimStaleError) as stale:
        await batch.complete(both)
    assert stale.value.incarnation_uuids == {deleted.incarnation_uuid}
    assert await _count(store, JobRow, "add") == 0


@pytest.mark.asyncio
async def test_an_add_job_batch_holds_its_lease(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid
    first = await _claim(store, "memory")
    assert first is not None

    assert await _claim(store, "memory") is None

    # An abandoned claim's jobs are claimable again after its lease and
    # backoff, and the abandoned claim no longer holds them.
    await _make_claimable(store)
    second = await _claim(store, "memory")
    assert second is not None
    assert second.attempts == {incarnation_uuid: 2}
    assert await first.renew(lease_seconds=LEASE_SECONDS) == set()
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}

    # The abandoned claim's completion raises and changes nothing; the latest
    # claim's deletes the job.
    with pytest.raises(JobClaimStaleError):
        await first.complete([incarnation_uuid])
    assert await second.renew(lease_seconds=LEASE_SECONDS) == {incarnation_uuid}
    await second.complete([incarnation_uuid])
    assert await _count(store, JobRow, "add") == 0


@pytest.mark.asyncio
async def test_a_failed_add_job_backs_off_and_stops_at_the_maximum(
    sqlalchemy_engine, caplog
):
    store = await _store(sqlalchemy_engine, max_claim_attempts=2)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    incarnation_uuid = record.incarnation_uuid

    first = await _claim(store, "memory")
    assert first is not None
    error = RuntimeError("the embedder refused")
    await first.fail({incarnation_uuid: error})
    assert "attempt 1" in error.__notes__[0]
    assert await first.renew(lease_seconds=LEASE_SECONDS) == set()
    assert await _claim(store, "memory") is None

    await _make_claimable(store)
    with caplog.at_level(logging.ERROR):
        second = await _claim(store, "memory")
    assert second is not None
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
    assert await _count(store, JobRow, "add") == 1


# Delete jobs


@pytest.mark.asyncio
async def test_a_delete_job_runs_two_passes_a_delay_apart(sqlalchemy_engine):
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
        assert first_pass.delete_jobs == [
            DeleteJob(
                incarnation_uuid=incarnation_uuid,
                second_pass=False,
                attempt=1,
            )
        ]
        await first_pass.progress([incarnation_uuid])
    assert await _claim(store, "first") is None

    await _make_claimable(store)
    second_pass = await _claim_some(store, "first")
    assert [(job.second_pass, job.attempt) for job in second_pass.delete_jobs] == [
        (True, 1)
    ]
    await second_pass.complete([incarnation_uuid])

    assert await _claim(store, "first") is None
    assert await _count(store, JobRow, "delete") == 1
    # The tombstone stays while the other consumer's job references it, and
    # goes with that job.
    assert await _count(store, ChangeRow, "delete") == 1
    last = await _claim_some(store, "second")
    await last.complete([incarnation_uuid])
    assert await _count(store, ChangeRow, "delete") == 0


@pytest.mark.asyncio
async def test_only_the_latest_delete_job_claim_ends_it(sqlalchemy_engine, caplog):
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
    before = await _delete_job_state(store)
    with pytest.raises(JobClaimStaleError):
        await abandoned.progress([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await abandoned.fail({incarnation_uuid: RuntimeError("late")})
    with pytest.raises(JobClaimStaleError):
        await abandoned.complete([incarnation_uuid])
    assert await _delete_job_state(store) == before

    # An end ends the claim.
    await latest.progress([incarnation_uuid])
    with pytest.raises(JobClaimStaleError):
        await latest.fail({incarnation_uuid: RuntimeError("after its end")})
    await _make_claimable(store)
    second_pass = await _claim_some(store, "memory")
    assert [(job.second_pass, job.attempt) for job in second_pass.delete_jobs] == [
        (True, 1)
    ]

    with caplog.at_level(logging.ERROR):
        await second_pass.fail(
            {incarnation_uuid: RuntimeError("the vector store refused")}
        )
    assert "no longer claimed" not in caplog.text
    await _make_claimable(store)
    retried = await _claim_some(store, "memory")
    assert [(job.second_pass, job.attempt) for job in retried.delete_jobs] == [
        (True, 2)
    ]
    await retried.complete([incarnation_uuid])
    assert await _count(store, JobRow, "delete") == 0


@pytest.mark.asyncio
async def test_a_claim_takes_a_partitions_jobs_of_both_kinds(sqlalchemy_engine):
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
    # A first pass is recorded only for a delete job.
    with pytest.raises(JobClaimStaleError):
        await batch.progress([kept.incarnation_uuid])
    await batch.progress([deleted.incarnation_uuid])
    await batch.complete([kept.incarnation_uuid])
    assert await _count(store, JobRow, "add") == 0
    assert await _count(store, JobRow, "delete") == 1


# Consumers and backfill


@pytest.mark.asyncio
async def test_a_consumer_registered_later_gets_earlier_ingots_by_backfill(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    earlier = await partition.add([_ingot() for _ in range(5)])
    await store.register_consumer("late")
    await store.register_consumer("late")
    [later] = await partition.add([_ingot()])
    await partition.delete([earlier[2].ingot.ingot_uuid])

    jobs = [await _count(store, JobRow, "add")]
    while await store.backfill("late", limit=2):
        jobs.append(await _count(store, JobRow, "add"))
        assert len(jobs) <= 100, "the backfill never ended"
    assert all(0 <= after - before <= 2 for before, after in pairwise(jobs))
    # Two of the partition's numbers at a time, up to the last before the
    # registration: three calls for five numbers.
    assert len(jobs) - 1 == 3
    assert not await store.backfill("late", limit=2)

    claimed, deleted = await _claim_all(store, "late")
    live = [*earlier[:2], *earlier[3:], later]
    assert sorted(record.incarnation_uuid for record in claimed) == sorted(
        record.incarnation_uuid for record in live
    )
    # The deletion reached the consumer too, though it never got the ingot.
    assert [job.incarnation_uuid for job in deleted] == [earlier[2].incarnation_uuid]


@pytest.mark.asyncio
async def test_an_ingot_added_after_a_registration_is_not_backfilled(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    [kept] = await partition.add([_ingot()])
    [last] = await partition.add([_ingot()])
    await store.register_consumer("late")
    # The last ingot accepted before the registration is deleted, so the
    # backfill ends at a number no live ingot holds.
    await partition.delete([last.ingot.ingot_uuid])
    [later] = await partition.add([_ingot()])

    await _backfill_all(store, "late")

    claimed = await _claimed_add_records(store, "late")
    assert sorted(record.incarnation_uuid for record in claimed) == sorted(
        [kept.incarnation_uuid, later.incarnation_uuid]
    )


@pytest.mark.asyncio
async def test_a_consumer_registered_before_any_ingot_has_nothing_to_backfill(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot()])

    assert not await store.backfill("memory", limit=10)
    assert len(await _claimed_add_records(store, "memory")) == 1

    with pytest.raises(ValueError, match="No consumer"):
        await store.backfill("unknown", limit=10)
    with pytest.raises(ValueError, match="at least 1"):
        await store.backfill("memory", limit=0)
    with pytest.raises(ValueError, match="Consumer name"):
        await store.register_consumer("")


@pytest.mark.asyncio
async def test_unregistering_a_consumer_deletes_its_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("kept")
    await store.register_consumer("dropped")
    _, partition = await _partition(store)
    [record, _] = await partition.add([_ingot(), _ingot()])
    await partition.delete([record.ingot.ingot_uuid])

    await store.unregister_consumer("dropped")
    await store.unregister_consumer("never registered")

    assert await _claim(store, "dropped") is None
    records, deleted = await _claim_all(store, "kept")
    assert (len(records), len(deleted)) == (1, 1)
    assert await _count(store, ChangeRow, "delete") == 1

    # Unregistering the consumer whose job the tombstone kept deletes it.
    await store.unregister_consumer("kept")
    assert await _count(store, ChangeRow, "delete") == 0


# Partitions


@pytest.mark.asyncio
async def test_a_purge_deletes_the_partitions_ingots_and_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine, purge_max_rows=2)
    await store.register_consumer("first")
    await store.register_consumer("second")
    purged_uuid, purged = await _partition(store)
    kept_uuid, kept = await _partition(store)
    records = await purged.add([_ingot() for _ in range(5)])
    await purged.delete([record.ingot.ingot_uuid for record in records[:2]])
    [kept_record] = await kept.add([_ingot()])

    calls = 1
    while await store.purge_partition(purged_uuid):
        calls += 1
    assert calls > 2

    async with store._engine.connect() as connection:
        for table in (ChangeRow, JobRow):
            left = (
                await connection.execute(
                    select(func.count())
                    .select_from(table)
                    .where(table.partition_uuid == purged_uuid)
                )
            ).scalar_one()
            assert left == 0
    assert await kept.get_by_incarnation([kept_record.incarnation_uuid])
    assert await _count(store, JobRow, "add") == 2

    await store.drop_partition(purged_uuid)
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
    async with store._engine.connect() as connection:
        assert (
            await connection.execute(select(func.count()).select_from(ChangeRow))
        ).scalar_one() == 0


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


@pytest.mark.asyncio
async def test_adds_of_overlapping_uuids_in_any_order_do_not_deadlock(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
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
    assert await _count(store, JobRow, "delete") == 10 * 1000


@pytest.mark.asyncio
async def test_a_deletion_waits_for_a_purge_of_its_partition(sqlalchemy_engine):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])

    async with write_connection(sqlalchemy_engine) as purge:
        # The purge's first statement.
        await purge.execute(
            select(PartitionRow.partition_uuid)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .with_for_update(key_share=True)
        )
        deletion = asyncio.create_task(partition.delete([record.ingot.ingot_uuid]))
        assert await _blocked_or_done(sqlalchemy_engine, deletion) == "blocked"
    await deletion


@pytest.mark.asyncio
async def test_a_backfill_skips_an_ingot_a_deletion_running_at_once_deletes(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    partition_uuid, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    await store.register_consumer("late")

    async with write_connection(sqlalchemy_engine) as deletion:
        # A deletion's first statement, then its delete of the add.
        await deletion.execute(
            select(PartitionRow.last_seq)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .with_for_update(key_share=True)
        )
        await deletion.execute(
            delete(ChangeRow).where(
                ChangeRow.incarnation_uuid == records[1].incarnation_uuid
            )
        )
        backfill = asyncio.create_task(store.backfill("late", limit=10))
        assert await _blocked_or_done(sqlalchemy_engine, backfill) == "blocked"
    assert await backfill

    claimed = await _claimed_add_records(store, "late")
    assert {record.incarnation_uuid for record in claimed} == {
        records[0].incarnation_uuid,
        records[2].incarnation_uuid,
    }


@pytest.mark.asyncio
async def test_a_backfill_waits_for_a_purge_of_a_partition_it_walks(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    partition_uuid, partition = await _partition(store)
    await partition.add([_ingot()])
    await store.register_consumer("late")

    async with write_connection(sqlalchemy_engine) as purge:
        # The purge's first statement.
        await purge.execute(
            select(PartitionRow.partition_uuid)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .with_for_update(key_share=True)
        )
        backfill = asyncio.create_task(store.backfill("late", limit=10))
        assert await _blocked_or_done(sqlalchemy_engine, backfill) == "blocked"
    assert await backfill


@pytest.mark.asyncio
async def test_claimers_running_at_once_claim_different_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(30)])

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

    # The registration's backfill covers what the add took.
    async with store._engine.connect() as connection:
        assert (
            await connection.execute(select(BackfillRow.through_seq))
        ).scalar_one() == 2
    await _backfill_all(store, "late")
    claimed = await _claimed_add_records(store, "late")
    assert [record.incarnation_uuid for record in claimed] == [earlier.incarnation_uuid]


@pytest.mark.asyncio
async def test_backfills_running_at_once_walk_different_partitions(
    sqlalchemy_engine,
):
    if sqlalchemy_engine.dialect.name != "postgresql":
        pytest.skip("SQLite serializes writers")
    store = await _store(sqlalchemy_engine)
    held_uuid, held = await _partition(store)
    _, free = await _partition(store)
    await held.add([_ingot()])
    [free_record] = await free.add([_ingot()])
    await store.register_consumer("late")

    async with write_connection(sqlalchemy_engine) as other_backfill:
        # Another call holding the first partition's backfill.
        await other_backfill.execute(
            select(BackfillRow.partition_uuid)
            .where(BackfillRow.partition_uuid == held_uuid)
            .with_for_update()
        )
        # Neither call waits on the held backfill: a call that did would
        # wait on this transaction, which outlives it.
        assert await asyncio.wait_for(store.backfill("late", limit=10), 30)
        # The other partition's backfill is done; the held one remains.
        assert await asyncio.wait_for(store.backfill("late", limit=10), 30)

    claimed = await _claimed_add_records(store, "late")
    assert [record.incarnation_uuid for record in claimed] == [
        free_record.incarnation_uuid
    ]
