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
    AddJobClaim,
    DeleteJobClaim,
    Ingot,
    IngotAlreadyExistsError,
    IngotTooLargeError,
    RequestTooLargeError,
)
from memmachine_server.common.ingot_store.sqlalchemy_ingot_store import (
    AddJobRow,
    DeleteJobRow,
    IngotRow,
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


async def _delete_job_state(store: SQLAlchemyIngotStore) -> tuple[bool, int, int]:
    """The one delete job's pass, attempts since its last pass, and claim generation."""
    async with store._engine.connect() as connection:
        return tuple(
            (
                await connection.execute(
                    select(
                        DeleteJobRow.second_pass,
                        DeleteJobRow.attempts_without_progress,
                        DeleteJobRow.claim_generation,
                    )
                )
            ).one()
        )


async def _claim_all_adds(
    store: SQLAlchemyIngotStore, consumer_name: str
) -> list[AddJobClaim]:
    """Claim every claimable add job of the consumer; a claim never takes a job twice, so the jobs run out."""
    claims = []
    while (
        claim := await store.claim_add_job(consumer_name, lease_seconds=LEASE_SECONDS)
    ) is not None:
        claims.append(claim)
        assert len(claims) <= 100, "claims took a job twice"
    return claims


async def _claim_delete(
    store: SQLAlchemyIngotStore, consumer_name: str
) -> DeleteJobClaim:
    claim = await store.claim_delete_job(consumer_name, lease_seconds=LEASE_SECONDS)
    assert claim is not None
    return claim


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
    assert await _count(store, IngotRow) == 1
    assert await _count(store, AddJobRow) == 1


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

    assert await _count(store, IngotRow) == 0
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


# Add jobs


@pytest.mark.asyncio
async def test_each_registered_consumer_gets_an_add_job_per_ingot(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("first")
    await store.register_consumer("second")
    partition_uuid, partition = await _partition(store)
    records = await partition.add([_ingot(b"a"), _ingot(b"b")])

    for consumer_name in ("first", "second"):
        claims = await _claim_all_adds(store, consumer_name)
        assert {claim.record.incarnation_uuid: claim.record for claim in claims} == {
            record.incarnation_uuid: record for record in records
        }
        assert {claim.partition_uuid for claim in claims} == {partition_uuid}
        assert {claim.attempt for claim in claims} == {1}
        for claim in claims:
            await claim.complete()

    assert await _count(store, AddJobRow) == 0
    assert await store.claim_add_job("first", lease_seconds=LEASE_SECONDS) is None


@pytest.mark.asyncio
async def test_a_store_without_consumers_writes_no_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])

    await partition.delete([record.ingot.ingot_uuid])

    assert await _count(store, AddJobRow) == 0
    assert await _count(store, DeleteJobRow) == 0


@pytest.mark.asyncio
async def test_a_deletion_ends_the_ingots_add_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record, other] = await partition.add([_ingot(), _ingot()])
    claim = await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS)
    assert claim is not None
    assert await claim.renew(lease_seconds=LEASE_SECONDS)

    await partition.delete([claim.record.ingot.ingot_uuid])

    assert not await claim.renew(lease_seconds=LEASE_SECONDS)
    [remaining] = await _claim_all_adds(store, "memory")
    assert remaining.record.incarnation_uuid != claim.record.incarnation_uuid
    assert remaining.record.incarnation_uuid in {
        record.incarnation_uuid,
        other.incarnation_uuid,
    }


@pytest.mark.asyncio
async def test_an_add_job_claim_holds_its_lease(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot()])
    first = await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS)
    assert first is not None

    assert await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS) is None

    # An abandoned claim's job is claimable again after its lease and backoff,
    # and the abandoned claim no longer holds it.
    await _make_claimable(store, AddJobRow)
    second = await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS)
    assert second is not None
    assert second.attempt == 2
    assert not await first.renew(lease_seconds=LEASE_SECONDS)
    assert await second.renew(lease_seconds=LEASE_SECONDS)

    # The abandoned claim's completion changes nothing; the latest claim's
    # deletes the job.
    await first.complete()
    assert await second.renew(lease_seconds=LEASE_SECONDS)
    await second.complete()
    assert await _count(store, AddJobRow) == 0


@pytest.mark.asyncio
async def test_a_failed_add_job_backs_off_and_stops_at_the_maximum(
    sqlalchemy_engine, caplog
):
    store = await _store(sqlalchemy_engine, max_claim_attempts=2)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    await partition.add([_ingot()])

    first = await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS)
    assert first is not None
    error = RuntimeError("the embedder refused")
    await first.fail(error)
    assert "attempt 1" in error.__notes__[0]
    assert not await first.renew(lease_seconds=LEASE_SECONDS)
    assert await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS) is None

    await _make_claimable(store, AddJobRow)
    with caplog.at_level(logging.ERROR):
        second = await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS)
    assert second is not None
    assert second.attempt == 2
    # Reported at the claim, for a claim that is abandoned.
    assert "on its last attempt, 2" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        await second.fail(RuntimeError("the embedder refused again"))
    assert "no longer claimed after 2 attempts" in caplog.text

    await _make_claimable(store, AddJobRow)
    assert await store.claim_add_job("memory", lease_seconds=LEASE_SECONDS) is None
    assert await _count(store, AddJobRow) == 1


# Delete jobs


@pytest.mark.asyncio
async def test_a_delete_job_runs_two_passes_a_delay_apart(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("first")
    await store.register_consumer("second")
    partition_uuid, partition = await _partition(store)
    [record] = await partition.add([_ingot()])

    await partition.delete([record.ingot.ingot_uuid])

    for consumer_name in ("first", "second"):
        first_pass = await _claim_delete(store, consumer_name)
        assert (
            first_pass.partition_uuid,
            first_pass.ingot_uuid,
            first_pass.incarnation_uuid,
            first_pass.second_pass,
            first_pass.attempt,
        ) == (
            partition_uuid,
            record.ingot.ingot_uuid,
            record.incarnation_uuid,
            False,
            1,
        )
        await first_pass.progress()
    assert await store.claim_delete_job("first", lease_seconds=LEASE_SECONDS) is None

    await _make_claimable(store, DeleteJobRow)
    second_pass = await _claim_delete(store, "first")
    assert (second_pass.second_pass, second_pass.attempt) == (True, 1)
    await second_pass.complete()

    assert await store.claim_delete_job("first", lease_seconds=LEASE_SECONDS) is None
    assert await _count(store, DeleteJobRow) == 1


@pytest.mark.asyncio
async def test_only_the_latest_delete_job_claim_ends_it(sqlalchemy_engine, caplog):
    store = await _store(sqlalchemy_engine, max_claim_attempts=3)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    [record] = await partition.add([_ingot()])
    await partition.delete([record.ingot.ingot_uuid])

    abandoned = await _claim_delete(store, "memory")
    await _make_claimable(store, DeleteJobRow)
    latest = await _claim_delete(store, "memory")
    assert latest.attempt == 2

    # The abandoned claim's ends change nothing.
    before = await _delete_job_state(store)
    await abandoned.progress()
    await abandoned.fail(RuntimeError("late"))
    await abandoned.complete()
    assert await _delete_job_state(store) == before

    await latest.progress()
    await latest.fail(RuntimeError("after its end"))
    await _make_claimable(store, DeleteJobRow)
    second_pass = await _claim_delete(store, "memory")
    assert (second_pass.second_pass, second_pass.attempt) == (True, 1)

    with caplog.at_level(logging.ERROR):
        await second_pass.fail(RuntimeError("the vector store refused"))
    assert "no longer claimed" not in caplog.text
    await _make_claimable(store, DeleteJobRow)
    retried = await _claim_delete(store, "memory")
    assert (retried.second_pass, retried.attempt) == (True, 2)
    await retried.complete()
    assert await _count(store, DeleteJobRow) == 0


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

    jobs = [await _count(store, AddJobRow)]
    while await store.backfill("late", limit=2):
        jobs.append(await _count(store, AddJobRow))
    assert all(0 <= after - before <= 2 for before, after in pairwise(jobs))
    # The four live earlier ingots, two at a time, and one more call when the
    # deleted ingot was the last accepted.
    assert len(jobs) - 1 in (2, 3)
    assert not await store.backfill("late", limit=2)

    claims = await _claim_all_adds(store, "late")
    live = [*earlier[:2], *earlier[3:], later]
    assert sorted(claim.record.incarnation_uuid for claim in claims) == sorted(
        record.incarnation_uuid for record in live
    )
    # The deletion reached the consumer too, though it never got the ingot.
    deleted = await _claim_delete(store, "late")
    assert deleted.incarnation_uuid == earlier[2].incarnation_uuid


@pytest.mark.asyncio
async def test_an_ingot_added_after_a_registration_is_not_backfilled(
    sqlalchemy_engine,
):
    store = await _store(sqlalchemy_engine)
    _, partition = await _partition(store)
    [kept] = await partition.add([_ingot()])
    [last] = await partition.add([_ingot()])
    await store.register_consumer("late")
    # The last ingot accepted before the registration is deleted, so the next
    # add takes a sequence number past every live ingot's.
    await partition.delete([last.ingot.ingot_uuid])
    [later] = await partition.add([_ingot()])

    while await store.backfill("late", limit=10):
        pass

    claims = await _claim_all_adds(store, "late")
    assert sorted(claim.record.incarnation_uuid for claim in claims) == sorted(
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
    assert len(await _claim_all_adds(store, "memory")) == 1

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

    assert await store.claim_add_job("dropped", lease_seconds=LEASE_SECONDS) is None
    assert await store.claim_delete_job("dropped", lease_seconds=LEASE_SECONDS) is None
    assert len(await _claim_all_adds(store, "kept")) == 1
    await _claim_delete(store, "kept")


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
        for table in (IngotRow, AddJobRow, DeleteJobRow):
            left = (
                await connection.execute(
                    select(func.count())
                    .select_from(table)
                    .where(table.partition_uuid == purged_uuid)
                )
            ).scalar_one()
            assert left == 0
    assert await kept.get_by_incarnation([kept_record.incarnation_uuid])
    assert await _count(store, AddJobRow) == 2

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
    assert await _count(store, DeleteJobRow) == 10 * 1000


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
            .with_for_update()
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
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(3)])
    await store.register_consumer("late")

    async with write_connection(sqlalchemy_engine) as deletion:
        await deletion.execute(
            delete(IngotRow).where(
                IngotRow.incarnation_uuid == records[1].incarnation_uuid
            )
        )
        backfill = asyncio.create_task(store.backfill("late", limit=10))
        assert await _blocked_or_done(sqlalchemy_engine, backfill) == "blocked"
    assert await backfill

    claims = await _claim_all_adds(store, "late")
    assert {claim.record.incarnation_uuid for claim in claims} == {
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
            .with_for_update()
        )
        backfill = asyncio.create_task(store.backfill("late", limit=10))
        assert await _blocked_or_done(sqlalchemy_engine, backfill) == "blocked"
    assert await backfill


@pytest.mark.asyncio
async def test_claimers_running_at_once_claim_different_jobs(sqlalchemy_engine):
    store = await _store(sqlalchemy_engine)
    await store.register_consumer("memory")
    _, partition = await _partition(store)
    records = await partition.add([_ingot() for _ in range(10)])

    claims = await asyncio.gather(
        *(store.claim_add_job("memory", lease_seconds=LEASE_SECONDS) for _ in range(10))
    )

    assert {claim.record.incarnation_uuid for claim in claims if claim} == {
        record.incarnation_uuid for record in records
    }
