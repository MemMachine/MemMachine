"""Event memory as an ingot store's consumer, run by the store's job runner."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from unittest.mock import NonCallableMagicMock, create_autospec
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import func, select, update

from memmachine_server.common.embedder import Embedder
from memmachine_server.common.ingot_store import Ingot, IngotJobRunner, IngotRecord
from memmachine_server.common.ingot_store.sqlalchemy_ingot_store import (
    AddJobRow,
    DeleteJobRow,
    SQLAlchemyIngotStore,
    SQLAlchemyIngotStoreParams,
    SQLAlchemyIngotStorePartition,
)
from memmachine_server.common.metrics_factory import OperationTracker
from memmachine_server.common.partition_registry import (
    PartitionRegistry,
    Registration,
)
from memmachine_server.common.vector_store import VectorStore
from memmachine_server.episodic_memory.event_memory.data_types import Event, TextBlock
from memmachine_server.episodic_memory.event_memory.deriver.text_deriver import (
    WholeTextDeriver,
)
from memmachine_server.episodic_memory.event_memory.event_memory import (
    EventMemory,
    EventMemoryParams,
)
from memmachine_server.episodic_memory.event_memory.ingot_consumer import (
    EventMemoryIngotConsumer,
)
from memmachine_server.episodic_memory.event_memory.segment_store import SegmentStore
from memmachine_server.episodic_memory.event_memory.segmenter.text_segmenter import (
    TextSegmenter,
)
from server_tests.memmachine_server.common.reranker.fake_embedder import (
    FakeEmbedder,
)

from .conftest import InMemorySegmentStorePartition, InMemoryVectorStorePartition

PAST_ANY_LEASE = timedelta(days=30)


def _ingot(text: str, **properties: int) -> Ingot:
    content = json.dumps(
        {
            "text": text,
            "timestamp": datetime.now(UTC).isoformat(),
            "properties": properties,
        }
    )
    return Ingot(ingot_uuid=uuid4(), content_kind="test/v1", content=content.encode())


def _event_from_record(record: IngotRecord) -> Event:
    """Decode a test record; raises ValueError for content that is not JSON."""
    content = json.loads(record.ingot.content)
    return Event(
        uuid=uuid4(),
        timestamp=datetime.fromisoformat(content["timestamp"]),
        blocks=[TextBlock(text=content["text"])],
        properties=content["properties"],
    )


@dataclass
class _Setup:
    ingot_store: SQLAlchemyIngotStore
    ingots: SQLAlchemyIngotStorePartition
    # The registry stand-in, whose `resolve` a test may change.
    partition_registry: NonCallableMagicMock
    segments: InMemorySegmentStorePartition
    vectors: InMemoryVectorStorePartition
    runner: IngotJobRunner


@pytest_asyncio.fixture
async def setup(
    sqlalchemy_engine,
    fake_store_schema,
    fake_vector_store_partition,
    fake_segment_store_partition,
    fake_embedder,
) -> _Setup:
    return await _build(
        sqlalchemy_engine,
        fake_store_schema,
        fake_vector_store_partition,
        fake_segment_store_partition,
        fake_embedder,
    )


async def _build(
    engine,
    store_schema,
    vectors: InMemoryVectorStorePartition,
    segments: InMemorySegmentStorePartition,
    embedder: Embedder,
) -> _Setup:
    ingot_store = SQLAlchemyIngotStore(
        SQLAlchemyIngotStoreParams(
            engine=engine,
            second_pass_delay_seconds=int(timedelta(days=1).total_seconds()),
        )
    )
    await ingot_store.prepare()
    await ingot_store.register_consumer("event_memory")
    partition_uuid = uuid4()
    await ingot_store.create_partition(partition_uuid)
    ingots = await ingot_store.get_partition(partition_uuid)
    assert ingots is not None

    # Event memory's partition named by the ingot partition's UUID.
    registration = create_autospec(Registration, instance=True)
    registration.partition_name = str(partition_uuid)
    registration.partition_uuid = uuid4()
    partition_registry = create_autospec(PartitionRegistry, instance=True)
    partition_registry.resolve.return_value = registration
    segment_store = create_autospec(SegmentStore, instance=True)
    segment_store.get_partition.return_value = segments
    vector_store = create_autospec(VectorStore, instance=True)
    vector_store.store_schema = store_schema
    vector_store.get_partition.return_value = vectors
    event_memory = EventMemory(
        EventMemoryParams(
            segment_store=segment_store,
            vector_store=vector_store,
            partition_registry=partition_registry,
            segmenter=TextSegmenter(),
            deriver=WholeTextDeriver(),
            embedder=embedder,
        )
    )
    runner = IngotJobRunner(
        ingot_store,
        "event_memory",
        EventMemoryIngotConsumer(event_memory, _event_from_record),
        batch_size=10,
        lease_seconds=300,
        tracker=OperationTracker(None, prefix="test"),
    )
    return _Setup(ingot_store, ingots, partition_registry, segments, vectors, runner)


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


def _stored_events(segments: InMemorySegmentStorePartition) -> set[UUID]:
    return {segment.event_uuid for segment in segments.segments.values()}


@pytest.mark.asyncio
async def test_ingots_reach_event_memory_as_events_under_their_incarnations(
    setup: _Setup,
):
    records = await setup.ingots.add([_ingot("first"), _ingot("second")])

    assert await setup.runner.run_add_jobs()

    assert _stored_events(setup.segments) == {r.incarnation_uuid for r in records}
    assert len(setup.vectors.records) == 2
    assert await _count(setup.ingot_store, AddJobRow) == 0


@pytest.mark.asyncio
async def test_a_batch_run_again_stores_nothing_twice(setup: _Setup):
    records = await setup.ingots.add([_ingot("first"), _ingot("second")])
    consumer = _consumer(setup)
    incarnation_uuids = {record.incarnation_uuid for record in records}

    async def renew() -> set[UUID]:
        return incarnation_uuids

    await consumer.add(setup.ingots._partition_uuid, records, renew)
    segments = dict(setup.segments.segments)
    vectors = set(setup.vectors.records)
    # Run again, as after a lease that ran out once the writes landed.
    await consumer.add(setup.ingots._partition_uuid, records, renew)

    assert setup.segments.segments == segments
    assert set(setup.vectors.records) == vectors


def _consumer(setup: _Setup) -> EventMemoryIngotConsumer:
    consumer = setup.runner._consumer
    assert isinstance(consumer, EventMemoryIngotConsumer)
    return consumer


@pytest.mark.asyncio
async def test_a_record_that_does_not_decode_fails_alone(setup: _Setup):
    [good] = await setup.ingots.add([_ingot("good")])
    await setup.ingots.add(
        [Ingot(ingot_uuid=uuid4(), content_kind="test/v1", content=b"not json")]
    )

    assert await setup.runner.run_add_jobs()

    assert _stored_events(setup.segments) == {good.incarnation_uuid}
    # The other job waits out its backoff.
    assert await _count(setup.ingot_store, AddJobRow) == 1


@pytest.mark.asyncio
async def test_an_event_with_illegal_properties_fails_alone(setup: _Setup):
    [good, bad] = await setup.ingots.add(
        [_ingot("good"), _ingot("bad", **{"Bad Key": 1})]
    )

    assert await setup.runner.run_add_jobs()

    assert _stored_events(setup.segments) == {good.incarnation_uuid}
    assert bad.incarnation_uuid not in _stored_events(setup.segments)
    assert await _count(setup.ingot_store, AddJobRow) == 1


@pytest.mark.asyncio
async def test_a_deleted_ingot_is_forgotten_in_two_passes(setup: _Setup):
    [record] = await setup.ingots.add([_ingot("forget me")])
    assert await setup.runner.run_add_jobs()
    event = _event_from_record(record).model_copy(
        update={"uuid": record.incarnation_uuid}
    )

    await setup.ingots.delete([record.ingot.ingot_uuid])
    assert await setup.runner.run_delete_jobs()

    assert setup.segments.segments == {}
    assert setup.vectors.records == {}
    # A write in flight at the first pass lands after it.
    partition = await _event_memory_partition(setup)
    await partition.encode_events([event])
    assert len(setup.vectors.records) == 1

    assert not await setup.runner.run_delete_jobs()
    await _make_claimable(setup.ingot_store, DeleteJobRow)
    assert await setup.runner.run_delete_jobs()

    assert setup.segments.segments == {}
    assert setup.vectors.records == {}
    assert dict(setup.segments.kept_derivatives) == {}
    assert await _count(setup.ingot_store, DeleteJobRow) == 0


async def _event_memory_partition(setup: _Setup):
    partition = await _consumer(setup)._event_memory.get_partition(
        str(setup.ingots._partition_uuid)
    )
    assert partition is not None
    return partition


@pytest.mark.asyncio
async def test_an_ingot_deleted_during_its_processing_is_not_stored(
    sqlalchemy_engine,
    fake_store_schema,
    fake_vector_store_partition,
    fake_segment_store_partition,
    fake_embedder,
):
    deleting: list[SQLAlchemyIngotStorePartition] = []
    to_delete: list[UUID] = []

    class _DeletingEmbedder(FakeEmbedder):
        """Deletes the ingots in `to_delete` while it embeds, after the batch's records were read."""

        async def _ingest_embed(self, inputs, max_attempts=1):
            await deleting[0].delete(to_delete)
            return await super()._ingest_embed(inputs, max_attempts)

    embedder = _DeletingEmbedder()
    setup = await _build(
        sqlalchemy_engine,
        fake_store_schema,
        fake_vector_store_partition,
        fake_segment_store_partition,
        embedder,
    )
    [deleted, kept] = await setup.ingots.add([_ingot("deleted"), _ingot("kept")])
    deleting.append(setup.ingots)
    to_delete.append(deleted.ingot.ingot_uuid)

    assert await setup.runner.run_add_jobs()

    assert _stored_events(setup.segments) == {kept.incarnation_uuid}
    assert await _count(setup.ingot_store, AddJobRow) == 0


@pytest.mark.asyncio
async def test_a_partition_event_memory_no_longer_holds_keeps_nothing(setup: _Setup):
    [record] = await setup.ingots.add([_ingot("orphan")])
    setup.partition_registry.resolve.return_value = None

    assert await setup.runner.run_add_jobs()
    await setup.ingots.delete([record.ingot.ingot_uuid])
    assert await setup.runner.run_delete_jobs()

    assert setup.segments.segments == {}
    assert setup.vectors.records == {}
    assert await _count(setup.ingot_store, AddJobRow) == 0
