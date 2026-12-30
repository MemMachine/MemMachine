"""Tests for SQLiteVectorStore."""

import asyncio
import contextlib
import logging
import math
import sqlite3
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import aiosqlite
import numpy as np
import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy import func, inspect, select, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    async_sessionmaker,
    create_async_engine,
)

from memmachine_server.common.data_types import PropertyType, SimilarityMetric
from memmachine_server.common.filter.filter_parser import (
    And,
    Comparison,
    In,
    Not,
    Or,
)
from memmachine_server.common.rw_locks import AsyncRWLock
from memmachine_server.common.sql import (
    enable_sqlite_explicit_begin,
    enable_sqlite_foreign_keys,
)
from memmachine_server.common.vector_store.data_types import (
    Record,
    VectorStoreSchema,
)
from memmachine_server.common.vector_store.sqlite_properties import (
    property_column_name,
)
from memmachine_server.common.vector_store.sqlite_vector_store import (
    BaseSQLiteVectorStore,
    IndexLoadError,
    PendingOperationCorruptError,
    SQLiteVectorStore,
    SQLiteVectorStoreParams,
    SQLiteVectorStorePartition,
)
from memmachine_server.common.vector_store.vector_search_engine.usearch_engine import (
    USearchVectorSearchEngine,
)
from memmachine_server.common.vector_store.vector_search_engine.vector_search_engine import (
    VectorSearchEngine,
)
from server_tests.memmachine_server.common.vector_store.declared_schema_contract import (
    DeclaredSchemaContract,
)

VECTOR_STORE_NAME = "test_vector_store"
VECTOR_DIM = 3
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

INDEXED_PROPERTIES: dict[str, PropertyType] = {
    "name": str,
    "age": int,
    "score": float,
    "active": bool,
    "created_at": datetime,
}

# The store's partition and pending operation tables, read through the public
# ORM base class.
partition_table = BaseSQLiteVectorStore.metadata.tables["vector_store_sqlite_pt"]
pending_operation_table = BaseSQLiteVectorStore.metadata.tables[
    "vector_store_sqlite_pd_op"
]


def _normalize(vector: list[float]) -> list[float]:
    magnitude = math.sqrt(sum(x * x for x in vector))
    return [x / magnitude for x in vector]


def _make_record(
    *,
    uuid=None,
    vector: list[float],
    properties: dict | None = None,
) -> Record:
    return Record(
        uuid=uuid or uuid4(),
        vector=vector,
        properties=properties or {},
    )


_RACE_WINDOW_SECONDS = 2.0


async def _wait_for(condition) -> None:
    """Poll `condition` until it holds, or give up quietly at the deadline.

    Both outcomes are expected. Without the write lock, the condition comes to
    hold while another `upsert` or `delete` is parked. With it, the operation
    that would make it hold has to wait. The assertions tell the cases apart.
    """
    # Polling, because the condition is what another task committed to the
    # database, which no in-process event tracks. The deadline sits between
    # polls: cancelling a query mid-flight returns its connection to the pool
    # with a read transaction still open, which blocks the next commit.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _RACE_WINDOW_SECONDS
    while loop.time() < deadline:
        if await condition():
            return
        await asyncio.sleep(0.01)


async def _stored(partition) -> dict[UUID, dict]:
    """The records the partition's table holds, UUID to properties.

    Read past the store, from the table itself, so the answer is exact
    rather than a search engine's approximation. The partition's store
    declares `INDEXED_PROPERTIES`.
    """
    table = partition._records_table
    async with partition._create_session() as session:
        rows = (await session.execute(select(table))).all()
    return {
        row.uuid: _declared_values(row._mapping, INDEXED_PROPERTIES) for row in rows
    }


def _declared_values(row, indexed_properties) -> dict:
    """A row's declared properties that hold a value, a datetime as its instant in UTC."""
    values = {}
    for key, property_type in indexed_properties.items():
        value = row[property_column_name(key)]
        if value is None:
            continue
        if property_type is datetime:
            value = _EPOCH + timedelta(microseconds=value)
        values[key] = value
    return values


_FETCH_LIMIT = 1000


async def _present_uuids(partition, record_uuids) -> list[UUID]:
    """Which of these UUIDs the partition's search engine finds, in the order given.

    With no score threshold, a probe vector in any direction lists
    the whole partition, up to `_FETCH_LIMIT` records.
    """
    record_uuids = list(record_uuids)
    if not record_uuids:
        return []
    probe = [1.0] + [0.0] * (VECTOR_DIM - 1)
    [result] = await partition.query(query_vectors=[probe], limit=_FETCH_LIMIT)
    present = {match.record_uuid for match in result.matches}
    return [uuid for uuid in record_uuids if uuid in present]


@pytest_asyncio.fixture
async def store(tmp_path):
    db_path = tmp_path / "test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    enable_sqlite_explicit_begin(engine)
    enable_sqlite_foreign_keys(engine)
    vector_store = SQLiteVectorStore(_params(engine))
    await vector_store.prepare()
    await vector_store.startup()
    yield vector_store
    await vector_store.shutdown()
    await engine.dispose()


def _engine_factory(ndim, metric):
    return USearchVectorSearchEngine(num_dimensions=ndim, similarity_metric=metric)


def _schema(**overrides) -> VectorStoreSchema:
    fields: dict[str, Any] = {
        "vector_dimensions": VECTOR_DIM,
        "similarity_metric": SimilarityMetric.COSINE,
        "indexed_properties": INDEXED_PROPERTIES,
    }
    fields.update(overrides)
    return VectorStoreSchema(**fields)


def _params(engine, **overrides) -> SQLiteVectorStoreParams:
    params: dict[str, Any] = {
        "sqlalchemy_engine": engine,
        "vector_store_name": VECTOR_STORE_NAME,
        "store_schema": _schema(),
        "vector_search_engine_factory": _engine_factory,
    }
    params.update(overrides)
    return SQLiteVectorStoreParams(**params)


async def _store_with(store, vector_store_name: str, **overrides) -> SQLiteVectorStore:
    """Another store over the fixture's engine: its own name, dimensions, or metric."""
    other = SQLiteVectorStore(
        _params(
            store._sqlalchemy_engine,
            vector_store_name=vector_store_name,
            store_schema=_schema(**overrides),
        )
    )
    await other.prepare()
    await other.startup()
    return other


async def _created(store: SQLiteVectorStore) -> SQLiteVectorStorePartition:
    """A handle on a freshly created partition."""
    partition_uuid = uuid4()
    await store.create_partition(partition_uuid)
    return await store.get_partition(partition_uuid)


async def _purge_and_drop(store: SQLiteVectorStore, partition_uuid: UUID) -> None:
    """Purge a partition until a purge finds nothing, then drop it."""
    while await store.purge_partition(partition_uuid):
        pass
    await store.drop_partition(partition_uuid)


@pytest_asyncio.fixture
async def partition(store):
    return await _created(store)


# ── Partition lifecycle ──


class TestPartitionLifecycle:
    @pytest.mark.asyncio
    async def test_a_created_partition_holds_its_records(self, store):
        partition = await _created(store)
        assert isinstance(partition, SQLiteVectorStorePartition)
        record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))

        await partition.upsert(records=[record])

        assert set(await _stored(partition)) == {record.uuid}
        [result] = await partition.query(query_vectors=[record.vector], limit=5)
        assert [match.record_uuid for match in result.matches] == [record.uuid]

    @pytest.mark.asyncio
    async def test_creating_a_partition_again_changes_nothing(self, tmp_path):
        store, engine = await _fresh_store(
            tmp_path / "test.db", tmp_path, save_threshold=1
        )
        partition = await _created(store)
        record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition.upsert(records=[record])
        assert await _get_index_saved(engine, partition._partition_uuid) is True

        await store.create_partition(partition._partition_uuid)

        assert await _get_index_saved(engine, partition._partition_uuid) is True
        assert set(await _stored(partition)) == {record.uuid}
        [result] = await partition.query(query_vectors=[record.vector], limit=5)
        assert [match.record_uuid for match in result.matches] == [record.uuid]

        await store.shutdown()
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_partitions_are_isolated_from_one_another(self, store):
        first = await _created(store)
        second = await _created(store)
        shared = _make_record(
            vector=_normalize([1.0, 0.0, 0.0]), properties={"name": "first"}
        )
        only_first = _make_record(vector=_normalize([1.0, 0.1, 0.0]))

        await first.upsert(records=[shared, only_first])
        await second.upsert(
            records=[
                _make_record(
                    uuid=shared.uuid,
                    vector=_normalize([0.0, 1.0, 0.0]),
                    properties={"name": "second"},
                )
            ]
        )

        assert await _stored(first) == {
            shared.uuid: {"name": "first"},
            only_first.uuid: {},
        }
        assert await _stored(second) == {shared.uuid: {"name": "second"}}
        [result] = await second.query(query_vectors=[shared.vector], limit=5)
        assert [match.record_uuid for match in result.matches] == [shared.uuid]

    @pytest.mark.asyncio
    async def test_drop_removes_what_the_partition_holds(self, tmp_path):
        store, engine = await _fresh_store(
            tmp_path / "test.db", tmp_path, save_threshold=2
        )
        baseline = await _table_names(engine)
        partition = await _created(store)
        partition_uuid = partition._partition_uuid
        # The first upsert's operations reach the save threshold and write
        # the index file; the second upsert's operation stays pending.
        await partition.upsert(
            records=[
                _make_record(vector=_normalize([1.0, 0.0, 0.0])),
                _make_record(vector=_normalize([0.0, 1.0, 0.0])),
            ]
        )
        await partition.upsert(
            records=[_make_record(vector=_normalize([0.0, 0.0, 1.0]))]
        )
        assert await _get_index_saved(engine, partition_uuid) is True
        assert len(await _table_names(engine) - baseline) == 1
        assert await _pending_operation_count(engine) == 1
        assert len(list((tmp_path / "indexes").glob("*.idx"))) == 1

        # The records live in the partition's own table and index, so the
        # purge finds none in shared storage, and the drop removes them.
        assert await store.purge_partition(partition_uuid) is False
        await store.drop_partition(partition_uuid)

        assert await _get_index_saved(engine, partition_uuid) is None
        assert await _table_names(engine) == baseline
        assert await _pending_operation_count(engine) == 0
        assert list((tmp_path / "indexes").glob("*.idx")) == []
        await store.drop_partition(partition_uuid)

        await store.shutdown()
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_an_unknown_partition_purges_nothing_and_drops(self, store):
        assert await store.purge_partition(uuid4()) is False
        await store.drop_partition(uuid4())

    @pytest.mark.asyncio
    async def test_unsupported_metric_raises(self, store):
        with pytest.raises(ValueError, match="does not support"):
            await _store_with(
                store, "bad_metric", similarity_metric=SimilarityMetric.MANHATTAN
            )

    @pytest.mark.parametrize(
        "vector_store_name",
        ["", "Upper", "with-hyphen", "trailing_newline\n", "x" * 33],
    )
    def test_a_vector_store_name_outside_the_rule_is_refused(
        self, tmp_path, vector_store_name
    ):
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
        with pytest.raises(ValidationError, match="Vector store name"):
            _params(engine, vector_store_name=vector_store_name)


# ── Upsert + Query ──


class TestUpsertAndQuery:
    @pytest.mark.asyncio
    async def test_upsert_and_query_basic(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])
        v3 = _normalize([1.0, 0.1, 0.0])

        r1 = _make_record(vector=v1, properties={"name": "a"})
        r2 = _make_record(vector=v2, properties={"name": "b"})
        r3 = _make_record(vector=v3, properties={"name": "c"})

        await partition.upsert(records=[r1, r2, r3])

        query_results = await partition.query(query_vectors=[v1], limit=3)
        matches = query_results[0].matches

        assert len(matches) == 3
        assert matches[0].record_uuid == r1.uuid
        assert matches[0].score >= matches[1].score >= matches[2].score

    @pytest.mark.asyncio
    async def test_upsert_update(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        record = _make_record(vector=v1, properties={"name": "original"})
        await partition.upsert(records=[record])

        updated = Record(
            uuid=record.uuid,
            vector=_normalize([0.0, 1.0, 0.0]),
            properties={"name": "updated"},
        )
        await partition.upsert(records=[updated])

        assert (await _stored(partition))[record.uuid]["name"] == "updated"

    @pytest.mark.asyncio
    async def test_query_with_similarity_threshold(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])

        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v2)

        await partition.upsert(records=[r1, r2])

        query_results = await partition.query(
            query_vectors=[v1], limit=10, score_threshold=0.9
        )
        matches = query_results[0].matches

        assert len(matches) == 1
        assert matches[0].record_uuid == r1.uuid

    @pytest.mark.asyncio
    async def test_query_with_limit(self, partition):
        vectors = [_normalize([1.0, float(index) * 0.01, 0.0]) for index in range(5)]
        records = [_make_record(vector=vector) for vector in vectors]
        await partition.upsert(records=records)

        query_results = await partition.query(query_vectors=[vectors[0]], limit=2)
        assert len(query_results[0].matches) == 2

    @pytest.mark.asyncio
    async def test_query_batch_multiple_vectors(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])

        r1 = _make_record(vector=v1, properties={"name": "a"})
        r2 = _make_record(vector=v2, properties={"name": "b"})
        await partition.upsert(records=[r1, r2])

        all_results = await partition.query(query_vectors=[v1, v2], limit=1)

        assert len(all_results) == 2
        assert all_results[0].matches[0].record_uuid == r1.uuid
        assert all_results[1].matches[0].record_uuid == r2.uuid

    @pytest.mark.asyncio
    async def test_query_empty_vectors(self, partition):
        all_results = await partition.query(query_vectors=[], limit=10)
        assert len(all_results) == 0

    @pytest.mark.asyncio
    async def test_upsert_empty_records(self, partition):
        await partition.upsert(records=[])

    @pytest.mark.asyncio
    async def test_empty_writes_return_while_another_connection_holds_the_write_lock(
        self, partition, tmp_path
    ):
        holder = sqlite3.connect(tmp_path / "test.db", isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        try:
            await partition.upsert(records=[])
            await partition.delete(record_uuids=[])
        finally:
            holder.execute("ROLLBACK")
            holder.close()


# ── Filters ──


class TestDeclaredSchema(DeclaredSchemaContract):
    """The declared-schema contract, against this store."""

    @staticmethod
    async def settle(partition) -> None:
        # A write commits before it returns, so reads reflect it already.
        pass


class TestFilters:
    async def _setup(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([1.0, 0.1, 0.0])
        v3 = _normalize([1.0, 0.2, 0.0])
        r1 = _make_record(
            vector=v1,
            properties={"name": "alice", "age": 30, "score": 9.5, "active": True},
        )
        r2 = _make_record(
            vector=v2,
            properties={"name": "bob", "age": 25, "score": 7.0, "active": False},
        )
        r3 = _make_record(
            vector=v3,
            properties={"name": "carol", "age": 35, "score": 8.0, "active": True},
        )
        await partition.upsert(records=[r1, r2, r3])
        return r1, r2, r3, v1

    async def _setup_floats(self, partition):
        vectors = [_normalize([1.0, float(index) * 0.01, 0.0]) for index in range(5)]
        scores = [-1.5, 0.0, 0.5, 1.5, 2.0]
        records = [
            _make_record(vector=vector, properties={"score": score})
            for vector, score in zip(vectors, scores, strict=True)
        ]
        await partition.upsert(records=records)
        return records, vectors[0]

    async def _setup_datetimes(self, partition):
        vectors = [_normalize([1.0, float(index) * 0.01, 0.0]) for index in range(5)]
        datetimes = [
            datetime(2024, 1, 1, tzinfo=UTC),
            datetime(2024, 3, 15, tzinfo=UTC),
            datetime(2024, 6, 1, tzinfo=UTC),
            datetime(2024, 9, 1, tzinfo=UTC),
            datetime(2024, 12, 31, tzinfo=UTC),
        ]
        records = [
            _make_record(
                vector=vector,
                properties={"name": f"r{index}", "created_at": dt},
            )
            for index, (vector, dt) in enumerate(zip(vectors, datetimes, strict=True))
        ]
        await partition.upsert(records=records)
        return records, vectors[0], datetimes

    async def _query(self, partition, query_vector, field, op, value):
        all_results = await partition.query(
            query_vectors=[query_vector],
            limit=10,
            property_filter=Comparison(field=field, op=op, value=value),
        )
        return {match.record_uuid for match in all_results[0].matches}

    # ── String / int ──

    @pytest.mark.asyncio
    async def test_eq_str(self, partition):
        r1, _r2, _r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "name", "=", "alice")
        assert r1.uuid in uuids
        assert len(uuids) == 1

    @pytest.mark.asyncio
    async def test_ne_str(self, partition):
        r1, r2, r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "name", "!=", "alice")
        assert r1.uuid not in uuids
        assert r2.uuid in uuids
        assert r3.uuid in uuids

    @pytest.mark.asyncio
    async def test_gt_int(self, partition):
        _r1, _r2, r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "age", ">", 30)
        assert len(uuids) == 1
        assert r3.uuid in uuids

    @pytest.mark.asyncio
    async def test_gte_int(self, partition):
        r1, _r2, r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "age", ">=", 30)
        assert r1.uuid in uuids
        assert r3.uuid in uuids
        assert len(uuids) == 2

    @pytest.mark.asyncio
    async def test_lt_int(self, partition):
        _r1, r2, _r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "age", "<", 30)
        assert len(uuids) == 1
        assert r2.uuid in uuids

    @pytest.mark.asyncio
    async def test_lte_int(self, partition):
        r1, r2, _r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "age", "<=", 30)
        assert r1.uuid in uuids
        assert r2.uuid in uuids
        assert len(uuids) == 2

    # ── Bool ──

    @pytest.mark.asyncio
    async def test_eq_bool(self, partition):
        r1, r2, r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "active", "=", True)
        assert r1.uuid in uuids
        assert r3.uuid in uuids
        assert r2.uuid not in uuids

    @pytest.mark.asyncio
    async def test_ne_bool(self, partition):
        r1, r2, r3, v1 = await self._setup(partition)
        uuids = await self._query(partition, v1, "active", "!=", True)
        assert r2.uuid in uuids
        assert r1.uuid not in uuids
        assert r3.uuid not in uuids

    # ── Float ──

    @pytest.mark.asyncio
    async def test_eq_float(self, partition):
        records, query_vector = await self._setup_floats(partition)
        uuids = await self._query(partition, query_vector, "score", "=", 0.5)
        assert records[2].uuid in uuids
        assert len(uuids) == 1

    @pytest.mark.asyncio
    async def test_gt_float(self, partition):
        records, query_vector = await self._setup_floats(partition)
        uuids = await self._query(partition, query_vector, "score", ">", 0.5)
        assert records[3].uuid in uuids
        assert records[4].uuid in uuids
        assert records[2].uuid not in uuids

    @pytest.mark.asyncio
    async def test_lt_float(self, partition):
        records, query_vector = await self._setup_floats(partition)
        uuids = await self._query(partition, query_vector, "score", "<", 0.5)
        assert records[0].uuid in uuids
        assert records[1].uuid in uuids
        assert records[2].uuid not in uuids

    # ── Datetime ──

    @pytest.mark.asyncio
    async def test_datetime_roundtrip(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        dt = datetime(2024, 6, 15, 12, 30, 0, tzinfo=UTC)
        r1 = _make_record(vector=v1, properties={"name": "test", "created_at": dt})
        await partition.upsert(records=[r1])

        assert (await _stored(partition))[r1.uuid]["created_at"] == dt

    @pytest.mark.asyncio
    async def test_eq_datetime(self, partition):
        records, query_vector, datetimes = await self._setup_datetimes(partition)
        uuids = await self._query(
            partition, query_vector, "created_at", "=", datetimes[2]
        )
        assert records[2].uuid in uuids
        assert len(uuids) == 1

    @pytest.mark.asyncio
    async def test_gt_datetime(self, partition):
        records, query_vector, datetimes = await self._setup_datetimes(partition)
        uuids = await self._query(
            partition, query_vector, "created_at", ">", datetimes[2]
        )
        assert records[3].uuid in uuids
        assert records[4].uuid in uuids
        assert records[2].uuid not in uuids

    @pytest.mark.asyncio
    async def test_lt_datetime(self, partition):
        records, query_vector, datetimes = await self._setup_datetimes(partition)
        uuids = await self._query(
            partition, query_vector, "created_at", "<", datetimes[2]
        )
        assert records[0].uuid in uuids
        assert records[1].uuid in uuids
        assert records[2].uuid not in uuids

    @pytest.mark.asyncio
    async def test_eq_datetime_cross_timezone(self, partition):
        """Equality matches the same instant expressed in a different timezone."""
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([1.0, 0.1, 0.0])
        dt_utc = datetime(2024, 6, 15, 12, 0, 0, tzinfo=UTC)
        dt_other = datetime(2024, 6, 15, 18, 0, 0, tzinfo=UTC)
        r1 = _make_record(vector=v1, properties={"name": "a", "created_at": dt_utc})
        r2 = _make_record(vector=v2, properties={"name": "b", "created_at": dt_other})
        await partition.upsert(records=[r1, r2])

        plus5 = timezone(timedelta(hours=5))
        dt_filter = datetime(2024, 6, 15, 17, 0, 0, tzinfo=plus5)
        uuids = await self._query(partition, v1, "created_at", "=", dt_filter)
        assert r1.uuid in uuids
        assert len(uuids) == 1

    @pytest.mark.asyncio
    async def test_a_datetime_is_stored_as_its_instant_in_utc(self, partition):
        """A datetime is stored as its instant, read back in UTC."""
        v1 = _normalize([1.0, 0.0, 0.0])
        est = timezone(timedelta(hours=-5))
        dt = datetime(2024, 6, 15, 7, 0, 0, tzinfo=est)
        r1 = _make_record(vector=v1, properties={"name": "tz", "created_at": dt})
        await partition.upsert(records=[r1])

        got = (await _stored(partition))[r1.uuid]["created_at"]
        assert got == dt
        assert got.utcoffset() == timedelta(0)

    # ── In / And / Or / Not ──

    @pytest.mark.asyncio
    async def test_in(self, partition):
        r1, _r2, r3, v1 = await self._setup(partition)
        query_results = await partition.query(
            query_vectors=[v1],
            limit=10,
            property_filter=In(field="name", values=["alice", "carol"]),
        )
        uuids = {match.record_uuid for match in query_results[0].matches}
        assert r1.uuid in uuids
        assert r3.uuid in uuids
        assert len(uuids) == 2

    @pytest.mark.asyncio
    async def test_and(self, partition):
        _r1, _r2, r3, v1 = await self._setup(partition)
        query_results = await partition.query(
            query_vectors=[v1],
            limit=10,
            property_filter=And(
                left=Comparison(field="active", op="=", value=True),
                right=Comparison(field="age", op=">", value=30),
            ),
        )
        matches = query_results[0].matches
        assert len(matches) == 1
        assert matches[0].record_uuid == r3.uuid

    @pytest.mark.asyncio
    async def test_or(self, partition):
        r1, _r2, r3, v1 = await self._setup(partition)
        query_results = await partition.query(
            query_vectors=[v1],
            limit=10,
            property_filter=Or(
                left=Comparison(field="name", op="=", value="alice"),
                right=Comparison(field="name", op="=", value="carol"),
            ),
        )
        uuids = {match.record_uuid for match in query_results[0].matches}
        assert r1.uuid in uuids
        assert r3.uuid in uuids
        assert len(uuids) == 2

    @pytest.mark.asyncio
    async def test_not(self, partition):
        r1, r2, _r3, v1 = await self._setup(partition)
        query_results = await partition.query(
            query_vectors=[v1],
            limit=10,
            property_filter=Not(expr=Comparison(field="age", op=">", value=30)),
        )
        uuids = {match.record_uuid for match in query_results[0].matches}
        assert r1.uuid in uuids
        assert r2.uuid in uuids
        assert len(uuids) == 2


# ── Delete ──


class TestDelete:
    @pytest.mark.asyncio
    async def test_delete_records(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])

        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v2)

        await partition.upsert(records=[r1, r2])
        await partition.delete(record_uuids=[r1.uuid])

        assert set(await _stored(partition)) == {r2.uuid}

    @pytest.mark.asyncio
    async def test_delete_empty_list(self, partition):
        await partition.delete(record_uuids=[])

    @pytest.mark.asyncio
    async def test_delete_nonexistent_uuid(self, partition):
        await partition.delete(record_uuids=[uuid4()])

    @pytest.mark.asyncio
    async def test_delete_removes_from_query(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        r1 = _make_record(vector=v1)
        await partition.upsert(records=[r1])
        await partition.delete(record_uuids=[r1.uuid])

        query_results = await partition.query(query_vectors=[v1], limit=10)
        assert len(query_results[0].matches) == 0


# ── Partition isolation ──


class TestPartitionIsolation:
    @pytest.mark.asyncio
    async def test_query_only_returns_own_partition(self, store):
        partition_a = await _created(store)
        partition_b = await _created(store)

        v1 = _normalize([1.0, 0.0, 0.0])
        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v1)

        await partition_a.upsert(records=[r1])
        await partition_b.upsert(records=[r2])

        results_a = await partition_a.query(query_vectors=[v1], limit=10)
        results_b = await partition_b.query(query_vectors=[v1], limit=10)

        uuids_a = {match.record_uuid for match in results_a[0].matches}
        uuids_b = {match.record_uuid for match in results_b[0].matches}
        assert uuids_a == {r1.uuid}
        assert uuids_b == {r2.uuid}

    @pytest.mark.asyncio
    async def test_a_query_returns_only_its_own_partitions_records(self, store):
        partition_a = await _created(store)
        partition_b = await _created(store)

        v1 = _normalize([1.0, 0.0, 0.0])
        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v1)

        await partition_a.upsert(records=[r1])
        await partition_b.upsert(records=[r2])

        [result] = await partition_a.query(query_vectors=[v1], limit=10)
        assert [match.record_uuid for match in result.matches] == [r1.uuid]

    @pytest.mark.asyncio
    async def test_delete_only_affects_own_partition(self, store):
        partition_a = await _created(store)
        partition_b = await _created(store)

        v1 = _normalize([1.0, 0.0, 0.0])
        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v1)

        await partition_a.upsert(records=[r1])
        await partition_b.upsert(records=[r2])

        await partition_a.delete(record_uuids=[r2.uuid])

        assert set(await _stored(partition_b)) == {r2.uuid}

    @pytest.mark.asyncio
    async def test_stores_on_one_engine_are_isolated(self, store):
        """Two stores over one engine, named differently, never see each other's rows."""
        other = await _store_with(store, "other_store")
        partition_a = await _created(store)
        partition_b = await _created(other)

        v1 = _normalize([1.0, 0.0, 0.0])
        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v1)

        await partition_a.upsert(records=[r1])
        await partition_b.upsert(records=[r2])

        results_a = await partition_a.query(query_vectors=[v1], limit=10)
        assert {match.record_uuid for match in results_a[0].matches} == {r1.uuid}

        await _purge_and_drop(store, partition_a._partition_uuid)
        assert set(await _stored(partition_b)) == {r2.uuid}
        await other.shutdown()

    @pytest.mark.asyncio
    async def test_stores_of_two_names_keep_their_records_in_separate_storage(
        self, tmp_path
    ):
        """Stores of two names share no storage, even on one engine and index
        directory and under one partition UUID."""
        index_directory = tmp_path / "indexes"
        store, engine = await _fresh_store(
            tmp_path / "test.db", tmp_path, save_threshold=1
        )
        other = SQLiteVectorStore(
            _params(
                engine,
                vector_store_name="other_store",
                index_directory=str(index_directory),
                save_threshold=1,
            )
        )
        await other.prepare()
        await other.startup()
        partition_uuid = uuid4()
        await store.create_partition(partition_uuid)
        await other.create_partition(partition_uuid)
        mine = await store.get_partition(partition_uuid)
        theirs = await other.get_partition(partition_uuid)
        vector = _normalize([1.0, 0.0, 0.0])
        my_record = _make_record(vector=vector)

        await mine.upsert(records=[my_record])

        assert await _stored(theirs) == {}
        [result] = await theirs.query(query_vectors=[vector], limit=10)
        assert result.matches == []

        their_record = _make_record(vector=vector)
        await theirs.upsert(records=[their_record])
        assert len(list(index_directory.glob("*.idx"))) == 2

        await _purge_and_drop(store, partition_uuid)

        assert set(await _stored(theirs)) == {their_record.uuid}
        [result] = await theirs.query(query_vectors=[vector], limit=10)
        assert [match.record_uuid for match in result.matches] == [their_record.uuid]
        assert len(list(index_directory.glob("*.idx"))) == 1

        await other.shutdown()
        await store.shutdown()
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_dropping_a_partition_does_not_affect_sibling(self, store):
        """Dropping one partition leaves a sibling's records searchable."""
        partition_a = await _created(store)
        partition_b = await _created(store)

        v1 = _normalize([1.0, 0.0, 0.0])
        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v1)
        await partition_a.upsert(records=[r1])
        await partition_b.upsert(records=[r2])

        await _purge_and_drop(store, partition_a._partition_uuid)

        results = await partition_b.query(query_vectors=[v1], limit=10)
        assert len(results[0].matches) == 1
        assert results[0].matches[0].record_uuid == r2.uuid


# ── Euclidean metric ──


class TestEuclideanMetric:
    @pytest.mark.asyncio
    async def test_euclidean_ordering(self, store):
        euclidean = await _store_with(
            store,
            "euclidean",
            vector_dimensions=2,
            similarity_metric=SimilarityMetric.EUCLIDEAN,
            indexed_properties={},
        )
        partition = await _created(euclidean)
        r1 = _make_record(vector=[0.0, 0.0])
        r2 = _make_record(vector=[3.0, 4.0])
        await partition.upsert(records=[r1, r2])

        results = await partition.query(query_vectors=[[0.0, 0.0]], limit=2)
        # Euclidean: lower distance = better match; best match is first
        assert results[0].matches[0].score < results[0].matches[1].score

        await euclidean.shutdown()


# ── No-properties store ──


class TestNoProperties:
    @pytest.mark.asyncio
    async def test_partition_without_properties(self, store):
        bare = await _store_with(
            store, "no_props", vector_dimensions=2, indexed_properties={}
        )
        partition = await _created(bare)
        r1 = _make_record(vector=[1.0, 0.0])
        await partition.upsert(records=[r1])

        results = await partition.query(query_vectors=[[1.0, 0.0]], limit=1)
        assert len(results[0].matches) == 1

        await bare.shutdown()


# ── USearch-specific: dot product metric ──


class TestDotProductMetric:
    @pytest.mark.asyncio
    async def test_dot_product_supported(self, store):
        """Dot product is supported by USearch but not sqlite-vec."""
        dot = await _store_with(store, "dot", similarity_metric=SimilarityMetric.DOT)
        partition = await _created(dot)
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])
        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v2)
        await partition.upsert(records=[r1, r2])

        results = await partition.query(query_vectors=[v1], limit=2)
        assert len(results[0].matches) == 2

        await dot.shutdown()


# ── Input validation ──


class TestInputValidation:
    def test_record_requires_a_vector(self):
        with pytest.raises(ValidationError):
            Record.model_validate({"uuid": uuid4()})

    def test_record_defaults_properties_to_empty(self):
        record = Record(uuid=uuid4(), vector=_normalize([1.0, 0.0, 0.0]))
        assert record.properties == {}

    @pytest.mark.asyncio
    async def test_upsert_accepts_a_record_without_properties(self, partition):
        record = Record(uuid=uuid4(), vector=_normalize([1.0, 0.0, 0.0]))
        await partition.upsert(records=[record])
        assert await _stored(partition) == {record.uuid: {}}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("key", "value"),
        [("age", "old"), ("age", 30.5), ("age", True), ("score", 3), ("score", "high")],
    )
    async def test_a_declared_property_of_another_type_is_refused(
        self, partition, key, value
    ):
        with pytest.raises(ValueError, match=f"{key!r} is declared"):
            await partition.upsert(
                records=[
                    _make_record(
                        vector=_normalize([1.0, 0.0, 0.0]), properties={key: value}
                    )
                ]
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "dimensions", [VECTOR_DIM - 1, VECTOR_DIM + 1], ids=["too_short", "too_long"]
    )
    async def test_a_vector_of_another_width_is_refused(self, partition, dimensions):
        vector = [1.0] * dimensions
        with pytest.raises(ValueError, match="dimensions"):
            await partition.upsert(records=[_make_record(vector=vector)])
        with pytest.raises(ValueError, match="dimensions"):
            await partition.query(query_vectors=[vector], limit=1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("coordinate", [math.nan, math.inf], ids=["nan", "inf"])
    async def test_a_query_vector_with_a_coordinate_that_is_not_finite_is_refused(
        self, partition, coordinate
    ):
        with pytest.raises(ValueError, match="not finite"):
            await partition.query(
                query_vectors=[[coordinate] + [1.0] * (VECTOR_DIM - 1)], limit=1
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("threshold", [math.nan, math.inf, -math.inf])
    async def test_a_score_threshold_that_is_not_finite_is_refused(
        self, partition, threshold
    ):
        with pytest.raises(ValueError, match="not finite"):
            await partition.query(
                query_vectors=[_normalize([1.0, 0.0, 0.0])],
                limit=1,
                score_threshold=threshold,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("limit", [0, -1])
    @pytest.mark.parametrize(
        "query_vectors",
        [[_normalize([1.0, 0.0, 0.0])], []],
        ids=["one_vector", "no_vectors"],
    )
    async def test_a_limit_that_is_not_positive_is_refused(
        self, partition, limit, query_vectors
    ):
        with pytest.raises(ValueError, match="not positive"):
            await partition.query(query_vectors=query_vectors, limit=limit)


# ── Score semantics ──


class TestScoreSemantics:
    @pytest.mark.asyncio
    async def test_cosine_higher_is_better(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])
        r1 = _make_record(vector=v1)
        r2 = _make_record(vector=v2)
        await partition.upsert(records=[r1, r2])

        results = await partition.query(query_vectors=[v1], limit=2)
        scores = [m.score for m in results[0].matches]
        assert scores[0] > scores[1]

    @pytest.mark.asyncio
    async def test_euclidean_lower_is_better(self, store):
        euclidean = await _store_with(
            store,
            "euclidean_score",
            vector_dimensions=2,
            similarity_metric=SimilarityMetric.EUCLIDEAN,
            indexed_properties={},
        )
        partition = await _created(euclidean)
        r1 = _make_record(vector=[0.0, 0.0])
        r2 = _make_record(vector=[3.0, 4.0])
        await partition.upsert(records=[r1, r2])

        results = await partition.query(query_vectors=[[0.0, 0.0]], limit=2)
        scores = [m.score for m in results[0].matches]
        assert scores[0] < scores[1]
        assert scores[0] == pytest.approx(0.0, abs=0.01)
        assert scores[1] == pytest.approx(5.0, abs=0.01)

        await euclidean.shutdown()


# A query, and vectors that each metric ranks in its own order, with no two
# tied under any metric.
_THRESHOLD_QUERY = [1.0, 0.0, 0.0]
_THRESHOLD_VECTORS = [
    [3.0, 3.0, 0.0],
    [1.0, 0.2, 0.0],
    [1.4, 0.4, 0.0],
    [1.6, 0.0, 0.0],
    [0.5, 0.05, 0.0],
]


class TestScoreThreshold:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "metric",
        [SimilarityMetric.COSINE, SimilarityMetric.DOT, SimilarityMetric.EUCLIDEAN],
    )
    async def test_a_threshold_keeps_a_match_scoring_exactly_it(self, store, metric):
        """A score threshold equal to a match's reported score keeps the
        match; one a step better than that score drops it."""
        name = f"edge_{metric.value}"
        edged = await _store_with(
            store, name, vector_dimensions=VECTOR_DIM, similarity_metric=metric
        )
        partition = await _created(edged)
        records = [_make_record(vector=vector) for vector in _THRESHOLD_VECTORS]
        await partition.upsert(records=records)
        [ranked] = await partition.query(
            query_vectors=[_THRESHOLD_QUERY], limit=len(records)
        )
        edge = ranked.matches[2]
        better = math.inf if metric.higher_is_better else -math.inf

        [at_edge] = await partition.query(
            query_vectors=[_THRESHOLD_QUERY],
            limit=len(records),
            score_threshold=edge.score,
        )
        [past_edge] = await partition.query(
            query_vectors=[_THRESHOLD_QUERY],
            limit=len(records),
            score_threshold=math.nextafter(edge.score, better),
        )

        assert [match.record_uuid for match in at_edge.matches] == [
            match.record_uuid for match in ranked.matches[:3]
        ]
        assert [match.record_uuid for match in past_edge.matches] == [
            match.record_uuid for match in ranked.matches[:2]
        ]
        await edged.shutdown()


# ── Upsert behavior ──


class TestUpsertBehavior:
    @pytest.mark.asyncio
    async def test_upsert_replaces_vector_and_properties(self, partition):
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])
        record_uuid = uuid4()

        await partition.upsert(
            records=[
                _make_record(uuid=record_uuid, vector=v1, properties={"name": "alice"})
            ]
        )
        await partition.upsert(
            records=[
                _make_record(uuid=record_uuid, vector=v2, properties={"name": "bob"})
            ]
        )

        assert await _stored(partition) == {record_uuid: {"name": "bob"}}

        results = await partition.query(query_vectors=[v2], limit=1)
        assert results[0].matches[0].record_uuid == record_uuid
        assert results[0].matches[0].score == pytest.approx(1.0, abs=0.01)


# ── Concurrent async behavior ──


class TestConcurrentAsync:
    @pytest.mark.asyncio
    async def test_concurrent_upserts(self, partition):
        """Multiple concurrent upserts should not error and all records should be persisted."""
        all_uuids: list[UUID] = []

        async def upsert_batch(start: int) -> None:
            records = [
                _make_record(vector=_normalize([float(i), 1.0, 0.0]))
                for i in range(start, start + 10)
            ]
            all_uuids.extend(r.uuid for r in records)
            await partition.upsert(records=records)

        await asyncio.gather(
            upsert_batch(0),
            upsert_batch(10),
            upsert_batch(20),
        )

        # Verify all records were persisted (deterministic, not ANN-dependent).
        assert set(await _stored(partition)) == set(all_uuids)

    @pytest.mark.asyncio
    async def test_concurrent_upsert_and_query(self, partition):
        """Query during upsert should not error (eventual consistency)."""
        records = [
            _make_record(vector=_normalize([float(i), 1.0, 0.0])) for i in range(20)
        ]
        await partition.upsert(records=records)

        async def query_loop() -> None:
            for _ in range(5):
                await partition.query(
                    query_vectors=[_normalize([1.0, 1.0, 0.0])], limit=10
                )

        async def upsert_more() -> None:
            more_records = [
                _make_record(vector=_normalize([float(i), 0.0, 1.0]))
                for i in range(20, 30)
            ]
            await partition.upsert(records=more_records)

        await asyncio.gather(query_loop(), upsert_more())

    @pytest.mark.asyncio
    async def test_concurrent_first_get_partition_calls_share_one_search_engine(
        self, tmp_path
    ):
        db_path = tmp_path / "test.db"
        creator, creator_engine = await _fresh_store(db_path, tmp_path)
        partition_uuid = (await _created(creator))._partition_uuid
        await creator.shutdown()
        await creator_engine.dispose()

        # A restarted store, whose first get_partition calls load the saved index.
        store, engine = await _fresh_store(db_path, tmp_path)
        first, second = await asyncio.gather(
            store.get_partition(partition_uuid),
            store.get_partition(partition_uuid),
        )
        record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await first.upsert(records=[record])
        [result] = await second.query(query_vectors=[record.vector], limit=1)
        assert [match.record_uuid for match in result.matches] == [record.uuid]

        await store.shutdown()
        await engine.dispose()


# ── Engine access ──


class _GatedAfterRemoveEngine(VectorSearchEngine):
    """Delegates to a real engine; the next remove() parks after removing."""

    def __init__(self, inner: VectorSearchEngine) -> None:
        self.inner = inner
        self.gate: asyncio.Event | None = None
        self.gate_reached = asyncio.Event()

    async def add(self, vectors):
        await self.inner.add(vectors)

    async def remove(self, keys):
        await self.inner.remove(keys)
        if self.gate is not None:
            gate, self.gate = self.gate, None
            self.gate_reached.set()
            await gate.wait()

    async def search(self, vectors, *, limit, allowed_keys=None):
        return await self.inner.search(vectors, limit=limit, allowed_keys=allowed_keys)

    async def save(self, path):
        await self.inner.save(path)

    async def load(self, path):
        await self.inner.load(path)


class TestEngineAccess:
    """The store's lock around its search engine calls."""

    @pytest.mark.asyncio
    async def test_a_reader_never_sees_a_rewrite_half_done(self, tmp_path):
        """A rewrite removes the old vector and adds the new one as one step.

        The store holds the engine lock across both calls, so a query issued
        between them waits, and then finds the new vector.
        """
        db_path = tmp_path / "test.db"
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
        enable_sqlite_explicit_begin(engine)
        enable_sqlite_foreign_keys(engine)
        wrapped: list[_GatedAfterRemoveEngine] = []

        def factory(ndim, metric):
            gated = _GatedAfterRemoveEngine(_engine_factory(ndim, metric))
            wrapped.append(gated)
            return gated

        store = SQLiteVectorStore(_params(engine, vector_search_engine_factory=factory))
        await store.prepare()
        await store.startup()
        # The store built one engine at construction, to refuse what no
        # engine of the factory can serve; the partition's is the next.
        wrapped.clear()
        try:
            partition = await _created(store)
            (gated_engine,) = wrapped
            record_uuid = uuid4()
            await partition.upsert(
                records=[
                    _make_record(uuid=record_uuid, vector=_normalize([1.0, 0.0, 0.0]))
                ]
            )

            gate = asyncio.Event()
            gated_engine.gate = gate
            rewrite_task = asyncio.create_task(
                partition.upsert(
                    records=[
                        _make_record(
                            uuid=record_uuid, vector=_normalize([0.0, 1.0, 0.0])
                        )
                    ]
                )
            )
            await gated_engine.gate_reached.wait()

            # Issued while the old vector is gone and the new one not yet added.
            query_task = asyncio.create_task(
                partition.query(query_vectors=[_normalize([0.0, 1.0, 0.0])], limit=1)
            )

            gate.set()
            await rewrite_task
            [result] = await query_task
            assert [m.record_uuid for m in result.matches] == [record_uuid]
        finally:
            await store.shutdown()
            await engine.dispose()


# ── Cancellation ──


class TestCancellation:
    """A cancelled call keeps the engine lock until its engine work has finished.

    Engines do their work in a thread, which a cancellation of the awaiting
    task leaves running. The call holds the lock until that work ends, so no
    engine call that the lock excludes runs beside it, and then raises
    `CancelledError`. An `upsert` or a `delete` whose transaction is closed
    finishes its whole change to the engine, the wait for the lock included.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancellations", [1, 2])
    async def test_a_rewrite_cancelled_in_its_remove_still_adds(
        self, tmp_path, cancellations
    ):
        """The rewrite holds the lock through its remove and its add, then raises.

        A cancellation arriving while the rewrite already waits for its thread
        changes nothing. A query issued while the remove's thread is parked
        waits for both calls and finds the new version.
        """
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped
            record_uuid = uuid4()
            await partition.upsert(
                records=[
                    _make_record(uuid=record_uuid, vector=_normalize([1.0, 0.0, 0.0]))
                ]
            )

            parked_engine.park = "remove"
            rewrite_task = asyncio.create_task(
                partition.upsert(
                    records=[
                        _make_record(
                            uuid=record_uuid, vector=_normalize([0.0, 1.0, 0.0])
                        )
                    ]
                )
            )
            await parked_engine.parked.wait()
            for _ in range(cancellations):
                await _cancel_and_expect_the_lock_kept(
                    rewrite_task, store, partition._partition_uuid
                )
            query_task = asyncio.create_task(
                partition.query(query_vectors=[_normalize([0.0, 1.0, 0.0])], limit=1)
            )

            parked_engine.release.set()
            with pytest.raises(asyncio.CancelledError):
                await rewrite_task
            assert rewrite_task.cancelling() == cancellations
            [result] = await query_task
            assert [m.record_uuid for m in result.matches] == [record_uuid]
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_deadline_expiring_in_a_rewrite_raises_timeout_error_after_it(
        self, tmp_path
    ):
        """`asyncio.timeout` reads the cancellation as its own.

        The rewrite finishes its engine step, the deadline raises
        `TimeoutError`, and the task is left with no cancellation pending.
        """
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped
            record_uuid = uuid4()
            await partition.upsert(
                records=[
                    _make_record(uuid=record_uuid, vector=_normalize([1.0, 0.0, 0.0]))
                ]
            )

            parked_engine.park = "remove"
            deadlines: list[asyncio.Timeout] = []

            async def rewrite_under_deadline() -> None:
                async with asyncio.timeout(None) as deadline:
                    deadlines.append(deadline)
                    await partition.upsert(
                        records=[
                            _make_record(
                                uuid=record_uuid, vector=_normalize([0.0, 1.0, 0.0])
                            )
                        ]
                    )

            rewrite_task = asyncio.create_task(rewrite_under_deadline())
            await parked_engine.parked.wait()
            [deadline] = deadlines
            # A deadline already past expires at the loop's next turn.
            deadline.reschedule(asyncio.get_running_loop().time())
            await asyncio.sleep(0)
            assert deadline.expired()

            parked_engine.release.set()
            with pytest.raises(TimeoutError):
                await rewrite_task
            assert rewrite_task.cancelling() == 0
            [result] = await partition.query(
                query_vectors=[_normalize([0.0, 1.0, 0.0])], limit=1
            )
            assert [m.record_uuid for m in result.matches] == [record_uuid]
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_an_upsert_cancelled_waiting_for_the_engine_lock_still_applies(
        self, tmp_path, monkeypatch
    ):
        """An upsert cancelled while it waits for the engine lock still changes the engine.

        The upsert commits and waits for the engine lock behind a parked
        search. Cancelled there, it still applies once the search ends, and
        then raises.
        """
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped

            parked_engine.park = "search"
            query_task = asyncio.create_task(
                partition.query(query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1)
            )
            await parked_engine.parked.wait()
            writer_waits = _signal_write_waits(monkeypatch, partition._engine_lock)
            record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
            upsert_task = asyncio.create_task(partition.upsert(records=[record]))
            await writer_waits.wait()

            upsert_task.cancel()
            # A cancellation lands at the task's next turn, before this one resumes.
            await asyncio.sleep(0)
            assert not upsert_task.done(), "the upsert gave up its engine update"

            parked_engine.release.set()
            await query_task
            with pytest.raises(asyncio.CancelledError):
                await upsert_task
            assert await _present_uuids(partition, [record.uuid]) == [record.uuid]
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_delete_cancelled_waiting_for_the_engine_lock_still_applies(
        self, tmp_path, monkeypatch
    ):
        """A delete cancelled while it waits for the engine lock still changes the engine.

        The delete commits and waits for the engine lock behind a parked
        search. Cancelled there, it still removes the vector once the search
        ends, and then raises.
        """
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped
            deleted = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
            decoy = _make_record(vector=_normalize([1.0, 1.0, 0.0]))
            await partition.upsert(records=[deleted, decoy])

            parked_engine.park = "search"
            query_task = asyncio.create_task(
                partition.query(query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1)
            )
            await parked_engine.parked.wait()
            writer_waits = _signal_write_waits(monkeypatch, partition._engine_lock)
            delete_task = asyncio.create_task(
                partition.delete(record_uuids=[deleted.uuid])
            )
            await writer_waits.wait()

            delete_task.cancel()
            # A cancellation lands at the task's next turn, before this one resumes.
            await asyncio.sleep(0)
            assert not delete_task.done(), "the delete gave up its engine update"

            parked_engine.release.set()
            await query_task
            with pytest.raises(asyncio.CancelledError):
                await delete_task
            # The deleted vector scores 1.0 here, so if it is still in the
            # engine it takes the only slot and resolves to nothing.
            [result] = await partition.query(
                query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1
            )
            assert [m.record_uuid for m in result.matches] == [decoy.uuid]
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_query_cancelled_in_its_search_holds_the_lock(self, tmp_path):
        """The search keeps the read side until its thread ends; the query raises."""
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped
            record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
            await partition.upsert(records=[record])

            parked_engine.park = "search"
            query_task = asyncio.create_task(
                partition.query(query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1)
            )
            await parked_engine.parked.wait()
            await _cancel_and_expect_the_lock_kept(
                query_task, store, partition._partition_uuid
            )

            parked_engine.release.set()
            with pytest.raises(asyncio.CancelledError):
                await query_task
            assert await _present_uuids(partition, [record.uuid]) == [record.uuid]
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_delete_cancelled_in_its_remove_still_removes(self, tmp_path):
        """The delete keeps the lock until its remove's thread ends, then raises."""
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped
            deleted = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
            decoy = _make_record(vector=_normalize([1.0, 1.0, 0.0]))
            await partition.upsert(records=[deleted, decoy])

            parked_engine.park = "remove"
            delete_task = asyncio.create_task(
                partition.delete(record_uuids=[deleted.uuid])
            )
            await parked_engine.parked.wait()
            await _cancel_and_expect_the_lock_kept(
                delete_task, store, partition._partition_uuid
            )

            parked_engine.release.set()
            with pytest.raises(asyncio.CancelledError):
                await delete_task
            # The deleted vector scores 1.0 here, so if it is still in the
            # engine it takes the only slot and resolves to nothing.
            [result] = await partition.query(
                query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1
            )
            assert [m.record_uuid for m in result.matches] == [decoy.uuid]
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_shutdown_cancelled_in_its_save_finishes_it_and_skips_the_trim(
        self, tmp_path
    ):
        """The save keeps the lock until the index is written, then raises.

        The index is published, and the trim that follows the save never runs.
        """
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped
            await partition.upsert(
                records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
            )

            parked_engine.park = "save"
            shutdown_task = asyncio.create_task(store.shutdown())
            await parked_engine.parked.wait()
            await _cancel_and_expect_the_lock_kept(
                shutdown_task, store, partition._partition_uuid
            )

            parked_engine.release.set()
            with pytest.raises(asyncio.CancelledError):
                await shutdown_task
            index_path = store._index_path(partition._partition_uuid)
            assert index_path is not None
            assert index_path.exists()
            assert await _pending_operation_count(engine) == 1
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_an_open_cancelled_in_its_load_holds_the_lock(self, tmp_path):
        """The load keeps the lock until its thread ends, then the open raises.

        The engine it loaded is not kept, and the next open loads another.
        """
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition1 = await _created(store1)
        record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition1.upsert(records=[record])
        await store1.shutdown()
        await engine1.dispose()

        factory, parked_engine = _first_engine_parks("load")
        engine2 = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
        enable_sqlite_explicit_begin(engine2)
        enable_sqlite_foreign_keys(engine2)
        store2 = SQLiteVectorStore(
            _params(
                engine2,
                vector_search_engine_factory=factory,
                index_directory=str(tmp_path / "indexes"),
            )
        )
        await store2.startup()
        try:
            open_task = asyncio.create_task(
                store2.get_partition(partition1._partition_uuid)
            )
            await parked_engine.parked.wait()
            await _cancel_and_expect_the_lock_kept(
                open_task, store2, partition1._partition_uuid
            )

            parked_engine.release.set()
            with pytest.raises(asyncio.CancelledError):
                await open_task
            partition2 = await store2.get_partition(partition1._partition_uuid)
            assert isinstance(partition2, SQLiteVectorStorePartition)
            assert partition2._search_engine is not parked_engine
            assert await _present_uuids(partition2, [record.uuid]) == [record.uuid]
        finally:
            parked_engine.release.set()
            await store2.shutdown()
            await engine2.dispose()

    @pytest.mark.asyncio
    async def test_a_startup_cancelled_in_its_replay_holds_the_lock(self, tmp_path):
        """The replay keeps the lock until its thread ends, then startup raises.

        Startup run again replays the log once more, and the record is found.
        """
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition1 = await _created(store1)
        record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition1.upsert(records=[record])
        # Crash, leaving the upsert in the log.
        await engine1.dispose()

        factory, parked_engine = _first_engine_parks("remove")
        engine2 = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
        enable_sqlite_explicit_begin(engine2)
        enable_sqlite_foreign_keys(engine2)
        store2 = SQLiteVectorStore(
            _params(
                engine2,
                vector_search_engine_factory=factory,
                index_directory=str(tmp_path / "indexes"),
            )
        )
        try:
            startup_task = asyncio.create_task(store2.startup())
            await parked_engine.parked.wait()
            await _cancel_and_expect_the_lock_kept(
                startup_task, store2, partition1._partition_uuid
            )

            parked_engine.release.set()
            with pytest.raises(asyncio.CancelledError):
                await startup_task

            await store2.startup()
            partition2 = await store2.get_partition(partition1._partition_uuid)
            assert await _present_uuids(partition2, [record.uuid]) == [record.uuid]
            await store2.shutdown()
        finally:
            parked_engine.release.set()
            await engine2.dispose()

    @pytest.mark.asyncio
    async def test_a_failure_after_a_cancellation_is_logged_and_not_raised(
        self, tmp_path, monkeypatch, caplog
    ):
        """The caller raises its cancellation; the failure goes to the log."""
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _ThreadParkedEngine
        )
        try:
            partition = await _created(store)
            (parked_engine,) = wrapped

            async def fail_search(vectors, *, limit, allowed_keys=None):
                raise OSError("the search failed")

            monkeypatch.setattr(parked_engine.inner, "search", fail_search)
            parked_engine.park = "search"
            query_task = asyncio.create_task(
                partition.query(query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1)
            )
            await parked_engine.parked.wait()
            query_task.cancel()
            # A cancellation lands at the task's next turn, before this one resumes.
            await asyncio.sleep(0)

            parked_engine.release.set()
            with caplog.at_level(logging.ERROR), pytest.raises(asyncio.CancelledError):
                await query_task
            [failure_log] = caplog.records
            assert failure_log.exc_info is not None
            assert isinstance(failure_log.exc_info[1], OSError)
        finally:
            for wrapped_engine in wrapped:
                wrapped_engine.release.set()
            await store.shutdown()
            await engine.dispose()


async def _cancel_and_expect_the_lock_kept(task, store, partition_uuid) -> None:
    """Cancel `task` while an engine thread works for it, and check what holds.

    The thread is still inside the operation, so the task must still be
    waiting for it, and the partition's engine lock must still be held.
    """
    task.cancel()
    # A cancellation lands at the task's next turn, before this one resumes.
    await asyncio.sleep(0)
    assert not task.done(), "the call ended while its thread ran"
    assert await _engine_lock_is_held(store, partition_uuid), (
        "the engine lock was released while its thread ran"
    )


async def _engine_lock_is_held(store, partition_uuid) -> bool:
    """Whether the write side of a partition's engine lock cannot be taken now.

    A probe gets one turn of the loop to take it: a free lock is taken and
    released within that turn, and a held one leaves the probe waiting, which
    is then cancelled. Nothing else may be waiting for the lock.
    """
    lock = store._engine_lock_for(partition_uuid)

    async def take_and_release() -> None:
        async with lock.write_lock():
            pass

    probe = asyncio.create_task(take_and_release())
    await asyncio.sleep(0)
    if probe.done():
        return False
    probe.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await probe
    return True


def _signal_write_waits(monkeypatch, lock) -> asyncio.Event:
    """An event set when a writer asks for the write side of `lock`.

    While the lock is held, the writer parks in the turn it asks, so a task
    the event wakes finds it waiting for the lock.
    """
    waiting = asyncio.Event()
    acquire_write = lock.acquire_write

    async def signaling_acquire_write() -> None:
        waiting.set()
        await acquire_write()

    monkeypatch.setattr(lock, "acquire_write", signaling_acquire_write)
    return waiting


def _first_engine_parks(operation: str):
    """An engine factory whose first partition's engine parks `operation`, and that engine.

    The store builds one engine at construction, to refuse what no engine of
    the factory can serve; it runs free, as do engines made after the parked
    one.
    """
    parked_engine = _ThreadParkedEngine(
        _engine_factory(VECTOR_DIM, SimilarityMetric.COSINE), park=operation
    )
    queued: list[_ThreadParkedEngine | None] = [parked_engine, None]

    def factory(ndim, metric):
        engine = queued.pop() if queued else None
        return engine if engine is not None else _engine_factory(ndim, metric)

    return factory, parked_engine


class _ThreadParkedEngine(VectorSearchEngine):
    """Delegates to a real engine; the next call named by `park` parks in a thread.

    That call first runs a step in a worker thread, as the real engines' calls
    do, which sets `parked` and blocks on `release`, a `threading.Event`, before
    the call delegates. A test can then cancel the caller while the thread is
    inside the operation. Each test sets `release` before it ends: a thread
    left blocked holds an executor worker for good.
    """

    def __init__(self, inner: VectorSearchEngine, park: str | None = None) -> None:
        self.inner = inner
        self.park = park
        self.parked = asyncio.Event()
        self.release = threading.Event()

    async def add(self, vectors):
        await self._maybe_park("add")
        await self.inner.add(vectors)

    async def remove(self, keys):
        await self._maybe_park("remove")
        await self.inner.remove(keys)

    async def search(self, vectors, *, limit, allowed_keys=None):
        await self._maybe_park("search")
        return await self.inner.search(vectors, limit=limit, allowed_keys=allowed_keys)

    async def save(self, path):
        await self._maybe_park("save")
        await self.inner.save(path)

    async def load(self, path):
        await self._maybe_park("load")
        await self.inner.load(path)

    async def _maybe_park(self, operation: str) -> None:
        if self.park != operation:
            return
        self.park = None
        loop = asyncio.get_running_loop()

        def wait_for_release() -> None:
            loop.call_soon_threadsafe(self.parked.set)
            self.release.wait()

        await asyncio.to_thread(wait_for_release)


# ── row_id reuse (issue #1468) ──


async def _row_id_of(partition, record_uuid) -> int:
    async with partition._create_session() as session:
        return (
            await session.execute(
                select(partition._records_table.c.row_id).where(
                    partition._records_table.c.uuid == record_uuid
                )
            )
        ).scalar_one()


async def _all_row_ids(partition) -> set[int]:
    async with partition._create_session() as session:
        rows = (await session.execute(select(partition._records_table.c.row_id))).all()
    return {row.row_id for row in rows}


async def _committed_name_is(partition, record_uuid, name: str) -> bool:
    """Whether SQLite currently holds `name` as the record's `name` property."""
    async with partition._create_session() as session:
        committed = (
            await session.execute(
                select(partition._records_table.c[property_column_name("name")]).where(
                    partition._records_table.c.uuid == record_uuid
                )
            )
        ).scalar_one_or_none()
    return committed == name


class TestRowIdReuse:
    """Regression tests for row_id reuse (issue #1468).

    Without AUTOINCREMENT, SQLite assigns max(row_id) + 1, so a deleted record's
    id can go to the next insert. The read path resolves scored keys to rows
    without a lock, so these tests pin the id policy itself.
    """

    @pytest.mark.asyncio
    async def test_row_ids_are_never_reused(self, partition):
        """A new record must not be assigned a previously deleted row_id."""
        record_a = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition.upsert(records=[record_a])
        row_id_a = await _row_id_of(partition, record_a.uuid)

        await partition.delete(record_uuids=[record_a.uuid])

        record_b = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
        await partition.upsert(records=[record_b])
        row_id_b = await _row_id_of(partition, record_b.uuid)

        assert row_id_b != row_id_a

    @pytest.mark.asyncio
    async def test_a_query_cannot_return_a_record_it_never_scored(
        self, partition, monkeypatch
    ):
        """A key the engine scored must never resolve to a later record.

        Writes run freely between scoring and row lookup, so a reused row_id
        would return a never-scored record with another's score: here, a
        record orthogonal to the query as a perfect hit. With ids never reused
        the stale key matches no row and is dropped.
        """
        scored = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition.upsert(records=[scored])

        # The query parks holding the scored key, after the engine search and
        # before the row lookup: the highest row_id, and so the one a reused
        # id would hand out next.
        gate = asyncio.Event()
        gate_reached = asyncio.Event()
        build_matches = partition._build_matches

        async def parked_build_matches(*args, **kwargs):
            gate_reached.set()
            await gate.wait()
            return await build_matches(*args, **kwargs)

        monkeypatch.setattr(partition, "_build_matches", parked_build_matches)
        query_task = asyncio.create_task(
            partition.query(query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1)
        )
        await gate_reached.wait()

        await partition.delete(record_uuids=[scored.uuid])
        successor = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
        await partition.upsert(records=[successor])

        gate.set()
        results = await query_task

        assert [match.record_uuid for match in results[0].matches] == [], (
            "a record the engine never scored was returned"
        )


class _GatedKeyFilter:
    """Wraps a query's key filter; the first check parks until `gate` is set.

    The check runs on the engine's worker thread, inside the search, so
    parking it holds the query between scoring and filtering while the event
    loop runs a rewrite.
    """

    def __init__(self, inner, loop: asyncio.AbstractEventLoop) -> None:
        self.inner = inner
        self.gate = threading.Event()
        self.gate_reached = asyncio.Event()
        self._loop = loop
        self._parked = False

    def __contains__(self, key: object) -> bool:
        if not self._parked:
            self._parked = True
            self._loop.call_soon_threadsafe(self.gate_reached.set)
            self.gate.wait()
        return key in self.inner


class TestVersionedKeys:
    """A key names one version of a record.

    Every `upsert` gives the record a new row id, so the score the engine computed under a
    key, the filter verdict for that key, and the uuid it resolves to belong to
    one version. A rewrite retires the old key.
    """

    @pytest.mark.asyncio
    async def test_a_rewrite_moves_the_record_to_a_new_row_id(self, partition):
        record_uuid = uuid4()
        await partition.upsert(
            records=[_make_record(uuid=record_uuid, vector=_normalize([1.0, 0.0, 0.0]))]
        )
        first_row_id = await _row_id_of(partition, record_uuid)

        await partition.upsert(
            records=[_make_record(uuid=record_uuid, vector=_normalize([0.0, 1.0, 0.0]))]
        )

        assert await _row_id_of(partition, record_uuid) != first_row_id
        assert first_row_id not in await _all_row_ids(partition)

    @pytest.mark.asyncio
    async def test_a_query_cannot_pair_a_score_with_a_later_version(
        self, partition, monkeypatch
    ):
        """Version 1 fails the filter and scores high; version 2 passes, low.

        The query scores version 1 and parks before the filter check, and
        version 2 commits in that gap. The check must not admit version 1's
        score on version 2's properties: the record is absent, or it comes
        back with version 2's score.
        """
        record_uuid = uuid4()
        query_vector = _normalize([1.0, 0.0, 0.0])
        await partition.upsert(
            records=[
                _make_record(
                    uuid=record_uuid, vector=query_vector, properties={"name": "alice"}
                )
            ]
        )

        loop = asyncio.get_running_loop()
        gated: list[_GatedKeyFilter] = []
        key_filter_built = asyncio.Event()
        build_key_filter = partition._build_key_filter

        def build_gated_key_filter(property_filter):
            key_filter = build_key_filter(property_filter)
            if gated:
                # Only the first query is held; the one at the end runs free.
                return key_filter
            gated.append(_GatedKeyFilter(key_filter, loop))
            key_filter_built.set()
            return gated[0]

        monkeypatch.setattr(partition, "_build_key_filter", build_gated_key_filter)
        query_task = asyncio.create_task(
            partition.query(
                query_vectors=[query_vector],
                limit=1,
                property_filter=Comparison(field="name", op="=", value="bob"),
            )
        )
        try:
            await key_filter_built.wait()
            await gated[0].gate_reached.wait()

            # Version 2 commits while the check is parked. Its engine apply
            # waits for the search to finish, which is fine, because the
            # check reads SQLite.
            rewrite_task = asyncio.create_task(
                partition.upsert(
                    records=[
                        _make_record(
                            uuid=record_uuid,
                            vector=_normalize([0.0, 1.0, 0.0]),
                            properties={"name": "bob"},
                        )
                    ]
                )
            )
            await _wait_for(lambda: _committed_name_is(partition, record_uuid, "bob"))
        finally:
            for key_filter in gated:
                key_filter.gate.set()

        results = await query_task
        await rewrite_task
        for match in results[0].matches:
            assert match.record_uuid == record_uuid
            assert match.score < 0.5, "version 1's score was returned for version 2"

        # Once the rewrite has fully applied, version 2 is what a query finds.
        [settled] = await partition.query(
            query_vectors=[query_vector],
            limit=1,
            property_filter=Comparison(field="name", op="=", value="bob"),
        )
        assert [m.record_uuid for m in settled.matches] == [record_uuid]
        assert settled.matches[0].score < 0.5


# ── Crash recovery & pending operations ──


async def _fresh_store(db_path, tmp_path, *, save_threshold=1000):
    """Create a new SQLiteVectorStore against the same DB file."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    enable_sqlite_explicit_begin(engine)
    enable_sqlite_foreign_keys(engine)
    params = _params(
        engine,
        index_directory=str(tmp_path / "indexes"),
        save_threshold=save_threshold,
    )
    store = SQLiteVectorStore(params)
    await store.prepare()
    await store.startup()
    return store, engine


async def _pending_operation_count(engine) -> int:
    """Count all rows in the pending operations table."""
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        return (
            await session.execute(
                select(func.count()).select_from(pending_operation_table)
            )
        ).scalar_one()


async def _set_all_pending_operations_unapplied(engine) -> None:
    """Mark all pending operations as unapplied (simulates crash before engine apply)."""
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session, session.begin():
        await session.execute(update(pending_operation_table).values(applied=False))


async def _unapplied_operation_counts(engine) -> dict[str, int]:
    """Count unapplied pending operations by the vector store they belong to."""
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(pending_operation_table.c.vector_store_name, func.count())
                .where(pending_operation_table.c.applied.is_(False))
                .group_by(pending_operation_table.c.vector_store_name)
            )
        ).all()
    return {row[0]: row[1] for row in rows}


class TestPendingLogStates:
    """What the pending operations log holds, and what a restart does with it."""

    @pytest.mark.asyncio
    async def test_replay_refuses_an_undecodable_vector(self, tmp_path):
        """A blob that is not a float32 vector is damage, not a shorter vector."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition = await _created(store1)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )

        session_factory = async_sessionmaker(engine1, expire_on_commit=False)
        async with session_factory() as session, session.begin():
            await session.execute(
                update(pending_operation_table).values(vector=b"\x01\x02\x03")
            )
        await engine1.dispose()

        with pytest.raises(PendingOperationCorruptError, match="cannot be decoded"):
            await _fresh_store(db_path, tmp_path)

    @pytest.mark.asyncio
    async def test_replay_refuses_a_vector_with_the_wrong_dimensions(self, tmp_path):
        """Whole 32-bit floats, but not as many as the store's dimensions."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition = await _created(store1)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )

        session_factory = async_sessionmaker(engine1, expire_on_commit=False)
        async with session_factory() as session, session.begin():
            await session.execute(
                update(pending_operation_table).values(
                    vector=np.zeros(VECTOR_DIM - 1, dtype=np.float32).tobytes()
                )
            )
        await engine1.dispose()

        with pytest.raises(PendingOperationCorruptError, match="dimension"):
            await _fresh_store(db_path, tmp_path)

    @pytest.mark.asyncio
    async def test_a_rewritten_uuid_replays_its_last_write(self, tmp_path):
        """After two upserts of one UUID, replay restores the second vector."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition = await _created(store1)
        first = _normalize([1.0, 0.0, 0.0])
        second = _normalize([0.0, 1.0, 0.0])
        record_uuid = uuid4()
        await partition.upsert(records=[_make_record(uuid=record_uuid, vector=first)])
        await partition.upsert(records=[_make_record(uuid=record_uuid, vector=second)])

        # Crash: dispose without shutting down, so nothing is saved or trimmed.
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)

        results = await partition_2.query(query_vectors=[second], limit=1)
        assert results[0].matches[0].record_uuid == record_uuid
        assert results[0].matches[0].score == pytest.approx(1.0, abs=0.01)

        # A query for the first vector returns the record once.
        stale = await partition_2.query(query_vectors=[first], limit=5)
        assert [m.record_uuid for m in stale[0].matches] == [record_uuid]

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_replaying_a_rewrite_the_saved_index_holds_is_harmless(
        self, tmp_path
    ):
        """Replay over an index that already holds the operations changes nothing.

        A rewrite whose engine step ran but whose log rows stayed unapplied, as
        when the write marking them fails, is published by the next save and
        kept in the log. Startup replays it, and the record is found once, at
        its new version.
        """
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition = await _created(store1)
        first = _normalize([1.0, 0.0, 0.0])
        second = _normalize([0.0, 1.0, 0.0])
        record_uuid = uuid4()
        await partition.upsert(records=[_make_record(uuid=record_uuid, vector=first)])
        await partition.upsert(records=[_make_record(uuid=record_uuid, vector=second)])
        await _set_all_pending_operations_unapplied(engine1)
        await store1.shutdown()
        # The delete of the old row id and the upsert of the new one.
        assert await _pending_operation_count(engine1) == 2
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)
        results = await partition_2.query(query_vectors=[second], limit=5)
        assert [m.record_uuid for m in results[0].matches] == [record_uuid]
        assert results[0].matches[0].score == pytest.approx(1.0, abs=0.01)

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_an_upsert_then_delete_of_one_uuid_stays_deleted(self, tmp_path):
        """A delete staged over an untrimmed upsert wins the replay."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition = await _created(store1)
        vector = _normalize([1.0, 0.0, 0.0])
        record = _make_record(vector=vector)
        await partition.upsert(records=[record])
        await partition.delete(record_uuids=[record.uuid])
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)
        results = await partition_2.query(query_vectors=[vector], limit=5)
        assert results[0].matches == []

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_a_failed_index_save_leaves_the_write_replayable(
        self, tmp_path, monkeypatch
    ):
        """A save that fails must not take the write with it.

        The log is trimmed only after the save returns.
        """
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path, save_threshold=1)
        partition = await _created(store1)
        vector = _normalize([1.0, 0.0, 0.0])
        record = _make_record(vector=vector)

        search_engine = partition._search_engine

        async def failing_save(path: Path) -> None:
            raise OSError("no space left on device")

        with monkeypatch.context() as patch:
            patch.setattr(search_engine, "save", failing_save)
            with pytest.raises(OSError, match="no space"):
                await partition.upsert(records=[record])

        assert await _pending_operation_count(engine1) == 1
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)
        results = await partition_2.query(query_vectors=[vector], limit=1)
        assert results[0].matches[0].record_uuid == record.uuid

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_save_threshold_counts_log_rows(self, tmp_path):
        """The save threshold counts rows of the log, not calls.

        An upsert of a record that is already stored logs a delete of the old
        key and an upsert of the new one. The delete takes the place of the old
        key's upsert if that is still in the log.
        """
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path, save_threshold=3)
        partition = await _created(store)
        record_uuid = uuid4()
        for i in range(6):
            await partition.upsert(
                records=[
                    _make_record(
                        uuid=record_uuid, vector=_normalize([1.0, float(i) + 1.0, 0.0])
                    )
                ]
            )

        # Upserts 3 and 5 reach the threshold of three and trim the log,
        # leaving the two rows of upsert 6.
        assert await _pending_operation_count(engine) == 2

        # Three distinct records reach it again.
        await partition.upsert(
            records=[
                _make_record(vector=_normalize([1.0, 0.0, 0.0])),
                _make_record(vector=_normalize([0.0, 1.0, 0.0])),
                _make_record(vector=_normalize([0.0, 0.0, 1.0])),
            ]
        )
        assert await _pending_operation_count(engine) == 0

        await store.shutdown()
        await engine.dispose()


class TestBatchEdges:
    """Batches that repeat a UUID, and records with equal scores."""

    @pytest.mark.asyncio
    async def test_upsert_batch_with_a_repeated_uuid_keeps_the_last(self, partition):
        record_uuid = uuid4()
        v1 = _normalize([1.0, 0.0, 0.0])
        v2 = _normalize([0.0, 1.0, 0.0])
        await partition.upsert(
            records=[
                _make_record(uuid=record_uuid, vector=v1, properties={"name": "first"}),
                _make_record(uuid=record_uuid, vector=v2, properties={"name": "last"}),
            ]
        )

        [named_last] = await partition.query(
            query_vectors=[v2],
            limit=5,
            property_filter=Comparison(field="name", op="=", value="last"),
        )
        assert [m.record_uuid for m in named_last.matches] == [record_uuid]

        results = await partition.query(query_vectors=[v2], limit=5)
        assert [m.record_uuid for m in results[0].matches] == [record_uuid]

    @pytest.mark.asyncio
    async def test_delete_tolerates_a_repeated_uuid(self, partition):
        record = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition.upsert(records=[record])

        await partition.delete(record_uuids=[record.uuid, record.uuid])

        assert await _present_uuids(partition, [record.uuid]) == []

    @pytest.mark.asyncio
    async def test_tied_scores_return_distinct_records(self, partition):
        """Identical vectors must not collapse into one match or duplicate one."""
        vector = _normalize([1.0, 0.0, 0.0])
        records = [_make_record(vector=vector) for _ in range(3)]
        await partition.upsert(records=records)

        results = await partition.query(query_vectors=[vector], limit=3)
        matched = [m.record_uuid for m in results[0].matches]
        assert len(matched) == 3
        assert set(matched) == {record.uuid for record in records}


class TestOneLockPerPartition:
    """The lock belongs to the store, not to a handle.

    A handle is constructed per `get_partition` call, so a per-handle lock
    would serialize nothing across handles.
    """

    @pytest.mark.asyncio
    async def test_two_handles_on_one_partition_are_serialized(self, tmp_path):
        """The same-uuid interleaving as one handle, across two handles.

        An upsert on one handle is parked before its engine change, and a
        delete of the same record starts on another handle. The delete must
        wait. If it ran, the upsert would then add a vector for a deleted
        record.
        """
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path)
        try:
            writer, gated_lock = await _created_with_gated_lock(store)
            deleter = await store.get_partition(writer._partition_uuid)
            assert deleter is not writer

            decoy = _make_record(vector=_normalize([1.0, 1.0, 0.0]))
            racer = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
            await writer.upsert(records=[decoy, racer])

            gate = asyncio.Event()
            gated_lock.park_before_write(gate)
            upsert_task = asyncio.create_task(
                writer.upsert(
                    records=[
                        _make_record(
                            uuid=racer.uuid, vector=_normalize([1.0, 0.0, 0.0])
                        )
                    ]
                )
            )
            await gated_lock.gate_reached.wait()

            # A task, not an await: with per-handle locks this runs to
            # completion inside the window; with the store's lock it waits.
            delete_task = asyncio.create_task(deleter.delete(record_uuids=[racer.uuid]))
            await _wait_for(lambda: _a_delete_has_been_applied(engine))

            gate.set()
            await asyncio.gather(upsert_task, delete_task)

            # The racer's vector scores 1.0 here, so if it is still in the
            # engine it takes the only slot and resolves to nothing.
            results = await writer.query(
                query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1
            )
            assert [match.record_uuid for match in results[0].matches] == [
                decoy.uuid
            ], "a vector belonging to no record is still in the engine"
        finally:
            await store.shutdown()
            await engine.dispose()


class TestConcurrentWrites:
    """Concurrent operations on different records all take effect."""

    @pytest.mark.asyncio
    async def test_concurrent_upsert_and_delete_of_disjoint_sets(self, partition):
        """Deleting one set while upserting another loses neither."""
        kept = [
            _make_record(vector=_normalize([1.0, float(i) + 1.0, 0.0]))
            for i in range(5)
        ]
        doomed = [
            _make_record(vector=_normalize([0.0, 1.0, float(i) + 1.0]))
            for i in range(5)
        ]
        await partition.upsert(records=doomed)

        await asyncio.gather(
            partition.upsert(records=kept),
            partition.delete(record_uuids=[record.uuid for record in doomed]),
        )

        candidates = [record.uuid for record in kept + doomed]
        surviving = set(await _present_uuids(partition, candidates))
        assert surviving == {record.uuid for record in kept}

    @pytest.mark.asyncio
    async def test_writes_racing_a_checkpoint_are_not_lost(self, tmp_path):
        """Concurrent upserts, each followed by a save, are all found after a restart."""
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path, save_threshold=1)
        partition = await _created(store)
        records = [
            _make_record(vector=_normalize([1.0, float(i) + 1.0, float(i)]))
            for i in range(20)
        ]
        await asyncio.gather(
            *(partition.upsert(records=[record]) for record in records)
        )

        await store.shutdown()
        await engine.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)
        found = set(
            await _present_uuids(partition_2, [record.uuid for record in records])
        )
        assert found == {record.uuid for record in records}

        await store2.shutdown()
        await engine2.dispose()


class TestCrashRecovery:
    """Tests for pending operations replay on startup."""

    @pytest.mark.asyncio
    async def test_replay_refuses_an_upsert_with_no_vector(self, tmp_path):
        """A damaged log row fails the restart instead of vanishing.

        Until the next index save the log holds the only copy of the vector,
        so a skipped row is a record no search can find.
        """
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition = await _created(store1)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )

        session_factory = async_sessionmaker(engine1, expire_on_commit=False)
        async with session_factory() as session, session.begin():
            await session.execute(update(pending_operation_table).values(vector=None))
        await engine1.dispose()

        with pytest.raises(PendingOperationCorruptError, match="no vector"):
            await _fresh_store(db_path, tmp_path)

    @pytest.mark.asyncio
    async def test_replay_refuses_an_unknown_operation_type(self, tmp_path):
        """An operation_type replay does not understand fails the restart."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition = await _created(store1)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )

        session_factory = async_sessionmaker(engine1, expire_on_commit=False)
        async with session_factory() as session, session.begin():
            await session.execute(
                update(pending_operation_table).values(operation_type="rewrite")
            )
        await engine1.dispose()

        with pytest.raises(
            PendingOperationCorruptError, match="unknown operation_type"
        ):
            await _fresh_store(db_path, tmp_path)

    @pytest.mark.asyncio
    async def test_replay_upserts_after_crash(self, tmp_path):
        """Records upserted before crash are queryable after restart."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)

        partition = await _created(store1)
        records = [
            _make_record(vector=_normalize([1.0, 0.0, 0.0])),
            _make_record(vector=_normalize([0.0, 1.0, 0.0])),
        ]
        await partition.upsert(records=records)

        # Simulate crash: dispose without shutdown (pending ops remain).
        await engine1.dispose()

        # Restart with fresh in-memory engines.
        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)

        results = await partition_2.query(
            query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=10
        )
        assert len(results[0].matches) == 2

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_replay_unapplied_upserts(self, tmp_path):
        """Unapplied pending upserts (crash before engine apply) are replayed."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)

        partition = await _created(store1)
        records = [
            _make_record(vector=_normalize([1.0, 0.0, 0.0])),
            _make_record(vector=_normalize([0.0, 1.0, 0.0])),
        ]
        await partition.upsert(records=records)

        # Simulate crash between SQLite commit and engine apply:
        # mark all pending ops as unapplied.
        await _set_all_pending_operations_unapplied(engine1)
        await engine1.dispose()

        # Restart: replay should re-apply unapplied ops to the engine.
        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)

        results = await partition_2.query(
            query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=10
        )
        assert len(results[0].matches) == 2

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_replay_applies_only_its_own_stores_operations(self, tmp_path):
        """A store's startup replays its own partitions' operations, not another store's."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        other = await _store_with(store1, "other_store")
        for vector_store in (store1, other):
            partition = await _created(vector_store)
            await partition.upsert(
                records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
            )

        await _set_all_pending_operations_unapplied(engine1)
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        assert await _unapplied_operation_counts(engine2) == {"other_store": 1}

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_replay_deletes_after_crash(self, tmp_path):
        """Pending delete operations are replayed on restart."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)

        partition = await _created(store1)
        r1 = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        r2 = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
        await partition.upsert(records=[r1, r2])
        await partition.delete(record_uuids=[r1.uuid])

        # Simulate crash.
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)

        results = await partition_2.query(
            query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=10
        )
        assert len(results[0].matches) == 1

        assert r1.uuid not in await _stored(partition_2)

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_replay_mixed_upserts_and_deletes(self, tmp_path):
        """Mixed upsert and delete pending ops are replayed correctly."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)

        partition = await _created(store1)
        r1 = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        r2 = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
        r3 = _make_record(vector=_normalize([0.0, 0.0, 1.0]))
        await partition.upsert(records=[r1, r2, r3])
        await partition.delete(record_uuids=[r2.uuid])

        # Simulate crash.
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)

        results = await partition_2.query(
            query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=10
        )
        assert len(results[0].matches) == 2

        assert set(await _stored(partition_2)) == {r1.uuid, r3.uuid}

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_save_threshold_clears_applied_ops(self, tmp_path):
        """Applied pending ops are deleted after save threshold is reached."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path, save_threshold=2)

        partition = await _created(store1)

        # Upsert 1 record: below threshold, pending op should remain.
        r1 = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition.upsert(records=[r1])
        assert await _pending_operation_count(engine1) == 1

        # Upsert 1 more: reaches threshold of 2, should trigger save + cleanup.
        r2 = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
        await partition.upsert(records=[r2])
        assert await _pending_operation_count(engine1) == 0

        await store1.shutdown()
        await engine1.dispose()

    @pytest.mark.asyncio
    async def test_cascade_deletes_pending_ops(self, tmp_path):
        """Dropping a partition cascades to its pending operations."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)

        partition = await _created(store1)
        records = [
            _make_record(vector=_normalize([1.0, 0.0, 0.0])),
            _make_record(vector=_normalize([0.0, 1.0, 0.0])),
        ]
        await partition.upsert(records=records)
        assert await _pending_operation_count(engine1) == 2

        await _purge_and_drop(store1, partition._partition_uuid)
        assert await _pending_operation_count(engine1) == 0

        await store1.shutdown()
        await engine1.dispose()

    @pytest.mark.asyncio
    async def test_require_started(self, tmp_path):
        """Store methods raise RuntimeError before startup."""
        db_path = tmp_path / "test.db"
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
        enable_sqlite_explicit_begin(engine)
        enable_sqlite_foreign_keys(engine)
        store = SQLiteVectorStore(_params(engine))

        with pytest.raises(RuntimeError, match="startup"):
            await store.create_partition(uuid4())

        with pytest.raises(RuntimeError, match="startup"):
            await store.get_partition(uuid4())

        with pytest.raises(RuntimeError, match="startup"):
            await store.drop_partition(uuid4())

        await engine.dispose()


# ── Concurrent write ordering (issue #1468) ──


class _GatedRemoveEngine(VectorSearchEngine):
    """Delegates to a real engine; the next remove() waits on `gate` first.

    delete() already suspends at its engine remove(), after the SQL commit;
    the gate widens that window so the interleaving is deterministic.
    """

    def __init__(self, inner: VectorSearchEngine) -> None:
        self.inner = inner
        self.gate: asyncio.Event | None = None
        self.gate_reached = asyncio.Event()

    async def add(self, vectors):
        await self.inner.add(vectors)

    async def remove(self, keys):
        if self.gate is not None:
            gate, self.gate = self.gate, None
            self.gate_reached.set()
            await gate.wait()
        await self.inner.remove(keys)

    async def search(self, vectors, *, limit, allowed_keys=None):
        return await self.inner.search(vectors, limit=limit, allowed_keys=allowed_keys)

    async def save(self, path):
        await self.inner.save(path)

    async def load(self, path):
        await self.inner.load(path)


class _GatedSaveEngine(VectorSearchEngine):
    """Delegates to a real engine; the first save after `gate` is set parks once it has written.

    A save writes the index under the engine lock, then releases the lock and
    trims the log. That first save arms `lock` to park once released, widening
    the window in which another operation can be applied to the engine: too
    late for the file, early enough for the trim to delete its log row.

    Later saves park before writing and fail once `blocked_save_release` is
    set, so a test can reach its crash without a save publishing what it is
    trying to observe.
    """

    def __init__(self, inner: VectorSearchEngine) -> None:
        self.inner = inner
        self.lock: _GatedEngineLock | None = None
        self.gate: asyncio.Event | None = None
        self.saves_blocked = False
        self.blocked_save_reached = asyncio.Event()
        self.blocked_save_release = asyncio.Event()

    async def add(self, vectors):
        await self.inner.add(vectors)

    async def remove(self, keys):
        await self.inner.remove(keys)

    async def search(self, vectors, *, limit, allowed_keys=None):
        return await self.inner.search(vectors, limit=limit, allowed_keys=allowed_keys)

    async def save(self, path):
        if self.gate is None:
            if self.saves_blocked:
                self.blocked_save_reached.set()
                await self.blocked_save_release.wait()
                raise RuntimeError("crashed before writing the index")
            await self.inner.save(path)
            return

        gate, self.gate = self.gate, None
        self.saves_blocked = True
        await self.inner.save(path)
        assert self.lock is not None
        self.lock.park_after_write(gate)

    async def load(self, path):
        await self.inner.load(path)


class _GatedEngineLock(AsyncRWLock):
    """A partition's engine lock that can park one write hold at its edge.

    The store takes the engine lock after a write's SQL commit, and a save
    releases it before its trim, so a gate inside an engine call parks with
    the lock held and no other write can reach the engine. These gates park
    outside the lock instead: before the next write hold takes it, or after
    the hold in progress releases it.
    """

    def __init__(self) -> None:
        super().__init__()
        self._park_before: asyncio.Event | None = None
        self._park_after: asyncio.Event | None = None
        self.gate_reached = asyncio.Event()

    def park_before_write(self, gate: asyncio.Event) -> None:
        """Park the next write hold, before it takes the lock, until `gate` is set."""
        self._park_before = gate

    def park_after_write(self, gate: asyncio.Event) -> None:
        """Park the write hold in progress, once released, until `gate` is set."""
        self._park_after = gate

    @contextlib.asynccontextmanager
    async def write_lock(self):
        if self._park_before is not None:
            gate, self._park_before = self._park_before, None
            self.gate_reached.set()
            await gate.wait()
        async with super().write_lock():
            yield
        if self._park_after is not None:
            gate, self._park_after = self._park_after, None
            self.gate_reached.set()
            await gate.wait()


async def _created_with_gated_lock(
    store: SQLiteVectorStore,
) -> tuple[SQLiteVectorStorePartition, _GatedEngineLock]:
    """A freshly created partition whose handles all take a gated engine lock."""
    partition_uuid = uuid4()
    await store.create_partition(partition_uuid)
    gated_lock = _GatedEngineLock()
    store._engine_locks[partition_uuid] = gated_lock
    return await store.get_partition(partition_uuid), gated_lock


async def _wrapped_engine_store(db_path, tmp_path, wrap, *, save_threshold=1000):
    """Create a store whose partitions' engines are wrapped by `wrap`, and collect them."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    enable_sqlite_explicit_begin(engine)
    enable_sqlite_foreign_keys(engine)
    wrapped: list = []

    def factory(ndim, metric):
        gated = wrap(_engine_factory(ndim, metric))
        wrapped.append(gated)
        return gated

    store = SQLiteVectorStore(
        _params(
            engine,
            vector_search_engine_factory=factory,
            index_directory=str(tmp_path / "indexes"),
            save_threshold=save_threshold,
        )
    )
    await store.prepare()
    await store.startup()
    # The store built one engine at construction, to refuse what no engine of
    # the factory can serve; the partitions' are the ones after it.
    wrapped.clear()
    return store, engine, wrapped


async def _record_exists(engine, store, partition_uuid, record_uuid) -> bool:
    """Whether a concurrent upsert's transaction has committed yet."""
    return record_uuid in await _stored_record_uuids(engine, store, partition_uuid)


async def _a_delete_has_been_applied(engine) -> bool:
    """Whether a concurrent delete has reached the search engine.

    An applied `upsert` that replaced a record also counts.

    Its pending row is marked applied last, so this is true only once the
    delete has both committed and removed from the engine.
    """
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        applied_deletes = (
            await session.execute(
                select(func.count())
                .select_from(pending_operation_table)
                .where(
                    pending_operation_table.c.operation_type == "delete",
                    pending_operation_table.c.applied.is_(True),
                )
            )
        ).scalar_one()
    return applied_deletes > 0


async def _both_writes_applied(engine) -> bool:
    """Whether a second write has reached the engine behind a parked save."""
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        applied = (
            await session.execute(
                select(func.count())
                .select_from(pending_operation_table)
                .where(pending_operation_table.c.applied.is_(True))
            )
        ).scalar_one()
    return applied == 2


class TestConcurrentWriteOrdering:
    """The engine must get a partition's changes in the order in which they committed.

    An `upsert` or a `delete` commits to SQLite before it changes the engine,
    so without the write lock two of them could reach the engine in the
    opposite order. Never reusing a row_id does not cover this, because an
    `upsert` that reaches the engine after a `delete` of the same record adds
    a vector under a key that has no row.
    """

    @pytest.mark.asyncio
    async def test_an_upsert_survives_a_delete_of_another_record(self, tmp_path):
        """A delete must not carry an unrelated concurrent upsert with it.

        A delete of A is parked at its engine removal, and an upsert of B
        starts. B must be searchable afterwards.
        """
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _GatedRemoveEngine
        )
        try:
            partition = await _created(store)
            (gated_engine,) = wrapped

            deleted = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
            await partition.upsert(records=[deleted])

            gate = asyncio.Event()
            gated_engine.gate = gate
            delete_task = asyncio.create_task(
                partition.delete(record_uuids=[deleted.uuid])
            )
            await gated_engine.gate_reached.wait()

            # A task, not an await, because the write lock makes this wait for
            # the delete.
            upserted = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
            upsert_task = asyncio.create_task(partition.upsert(records=[upserted]))
            await _wait_for(
                lambda: _record_exists(
                    engine, store, partition._partition_uuid, upserted.uuid
                )
            )

            gate.set()
            await asyncio.gather(delete_task, upsert_task)

            results = await partition.query(
                query_vectors=[_normalize([0.0, 1.0, 0.0])], limit=5
            )
            assert upserted.uuid in {
                match.record_uuid for match in results[0].matches
            }, "upserted record lost from the search engine"
        finally:
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_an_upsert_cannot_overtake_a_delete_of_the_same_uuid(self, tmp_path):
        """A vector re-added after its record is deleted belongs to nothing.

        An upsert is parked between its commit and its engine change, and a
        delete of the same record starts. The delete must wait. If it ran, the
        upsert would then add a vector that has no row, which could take a
        place in results and would be saved.
        """
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path)
        try:
            partition, gated_lock = await _created_with_gated_lock(store)

            # The record the query should return once the racers are done.
            decoy = _make_record(vector=_normalize([1.0, 1.0, 0.0]))
            racer = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
            await partition.upsert(records=[decoy, racer])

            # upsert(racer) commits, then parks before its engine apply.
            gate = asyncio.Event()
            gated_lock.park_before_write(gate)
            upsert_task = asyncio.create_task(
                partition.upsert(
                    records=[
                        _make_record(
                            uuid=racer.uuid, vector=_normalize([1.0, 0.0, 0.0])
                        )
                    ]
                )
            )
            await gated_lock.gate_reached.wait()

            # Without the write lock, this delete would run while the upsert is
            # parked.
            delete_task = asyncio.create_task(
                partition.delete(record_uuids=[racer.uuid])
            )
            await _wait_for(lambda: _a_delete_has_been_applied(engine))

            gate.set()
            await asyncio.gather(upsert_task, delete_task)

            # The racer's vector scores 1.0 here, so if it is still in the
            # engine it takes the only slot and resolves to nothing.
            results = await partition.query(
                query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=1
            )
            assert [match.record_uuid for match in results[0].matches] == [decoy.uuid]
        finally:
            await store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_save_cannot_trim_a_write_it_did_not_publish(self, tmp_path):
        """A save must not trim an operation that its index file does not hold.

        An upsert applied to the engine after the file is written and before
        the trim would be in neither the file nor the log, so a process crash
        would lose its vector.
        """
        db_path = tmp_path / "test.db"
        store, engine, wrapped = await _wrapped_engine_store(
            db_path, tmp_path, _GatedSaveEngine, save_threshold=1
        )
        partition, gated_lock = await _created_with_gated_lock(store)
        (gated_engine,) = wrapped
        gated_engine.lock = gated_lock

        # This upsert's own save parks with the index written, the engine lock
        # released, and the trim still to come.
        gate = asyncio.Event()
        gated_engine.gate = gate
        published = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        publish_task = asyncio.create_task(partition.upsert(records=[published]))
        await gated_lock.gate_reached.wait()

        # Without the write lock, this upsert would be applied and marked as
        # applied here, too late for the index file.
        behind = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
        behind_task = asyncio.create_task(partition.upsert(records=[behind]))
        await _wait_for(lambda: _both_writes_applied(engine))

        gate.set()
        await publish_task

        # The second upsert parks in its own save, which never writes the
        # file. By then it is committed, applied, and marked as applied.
        async with asyncio.timeout(_RACE_WINDOW_SECONDS):
            await gated_engine.blocked_save_reached.wait()

        # Crash. A cancellation would wait for the parked save, so the save
        # fails instead, publishing nothing.
        gated_engine.blocked_save_release.set()
        await asyncio.gather(behind_task, return_exceptions=True)
        await engine.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        try:
            partition_2 = await store2.get_partition(partition._partition_uuid)

            # The record is still a row.
            assert behind.uuid in await _stored_record_uuids(
                engine2, store2, partition._partition_uuid
            )

            results = await partition_2.query(
                query_vectors=[_normalize([0.0, 1.0, 0.0])], limit=5
            )
            assert behind.uuid in {match.record_uuid for match in results[0].matches}, (
                "a committed write was trimmed by a save that never published it"
            )
        finally:
            await store2.shutdown()
            await engine2.dispose()


# ── Index file durability contract ──


async def _get_index_saved(engine, partition_uuid: UUID) -> bool | None:
    """The index_saved flag of the test store's partition, or None if it has no row."""
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        return (
            await session.execute(
                select(partition_table.c.index_saved).where(
                    partition_table.c.vector_store_name == VECTOR_STORE_NAME,
                    partition_table.c.partition_uuid == partition_uuid,
                )
            )
        ).scalar_one_or_none()


async def _stored_record_uuids(
    engine, store: SQLiteVectorStore, partition_uuid: UUID
) -> set[UUID]:
    """The UUIDs a partition's records table holds."""
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        rows = (
            await session.execute(select(store._records_table(partition_uuid).c.uuid))
        ).all()
    return {row.uuid for row in rows}


class TestIndexFileDurability:
    """Once the index has been saved, the file is part of the durable contract."""

    @pytest.mark.asyncio
    async def test_saved_flag_starts_false(self, tmp_path):
        """A freshly created partition has index_saved=False."""
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path)
        partition = await _created(store)

        assert await _get_index_saved(engine, partition._partition_uuid) is False

        await store.shutdown()
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_saved_flag_flips_on_save_threshold(self, tmp_path):
        """Crossing the save threshold flips index_saved to True."""
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path, save_threshold=1)

        partition = await _created(store)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )

        assert await _get_index_saved(engine, partition._partition_uuid) is True

        await store.shutdown()
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_saved_flag_flips_on_clean_shutdown(self, tmp_path):
        """Clean shutdown flips index_saved to True even below save_threshold."""
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path, save_threshold=1000)

        partition = await _created(store)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )

        # Below save_threshold, so _maybe_save_index has not flipped the flag yet.
        assert await _get_index_saved(engine, partition._partition_uuid) is False

        await store.shutdown()
        assert await _get_index_saved(engine, partition._partition_uuid) is True

        await engine.dispose()

    @pytest.mark.asyncio
    async def test_shutdown_closes_the_connections_a_filtered_query_opened(
        self, tmp_path
    ):
        db_path = tmp_path / "test.db"
        store, engine = await _fresh_store(db_path, tmp_path)

        partition = await _created(store)
        vector = _normalize([1.0, 0.0, 0.0])
        await partition.upsert(
            records=[_make_record(vector=vector, properties={"name": "alice"})]
        )
        await partition.query(
            query_vectors=[vector],
            limit=1,
            property_filter=Comparison(field="name", op="=", value="alice"),
        )
        pool = store._sync_sqlalchemy_engine.pool
        assert pool.checkedin() == 1

        await store.shutdown()
        assert pool.checkedin() == 0

        await engine.dispose()

    @pytest.mark.asyncio
    async def test_missing_file_when_saved_raises(self, tmp_path):
        """If the index has been saved, a missing file is loud, not silent."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)

        partition = await _created(store1)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )
        await store1.shutdown()
        await engine1.dispose()

        # Operator deletes the index file out from under us.
        index_dir = tmp_path / "indexes"
        idx_files = list(index_dir.glob("*.idx"))
        assert len(idx_files) == 1
        idx_files[0].unlink()

        # Restart: get_partition raises the load failure instead of
        # returning an engine rebuilt empty.
        store2, engine2 = await _fresh_store(db_path, tmp_path)
        with pytest.raises(IndexLoadError) as exc_info:
            await store2.get_partition(partition._partition_uuid)
        assert exc_info.value.vector_store_name == VECTOR_STORE_NAME
        assert exc_info.value.partition_uuid == partition._partition_uuid
        assert exc_info.value.__cause__ is not None

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_corrupt_file_when_saved_raises(self, tmp_path):
        """If the index has been saved, a corrupt file is loud, not silent."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)

        partition = await _created(store1)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )
        await store1.shutdown()
        await engine1.dispose()

        index_dir = tmp_path / "indexes"
        idx_files = list(index_dir.glob("*.idx"))
        assert len(idx_files) == 1
        idx_files[0].write_bytes(b"not a valid index file")

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        with pytest.raises(IndexLoadError) as exc_info:
            await store2.get_partition(partition._partition_uuid)
        assert exc_info.value.vector_store_name == VECTOR_STORE_NAME
        assert exc_info.value.partition_uuid == partition._partition_uuid
        assert exc_info.value.__cause__ is not None

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_missing_file_before_saved_recovers(self, tmp_path):
        """Crash before the first save: empty engine + WAL replay is correct."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path, save_threshold=1000)

        partition = await _created(store1)
        await partition.upsert(
            records=[
                _make_record(vector=_normalize([1.0, 0.0, 0.0])),
                _make_record(vector=_normalize([0.0, 1.0, 0.0])),
            ]
        )

        # Crash without shutdown: index_saved stays False, no file on disk.
        await engine1.dispose()
        assert not (tmp_path / "indexes").exists() or not list(
            (tmp_path / "indexes").glob("*.idx")
        )

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)

        results = await partition_2.query(
            query_vectors=[_normalize([1.0, 0.0, 0.0])], limit=10
        )
        assert len(results[0].matches) == 2

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_a_reverted_publication_costs_search_not_the_record_row(
        self, tmp_path
    ):
        """After a device reverts every publication that held a record, the record keeps its row, and search omits it.

        A device that loses a flushed write while keeping a later one can
        revert a publication after the store has deleted the pending
        operations that publication held.
        """
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path, save_threshold=1)

        partition = await _created(store1)
        r1 = _make_record(vector=_normalize([1.0, 0.0, 0.0]))
        await partition.upsert(records=[r1])

        index_dir = tmp_path / "indexes"
        idx_files = list(index_dir.glob("*.idx"))
        assert len(idx_files) == 1
        published_without_r2 = idx_files[0].read_bytes()

        # With `save_threshold=1`, this upsert saves an index holding r1 and
        # r2, then deletes the pending operation that holds r2's vector.
        r2 = _make_record(vector=_normalize([0.0, 1.0, 0.0]))
        await partition.upsert(records=[r2])
        assert await _pending_operation_count(engine1) == 0

        await store1.shutdown()
        await engine1.dispose()

        # Simulate a device that lost both publications that held r2: the save
        # the upsert made and the save `shutdown` made.
        idx_files[0].write_bytes(published_without_r2)

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition_2 = await store2.get_partition(partition._partition_uuid)

        assert await _stored_record_uuids(
            engine2, store2, partition._partition_uuid
        ) == {r1.uuid, r2.uuid}

        results = await partition_2.query(query_vectors=[r2.vector], limit=10)
        assert [match.record_uuid for match in results[0].matches] == [r1.uuid]

        await store2.shutdown()
        await engine2.dispose()


# ── Partition resources ──


async def _table_names(engine) -> set[str]:
    async with engine.connect() as connection:
        return set(
            await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).get_table_names()
            )
        )


class TestPartitionResources:
    """A partition's tables and index file exist until it is dropped."""

    @pytest.mark.asyncio
    async def test_dropping_a_partition_leaves_no_tables_or_index_files(self, tmp_path):
        store, engine = await _fresh_store(
            tmp_path / "test.db", tmp_path, save_threshold=1
        )
        baseline = await _table_names(engine)
        partition = await _created(store)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )
        assert len(await _table_names(engine) - baseline) == 1
        assert len(list((tmp_path / "indexes").glob("*.idx"))) == 1

        await _purge_and_drop(store, partition._partition_uuid)

        assert await _table_names(engine) == baseline
        assert list((tmp_path / "indexes").glob("*.idx")) == []

        await store.shutdown()
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_get_partition_call_that_loses_a_race_leaves_the_winners_engine(
        self, tmp_path
    ):
        """Both handles' records survive a restart, saved from the one engine they hold."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(db_path, tmp_path)
        partition_uuid = uuid4()
        await store1.create_partition(partition_uuid)
        partitions = await asyncio.gather(
            store1.get_partition(partition_uuid),
            store1.get_partition(partition_uuid),
        )
        records = [
            _make_record(vector=_normalize([1.0, 0.0, 0.0])),
            _make_record(vector=_normalize([0.0, 1.0, 0.0])),
        ]
        for partition, record in zip(partitions, records, strict=True):
            await partition.upsert(records=[record])
        await store1.shutdown()
        await engine1.dispose()

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        partition = await store2.get_partition(partition_uuid)
        [found] = await partition.query(query_vectors=[records[0].vector], limit=5)
        assert {match.record_uuid for match in found.matches} == {
            record.uuid for record in records
        }

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_concurrent_creations_of_a_partition_leave_one_table(self, store):
        engine = store._sqlalchemy_engine
        baseline = await _table_names(engine)
        partition_uuid = uuid4()

        await asyncio.gather(
            store.create_partition(partition_uuid),
            store.create_partition(partition_uuid),
        )

        assert len(await _table_names(engine) - baseline) == 1
        await _purge_and_drop(store, partition_uuid)
        assert await _table_names(engine) == baseline

    @pytest.mark.asyncio
    @pytest.mark.parametrize("save_threshold", [1, 1000])
    async def test_a_drop_removes_what_an_interrupted_save_left(
        self, tmp_path, save_threshold
    ):
        """A drop removes the temp file whether or not the partition's index was ever saved or is opened again."""
        db_path = tmp_path / "test.db"
        store1, engine1 = await _fresh_store(
            db_path, tmp_path, save_threshold=save_threshold
        )
        partition = await _created(store1)
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )
        index_saved = await _get_index_saved(engine1, partition._partition_uuid)
        assert index_saved is (save_threshold == 1)
        # The process dies inside its next save, so `store1` is not shut down.
        await engine1.dispose()
        index_path = store1._index_path(partition._partition_uuid)
        index_temp_file_path = index_path.with_name(f"{index_path.name}.tmp")
        index_temp_file_path.write_bytes(b"part of an index")

        store2, engine2 = await _fresh_store(db_path, tmp_path)
        await _purge_and_drop(store2, partition._partition_uuid)

        assert list(index_path.parent.iterdir()) == []

        await store2.shutdown()
        await engine2.dispose()

    @pytest.mark.asyncio
    async def test_a_repeated_drop_removes_the_files_the_first_left(self, tmp_path):
        """A drop cut short after its commit leaves the partition's files, and the drop that repeats it removes them."""
        store, engine = await _fresh_store(tmp_path / "test.db", tmp_path)
        partition = await _created(store)
        index_path = store._index_path(partition._partition_uuid)
        await _purge_and_drop(store, partition._partition_uuid)
        index_path.write_bytes(b"an index")
        index_path.with_name(f"{index_path.name}.tmp").write_bytes(b"part of one")

        await _purge_and_drop(store, partition._partition_uuid)

        assert list(index_path.parent.iterdir()) == []

        await store.shutdown()
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_a_save_that_a_drop_overtakes_leaves_no_index_file(self, tmp_path):
        """A save that finds its partition dropped removes the file it wrote."""
        stores: list[SQLiteVectorStore] = []
        partition_uuid = uuid4()

        class _DroppedWhileSaving(USearchVectorSearchEngine):
            async def save(self, path: Path) -> None:
                await _purge_and_drop(stores[0], partition_uuid)
                await super().save(path)

        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
        enable_sqlite_explicit_begin(engine)
        enable_sqlite_foreign_keys(engine)
        store = SQLiteVectorStore(
            _params(
                engine,
                index_directory=str(tmp_path / "indexes"),
                save_threshold=1,
                vector_search_engine_factory=lambda ndim, metric: _DroppedWhileSaving(
                    num_dimensions=ndim, similarity_metric=metric
                ),
            )
        )
        stores.append(store)
        await store.prepare()
        await store.startup()
        await store.create_partition(partition_uuid)
        partition = await store.get_partition(partition_uuid)

        # Crossing the save threshold saves the index, and the drop commits
        # before the file is written.
        await partition.upsert(
            records=[_make_record(vector=_normalize([1.0, 0.0, 0.0]))]
        )

        assert list((tmp_path / "indexes").glob("*.idx")) == []

        await store.shutdown()
        await engine.dispose()


@pytest.mark.asyncio
async def test_the_store_answers_the_schema_it_was_built_with(store):
    assert store.store_schema == _schema()


_VARIABLE_LIMIT = 999


def _engine_with_variable_limit(db_path: Path) -> AsyncEngine:
    """Create a SQLite engine whose connections enforce a 999-variable limit."""

    def connect() -> sqlite3.Connection:
        connection = sqlite3.connect(db_path)
        connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, _VARIABLE_LIMIT)
        return connection

    async def create_connection() -> aiosqlite.Connection:
        return await aiosqlite.Connection(connect, iter_chunk_size=64)

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        async_creator=create_connection,
        insertmanyvalues_page_size=100,
    )
    enable_sqlite_explicit_begin(engine)
    enable_sqlite_foreign_keys(engine)
    return engine


def _distinct_records(count: int) -> list[Record]:
    """Build records whose unit vectors point in distinct directions."""
    return [
        _make_record(vector=_normalize([math.cos(i), math.sin(i), 1.0]))
        for i in range(count)
    ]


async def _unapplied_pending_count(engine: AsyncEngine) -> int:
    async with engine.connect() as connection:
        return int(
            await connection.scalar(
                select(func.count())
                .select_from(pending_operation_table)
                .where(pending_operation_table.c.applied.is_(False))
            )
            or 0
        )


@pytest_asyncio.fixture
async def limited_store(tmp_path):
    engine = _engine_with_variable_limit(tmp_path / "limited.db")
    vector_store = SQLiteVectorStore(_params(engine))
    await vector_store.prepare()
    await vector_store.startup()
    yield vector_store, engine
    await vector_store.shutdown()
    await engine.dispose()


class TestMoreRecordsThanOneStatementCanBind:
    """Operations over more records than SQLite's 999-variable limit succeed."""

    @pytest.fixture(autouse=True)
    def _batches_below_variable_limit(self, monkeypatch):
        monkeypatch.setattr(
            "memmachine_server.common.vector_store.sqlite_vector_store._MAX_IN_LIST_SIZE",
            900,
        )

    @pytest.mark.asyncio
    async def test_upsert_more_records_than_one_statement_can_bind(self, limited_store):
        vector_store, engine = limited_store
        partition = await _created(vector_store)
        records = _distinct_records(_VARIABLE_LIMIT + 6)

        await partition.upsert(records=records)

        assert set(await _stored(partition)) == {record.uuid for record in records}
        assert await _unapplied_pending_count(engine) == 0

    @pytest.mark.asyncio
    async def test_restart_replays_more_pending_operations_than_one_statement_can_bind(
        self, tmp_path
    ):
        engine = _engine_with_variable_limit(tmp_path / "limited.db")
        vector_store: SQLiteVectorStore | None = SQLiteVectorStore(_params(engine))
        try:
            await vector_store.prepare()
            await vector_store.startup()
            partition = await _created(vector_store)
            records = _distinct_records(_VARIABLE_LIMIT + 6)
            await partition.upsert(records=records)

            # Mark every operation unapplied so the final count checks the replay.
            async with async_sessionmaker(engine)() as session, session.begin():
                await session.execute(
                    update(pending_operation_table).values(applied=False)
                )

            await vector_store.shutdown()
            vector_store = None
            restarted_store = SQLiteVectorStore(_params(engine))
            await restarted_store.startup()
            # Only a started store is shut down in `finally`.
            vector_store = restarted_store
            restarted_partition = await vector_store.get_partition(
                partition._partition_uuid
            )

            [result] = await restarted_partition.query(
                query_vectors=[records[0].vector], limit=len(records)
            )
            # The search is approximate, so it may not return every record.
            assert len(result.matches) > len(records) // 2
            assert {match.record_uuid for match in result.matches} <= {
                record.uuid for record in records
            }
            assert await _unapplied_pending_count(engine) == 0
        finally:
            if vector_store is not None:
                await vector_store.shutdown()
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_query_returns_more_matches_than_one_statement_can_bind(
        self, limited_store
    ):
        vector_store, engine = limited_store
        partition = await _created(vector_store)
        records = _distinct_records(_VARIABLE_LIMIT * 2)
        await partition.upsert(records=records)

        [result] = await partition.query(
            query_vectors=[records[0].vector], limit=len(records)
        )

        assert len(result.matches) > _VARIABLE_LIMIT
        assert {match.record_uuid for match in result.matches} <= {
            record.uuid for record in records
        }
        assert await _unapplied_pending_count(engine) == 0

    @pytest.mark.asyncio
    async def test_delete_removes_more_records_than_one_statement_can_bind(
        self, limited_store
    ):
        vector_store, engine = limited_store
        partition = await _created(vector_store)
        records = _distinct_records(_VARIABLE_LIMIT + 6)
        await partition.upsert(records=records)

        # Duplicate UUIDs, even across batches, are accepted.
        await partition.delete(record_uuids=(record.uuid for record in records * 2))

        assert await _stored(partition) == {}
        assert await _unapplied_pending_count(engine) == 0
