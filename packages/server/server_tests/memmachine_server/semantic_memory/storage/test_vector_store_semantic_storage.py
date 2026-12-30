from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from uuid import UUID, uuid4

import numpy as np
import pytest
import pytest_asyncio
from sqlalchemy import insert
from sqlalchemy.exc import StatementError

from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.filter.filter_parser import parse_filter
from memmachine_server.common.vector_store import Record, VectorStoreSchema
from memmachine_server.semantic_memory.storage.storage_base import SemanticStorage
from memmachine_server.semantic_memory.storage.vector_store_semantic_storage import (
    VectorSemanticFeature,
    VectorStoreSemanticStorage,
)
from server_tests.memmachine_server.common.vector_store.in_memory_vector_store_partition import (
    InMemoryVectorStorePartition,
)


@pytest.fixture
def vector_store_partition() -> InMemoryVectorStorePartition:
    return InMemoryVectorStorePartition(
        store_schema=VectorStoreSchema(
            vector_dimensions=2,
            similarity_metric=SimilarityMetric.COSINE,
            indexed_properties={
                "set_id": str,
                "category": str,
                "tag": str,
                "feature_name": str,
            },
        )
    )


async def _vector_uuid(storage: VectorStoreSemanticStorage, feature_id) -> UUID:
    """The uuid of the vector record a feature owns, read off its own row."""
    async with storage._create_session() as session:
        row = await session.get(VectorSemanticFeature, int(feature_id))
    assert row is not None
    return row.vector_uuid


@pytest.mark.asyncio
async def test_older_than_compares_instants_not_wall_clocks(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
):
    """A non-UTC-offset bound names an instant on SQLite, not a wall clock.

    created_at is server-generated UTC; the bound below is an instant
    BEFORE the row's creation whose +08:00 wall clock lies far after it,
    so comparing wall clocks wrongly selects the row.
    """
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        await storage.add_history_to_set(
            set_id="user", history_id=UUID("550e8400-e29b-41d4-a716-446655440001")
        )

        cutoff = (datetime.now(UTC) - timedelta(minutes=5)).astimezone(
            timezone(timedelta(hours=8))
        )
        set_ids = {sid async for sid in storage.get_history_set_ids(older_than=cutoff)}
        assert set_ids == set()
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_add_update_delete_feature_keeps_the_vector_store_partition_in_sync(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
):
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        feature_id = await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
        )

        record_uuid = await _vector_uuid(storage, feature_id)
        assert record_uuid in vector_store_partition.records
        assert vector_store_partition.records[record_uuid].vector == [1.0, 0.0]

        await storage.update_feature(
            feature_id,
            value="sushi",
            embedding=np.array([0.0, 1.0], dtype=float),
        )
        assert vector_store_partition.records[record_uuid].vector == [0.0, 1.0]

        feature = await storage.get_feature(feature_id)
        assert feature is not None
        assert feature.value == "sushi"

        await storage.delete_features([feature_id])
        assert record_uuid not in vector_store_partition.records
        assert await storage.get_feature(feature_id) is None
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_vector_search_returns_relational_features_in_similarity_order(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
):
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
        )
        await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="sushi",
            tag="food",
            embedding=np.array([0.0, 1.0], dtype=float),
        )

        results = [
            feature
            async for feature in storage.get_feature_set(
                filter_expr=parse_filter("set_id IN (user)"),
                vector_search_opts=SemanticStorage.VectorSearchOpts(
                    query_embedding=np.array([0.9, 0.1], dtype=float),
                ),
            )
        ]

        assert [feature.value for feature in results] == ["pizza", "sushi"]
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_numeric_metadata_filter_skips_values_that_are_not_numbers(
    sqlalchemy_engine,
    vector_store_partition: InMemoryVectorStorePartition,
):
    """On PostgreSQL, one text value for the key failed the whole query (#1917)."""
    storage = VectorStoreSemanticStorage(sqlalchemy_engine, vector_store_partition)
    await storage.prepare()
    await storage.startup()
    try:
        for value, size in [
            ("large", "large"),
            ("five", 5),
            ("two", 2),
            ("five_text", "5"),
            ("flag", True),
        ]:
            await storage.add_feature(
                set_id="user",
                category_name="default",
                feature="size",
                value=value,
                tag="misc",
                embedding=np.array([1.0, 0.0], dtype=float),
                metadata={"size": size},
            )

        async def values(filter_str: str) -> set[str]:
            return {
                feature.value
                async for feature in storage.get_feature_set(
                    filter_expr=parse_filter(filter_str)
                )
            }

        assert await values("metadata.size > 3") == {"five", "five_text"}
        assert await values("metadata.size < 3") == {"two"}
        assert await values("metadata.size = true") == {"flag"}
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_vector_records_carry_no_properties(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
):
    """The feature row is the authority; the vector record holds a vector."""
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        feature_id = await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
            metadata={"source": "chat"},
        )
        record_uuid = await _vector_uuid(storage, feature_id)
        assert not vector_store_partition.records[record_uuid].properties

        await storage.update_feature(
            feature_id,
            value="sushi",
            embedding=np.array([0.0, 1.0], dtype=float),
        )
        assert not vector_store_partition.records[record_uuid].properties
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_an_update_without_an_embedding_leaves_the_vector_record_alone(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
):
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        feature_id = await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
        )
        record_uuid = await _vector_uuid(storage, feature_id)
        before = vector_store_partition.records[record_uuid]

        await storage.update_feature(feature_id, value="sushi", tag="meal")

        assert vector_store_partition.records[record_uuid] == before
        feature = await storage.get_feature(feature_id)
        assert feature is not None
        assert (feature.value, feature.tag) == ("sushi", "meal")
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_an_update_reads_nothing_back_from_the_vector_store(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
):
    """An update succeeds with the vector record absent, as a backend may not show it yet."""
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        feature_id = await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
        )
        record_uuid = await _vector_uuid(storage, feature_id)
        del vector_store_partition.records[record_uuid]

        await storage.update_feature(feature_id, value="sushi")
        feature = await storage.get_feature(feature_id)
        assert feature is not None
        assert feature.value == "sushi"

        await storage.update_feature(
            feature_id, embedding=np.array([0.0, 1.0], dtype=float)
        )
        assert vector_store_partition.records[record_uuid].vector == [0.0, 1.0]
    finally:
        await storage.delete_all()
        await storage.cleanup()


# More features than SQLite binds in one statement (32,766 parameters): the
# feature store's deletions must not bind every feature they delete.
_MANY_FEATURES = 40_000


@pytest.mark.asyncio
async def test_delete_feature_set_keeps_rows_when_vector_delete_fails(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
    monkeypatch,
):
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        feature_id = await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
        )
        record_uuid = await _vector_uuid(storage, feature_id)
        delete_vectors = vector_store_partition.delete

        async def unreachable(*, record_uuids):
            raise ConnectionError("vector store unreachable")

        monkeypatch.setattr(vector_store_partition, "delete", unreachable)
        with pytest.raises(ConnectionError):
            await storage.delete_feature_set(
                filter_expr=parse_filter("set_id IN (user)")
            )
        assert await storage.get_feature(feature_id) is not None

        monkeypatch.setattr(vector_store_partition, "delete", delete_vectors)
        await storage.delete_feature_set(filter_expr=parse_filter("set_id IN (user)"))
        assert await storage.get_feature(feature_id) is None
        assert record_uuid not in vector_store_partition.records
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_delete_feature_set_keeps_a_late_row_when_its_vector_delete_fails(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
    monkeypatch,
):
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        first_id = await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
        )
        delete_vectors = vector_store_partition.delete
        late_ids = []

        async def add_late_row_then_fail(*, record_uuids):
            if late_ids:
                raise ConnectionError("vector store unreachable")
            late_ids.append(
                await storage.add_feature(
                    set_id="user",
                    category_name="default",
                    feature="likes",
                    value="sushi",
                    tag="food",
                    embedding=np.array([0.0, 1.0], dtype=float),
                )
            )
            await delete_vectors(record_uuids=record_uuids)

        monkeypatch.setattr(vector_store_partition, "delete", add_late_row_then_fail)
        with pytest.raises(ConnectionError):
            await storage.delete_feature_set(
                filter_expr=parse_filter("set_id IN (user)")
            )
        assert await storage.get_feature(first_id) is None
        assert await storage.get_feature(late_ids[0]) is not None
        late_uuid = await _vector_uuid(storage, late_ids[0])
        assert late_uuid in vector_store_partition.records

        monkeypatch.setattr(vector_store_partition, "delete", delete_vectors)
        await storage.delete_feature_set(filter_expr=parse_filter("set_id IN (user)"))
        assert await storage.get_feature(late_ids[0]) is None
        assert late_uuid not in vector_store_partition.records
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
async def test_delete_feature_set_deletes_a_row_that_stops_matching_with_its_vector(
    sqlalchemy_sqlite_engine,
    vector_store_partition: InMemoryVectorStorePartition,
    monkeypatch,
):
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, vector_store_partition
    )
    await storage.prepare()
    await storage.startup()
    try:
        feature_id = await storage.add_feature(
            set_id="user",
            category_name="default",
            feature="likes",
            value="pizza",
            tag="food",
            embedding=np.array([1.0, 0.0], dtype=float),
        )
        record_uuid = await _vector_uuid(storage, feature_id)
        delete_vectors = vector_store_partition.delete
        renamed = False

        async def rename_then_delete(*, record_uuids):
            nonlocal renamed
            if not renamed:
                renamed = True
                await storage.update_feature(feature_id, category_name="renamed")
            await delete_vectors(record_uuids=record_uuids)

        monkeypatch.setattr(vector_store_partition, "delete", rename_then_delete)
        await storage.delete_feature_set(
            filter_expr=parse_filter("category IN (default)")
        )

        assert await storage.get_feature(feature_id) is None
        assert record_uuid not in vector_store_partition.records
    finally:
        await storage.delete_all()
        await storage.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("deletion", ["delete_all", "delete_feature_set"])
async def test_deleting_more_features_than_sqlite_binds_removes_every_vector_record(
    sqlalchemy_engine,
    vector_store_partition: InMemoryVectorStorePartition,
    deletion: str,
):
    storage = VectorStoreSemanticStorage(sqlalchemy_engine, vector_store_partition)
    await storage.prepare()
    await storage.startup()
    try:
        vector_uuids = [uuid4() for _ in range(_MANY_FEATURES)]
        async with storage._create_session() as session:
            await session.execute(
                insert(VectorSemanticFeature),
                [
                    {
                        "vector_uuid": vector_uuid,
                        "set_id": "user",
                        "semantic_category_id": "profile",
                        "tag_id": "tag",
                        "feature": "feature",
                        "value": "value",
                    }
                    for vector_uuid in vector_uuids
                ],
            )
            await session.commit()
        await vector_store_partition.upsert(
            records=[
                Record(uuid=vector_uuid, vector=[1.0, 0.0])
                for vector_uuid in vector_uuids
            ]
        )

        if deletion == "delete_all":
            await storage.delete_all()
        else:
            await storage.delete_feature_set(
                filter_expr=parse_filter("set_id IN (user)")
            )

        assert vector_store_partition.records == {}
    finally:
        await storage.delete_all()
        await storage.cleanup()


class TestSQLiteSemanticVectors:
    @pytest_asyncio.fixture
    async def semantic_storage(self, sqlalchemy_sqlite_engine):
        from memmachine_server.common.vector_store.sqlite_vector_store import (
            SQLiteVectorStore,
            SQLiteVectorStoreParams,
        )
        from memmachine_server.common.vector_store.vector_search_engine.usearch_engine import (
            USearchVectorSearchEngine,
        )

        store = SQLiteVectorStore(
            SQLiteVectorStoreParams(
                sqlalchemy_engine=sqlalchemy_sqlite_engine,
                vector_store_name="semantic",
                store_schema=VectorStoreSchema(
                    vector_dimensions=2,
                    similarity_metric=SimilarityMetric.COSINE,
                    indexed_properties={},
                ),
                vector_search_engine_factory=lambda n, metric: (
                    USearchVectorSearchEngine(
                        num_dimensions=n, similarity_metric=metric
                    )
                ),
            )
        )
        await store.prepare()
        await store.startup()
        try:
            key = uuid4()
            await store.create_partition(key)
            storage = VectorStoreSemanticStorage(
                sqlalchemy_sqlite_engine,
                await store.get_partition(key),
                vector_dimensions=store.store_schema.vector_dimensions,
            )
            await storage.prepare()
            await storage.startup()
            yield storage
            await storage.cleanup()
        finally:
            await store.shutdown()

    @pytest.mark.asyncio
    async def test_rejected_vector_leaves_no_feature(self, semantic_storage):
        with pytest.raises(ValueError, match="3 dimensions"):
            await semantic_storage.add_feature(
                set_id="user",
                category_name="food",
                feature="fruit",
                value="pear",
                tag="likes",
                embedding=np.ones(3),
            )
        assert [row async for row in semantic_storage.get_feature_set()] == []

    @pytest.mark.asyncio
    async def test_reject_incompatible_embedder(self, semantic_service):
        with pytest.raises(ValueError, match=r"3 dimensions.*2"):
            await semantic_service.set_set_id_config(set_id="user", embedder_name="3")
        assert (
            await semantic_service.get_set_id_config(set_id="user")
        ).embedder_name is None
        await semantic_service.set_set_id_config(set_id="user", embedder_name="2")

    @pytest.mark.asyncio
    async def test_failed_sql_insert_removes_vector(self, semantic_storage):
        with pytest.raises(StatementError):
            await semantic_storage.add_feature(
                set_id="user",
                category_name="food",
                feature="fruit",
                value="pear",
                tag="likes",
                embedding=np.ones(2),
                metadata={"invalid_json": object()},
            )
        result = await semantic_storage._vector_partition.query(
            query_vectors=[[1.0, 1.0]], limit=1
        )
        assert result[0].matches == []
