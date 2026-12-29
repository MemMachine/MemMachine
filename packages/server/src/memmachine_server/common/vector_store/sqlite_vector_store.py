"""
Vector store backed by SQLite + pluggable vector search engine.

Each partition gets its own records table, vector search engine, and index
file. A pending operations table tracks search engine operations for crash
recovery: on a store's startup, its partitions' unfinalized operations are
replayed.
"""

import asyncio
import logging
from collections import defaultdict
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from itertools import batched
from pathlib import Path
from typing import override
from uuid import UUID

import numpy as np
from pydantic import Field, InstanceOf, field_validator
from sqlalchemy import (
    Boolean,
    Column,
    ForeignKeyConstraint,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Uuid,
    create_engine,
    delete,
    event,
    func,
    select,
    update,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, MappedColumn, Session, mapped_column
from sqlalchemy.pool import ConnectionPoolEntry
from sqlalchemy.sql.elements import ColumnElement

from memmachine_server.common.data_types import (
    SimilarityMetric,
)
from memmachine_server.common.filter.filter_parser import FilterExpr
from memmachine_server.common.rw_locks import AsyncRWLock
from memmachine_server.common.sql import validate_engine_connections, write_session

from .data_types import (
    _IDENTIFIER_MAX_BYTES,
    QueryMatch,
    QueryResult,
    Record,
    VectorStoreSchema,
)
from .sqlite_properties import (
    compile_property_filter,
    property_column_values,
    property_columns,
    property_indexes,
)
from .utils import (
    validate_declared_properties,
    validate_dimensions,
    validate_limit,
    validate_query_vector,
    validate_score_threshold,
    validate_supported_filter,
)
from .vector_search_engine import VectorSearchEngine
from .vector_search_engine.index_persistence import (
    create_index_directory,
    remove_stale_index_temp_file,
)
from .vector_store import VectorStore, VectorStoreParams, VectorStorePartition

logger = logging.getLogger(__name__)

# Maximum number of values bound in a single `IN (...)` clause, leaving room
# for the statement's other parameters below SQLite's default limit.
_MAX_IN_LIST_SIZE = 10_000


class IndexLoadError(RuntimeError):
    """A partition's saved index is missing or could not be loaded.

    `__cause__` is the error that the engine raised. Read its message before
    choosing a remedy, because its type can be the same for a damaged file and
    for one that this process may not read. The records of a damaged index
    have to be upserted again. An unreadable index may be intact.
    """

    def __init__(
        self, vector_store_name: str, partition_uuid: UUID, path: Path
    ) -> None:
        """Initialize with the vector store, the partition, and the index file path."""
        self.vector_store_name = vector_store_name
        self.partition_uuid = partition_uuid
        self.path = path
        super().__init__(
            f"Index for partition {partition_uuid} of vector store "
            f"{vector_store_name!r} at {path} could not be loaded"
        )


class PendingOperationCorruptError(RuntimeError):
    """A pending operation cannot be replayed.

    It is an upsert with no vector, an upsert whose vector is not a whole
    number of 32-bit floats or does not have the store's dimensions, or an
    operation of an unknown type. Either something else changed the database,
    or the store was started with a different number of dimensions from the one
    that the log was written with.

    Check the store's dimensions first. Do not clear the log to get past the
    error, because the log holds the only durable copy of every vector that is
    not in a saved index. Repair the row, or delete that row and accept the
    loss.
    """

    def __init__(
        self,
        vector_store_name: str,
        partition_uuid: UUID,
        record_row_id: int,
        reason: str,
    ) -> None:
        """Initialize with the partition, the row, and what is wrong with it."""
        self.vector_store_name = vector_store_name
        self.partition_uuid = partition_uuid
        self.record_row_id = record_row_id
        super().__init__(
            f"Pending operation with record_row_id {record_row_id} of partition "
            f"{partition_uuid} of vector store {vector_store_name!r} cannot be "
            f"replayed: {reason}"
        )


class BaseSQLiteVectorStore(DeclarativeBase):
    """Base class for SQLiteVectorStore ORM models."""


class _PartitionRow(BaseSQLiteVectorStore):
    """One row per created partition, keyed by its store's name and its UUID."""

    __tablename__ = "vector_store_sqlite_pt"

    vector_store_name: MappedColumn[str] = mapped_column(
        String(_IDENTIFIER_MAX_BYTES), primary_key=True
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    # Flips to True after the first successful index save.
    # Once True, the on-disk index file is part of the durable contract:
    # missing or corrupt is treated as an error rather than silently rebuilt empty.
    index_saved: MappedColumn[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )


class _PendingOperationRow(BaseSQLiteVectorStore):
    """
    Pending partition operations for crash recovery.

    One row per (store, partition, key), where the key is a record's `row_id`.
    A new operation on a key replaces the old one. An `upsert` that replaces a
    record writes two rows, a `delete` of the old key and an `upsert` of the
    new one. Lifecycle:
    1. Inserted in the same SQLite transaction as the records table change.
    2. Marked `applied=True` after the search engine processes the operation.
    3. Applied operations are deleted after the search engine is saved to disk.
    4. On a store's startup, its partitions' remaining rows (applied or not)
       are replayed. A row that cannot be replayed stops the startup.
    """

    __tablename__ = "vector_store_sqlite_pd_op"
    __table_args__ = (
        ForeignKeyConstraint(
            ["vector_store_name", "partition_uuid"],
            [
                f"{_PartitionRow.__tablename__}.vector_store_name",
                f"{_PartitionRow.__tablename__}.partition_uuid",
            ],
            ondelete="CASCADE",
        ),
    )

    vector_store_name: MappedColumn[str] = mapped_column(
        String(_IDENTIFIER_MAX_BYTES), primary_key=True
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    record_row_id: MappedColumn[int] = mapped_column(Integer, primary_key=True)
    operation_type: MappedColumn[str] = mapped_column(
        String(8), nullable=False
    )  # "upsert" or "delete"
    vector: MappedColumn[bytes | None] = mapped_column(LargeBinary, nullable=True)
    applied: MappedColumn[bool] = mapped_column(Boolean, nullable=False, default=False)


def _enable_sqlite_foreign_keys(
    dbapi_connection: DBAPIConnection, _record: ConnectionPoolEntry
) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


async def _save_partition_index(
    *,
    create_session: async_sessionmaker[AsyncSession],
    vector_store_name: str,
    partition_uuid: UUID,
    search_engine: VectorSearchEngine,
    engine_lock: AsyncRWLock,
    path: Path,
) -> None:
    """
    Save a partition's index to `path`, mark it saved, and delete its applied pending operations.

    If the partition's row is gone by then, this deletes the saved file instead.

    The caller must hold the partition's write lock. Without it, an `upsert`
    could be applied to the engine between the save and the deletion, and its
    vector would then be in neither the file nor the log.
    """
    async with engine_lock.write_lock():
        await _finish_despite_cancellation(search_engine.save(path))

    async with write_session(create_session) as session:
        # SQLite's write lock holds off a drop until this transaction commits,
        # and the drop then unlinks the file; no matching row means a drop
        # committed first, so the save unlinks the file it wrote.
        saved = await (await session.connection()).execute(
            update(_PartitionRow)
            .where(
                _PartitionRow.vector_store_name == vector_store_name,
                _PartitionRow.partition_uuid == partition_uuid,
            )
            .values(index_saved=True)
        )
        if saved.rowcount == 0:
            await asyncio.to_thread(path.unlink, missing_ok=True)
            return
        # The records table has no vector column, so until the index is saved,
        # an upsert's pending operation is the only durable copy of the upserted
        # vector.
        await session.execute(
            delete(_PendingOperationRow).where(
                _PendingOperationRow.vector_store_name == vector_store_name,
                _PendingOperationRow.partition_uuid == partition_uuid,
                _PendingOperationRow.applied.is_(True),
            )
        )


class SQLiteVectorStorePartition(VectorStorePartition):
    """A partition backed by SQLite and a pluggable vector search engine.

    The `upsert`s and `delete`s of a partition run one at a time, through
    every handle that shares `write_lock`, so the engine gets their changes in
    the order in which they committed. A `query` does not take that lock.
    While an `upsert` replaces a record, a `query` can leave that record out.

    Once the transaction of an `upsert` or a `delete` is closed, a cancellation
    of the call does not stop the rest: the change to the engine, the marking
    of its operations as applied, and any save that it starts. The call raises
    `CancelledError` after that, so an `upsert` or a `delete` that raises it may
    have taken effect. A `query` that is cancelled during its search raises it
    once the search has ended.
    """

    class _KeyFilter:
        """Per-candidate SQL filter using a sync SQLAlchemy session."""

        def __init__(
            self,
            sync_sqlalchemy_engine: Engine,
            records_table: Table,
            filter_expression: ColumnElement[bool],
        ) -> None:
            """Initialize with a sync SQLAlchemy engine, records table, and filter expression."""
            self._sync_sqlalchemy_engine = sync_sqlalchemy_engine
            self._records_table = records_table
            self._filter_expression = filter_expression

            self._cache: dict[int, bool] = {}
            self._session: Session | None = None

        def _get_session(self) -> Session:
            if self._session is None:
                self._session = Session(self._sync_sqlalchemy_engine)
            return self._session

        def __contains__(self, key: object) -> bool:
            """Return whether the key passes the SQL filter."""
            if not isinstance(key, int):
                return False
            if key in self._cache:
                return self._cache[key]

            row = (
                self._get_session()
                .execute(
                    select(self._records_table.c.row_id).where(
                        self._records_table.c.row_id == key,
                        self._filter_expression,
                    )
                )
                .scalar()
            )
            result = row is not None
            self._cache[key] = result
            return result

        def __del__(self) -> None:
            if self._session is not None:
                self._session.close()

    def __init__(
        self,
        *,
        create_session: async_sessionmaker[AsyncSession],
        sync_sqlalchemy_engine: Engine,
        records_table: Table,
        search_engine: VectorSearchEngine,
        engine_lock: AsyncRWLock,
        write_lock: asyncio.Lock,
        vector_store_name: str,
        partition_uuid: UUID,
        store_schema: VectorStoreSchema,
        index_path: Path | None,
        save_threshold: int,
    ) -> None:
        """Initialize a handle on one partition."""
        self._create_session = create_session
        self._sync_sqlalchemy_engine = sync_sqlalchemy_engine
        self._records_table = records_table
        self._search_engine = search_engine
        self._engine_lock = engine_lock
        self._write_lock = write_lock

        self._vector_store_name = vector_store_name
        self._partition_uuid = partition_uuid

        self._store_schema = store_schema

        self._index_path = index_path
        self._save_threshold = save_threshold

    async def _maybe_save_index(self) -> None:
        """Save the index to disk if the number of applied pending operations has reached the threshold.

        The caller must hold the write lock. See `_save_partition_index`.
        """
        if self._index_path is None:
            return

        async with self._create_session() as session:
            count = (
                await session.execute(
                    select(func.count()).where(
                        _PendingOperationRow.vector_store_name
                        == self._vector_store_name,
                        _PendingOperationRow.partition_uuid == self._partition_uuid,
                        _PendingOperationRow.applied.is_(True),
                    )
                )
            ).scalar_one()

        if count >= self._save_threshold:
            await _save_partition_index(
                create_session=self._create_session,
                vector_store_name=self._vector_store_name,
                partition_uuid=self._partition_uuid,
                search_engine=self._search_engine,
                engine_lock=self._engine_lock,
                path=self._index_path,
            )

    @override
    async def upsert(self, *, records: Iterable[Record]) -> None:
        # A call may have a record more than once. Only the last one is stored.
        records = list({record.uuid: record for record in records}.values())
        for record in records:
            validate_declared_properties(
                record.properties, self._store_schema.indexed_properties
            )
            validate_dimensions(record.vector, self._store_schema.vector_dimensions)
        if not records:
            return

        async with self._write_lock:
            async with write_session(self._create_session) as session:
                # Every `upsert` gives the record a new row id, so a key names
                # one version of it. A query that scored the previous version finds
                # no row under its key and drops it, rather than pairing that
                # score with this version's properties.
                replaced_row_ids: list[int] = []
                for batch in batched(
                    [record.uuid for record in records], _MAX_IN_LIST_SIZE
                ):
                    replaced_row_ids.extend(
                        (
                            await session.execute(
                                delete(self._records_table)
                                .where(self._records_table.c.uuid.in_(batch))
                                .returning(self._records_table.c.row_id)
                            )
                        ).scalars()
                    )
                rows = (
                    await session.execute(
                        sqlite_insert(self._records_table).returning(
                            self._records_table.c.uuid, self._records_table.c.row_id
                        ),
                        [
                            {
                                "uuid": record.uuid,
                                **property_column_values(
                                    record.properties,
                                    self._store_schema.indexed_properties,
                                ),
                            }
                            for record in records
                        ],
                    )
                ).all()
                uuid_to_row_id: dict[UUID, int] = {row.uuid: row.row_id for row in rows}

                pending_operation_values = [
                    {
                        "vector_store_name": self._vector_store_name,
                        "partition_uuid": self._partition_uuid,
                        "record_row_id": row_id,
                        "operation_type": "delete",
                        "vector": None,
                        "applied": False,
                    }
                    for row_id in replaced_row_ids
                ] + [
                    {
                        "vector_store_name": self._vector_store_name,
                        "partition_uuid": self._partition_uuid,
                        "record_row_id": uuid_to_row_id[record.uuid],
                        "operation_type": "upsert",
                        "vector": np.array(record.vector, dtype=np.float32).tobytes(),
                        "applied": False,
                    }
                    for record in records
                ]
                upsert_pending_operation = sqlite_insert(_PendingOperationRow)
                await session.execute(
                    upsert_pending_operation.on_conflict_do_update(
                        index_elements=[
                            "vector_store_name",
                            "partition_uuid",
                            "record_row_id",
                        ],
                        set_={
                            "operation_type": upsert_pending_operation.excluded.operation_type,
                            "vector": upsert_pending_operation.excluded.vector,
                            "applied": upsert_pending_operation.excluded.applied,
                        },
                    ),
                    pending_operation_values,
                )

            await _finish_despite_cancellation(
                self._apply_engine_upserts(records, uuid_to_row_id, replaced_row_ids)
            )

    async def _apply_engine_upserts(
        self,
        records: Iterable[Record],
        uuid_to_row_id: Mapping[UUID, int],
        replaced_row_ids: Sequence[int],
    ) -> None:
        """Replace the records' vectors in the engine after the SQLite commit.

        This also marks the operations as applied, and saves the index if the
        threshold is reached. Call it through `_finish_despite_cancellation`,
        because the upsert has committed and a cancellation must not leave the
        engine behind SQLite.
        """
        vectors_by_row_id: dict[int, list[float]] = {
            uuid_to_row_id[record.uuid]: record.vector
            for record in records
            if record.vector is not None
        }

        # One hold for both calls, so no search runs between them.
        async with self._engine_lock.write_lock():
            if replaced_row_ids:
                await self._search_engine.remove(replaced_row_ids)
            if vectors_by_row_id:
                await self._search_engine.add(vectors_by_row_id)

        applied_row_ids = [*replaced_row_ids, *vectors_by_row_id.keys()]
        if not applied_row_ids:
            return

        async with write_session(self._create_session) as session:
            for batch in batched(applied_row_ids, _MAX_IN_LIST_SIZE):
                await session.execute(
                    update(_PendingOperationRow)
                    .where(
                        _PendingOperationRow.vector_store_name
                        == self._vector_store_name,
                        _PendingOperationRow.partition_uuid == self._partition_uuid,
                        _PendingOperationRow.record_row_id.in_(batch),
                        _PendingOperationRow.applied.is_(False),
                    )
                    .values(applied=True)
                )

        await self._maybe_save_index()

    @override
    async def query(
        self,
        *,
        query_vectors: Iterable[Sequence[float]],
        limit: int,
        score_threshold: float | None = None,
        property_filter: FilterExpr | None = None,
    ) -> list[QueryResult]:
        validate_limit(limit)
        query_vectors = list(query_vectors)
        for query_vector in query_vectors:
            validate_query_vector(query_vector, self._store_schema.vector_dimensions)
        validate_score_threshold(score_threshold)

        if property_filter is not None:
            validate_supported_filter(
                property_filter, self._store_schema.indexed_properties
            )

        if not query_vectors:
            return []

        key_filter = self._build_key_filter(property_filter)

        async with self._engine_lock.read_lock():
            search_results = await _finish_despite_cancellation(
                self._search_engine.search(
                    query_vectors, limit=limit, allowed_keys=key_filter
                )
            )

        results: list[QueryResult] = []
        for search_result in search_results:
            if not search_result.matches:
                results.append(QueryResult(matches=[]))
                continue
            matches = await self._build_matches(
                row_id_to_score={m.key: m.score for m in search_result.matches},
                score_threshold=score_threshold,
            )
            results.append(QueryResult(matches=matches))

        return results

    def _build_key_filter(
        self, property_filter: FilterExpr | None
    ) -> _KeyFilter | None:
        if property_filter is None:
            return None

        return SQLiteVectorStorePartition._KeyFilter(
            sync_sqlalchemy_engine=self._sync_sqlalchemy_engine,
            records_table=self._records_table,
            filter_expression=compile_property_filter(
                property_filter,
                self._records_table,
                self._store_schema.indexed_properties,
            ),
        )

    async def _build_matches(
        self,
        row_id_to_score: Mapping[int, float],
        score_threshold: float | None,
    ) -> list[QueryMatch]:
        async with self._create_session() as session:
            matched_rows = []
            for batch in batched(row_id_to_score, _MAX_IN_LIST_SIZE):
                fetch_records = select(
                    self._records_table.c.uuid, self._records_table.c.row_id
                ).where(
                    self._records_table.c.row_id.in_(batch),
                )
                matched_rows.extend((await session.execute(fetch_records)).all())

        higher_is_better = self._store_schema.similarity_metric.higher_is_better
        matches: list[QueryMatch] = []
        for row in matched_rows:
            score = row_id_to_score.get(row.row_id)
            if score is None:
                continue

            if score_threshold is not None and (
                score < score_threshold if higher_is_better else score > score_threshold
            ):
                continue

            matches.append(QueryMatch(score=score, record_uuid=row.uuid))

        matches.sort(
            key=lambda match: match.score,
            reverse=self._store_schema.similarity_metric.higher_is_better,
        )
        return matches

    @override
    async def delete(self, *, record_uuids: Iterable[UUID]) -> None:
        record_uuids = set(record_uuids)
        if not record_uuids:
            return

        async with self._write_lock:
            async with write_session(self._create_session) as session:
                rows = []
                for batch in batched(record_uuids, _MAX_IN_LIST_SIZE):
                    rows.extend(
                        (
                            await session.execute(
                                select(self._records_table.c.row_id).where(
                                    self._records_table.c.uuid.in_(batch),
                                )
                            )
                        ).all()
                    )
                if not rows:
                    return

                record_row_ids = [row.row_id for row in rows]

                upsert_pending_operation = sqlite_insert(_PendingOperationRow)
                await session.execute(
                    upsert_pending_operation.on_conflict_do_update(
                        index_elements=[
                            "vector_store_name",
                            "partition_uuid",
                            "record_row_id",
                        ],
                        set_={
                            "operation_type": upsert_pending_operation.excluded.operation_type,
                            "applied": upsert_pending_operation.excluded.applied,
                        },
                    ),
                    [
                        {
                            "vector_store_name": self._vector_store_name,
                            "partition_uuid": self._partition_uuid,
                            "record_row_id": record_row_id,
                            "operation_type": "delete",
                            "applied": False,
                        }
                        for record_row_id in record_row_ids
                    ],
                )

                for batch in batched(record_uuids, _MAX_IN_LIST_SIZE):
                    await session.execute(
                        delete(self._records_table).where(
                            self._records_table.c.uuid.in_(batch),
                        )
                    )

            await _finish_despite_cancellation(
                self._apply_engine_deletes(record_row_ids)
            )

    async def _apply_engine_deletes(self, record_row_ids: Sequence[int]) -> None:
        """Remove the records' vectors from the engine after the SQLite commit.

        This also marks the operations as applied, and saves the index if the
        threshold is reached. Call it through `_finish_despite_cancellation`,
        because the delete has committed and a cancellation must not leave the
        engine behind SQLite.
        """
        async with self._engine_lock.write_lock():
            await self._search_engine.remove(record_row_ids)
        async with write_session(self._create_session) as session:
            for batch in batched(record_row_ids, _MAX_IN_LIST_SIZE):
                await session.execute(
                    update(_PendingOperationRow)
                    .where(
                        _PendingOperationRow.vector_store_name
                        == self._vector_store_name,
                        _PendingOperationRow.partition_uuid == self._partition_uuid,
                        _PendingOperationRow.record_row_id.in_(batch),
                        _PendingOperationRow.applied.is_(False),
                    )
                    .values(applied=True)
                )
        await self._maybe_save_index()


VectorSearchEngineFactory = Callable[[int, SimilarityMetric], VectorSearchEngine]
"""Callable that creates a VectorSearchEngine given (num_dimensions, similarity_metric)."""


class SQLiteVectorStoreParams(VectorStoreParams):
    """Parameters for constructing a SQLiteVectorStore.

    Stores of different names may share the engine and the index directory.

    Attributes:
        sqlalchemy_engine (AsyncEngine):
            Async SQLAlchemy engine (sqlite+aiosqlite), set up by
            `enable_sqlite_explicit_begin` and `enable_sqlite_foreign_keys`
            at its creation.
        vector_search_engine_factory (Callable[[int, SimilarityMetric], VectorSearchEngine]):
            Factory for creating :class:`VectorSearchEngine` instances.
            Receives `(ndim, metric)` and returns a search engine.
        index_directory (str | None):
            Directory for persisting index files.
            If None, indexes are in-memory only
            (default: None).
        save_threshold (int):
            Number of engine operations before auto-saving the index to disk.
            Only applies when index_directory is set
            (default: 1000).
    """

    sqlalchemy_engine: InstanceOf[AsyncEngine] = Field(
        ...,
        description=(
            "Async SQLAlchemy engine (sqlite+aiosqlite), set up by "
            "enable_sqlite_explicit_begin and enable_sqlite_foreign_keys at its "
            "creation"
        ),
    )
    vector_search_engine_factory: VectorSearchEngineFactory = Field(
        ...,
        description=(
            "Factory for creating VectorSearchEngine instances. "
            "Receives `(ndim, metric)` and returns a search engine"
        ),
    )
    index_directory: str | None = Field(
        None,
        description=(
            "Directory for persisting index files. If None, indexes are in-memory only"
        ),
    )
    save_threshold: int = Field(
        1000,
        description=(
            "Number of engine operations before auto-saving the index to disk. "
            "Only applies when index_directory is set"
        ),
    )

    @field_validator("sqlalchemy_engine")
    @classmethod
    def _validate_engine(cls, engine: AsyncEngine) -> AsyncEngine:
        validate_engine_connections(engine)
        return engine


class SQLiteVectorStore(VectorStore):
    """
    Vector store backed by SQLite + a pluggable vector search engine.

    Each partition gets its own records table and engine instance. A
    declared property is a typed, indexed column of the records table. The
    engine and its index file live in the process that got the partition's
    handle, so one process at a time may use a partition.

    `startup` raises `PendingOperationCorruptError` if an operation in the log
    cannot be replayed. `startup` and `get_partition` raise `IndexLoadError` if
    a partition's saved index cannot be loaded.

    A `startup`, `get_partition`, or `shutdown` that is cancelled while a search
    engine works raises `CancelledError` once that work has finished. The store
    is then not started, or not shut down, and the call can be made again.
    """

    def __init__(self, params: SQLiteVectorStoreParams) -> None:
        """Initialize the vector store with the provided parameters."""
        self._sqlalchemy_engine = params.sqlalchemy_engine
        self._vector_store_name = params.vector_store_name
        self._store_schema = params.store_schema
        self._vector_search_engine_factory = params.vector_search_engine_factory
        # An engine refuses a metric or dimensionality it cannot serve; one
        # built now refuses them before any partition is created.
        self._vector_search_engine_factory(
            self._store_schema.vector_dimensions,
            self._store_schema.similarity_metric,
        )

        self._index_directory = (
            Path(params.index_directory) if params.index_directory else None
        )
        self._save_threshold = params.save_threshold

        self._create_session = async_sessionmaker(
            self._sqlalchemy_engine, expire_on_commit=False
        )
        self._search_engines: dict[UUID, VectorSearchEngine] = {}
        self._engine_locks: dict[UUID, AsyncRWLock] = {}
        self._write_locks: dict[UUID, asyncio.Lock] = {}
        self._sa_metadata = MetaData()

        self._sync_sqlalchemy_engine = create_engine(
            str(self._sqlalchemy_engine.url).replace("aiosqlite", "pysqlite")
        )

        event.listen(
            self._sync_sqlalchemy_engine, "connect", _enable_sqlite_foreign_keys
        )

        self._started = False

    def _require_started(self) -> None:
        if not self._started:
            raise RuntimeError(
                "VectorStore has not been started. Call startup() first."
            )

    @property
    @override
    def store_schema(self) -> VectorStoreSchema:
        return self._store_schema

    @override
    async def prepare(self) -> None:
        if self._index_directory is not None:
            await asyncio.to_thread(create_index_directory, self._index_directory)
        async with self._sqlalchemy_engine.begin() as connection:
            await connection.run_sync(BaseSQLiteVectorStore.metadata.create_all)

    @override
    async def startup(self) -> None:
        if self._started:
            return

        await self._replay_pending_operations()

        self._started = True

    async def _replay_pending_operations(self) -> None:
        """Replay any pending engine operations of this store's partitions."""
        async with self._create_session() as session:
            operations = (
                (
                    await session.execute(
                        select(_PendingOperationRow).where(
                            _PendingOperationRow.vector_store_name
                            == self._vector_store_name
                        )
                    )
                )
                .scalars()
                .all()
            )

        operations_by_partition_uuid: dict[UUID, list[_PendingOperationRow]] = (
            defaultdict(list)
        )
        for operation in operations:
            operations_by_partition_uuid[operation.partition_uuid].append(operation)

        for (
            partition_uuid,
            partition_operations,
        ) in operations_by_partition_uuid.items():
            await self._replay_partition_operations(
                partition_uuid, partition_operations
            )

    async def _replay_partition_operations(
        self,
        partition_uuid: UUID,
        operations: Iterable[_PendingOperationRow],
    ) -> None:
        search_engine = await self._get_or_create_vector_search_engine(partition_uuid)

        # Skipping an operation that cannot be replayed would lose its vector,
        # and nothing would report it, so refuse it. See
        # `PendingOperationCorruptError`.
        upserted_vectors: dict[int, list[float]] = {}
        deleted_row_ids: list[int] = []
        for operation in operations:
            if operation.operation_type == "upsert":
                if operation.vector is None:
                    raise PendingOperationCorruptError(
                        self._vector_store_name,
                        partition_uuid,
                        operation.record_row_id,
                        "upsert with no vector",
                    )
                try:
                    vector = np.frombuffer(operation.vector, dtype=np.float32)
                except ValueError as error:
                    raise PendingOperationCorruptError(
                        self._vector_store_name,
                        partition_uuid,
                        operation.record_row_id,
                        f"vector cannot be decoded: {error}",
                    ) from error
                if vector.size != self._store_schema.vector_dimensions:
                    raise PendingOperationCorruptError(
                        self._vector_store_name,
                        partition_uuid,
                        operation.record_row_id,
                        f"holds a {vector.size}-dimension vector in a "
                        f"{self._store_schema.vector_dimensions}-dimension store",
                    )
                upserted_vectors[operation.record_row_id] = [
                    float(value) for value in vector.flat
                ]
            elif operation.operation_type == "delete":
                deleted_row_ids.append(operation.record_row_id)
            else:
                raise PendingOperationCorruptError(
                    self._vector_store_name,
                    partition_uuid,
                    operation.record_row_id,
                    f"unknown operation_type {operation.operation_type!r}",
                )

        all_row_ids = list(upserted_vectors.keys()) + deleted_row_ids
        if not all_row_ids:
            return

        async with self._engine_lock_for(partition_uuid).write_lock():
            await _finish_despite_cancellation(
                _remove_then_add(search_engine, all_row_ids, upserted_vectors)
            )

        async with write_session(self._create_session) as session:
            for batch in batched(all_row_ids, _MAX_IN_LIST_SIZE):
                await session.execute(
                    update(_PendingOperationRow)
                    .where(
                        _PendingOperationRow.vector_store_name
                        == self._vector_store_name,
                        _PendingOperationRow.partition_uuid == partition_uuid,
                        _PendingOperationRow.record_row_id.in_(batch),
                    )
                    .values(applied=True)
                )

    @override
    async def shutdown(self) -> None:
        self._require_started()
        if self._index_directory is not None:
            for partition_uuid, search_engine in self._search_engines.items():
                path = self._index_path(partition_uuid)
                assert path is not None
                async with self._write_lock_for(partition_uuid):
                    await _save_partition_index(
                        create_session=self._create_session,
                        vector_store_name=self._vector_store_name,
                        partition_uuid=partition_uuid,
                        search_engine=search_engine,
                        engine_lock=self._engine_lock_for(partition_uuid),
                        path=path,
                    )
        self._search_engines.clear()
        self._engine_locks.clear()
        self._write_locks.clear()
        self._sync_sqlalchemy_engine.dispose()
        self._started = False

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        self._require_started()
        async with write_session(self._create_session) as session:
            await session.execute(
                sqlite_insert(_PartitionRow)
                .values(
                    partition_uuid=partition_uuid,
                    vector_store_name=self._vector_store_name,
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        _PartitionRow.vector_store_name,
                        _PartitionRow.partition_uuid,
                    ]
                )
            )
            connection = await session.connection()
            await connection.run_sync(
                self._sa_metadata.create_all,
                tables=[self._records_table(partition_uuid)],
            )

    @override
    async def get_partition(self, partition_uuid: UUID) -> SQLiteVectorStorePartition:
        self._require_started()
        index_path = self._index_path(partition_uuid)
        return SQLiteVectorStorePartition(
            create_session=self._create_session,
            sync_sqlalchemy_engine=self._sync_sqlalchemy_engine,
            records_table=self._records_table(partition_uuid),
            search_engine=await self._get_or_create_vector_search_engine(
                partition_uuid
            ),
            engine_lock=self._engine_lock_for(partition_uuid),
            write_lock=self._write_lock_for(partition_uuid),
            vector_store_name=self._vector_store_name,
            partition_uuid=partition_uuid,
            store_schema=self._store_schema,
            index_path=index_path,
            save_threshold=self._save_threshold,
        )

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        # A partition's records live in its own table and index, which
        # drop_partition removes.
        return False

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        # The partition's pending operations are deleted with its row by the
        # foreign key's cascade.
        self._require_started()
        records_table = self._records_table(partition_uuid)
        async with write_session(self._create_session) as session:
            await session.execute(
                delete(_PartitionRow).where(
                    _PartitionRow.vector_store_name == self._vector_store_name,
                    _PartitionRow.partition_uuid == partition_uuid,
                )
            )
            connection = await session.connection()
            await connection.run_sync(
                self._sa_metadata.drop_all, tables=[records_table]
            )
        self._sa_metadata.remove(records_table)
        self._search_engines.pop(partition_uuid, None)
        self._engine_locks.pop(partition_uuid, None)
        self._write_locks.pop(partition_uuid, None)

        # A save that starts after this commit unlinks its own file.
        index_path = self._index_path(partition_uuid)
        if index_path is not None:
            await asyncio.to_thread(index_path.unlink, missing_ok=True)
            # An interrupted save can leave a temp file. A save in progress
            # writes its temp file at the same path, so removing the file can
            # make that save fail, which loses nothing because the partition
            # is dropped.
            await asyncio.to_thread(remove_stale_index_temp_file, index_path)

    # Helpers.

    def _partition_prefix(self, partition_uuid: UUID) -> str:
        """
        Unique prefix for the native resources of the store's partition.

        The fixed-length hex of the partition UUID precedes the store's name.
        Only names continuing `vector_store_sqlite_` with a hex digit can
        share the prefix.
        """
        return f"vector_store_sqlite_{partition_uuid.hex}_{self._vector_store_name}"

    def _records_table(self, partition_uuid: UUID) -> Table:
        """The partition's records table, built once per partition."""
        name = f"{self._partition_prefix(partition_uuid)}_rc"
        records_table = self._sa_metadata.tables.get(name)
        if records_table is not None:
            return records_table
        records_table = Table(
            name,
            self._sa_metadata,
            Column("row_id", Integer, primary_key=True, autoincrement=True),
            Column("uuid", Uuid, nullable=False, unique=True),
            *property_columns(self._store_schema.indexed_properties),
            # Without AUTOINCREMENT, SQLite gives the row_id of a deleted highest
            # row to the next insert. query() resolves scored keys to rows without
            # a lock, so a scored key could resolve to a record other than the one
            # the engine scored.
            sqlite_autoincrement=True,
        )
        property_indexes(records_table, self._store_schema.indexed_properties)
        return records_table

    def _engine_lock_for(self, partition_uuid: UUID) -> AsyncRWLock:
        """Get or create the lock that guards a partition's search engine.

        A search takes the read side, and every other engine call takes the
        write side. The holder keeps the lock until its engine calls have
        finished, threads included, even if it is cancelled (see
        `_finish_despite_cancellation`). Every handle on the partition shares
        the lock. It is removed together with the engine, by `drop_partition`
        and `shutdown`.
        """
        return self._engine_locks.setdefault(partition_uuid, AsyncRWLock())

    def _write_lock_for(self, partition_uuid: UUID) -> asyncio.Lock:
        """Get or create the lock that makes a partition's `upsert`s and `delete`s run one at a time.

        Each holds it from before its transaction until it has changed the
        engine, marked its operations as applied, and finished any save that
        it started, so the engine gets the changes in the order in which they
        committed. A save holds it until the trim, so no operation is applied
        between the index file and the trim. Every handle on the partition
        shares the lock. It is removed together with the engine, by
        `drop_partition` and `shutdown`.
        """
        return self._write_locks.setdefault(partition_uuid, asyncio.Lock())

    def _index_path(self, partition_uuid: UUID) -> Path | None:
        """Return the on-disk index path for a partition, or None if in-memory."""
        if self._index_directory is None:
            return None
        return self._index_directory / f"{self._partition_prefix(partition_uuid)}.idx"

    async def _get_or_create_vector_search_engine(
        self, partition_uuid: UUID
    ) -> VectorSearchEngine:
        if partition_uuid in self._search_engines:
            return self._search_engines[partition_uuid]

        search_engine = self._vector_search_engine_factory(
            self._store_schema.vector_dimensions,
            self._store_schema.similarity_metric,
        )

        index_path = self._index_path(partition_uuid)
        if index_path is not None:
            async with self._create_session() as session:
                saved = (
                    await session.execute(
                        select(_PartitionRow.index_saved).where(
                            _PartitionRow.vector_store_name == self._vector_store_name,
                            _PartitionRow.partition_uuid == partition_uuid,
                        )
                    )
                ).scalar_one_or_none()

            if saved:
                # `load` does not document what it raises, so this catches
                # every `Exception`.
                try:
                    async with self._engine_lock_for(partition_uuid).write_lock():
                        await _finish_despite_cancellation(
                            search_engine.load(index_path)
                        )
                except Exception as e:
                    raise IndexLoadError(
                        self._vector_store_name, partition_uuid, index_path
                    ) from e

        # Every handle on a partition shares one engine: concurrent calls
        # that each build an engine all return the engine cached first.
        return self._search_engines.setdefault(partition_uuid, search_engine)


async def _finish_despite_cancellation[T](work: Coroutine[None, None, T]) -> T:
    """Wait for `work` to end, then return its result or raise its error.

    If the caller is cancelled in the meantime, this still waits for `work`,
    however many times the caller is cancelled, and then raises
    `CancelledError`. An error of `work` is then logged, not raised. A lock that
    the caller holds around this call is therefore held until `work` and its
    threads have ended.

    The cancellation is not taken back, so `asyncio.timeout` and task groups
    work as usual. A cancellation of every task, as at the end of
    `asyncio.run`, also stops `work`.
    """
    task = asyncio.create_task(work)
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError as cancelled:
            cancellation = cancelled
    if cancellation is None:
        return task.result()
    if not task.cancelled() and (failure := task.exception()) is not None:
        logger.error(
            "Search engine work failed after its caller was cancelled. If it was "
            "an upsert or a delete, searches may not show the change until the "
            "next startup.",
            exc_info=failure,
        )
    raise cancellation


async def _remove_then_add(
    search_engine: VectorSearchEngine,
    keys: Sequence[int],
    vectors: Mapping[int, Sequence[float]],
) -> None:
    """Remove `keys` from the search engine, then add `vectors`, skipping either if empty."""
    if keys:
        await search_engine.remove(keys)
    if vectors:
        await search_engine.add(vectors)
