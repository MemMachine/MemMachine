"""
An ingot store in a relational database, through SQLAlchemy.

Each partition is a numbered log of changes, kept compacted. An add is a
change row, with its ingot in a row of its own while the ingot is live. A
deletion deletes the add, and its ingot with it, and writes a tombstone,
which stays only while a job references it. A counter on the partition's row
numbers the partition's changes, and every add, deletion, and purge batch of
a partition locks that row first, so they take turns. Each change gets one
job for each registered consumer, in the change's transaction. A claim is a
lease on a batch of one partition's jobs of both kinds, fenced by a claim
generation, taken by one short write and ended by others.
"""

import json
import logging
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import override
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, InstanceOf, JsonValue, field_validator
from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    ColumnElement,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    Interval,
    LargeBinary,
    Row,
    Select,
    SQLColumnExpression,
    String,
    UniqueConstraint,
    Uuid,
    and_,
    any_,
    case,
    delete,
    exists,
    func,
    insert,
    literal,
    literal_column,
    select,
    text,
    true,
    union_all,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.orm import (
    DeclarativeBase,
    InstrumentedAttribute,
    MappedColumn,
    mapped_column,
)

from memmachine_server.common.metrics_factory import MetricsFactory, OperationTracker
from memmachine_server.common.properties_json import (
    decode_properties,
    encode_properties,
)
from memmachine_server.common.sql import validate_engine_connections, write_connection
from memmachine_server.common.utils import ensure_tz_aware

from .data_types import (
    _CONSUMER_NAME_MAX_BYTES,
    _CONTENT_KIND_MAX_BYTES,
    DeleteJob,
    Ingot,
    IngotAlreadyExistsError,
    IngotRecord,
    IngotTooLargeError,
    JobClaimStaleError,
    PartitionDroppedError,
    RequestTooLargeError,
    validate_consumer_name,
    validate_content_kind,
)
from .ingot_store import (
    IngotStore,
    IngotStorePartition,
    JobBatch,
)

logger = logging.getLogger(__name__)

_JSON_AUTO = JSON().with_variant(JSONB, "postgresql")

# The first SQLite with RETURNING and materialized common table expressions,
# which the store uses.
_MIN_SQLITE_VERSION = (3, 35)

# The kinds of change, and of the jobs that deliver them.
_ADD = "add"
_DELETE = "delete"


class BaseIngotStore(DeclarativeBase):
    """Base class for ingot store tables."""


class PartitionRow(BaseIngotStore):
    """
    One row per created partition.

    Every add, deletion, and purge batch of the partition locks the row
    first, in the mode an update takes, so they take turns. A backfill batch
    locks it in a shared mode, which they wait for and which waits for them.
    Dropping the partition deletes the row, and its backfill marks by
    cascade.
    """

    __tablename__ = "ingot_store_pt"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    # The number of the partition's latest change, 0 before its first. Each
    # change takes the next number.
    last_seq: MappedColumn[int] = mapped_column(BigInteger, nullable=False, default=0)
    # How far the purge's walk got: it deleted the partition's changes
    # numbered at or below it. NULL until its first batch.
    changes_purged_through: MappedColumn[int | None] = mapped_column(
        BigInteger, nullable=True
    )


class ConsumerRow(BaseIngotStore):
    """
    A registered consumer.

    Unregistering it deletes its jobs and its backfill marks, by cascade.
    """

    __tablename__ = "ingot_store_cs"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )


class BackfillRow(BaseIngotStore):
    """
    A consumer's backfill of one partition: add jobs for the partition's ingots accepted before the consumer's registration.

    The backfill walks the partition's changes in number order. The row is
    deleted when the walk passes its end, with its consumer, and with its
    partition's row.
    """

    __tablename__ = "ingot_store_bf"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    # The partition's latest change number at the registration, where the
    # walk ends.
    through_seq: MappedColumn[int] = mapped_column(BigInteger, nullable=False)
    # How far the walk got: it passed the changes numbered at or below it.
    walked_seq: MappedColumn[int] = mapped_column(BigInteger, nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["consumer_name"],
            ["ingot_store_cs.consumer_name"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["partition_uuid"],
            ["ingot_store_pt.partition_uuid"],
            ondelete="CASCADE",
        ),
        # A row exists only while its walk has changes left to pass.
        CheckConstraint("walked_seq < through_seq", name="ingot_store_bf__walk"),
        # Serves the cascade from the partition's row.
        Index("ingot_store_bf__pu", "partition_uuid"),
    )


class ChangeRow(BaseIngotStore):
    """
    A change to a partition: the add of an ingot, while the ingot is live, or a deletion's tombstone.

    A deletion deletes its ingot's add, and the add's ingot and jobs by
    cascade. A tombstone stays while a job references it.
    """

    __tablename__ = "ingot_store_ch"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    # The change's number, from its partition's counter: unique within the
    # partition across both kinds, and in the order the partition's writes
    # took their turns.
    seq: MappedColumn[int] = mapped_column(BigInteger, primary_key=True)
    kind: MappedColumn[str] = mapped_column(String(6), nullable=False)
    # The incarnation the change starts or ends.
    incarnation_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)

    # No foreign key to the partition's row: the purge deletes a partition's
    # changes in bounded batches, and the drop deletes the row alone.
    __table_args__ = (
        CheckConstraint("kind IN ('add', 'delete')", name="ingot_store_ch__kind"),
        # At most one add and one deletion of an incarnation, and the jobs'
        # foreign key. The store mints incarnations at random, so they are
        # unique without their partition, and the deletion of adds, the
        # jobs' foreign key, and tombstone lookups name the incarnation alone.
        UniqueConstraint("incarnation_uuid", "kind", name="ingot_store_ch__in_kd"),
    )


class IngotRow(BaseIngotStore):
    """
    A live ingot, the content of an add.

    Keyed by its add's number, and deleted with its add, by cascade.
    """

    __tablename__ = "ingot_store_ig"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    # The number of the ingot's add.
    seq: MappedColumn[int] = mapped_column(BigInteger, primary_key=True)
    ingot_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    incarnation_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    # When the store accepted the ingot, on the database clock.
    added_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    content_kind: MappedColumn[str] = mapped_column(
        String(_CONTENT_KIND_MAX_BYTES), nullable=False
    )
    content: MappedColumn[bytes] = mapped_column(LargeBinary, nullable=False)
    properties: MappedColumn[dict[str, JsonValue]] = mapped_column(
        _JSON_AUTO, nullable=False
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["partition_uuid", "seq"],
            ["ingot_store_ch.partition_uuid", "ingot_store_ch.seq"],
            ondelete="CASCADE",
        ),
        # Refuses a UUID a live ingot of the partition holds. Ingot UUIDs are
        # the caller's, so they are unique within a partition alone.
        UniqueConstraint("partition_uuid", "ingot_uuid", name="ingot_store_ig__pu_iu"),
        # Serves reads by incarnation, which name the incarnation alone.
        UniqueConstraint("incarnation_uuid", name="ingot_store_ig__in"),
    )


class JobRow(BaseIngotStore):
    """
    A consumer's job for one change: an add's ingot to process in one pass, or a deletion's incarnation whose data the consumer removes in two, the second after the store's second-pass delay.

    Deleted when its last pass completes, with its change, and with its
    consumer.
    """

    __tablename__ = "ingot_store_jb"

    # The job's handle for the claim that holds it: a claim takes jobs by
    # their UUIDs, and its batch renews and ends them by UUID and claim
    # generation together. The store mints it at random, so it is unique
    # without its partition. Anything that names a job beyond its claim,
    # such as a log line or another table, uses its incarnation, kind, and
    # consumer.
    job_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), nullable=False
    )
    incarnation_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    kind: MappedColumn[str] = mapped_column(String(6), nullable=False)
    # The job's passes done: an add's job has one pass and a deletion's two,
    # and the job is deleted when its last completes.
    passes_completed: MappedColumn[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    # When a claim may take the job: once written, once the second-pass delay
    # has passed since its first pass, once an open claim's lease and then
    # the backoff have passed, or once the backoff after a failed claim has
    # passed.
    claimable_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # Claims taken since the job's last pass, the open one included.
    attempts_without_progress: MappedColumn[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    # Advanced by each claim, to one more than the largest among its jobs,
    # and by each end that keeps the job, so a renewal or an end acts only
    # under the claim that holds the job, and once.
    claim_generation: MappedColumn[int] = mapped_column(
        BigInteger, nullable=False, default=0
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["incarnation_uuid", "kind"],
            ["ingot_store_ch.incarnation_uuid", "ingot_store_ch.kind"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["consumer_name"],
            ["ingot_store_cs.consumer_name"],
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "passes_completed = 0 OR (kind = 'delete' AND passes_completed = 1)",
            name="ingot_store_jb__passes",
        ),
        # One job per change and consumer. Led by the change's incarnation,
        # so it serves the cascade from a change and the lookup of a
        # tombstone's jobs, which name the incarnation alone.
        UniqueConstraint(
            "incarnation_uuid", "kind", "consumer_name", name="ingot_store_jb__in_kd_cn"
        ),
        # Serves the choice of a claim's partition, and the unregistration's
        # cascade.
        Index("ingot_store_jb__cn_ca", "consumer_name", "claimable_at"),
        # Serves a claim's jobs of one partition.
        Index(
            "ingot_store_jb__cn_pu_ca",
            "consumer_name",
            "partition_uuid",
            "claimable_at",
        ),
    )


class SQLAlchemyIngotStoreParams(BaseModel):
    """
    Parameters for SQLAlchemyIngotStore.

    Attributes:
        engine (AsyncEngine):
            Async SQLAlchemy engine, on PostgreSQL or SQLite. On SQLite it
            must enforce foreign keys on every connection, registered at
            engine creation (enable_sqlite_foreign_keys): the store relies on
            the jobs' cascades and does not verify enforcement. It must also
            begin its transactions explicitly, set up at engine creation
            (enable_sqlite_explicit_begin): the store's write transactions
            take SQLite's write lock at BEGIN.
        metrics_factory (MetricsFactory | None):
            An instance of MetricsFactory for collecting usage metrics
            (default: None).
        second_pass_delay_seconds (int):
            Seconds from a deletion job's first pass until its second comes
            due, on the database clock. It must exceed, by a wide margin, the
            longest a consumer's write can be in flight after the renewal
            before it.
        max_ingots_per_request (int):
            The most ingots an add, or UUIDs a deletion, holds
            (default: 1000).
        max_ingot_bytes (int):
            The largest ingot an add accepts: its content's bytes and its
            properties' encoded bytes (default: 1048576).
        max_request_bytes (int):
            The most bytes of ingots an add holds (default: 16777216).
        max_claim_attempts (int):
            The most claims on a job since its last pass, after which the job
            is no longer claimed (default: 10).
        base_claim_retry_backoff_seconds (int):
            Seconds before a job is claimable again after a failed claim, or
            after the lease of a claim never ended, doubled for each further
            attempt (default: 30).
        max_claim_retry_backoff_seconds (int):
            The longest the claim retry backoff grows to (default: 86400).
        purge_max_rows (int):
            The most changes a purge call finds and deletes. Each change's
            jobs are deleted with it by cascade, so a call's transaction
            scales with the registered consumers too (default: 10000).
    """

    engine: InstanceOf[AsyncEngine] = Field(
        ...,
        description=(
            "Async SQLAlchemy engine, on PostgreSQL or SQLite. On SQLite it "
            "must enforce foreign keys on every connection, registered at "
            "engine creation (enable_sqlite_foreign_keys): the store relies on "
            "the jobs' cascades and does not verify enforcement. It must also "
            "begin its transactions explicitly, set up at engine creation "
            "(enable_sqlite_explicit_begin): the store's write transactions "
            "take SQLite's write lock at BEGIN"
        ),
    )
    metrics_factory: InstanceOf[MetricsFactory] | None = Field(
        None,
        description="An instance of MetricsFactory for collecting usage metrics",
    )
    second_pass_delay_seconds: int = Field(
        ...,
        ge=0,
        description=(
            "Seconds from a deletion job's first pass until its second comes "
            "due, on the database clock. It must exceed, by a wide margin, the "
            "longest a consumer's write can be in flight after the renewal "
            "before it"
        ),
    )
    max_ingots_per_request: int = Field(
        1000,
        gt=0,
        description="The most ingots an add, or UUIDs a deletion, holds",
    )
    max_ingot_bytes: int = Field(
        1_048_576,
        gt=0,
        description=(
            "The largest ingot an add accepts: its content's bytes and its "
            "properties' encoded bytes"
        ),
    )
    max_request_bytes: int = Field(
        16_777_216,
        gt=0,
        description="The most bytes of ingots an add holds",
    )
    max_claim_attempts: int = Field(
        10,
        gt=0,
        description=(
            "The most claims on a job since its last pass, after which the job "
            "is no longer claimed"
        ),
    )
    base_claim_retry_backoff_seconds: int = Field(
        30,
        gt=0,
        description=(
            "Seconds before a job is claimable again after a failed claim, or "
            "after the lease of a claim never ended, doubled for each further "
            "attempt"
        ),
    )
    max_claim_retry_backoff_seconds: int = Field(
        86400, gt=0, description="The longest the claim retry backoff grows to"
    )
    purge_max_rows: int = Field(
        10_000,
        gt=0,
        description=(
            "The most changes a purge call finds and deletes. Each change's "
            "jobs are deleted with it by cascade, so a call's transaction "
            "scales with the registered consumers too"
        ),
    )

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, engine: AsyncEngine) -> AsyncEngine:
        if engine.dialect.name not in ("postgresql", "sqlite"):
            raise ValueError(
                f"Engine uses the {engine.dialect.name} dialect, which the store "
                "does not support. Use PostgreSQL or SQLite."
            )
        # The store's arbitration needs every transaction on its own
        # connection to one database.
        validate_engine_connections(engine)
        if (
            engine.dialect.name == "sqlite"
            and sqlite3.sqlite_version_info < _MIN_SQLITE_VERSION
        ):
            minimum = ".".join(str(part) for part in _MIN_SQLITE_VERSION)
            raise ValueError(
                f"SQLite runtime {sqlite3.sqlite_version} lacks the RETURNING "
                f"support the store depends on. Use SQLite {minimum} or newer."
            )
        return engine


@dataclass(frozen=True)
class _ClaimSettings:
    """What every claim of a store needs to end itself."""

    engine: AsyncEngine = field(repr=False, compare=False)
    tracker: OperationTracker = field(repr=False, compare=False)
    max_claim_attempts: int
    base_claim_retry_backoff_seconds: int
    max_claim_retry_backoff_seconds: int
    second_pass_delay_seconds: int


class SQLAlchemyIngotStorePartition(IngotStorePartition):
    """A handle on one partition's ingots, whose methods read and write the store's tables directly."""

    def __init__(
        self,
        partition_uuid: UUID,
        params: SQLAlchemyIngotStoreParams,
        tracker: OperationTracker,
    ) -> None:
        """Initialize with a partition, the store's parameters, and the store's tracker."""
        # Change rows are keyed by the partition's UUID, so the handle reaches
        # its partition's rows alone.
        self._partition_uuid = partition_uuid
        self._engine = params.engine
        self._max_ingots_per_request = params.max_ingots_per_request
        self._max_ingot_bytes = params.max_ingot_bytes
        self._max_request_bytes = params.max_request_bytes
        self._tracker = tracker
        self._is_sqlite = self._engine.dialect.name == "sqlite"

    @override
    async def add(self, ingots: Iterable[Ingot]) -> list[IngotRecord]:
        ingots = list(ingots)
        if not ingots:
            return []
        encoded_properties = self._check_add_request(ingots)

        incarnation_uuids = {ingot.ingot_uuid: uuid4() for ingot in ingots}
        try:
            async with (
                self._tracker("add"),
                write_connection(self._engine) as connection,
            ):
                # Taking the numbers locks the partition's row, so the add
                # takes its turn among the partition's writes.
                last_seq = (
                    await connection.execute(
                        update(PartitionRow)
                        .where(PartitionRow.partition_uuid == self._partition_uuid)
                        .values(last_seq=PartitionRow.last_seq + len(ingots))
                        .returning(PartitionRow.last_seq)
                    )
                ).scalar_one_or_none()
                if last_seq is None:
                    raise PartitionDroppedError(self._partition_uuid)
                first_seq = last_seq - len(ingots) + 1
                await connection.execute(
                    insert(ChangeRow),
                    [
                        {
                            "partition_uuid": self._partition_uuid,
                            "seq": first_seq + i,
                            "kind": _ADD,
                            "incarnation_uuid": incarnation_uuids[ingot.ingot_uuid],
                        }
                        for i, ingot in enumerate(ingots)
                    ],
                )
                inserted = (
                    await connection.execute(
                        # Matched to the ingots by UUID: asking for the
                        # returned rows in the request's order makes
                        # SQLAlchemy insert one row per statement on SQLite.
                        insert(IngotRow).returning(
                            IngotRow.ingot_uuid, IngotRow.added_at
                        ),
                        [
                            {
                                "partition_uuid": self._partition_uuid,
                                "seq": first_seq + i,
                                "ingot_uuid": ingot.ingot_uuid,
                                "incarnation_uuid": incarnation_uuids[ingot.ingot_uuid],
                                "content_kind": ingot.content_kind,
                                "content": ingot.content,
                                "properties": encoded_properties[i],
                            }
                            for i, ingot in enumerate(ingots)
                        ],
                    )
                ).all()
                await _insert_jobs(
                    connection,
                    self._partition_uuid,
                    _ADD,
                    incarnation_uuids.values(),
                    await _consumer_names(connection),
                )
        except IntegrityError as err:
            existing = await self._live_ingot_uuids(
                ingot.ingot_uuid for ingot in ingots
            )
            if existing:
                raise IngotAlreadyExistsError(existing) from err
            raise

        added_at = {row.ingot_uuid: ensure_tz_aware(row.added_at) for row in inserted}
        return [
            IngotRecord(
                ingot=ingot,
                incarnation_uuid=incarnation_uuids[ingot.ingot_uuid],
                added_at=added_at[ingot.ingot_uuid],
            )
            for ingot in ingots
        ]

    def _check_add_request(
        self, ingots: Sequence[Ingot]
    ) -> list[dict[str, dict[str, bool | int | float | str]]]:
        """Refuse an add request the store does not accept, on the ingots alone; return each ingot's encoded properties."""
        if len(ingots) > self._max_ingots_per_request:
            raise RequestTooLargeError(
                unit="ingots",
                requested=len(ingots),
                maximum=self._max_ingots_per_request,
            )
        if len({ingot.ingot_uuid for ingot in ingots}) < len(ingots):
            raise ValueError("The request holds two ingots under one UUID")
        encoded_properties = []
        sizes = []
        for ingot in ingots:
            validate_content_kind(ingot.content_kind)
            encoded = encode_properties(ingot.properties)
            encoded_properties.append(encoded)
            sizes.append(len(ingot.content) + len(json.dumps(encoded).encode()))
        too_large = [
            ingot.ingot_uuid
            for ingot, size in zip(ingots, sizes, strict=True)
            if size > self._max_ingot_bytes
        ]
        if too_large:
            raise IngotTooLargeError(too_large, maximum_bytes=self._max_ingot_bytes)
        if sum(sizes) > self._max_request_bytes:
            raise RequestTooLargeError(
                unit="bytes", requested=sum(sizes), maximum=self._max_request_bytes
            )
        return encoded_properties

    async def _live_ingot_uuids(self, ingot_uuids: Iterable[UUID]) -> set[UUID]:
        """Which of the UUIDs live ingots of the partition hold."""
        async with self._engine.connect() as connection:
            rows = await connection.execute(
                _restrict_to_keys(
                    select(IngotRow.ingot_uuid).where(
                        IngotRow.partition_uuid == self._partition_uuid
                    ),
                    IngotRow.ingot_uuid,
                    set(ingot_uuids),
                    is_sqlite=self._is_sqlite,
                )
            )
            return set(rows.scalars())

    @override
    async def delete(self, ingot_uuids: Iterable[UUID]) -> None:
        ingot_uuids = set(ingot_uuids)
        if not ingot_uuids:
            return
        if len(ingot_uuids) > self._max_ingots_per_request:
            raise RequestTooLargeError(
                unit="ingots",
                requested=len(ingot_uuids),
                maximum=self._max_ingots_per_request,
            )

        async with (
            self._tracker("delete"),
            write_connection(self._engine) as connection,
        ):
            # The partition's row is locked first, in the mode taking numbers
            # locks it in, so the deletion takes its turn among the
            # partition's writes. A dropped partition has no row, and no
            # ingots.
            last_seq = (
                await connection.execute(
                    select(PartitionRow.last_seq)
                    .where(PartitionRow.partition_uuid == self._partition_uuid)
                    .with_for_update(key_share=True)
                )
            ).scalar_one_or_none()
            if last_seq is None:
                return
            # One lookup per key, so the planner chooses its plan for one key
            # at a time.
            deleted = list(
                (
                    await connection.execute(
                        _restrict_to_keys(
                            select(IngotRow.incarnation_uuid).where(
                                IngotRow.partition_uuid == self._partition_uuid
                            ),
                            IngotRow.ingot_uuid,
                            ingot_uuids,
                            is_sqlite=self._is_sqlite,
                        )
                    )
                ).scalars()
            )
            if not deleted:
                return
            await connection.execute(
                update(PartitionRow)
                .where(PartitionRow.partition_uuid == self._partition_uuid)
                .values(last_seq=last_seq + len(deleted))
            )
            # Deleted by incarnation, through the index it leads. The cascades
            # delete the adds' ingots and jobs.
            await connection.execute(
                delete(ChangeRow).where(
                    _by_incarnation(set(deleted), _ADD, is_sqlite=self._is_sqlite)
                )
            )
            consumer_names = await _consumer_names(connection)
            if not consumer_names:
                # A tombstone is kept only while a job references it.
                return
            await connection.execute(
                insert(ChangeRow),
                [
                    {
                        "partition_uuid": self._partition_uuid,
                        "seq": last_seq + 1 + i,
                        "kind": _DELETE,
                        "incarnation_uuid": incarnation_uuid,
                    }
                    for i, incarnation_uuid in enumerate(deleted)
                ],
            )
            await _insert_jobs(
                connection, self._partition_uuid, _DELETE, deleted, consumer_names
            )

    @override
    async def get_by_incarnation(
        self, incarnation_uuids: Iterable[UUID]
    ) -> dict[UUID, IngotRecord]:
        incarnation_uuids = set(incarnation_uuids)
        if not incarnation_uuids:
            return {}

        async with (
            self._tracker("get_by_incarnation"),
            self._engine.connect() as connection,
        ):
            # Looked up by incarnation alone, and kept only where they are the
            # partition's: a condition on the partition would let a plan read
            # the partition's ingots through their primary key instead.
            rows = await connection.execute(
                select(*_RECORD_COLUMNS, IngotRow.partition_uuid).where(
                    _ingots_of(incarnation_uuids, is_sqlite=self._is_sqlite)
                )
            )
            return {
                row.incarnation_uuid: _record_from_row(row)
                for row in rows
                if row.partition_uuid == self._partition_uuid
            }


class SQLAlchemyIngotStore(IngotStore):
    """
    An ingot store in a relational database.

    No transaction stays open while a consumer runs a batch. A claim that takes
    a job's last attempt is reported, and so is its failure. The job then
    stays unclaimed until its change or its partition is deleted, or an
    operator resets its attempts.
    """

    def __init__(self, params: SQLAlchemyIngotStoreParams) -> None:
        """Initialize with the provided parameters."""
        self._params = params
        self._engine = params.engine
        self._is_sqlite = self._engine.dialect.name == "sqlite"
        self._tracker = OperationTracker(
            params.metrics_factory, prefix="ingot_store_sqlalchemy"
        )
        self._purge_max_rows = params.purge_max_rows
        self._claim_settings = _ClaimSettings(
            engine=self._engine,
            tracker=self._tracker,
            max_claim_attempts=params.max_claim_attempts,
            base_claim_retry_backoff_seconds=params.base_claim_retry_backoff_seconds,
            max_claim_retry_backoff_seconds=params.max_claim_retry_backoff_seconds,
            second_pass_delay_seconds=params.second_pass_delay_seconds,
        )

    # Lifecycle

    @override
    async def prepare(self) -> None:
        async with self._tracker("prepare"), self._engine.begin() as connection:
            await connection.run_sync(BaseIngotStore.metadata.create_all)

    @override
    async def startup(self) -> None:
        pass

    # Consumers

    @override
    async def register_consumer(self, consumer_name: str) -> None:
        validate_consumer_name(consumer_name)
        async with (
            self._tracker("register_consumer"),
            write_connection(self._engine) as connection,
        ):
            if await _is_registered(connection, consumer_name):
                return
            await self._lock_out_writers(connection)
            if await _is_registered(connection, consumer_name):
                return
            await connection.execute(
                insert(ConsumerRow).values(consumer_name=consumer_name)
            )
            # Every partition with changes gets a backfill ending at its
            # latest change. No add runs while the lock is held, so every add
            # after it writes the consumer's job itself.
            await connection.execute(
                insert(BackfillRow).from_select(
                    [
                        BackfillRow.consumer_name,
                        BackfillRow.partition_uuid,
                        BackfillRow.through_seq,
                        BackfillRow.walked_seq,
                    ],
                    select(
                        literal(consumer_name, String(_CONSUMER_NAME_MAX_BYTES)),
                        PartitionRow.partition_uuid,
                        PartitionRow.last_seq,
                        literal(0, BigInteger),
                    ).where(PartitionRow.last_seq > 0),
                )
            )

    @override
    async def unregister_consumer(self, consumer_name: str) -> None:
        validate_consumer_name(consumer_name)
        async with (
            self._tracker("unregister_consumer"),
            write_connection(self._engine) as connection,
        ):
            if not await _is_registered(connection, consumer_name):
                return
            await self._lock_out_writers(connection)
            # The tombstones the consumer's delete jobs reference, the only
            # ones the unregistration can leave unreferenced. They are locked
            # before the jobs, in number order within each partition, as the
            # purge and the jobs' ends lock them.
            tombstones: dict[UUID, set[UUID]] = {}
            for partition_uuid, incarnation_uuid in await connection.execute(
                select(JobRow.partition_uuid, JobRow.incarnation_uuid).where(
                    JobRow.consumer_name == consumer_name,
                    _kind_is(JobRow.kind, _DELETE),
                )
            ):
                tombstones.setdefault(partition_uuid, set()).add(incarnation_uuid)
            for partition_uuid in sorted(tombstones):
                await _lock_tombstones(connection, tombstones[partition_uuid])
            # The cascades delete the consumer's jobs and backfills.
            await connection.execute(
                delete(ConsumerRow).where(ConsumerRow.consumer_name == consumer_name)
            )
            for incarnation_uuids in tombstones.values():
                await _delete_unreferenced_tombstones(connection, incarnation_uuids)

    async def _lock_out_writers(self, connection: AsyncConnection) -> None:
        """
        Wait for the adds and deletions in flight, and hold off new ones until the transaction ends.

        Each takes a lock on the partitions' table, by updating a partition's
        row, that this lock conflicts with. On SQLite the write transaction
        holds the database's write lock from BEGIN already.
        """
        if self._is_sqlite:
            return
        await connection.execute(
            text(f"LOCK TABLE {PartitionRow.__tablename__} IN SHARE ROW EXCLUSIVE MODE")
        )

    @override
    async def backfill(self, consumer_name: str, *, limit: int) -> bool:
        if limit < 1:
            raise ValueError(f"Backfill limit {limit} must be at least 1")
        async with (
            self._tracker("backfill"),
            write_connection(self._engine) as connection,
        ):
            if not await _is_registered(connection, consumer_name):
                raise ValueError(f"No consumer is registered as {consumer_name!r}")
            # One of the consumer's partitions no other backfill call holds,
            # so calls walk different partitions at once. SQLite drops the
            # locking clause; there the write transaction serializes calls.
            backfill = (
                await connection.execute(
                    select(
                        BackfillRow.partition_uuid,
                        BackfillRow.through_seq,
                        BackfillRow.walked_seq,
                    )
                    .where(BackfillRow.consumer_name == consumer_name)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
            ).one_or_none()
            if backfill is None:
                # Every partition's walk has ended, unless other calls hold
                # the ones left.
                return (
                    await connection.execute(
                        select(
                            exists().where(BackfillRow.consumer_name == consumer_name)
                        )
                    )
                ).scalar_one()
            partition_uuid, through_seq, walked_seq = backfill

            # The partition's row is locked in a shared mode, which the
            # partition's writes and its purge wait for and which waits for
            # them, so a deleted ingot is passed over.
            await connection.execute(
                select(PartitionRow.partition_uuid)
                .where(PartitionRow.partition_uuid == partition_uuid)
                .with_for_update(read=True)
            )
            # The live ingots among the next `limit` numbers, whatever changes
            # took them: a range of the partition's numbers, with no order to
            # sort by.
            end_seq = min(walked_seq + limit, through_seq)
            incarnation_uuids = (
                await connection.execute(
                    select(IngotRow.incarnation_uuid).where(
                        IngotRow.partition_uuid == partition_uuid,
                        IngotRow.seq > walked_seq,
                        IngotRow.seq <= end_seq,
                    )
                )
            ).scalars()
            await _insert_jobs(
                connection,
                partition_uuid,
                _ADD,
                list(incarnation_uuids),
                [consumer_name],
            )
            this_backfill = and_(
                BackfillRow.consumer_name == consumer_name,
                BackfillRow.partition_uuid == partition_uuid,
            )
            if end_seq == through_seq:
                await connection.execute(delete(BackfillRow).where(this_backfill))
            else:
                await connection.execute(
                    update(BackfillRow).where(this_backfill).values(walked_seq=end_seq)
                )
            return True

    # Claims

    @override
    async def claim_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> JobBatch | None:
        if limit < 1:
            raise ValueError(f"Claim limit {limit} must be at least 1")
        async with (
            self._tracker("claim_jobs"),
            write_connection(self._engine) as connection,
        ):
            claimed = await self._claim_batch(
                connection, consumer_name, limit=limit, lease_seconds=lease_seconds
            )
            if not claimed:
                return None
            partition_uuid = claimed[0].partition_uuid
            adds = [row for row in claimed if row.kind == _ADD]
            # The ingots' rows exist: the claim holds their add jobs' rows,
            # which a deletion of an ingot deletes by cascade.
            ingot_rows = (
                (
                    await connection.execute(
                        select(*_RECORD_COLUMNS).where(
                            _ingots_of(
                                {row.incarnation_uuid for row in adds},
                                is_sqlite=self._is_sqlite,
                            )
                        )
                    )
                ).all()
                if adds
                else []
            )
        return _SQLAlchemyJobBatch(
            partition_uuid=partition_uuid,
            records=[_record_from_row(row) for row in ingot_rows],
            attempts={
                row.incarnation_uuid: row.attempts_without_progress for row in adds
            },
            delete_jobs=[
                DeleteJob(
                    incarnation_uuid=row.incarnation_uuid,
                    second_pass=row.passes_completed == 1,
                    attempt=row.attempts_without_progress,
                )
                for row in claimed
                if row.kind == _DELETE
            ],
            consumer_name=consumer_name,
            claim_generation=claimed[0].claim_generation,
            settings=self._claim_settings,
            job_uuids={row.incarnation_uuid: row.job_uuid for row in claimed},
        )

    async def _claim_batch(
        self,
        connection: AsyncConnection,
        consumer_name: str,
        *,
        limit: int,
        lease_seconds: int,
    ) -> Sequence[Row]:
        """
        Claim up to `limit` of a consumer's claimable jobs, of both kinds, all of the partition whose claimable job came due first.

        A due job is claimable unless it has had the maximum of attempts
        since its last pass. The claim holds its jobs for `lease_seconds` and
        then the backoff, under one claim generation, one more than the
        largest among its jobs, and returns the jobs' rows as the claim left
        them.
        """
        dialect_name = self._engine.dialect.name
        max_claim_attempts = self._claim_settings.max_claim_attempts
        claimable = and_(
            JobRow.consumer_name == consumer_name,
            JobRow.claimable_at <= func.now(),
            JobRow.attempts_without_progress < max_claim_attempts,
        )
        # Materialized CTEs are evaluated once per statement, so the update
        # takes exactly the jobs they locked, and the claim holds no other
        # lock. SQLite drops the locking clauses; there the write transaction
        # serializes claims. The update finds the locked jobs by their UUIDs,
        # which lead the primary key, so each is one probe.
        oldest = (
            select(JobRow.job_uuid, JobRow.partition_uuid, JobRow.claim_generation)
            .where(claimable)
            .order_by(JobRow.claimable_at)
            .limit(1)
            .with_for_update(skip_locked=True)
            .cte("oldest")
            .prefix_with("MATERIALIZED")
        )
        # The rest of the batch is any of the partition's other claimable
        # jobs, in no order, so a claim stops at its limit however many jobs
        # the partition has due, where an order would read and sort them all.
        others = (
            select(JobRow.job_uuid, JobRow.claim_generation)
            .where(
                claimable,
                JobRow.partition_uuid
                == select(oldest.c.partition_uuid).scalar_subquery(),
                JobRow.job_uuid != select(oldest.c.job_uuid).scalar_subquery(),
            )
            .limit(limit - 1)
            .with_for_update(skip_locked=True)
            .cte("others")
            .prefix_with("MATERIALIZED")
        )
        batch = union_all(
            select(oldest.c.job_uuid, oldest.c.claim_generation),
            select(others.c.job_uuid, others.c.claim_generation),
        ).cte("batch")
        # One more than the largest generation among the batch's jobs: each
        # claim advances every job it takes past every claim before it.
        generation = select(func.max(batch.c.claim_generation) + 1).scalar_subquery()
        if dialect_name == "postgresql":
            # One array of the locked jobs' UUIDs, so the update looks each up
            # in the key's index rather than joining the batch to the table.
            taken = JobRow.job_uuid == any_(
                func.array(select(batch.c.job_uuid).scalar_subquery())
            )
        else:
            taken = JobRow.job_uuid.in_(select(batch.c.job_uuid))
        claimed = (
            await connection.execute(
                update(JobRow)
                .where(taken)
                .values(
                    attempts_without_progress=JobRow.attempts_without_progress + 1,
                    claimable_at=_seconds_from_now(
                        dialect_name,
                        lease_seconds
                        + _claim_retry_backoff_seconds(
                            dialect_name,
                            JobRow.attempts_without_progress + 1,
                            base_seconds=self._claim_settings.base_claim_retry_backoff_seconds,
                            max_seconds=self._claim_settings.max_claim_retry_backoff_seconds,
                        ),
                    ),
                    claim_generation=generation,
                )
                .returning(*JobRow.__table__.columns)
            )
        ).all()
        last_attempts = [
            row.incarnation_uuid
            for row in claimed
            if row.attempts_without_progress >= max_claim_attempts
        ]
        if last_attempts:
            logger.error(
                "A claim of consumer %r took the last attempt, %d, of %d jobs in "
                "partition %s; if the claim fails or is abandoned, they are no "
                "longer claimed. Set their attempts_without_progress to 0 in %s "
                "to claim them again.",
                consumer_name,
                max_claim_attempts,
                len(last_attempts),
                claimed[0].partition_uuid,
                JobRow.__tablename__,
            )
        return claimed

    # Partitions

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        async with self._tracker("create_partition"):
            try:
                async with write_connection(self._engine) as connection:
                    await connection.execute(
                        insert(PartitionRow).values(partition_uuid=partition_uuid)
                    )
            except IntegrityError:
                # A conflicting row means a repeat creation, which succeeds.
                if await self._get_partition_row(partition_uuid) is None:
                    raise

    @override
    async def get_partition(
        self, partition_uuid: UUID
    ) -> SQLAlchemyIngotStorePartition | None:
        async with self._tracker("get_partition"):
            if await self._get_partition_row(partition_uuid) is None:
                return None
            return SQLAlchemyIngotStorePartition(
                partition_uuid, self._params, self._tracker
            )

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        # One transaction per call: the call deletes up to the bound and
        # commits, or a raise rolls the whole call back, cursor included, so
        # a call that fails on contention is safe to repeat. Purgers of one
        # partition lock its row as its writes do, so each reads the cursor
        # its predecessor committed; on SQLite, which drops locking clauses,
        # the call holds the write lock from BEGIN.
        async with (
            self._tracker("purge_partition"),
            write_connection(self._engine) as connection,
        ):
            partition_row = (
                await connection.execute(
                    select(PartitionRow.changes_purged_through)
                    .where(PartitionRow.partition_uuid == partition_uuid)
                    .with_for_update(key_share=True)
                )
            ).one_or_none()
            purged_through = (
                None if partition_row is None else partition_row.changes_purged_through
            )
            # Each change takes a number past every earlier change's, under
            # the row's lock, so no change appears behind the cursor: the walk
            # ends at the first call that finds nothing after it. Deleting a
            # change deletes its jobs, of every consumer, by cascade.
            found, last_seq = await _purge_batch(
                connection,
                partition_uuid,
                after=purged_through,
                limit=self._purge_max_rows,
            )
            if last_seq is not None and partition_row is not None:
                await connection.execute(
                    update(PartitionRow)
                    .where(PartitionRow.partition_uuid == partition_uuid)
                    .values(changes_purged_through=last_seq)
                )
            return found > 0

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        async with (
            self._tracker("drop_partition"),
            write_connection(self._engine) as connection,
        ):
            # The cascade deletes the partition's backfills.
            await connection.execute(
                delete(PartitionRow).where(
                    PartitionRow.partition_uuid == partition_uuid
                )
            )

    async def _get_partition_row(self, partition_uuid: UUID) -> UUID | None:
        """The partition's UUID, if the store holds a row for it."""
        async with self._engine.connect() as connection:
            return (
                await connection.execute(
                    select(PartitionRow.partition_uuid).where(
                        PartitionRow.partition_uuid == partition_uuid
                    )
                )
            ).scalar_one_or_none()


@dataclass(frozen=True)
class _SQLAlchemyJobBatch(JobBatch):
    """A job batch whose methods write the store's tables directly."""

    consumer_name: str
    claim_generation: int
    settings: _ClaimSettings = field(repr=False, compare=False)
    # The UUID of each job the claim took, by incarnation.
    job_uuids: dict[UUID, UUID] = field(repr=False, compare=False)

    # Each statement matches the batch's claim generation, and each end
    # advances it or deletes the job, so it acts only on the jobs the batch
    # still holds, and once.

    @override
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        dialect_name = self.settings.engine.dialect.name
        async with (
            self.settings.tracker("renew_job_batch"),
            write_connection(self.settings.engine) as connection,
        ):
            # The update holds the jobs' rows, as the claim did: a deletion of
            # an ingot, which deletes its add job by cascade, waits for this
            # transaction, or this update finds the job gone.
            renewed = (
                await connection.execute(
                    update(JobRow)
                    .where(self._held(self.job_uuids))
                    .values(
                        claimable_at=_seconds_from_now(
                            dialect_name,
                            lease_seconds
                            + _claim_retry_backoff_seconds(
                                dialect_name,
                                JobRow.attempts_without_progress,
                                base_seconds=self.settings.base_claim_retry_backoff_seconds,
                                max_seconds=self.settings.max_claim_retry_backoff_seconds,
                            ),
                        )
                    )
                    .returning(JobRow.incarnation_uuid)
                )
            ).scalars()
            return set(renewed)

    @override
    async def progress(self, incarnation_uuids: Iterable[UUID]) -> None:
        incarnation_uuids = set(incarnation_uuids)
        if not incarnation_uuids:
            return
        async with (
            self.settings.tracker("progress_delete_jobs"),
            write_connection(self.settings.engine) as connection,
        ):
            progressed = set(
                (
                    await connection.execute(
                        update(JobRow)
                        .where(
                            self._held(incarnation_uuids),
                            _kind_is(JobRow.kind, _DELETE),
                        )
                        .values(
                            passes_completed=1,
                            claimable_at=_seconds_from_now(
                                self.settings.engine.dialect.name,
                                self.settings.second_pass_delay_seconds,
                            ),
                            attempts_without_progress=0,
                            claim_generation=JobRow.claim_generation + 1,
                        )
                        .returning(JobRow.incarnation_uuid)
                    )
                ).scalars()
            )
        self._raise_if_stale(incarnation_uuids - progressed)

    @override
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        incarnation_uuids = set(incarnation_uuids)
        if not incarnation_uuids:
            return
        deletions = incarnation_uuids & {
            job.incarnation_uuid for job in self.delete_jobs
        }
        async with (
            self.settings.tracker("complete_jobs"),
            write_connection(self.settings.engine) as connection,
        ):
            # The tombstones are locked before the jobs, in number order, as
            # the purge locks them, so that of two consumers ending the last
            # jobs of a tombstone at once, the later sees the earlier's
            # deletion and deletes the tombstone.
            if deletions:
                await _lock_tombstones(connection, deletions)
            completed = (
                await connection.execute(
                    delete(JobRow)
                    .where(self._held(incarnation_uuids))
                    .returning(JobRow.incarnation_uuid, JobRow.kind)
                )
            ).all()
            await _delete_unreferenced_tombstones(
                connection,
                {row.incarnation_uuid for row in completed if row.kind == _DELETE},
            )
        self._raise_if_stale(
            incarnation_uuids - {row.incarnation_uuid for row in completed}
        )

    @override
    async def fail(self, errors: Mapping[UUID, Exception]) -> None:
        if not errors:
            return
        delete_jobs = {job.incarnation_uuid: job for job in self.delete_jobs}
        for incarnation_uuid, error in errors.items():
            job = delete_jobs.get(incarnation_uuid)
            if job is None:
                error.add_note(
                    f"Add job of incarnation {incarnation_uuid} for consumer "
                    f"{self.consumer_name!r} in partition {self.partition_uuid}, "
                    f"attempt {self.attempts.get(incarnation_uuid)}"
                )
            else:
                error.add_note(
                    f"{'Second' if job.second_pass else 'First'} pass of the "
                    f"delete job of incarnation {incarnation_uuid} for consumer "
                    f"{self.consumer_name!r} in partition {self.partition_uuid}, "
                    f"attempt {job.attempt}"
                )
        async with (
            self.settings.tracker("fail_jobs"),
            write_connection(self.settings.engine) as connection,
        ):
            failed = await _fail_jobs(
                connection, self._held(errors), settings=self.settings
            )
        _report_exhausted(
            self.consumer_name,
            self.partition_uuid,
            failed,
            errors,
            max_claim_attempts=self.settings.max_claim_attempts,
        )
        self._raise_if_stale(set(errors) - {row.incarnation_uuid for row in failed})

    def _held(self, incarnation_uuids: Iterable[UUID]) -> ColumnElement[bool]:
        """The jobs of the incarnations that the batch still holds."""
        return _held_jobs(
            [self.job_uuids[i] for i in incarnation_uuids if i in self.job_uuids],
            self.claim_generation,
            is_sqlite=self.settings.engine.dialect.name == "sqlite",
        )

    def _raise_if_stale(self, stale: set[UUID]) -> None:
        """Raise for the jobs the batch no longer held."""
        if stale:
            raise JobClaimStaleError(self.consumer_name, self.partition_uuid, stale)


async def _fail_jobs(
    connection: AsyncConnection,
    held: ColumnElement[bool],
    *,
    settings: _ClaimSettings,
) -> Sequence[Row]:
    """End the `held` jobs as failed: claimable again after the backoff, under no claim; return their incarnations, kinds, and attempts."""
    dialect_name = settings.engine.dialect.name
    return (
        await connection.execute(
            update(JobRow)
            .where(held)
            .values(
                claimable_at=_seconds_from_now(
                    dialect_name,
                    _claim_retry_backoff_seconds(
                        dialect_name,
                        JobRow.attempts_without_progress,
                        base_seconds=settings.base_claim_retry_backoff_seconds,
                        max_seconds=settings.max_claim_retry_backoff_seconds,
                    ),
                ),
                claim_generation=JobRow.claim_generation + 1,
            )
            .returning(
                JobRow.incarnation_uuid,
                JobRow.kind,
                JobRow.attempts_without_progress,
            )
        )
    ).all()


def _held_jobs(
    job_uuids: list[UUID], claim_generation: int, *, is_sqlite: bool
) -> ColumnElement[bool]:
    """
    Match the jobs of `job_uuids` that the claim of `claim_generation` still holds.

    The job UUIDs lead the primary key: one probe per job. The claim
    generation, which no index covers, fences the jobs: every later claim of
    a job, and every end that keeps it, advances it.
    """
    if is_sqlite:
        matched = JobRow.job_uuid.in_(job_uuids)
    else:
        matched = JobRow.job_uuid == any_(literal(job_uuids, ARRAY(Uuid)))
    return and_(matched, JobRow.claim_generation == claim_generation)


async def _lock_tombstones(
    connection: AsyncConnection, incarnation_uuids: set[UUID]
) -> None:
    """Lock the tombstones of the incarnations, of one partition, in number order."""
    await connection.execute(
        select(ChangeRow.seq)
        .where(
            _by_incarnation(
                incarnation_uuids,
                _DELETE,
                is_sqlite=connection.dialect.name == "sqlite",
            )
        )
        .order_by(ChangeRow.seq)
        .with_for_update()
    )


async def _delete_unreferenced_tombstones(
    connection: AsyncConnection, incarnation_uuids: set[UUID]
) -> None:
    """
    Delete the tombstones of the incarnations that no job references any more.

    Two lookups by incarnation, each served by an index it leads, where an
    anti-join could read the jobs once per tombstone: the tombstones that
    jobs still reference, then a deletion of the rest.
    """
    if not incarnation_uuids:
        return
    is_sqlite = connection.dialect.name == "sqlite"
    referenced = set(
        (
            await connection.execute(
                select(JobRow.incarnation_uuid).where(
                    _incarnation_in(
                        JobRow.incarnation_uuid, incarnation_uuids, is_sqlite
                    ),
                    _kind_is(JobRow.kind, _DELETE),
                )
            )
        ).scalars()
    )
    unreferenced = incarnation_uuids - referenced
    if unreferenced:
        await connection.execute(
            delete(ChangeRow).where(
                _by_incarnation(unreferenced, _DELETE, is_sqlite=is_sqlite)
            )
        )


async def _is_registered(connection: AsyncConnection, consumer_name: str) -> bool:
    """Whether a consumer is registered under the name."""
    return (
        await connection.execute(
            select(ConsumerRow.consumer_name).where(
                ConsumerRow.consumer_name == consumer_name
            )
        )
    ).scalar_one_or_none() is not None


async def _consumer_names(connection: AsyncConnection) -> list[str]:
    """The registered consumers' names."""
    return list((await connection.execute(select(ConsumerRow.consumer_name))).scalars())


async def _insert_jobs(
    connection: AsyncConnection,
    partition_uuid: UUID,
    kind: str,
    incarnation_uuids: Iterable[UUID],
    consumer_names: Sequence[str],
) -> None:
    """Write one job of `kind`, due at once, for each of the incarnations' changes and each of the consumers."""
    jobs = [
        {
            "job_uuid": uuid4(),
            "consumer_name": consumer_name,
            "partition_uuid": partition_uuid,
            "incarnation_uuid": incarnation_uuid,
            "kind": kind,
        }
        for incarnation_uuid in incarnation_uuids
        for consumer_name in consumer_names
    ]
    if jobs:
        await connection.execute(insert(JobRow), jobs)


def _kind_is(column: InstrumentedAttribute[str], kind: str) -> ColumnElement[bool]:
    """
    Match `column` to `kind`, named in the statement's text.

    A partial index's condition applies to a statement only where the
    planner can prove it from constants, and a parameter is no constant in a
    prepared statement's generic plan.
    """
    return column == literal_column(f"'{kind}'")


def _incarnation_in(
    column: InstrumentedAttribute[UUID],
    incarnation_uuids: set[UUID],
    is_sqlite: bool,
) -> ColumnElement[bool]:
    """Match `column` to `incarnation_uuids`, given as one array parameter on PostgreSQL."""
    if is_sqlite:
        return column.in_(incarnation_uuids)
    return column == any_(literal(sorted(incarnation_uuids), ARRAY(Uuid)))


def _ingots_of(incarnation_uuids: set[UUID], *, is_sqlite: bool) -> ColumnElement[bool]:
    """
    Match the live ingots of `incarnation_uuids`.

    The condition names the incarnation alone, which one index serves, one
    probe per key.
    """
    return _incarnation_in(IngotRow.incarnation_uuid, incarnation_uuids, is_sqlite)


def _by_incarnation(
    incarnation_uuids: set[UUID], kind: str, *, is_sqlite: bool
) -> ColumnElement[bool]:
    """
    Match the changes of `kind` of `incarnation_uuids`.

    The condition names the incarnation and kind alone, which one index
    serves, one probe per key.
    """
    return and_(
        _incarnation_in(ChangeRow.incarnation_uuid, incarnation_uuids, is_sqlite),
        _kind_is(ChangeRow.kind, kind),
    )


# The columns a record is built from.
_RECORD_COLUMNS = (
    IngotRow.ingot_uuid,
    IngotRow.incarnation_uuid,
    IngotRow.added_at,
    IngotRow.content_kind,
    IngotRow.content,
    IngotRow.properties,
)


def _record_from_row(row: Row) -> IngotRecord:
    """Build an ingot's record from a row of `_RECORD_COLUMNS`."""
    return IngotRecord(
        ingot=Ingot(
            ingot_uuid=row.ingot_uuid,
            content_kind=row.content_kind,
            content=row.content,
            properties=decode_properties(row.properties),
        ),
        incarnation_uuid=row.incarnation_uuid,
        added_at=ensure_tz_aware(row.added_at),
    )


def _report_exhausted(
    consumer_name: str,
    partition_uuid: UUID,
    failed: Sequence[Row],
    errors: Mapping[UUID, Exception],
    *,
    max_claim_attempts: int,
) -> None:
    """Report the failed jobs that reached the maximum of attempts, which no claim takes again."""
    exhausted = [
        row for row in failed if row.attempts_without_progress >= max_claim_attempts
    ]
    if exhausted:
        logger.error(
            "Jobs of %d incarnations for consumer %r in partition %s are no "
            "longer claimed after %d attempts; last error of the first, a %s "
            "job: %r. Set their attempts_without_progress to 0 in %s to claim "
            "them again.",
            len(exhausted),
            consumer_name,
            partition_uuid,
            max_claim_attempts,
            exhausted[0].kind,
            errors[exhausted[0].incarnation_uuid],
            JobRow.__tablename__,
        )


async def _purge_batch(
    connection: AsyncConnection,
    partition_uuid: UUID,
    *,
    after: int | None,
    limit: int,
) -> tuple[int, int | None]:
    """
    Delete up to `limit` of a partition's changes in number order, after `after`.

    Returns how many changes the batch's search found and the last number it
    found: every decision rests on what the search found, since another
    transaction may delete some of the batch first. The batch continues after
    the cursor, so it reads no row an earlier batch of its walk deleted:
    PostgreSQL keeps deleted rows in the table and its indexes until vacuum.
    """
    after_cursor = [] if after is None else [ChangeRow.seq > after]
    batch = (
        select(ChangeRow.seq)
        .where(ChangeRow.partition_uuid == partition_uuid, *after_cursor)
        .order_by(ChangeRow.seq)
        .limit(limit)
        .subquery()
    )
    # The batch's size and its last number, in one statement.
    row = (
        await connection.execute(
            select(batch.c.seq, func.count().over())
            .order_by(batch.c.seq.desc())
            .limit(1)
        )
    ).one_or_none()
    if row is None:
        return 0, None
    last_seq, found = row
    await connection.execute(
        delete(ChangeRow).where(
            ChangeRow.partition_uuid == partition_uuid,
            *after_cursor,
            ChangeRow.seq <= last_seq,
        )
    )
    return found, last_seq


def _restrict_to_keys(
    rows: Select,
    key_column: SQLColumnExpression[UUID | None],
    keys: set[UUID],
    *,
    is_sqlite: bool,
) -> Select:
    """
    Select the `rows` whose `key_column` is one of `keys`.

    `rows` selects from one partition's rows of one table. On PostgreSQL the
    statement joins each key to a subquery of that key's rows, so the planner
    chooses a plan for one key at a time: given the keys as one `IN` list, it
    would choose one plan for the whole list, and where it estimates the
    partition to hold few rows, that plan would scan all the partition's
    rows, however many the partition holds.
    """
    if is_sqlite:
        return rows.where(key_column.in_(keys))
    key_table = (
        func.unnest(literal(sorted(keys), ARRAY(Uuid)))
        .table_valued("key")
        .render_derived(name="keys")
    )
    # The OFFSET keeps the planner from merging the subquery into the
    # statement, where it would choose one plan for all the keys. Its zero is
    # a literal: PostgreSQL plans a Limit node for an OFFSET given as a
    # parameter.
    rows_of_key = (
        rows.where(key_column == key_table.c.key)
        .offset(literal_column("0"))
        .lateral("rows")
    )
    return select(rows_of_key).select_from(key_table.join(rows_of_key, true()))


def _seconds_from_now(
    dialect_name: str, seconds: int | ColumnElement[int]
) -> ColumnElement[datetime]:
    """The time `seconds` from now, on the database clock."""
    if dialect_name == "sqlite":
        # datetime() emits CURRENT_TIMESTAMP's text form, so stored stamps
        # compare with it in time order.
        return func.datetime(
            "now",
            func.printf("+%d seconds", seconds),
            type_=DateTime(timezone=True),
        )
    return func.now() + literal(timedelta(seconds=1), Interval) * seconds


def _claim_retry_backoff_seconds(
    dialect_name: str,
    attempts: ColumnElement[int] | InstrumentedAttribute[int],
    *,
    base_seconds: int,
    max_seconds: int,
) -> ColumnElement[int]:
    """The claim retry backoff in seconds after `attempts` attempts, computed by the database: `base_seconds` doubled for each attempt after the first, at most `max_seconds`."""
    # 1 << (a - 1) is 2 ** (a - 1) on both dialects. The shift stops at the
    # first doubling that reaches `max_seconds`, so the backoff neither
    # overflows nor wraps however many attempts a job has had.
    max_shift = 0
    while base_seconds << max_shift < max_seconds:
        max_shift += 1
    doublings = literal(1, Integer).op("<<")(
        case((attempts > max_shift, max_shift), else_=attempts - 1)
    )
    smaller = func.min if dialect_name == "sqlite" else func.least
    return smaller(base_seconds * doublings, max_seconds, type_=Integer)
