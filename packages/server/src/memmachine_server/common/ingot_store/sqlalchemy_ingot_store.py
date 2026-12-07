"""
An ingot store in a relational database, through SQLAlchemy.

The store keeps each live ingot as a row, each consumer's add jobs and
delete jobs as rows of their own, and its registered consumers. An add is
one transaction that inserts the ingots and their add jobs; a unique key on
the partition and the ingot UUID refuses a UUID a live ingot holds. A
deletion is one transaction that deletes the ingots, and their add jobs by
cascade, and inserts their delete jobs. A claim is a lease on a batch of one
partition's jobs under a claim UUID, taken by one short write and ended by
others.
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
    Boolean,
    ColumnElement,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    Interval,
    Label,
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
    cast,
    delete,
    false,
    func,
    insert,
    literal,
    literal_column,
    select,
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
from sqlalchemy.types import UserDefinedType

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
    RequestTooLargeError,
    validate_consumer_name,
    validate_content_kind,
)
from .ingot_store import (
    AddJobBatch,
    DeleteJobBatch,
    IngotStore,
    IngotStorePartition,
)

logger = logging.getLogger(__name__)

_JSON_AUTO = JSON().with_variant(JSONB, "postgresql")

# The first SQLite with RETURNING and materialized common table expressions,
# which the store uses.
_MIN_SQLITE_VERSION = (3, 35)


class BaseIngotStore(DeclarativeBase):
    """Base class for ingot store tables."""


class PartitionRow(BaseIngotStore):
    """
    One row per created partition.

    The row holds the purge's cursors, one per table the purge walks: the
    current walk passed the partition's rows of that table keyed at or below
    the cursor, deleting them. A cursor is NULL until its walk's first full
    batch, and again once the walks reach the end. Dropping the partition
    deletes the row.
    """

    __tablename__ = "ingot_store_pt"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    ingots_purged_through: MappedColumn[UUID | None] = mapped_column(
        Uuid, nullable=True
    )
    delete_jobs_purged_through: MappedColumn[UUID | None] = mapped_column(
        Uuid, nullable=True
    )


class ConsumerRow(BaseIngotStore):
    """A registered consumer, and its backfill's walk over the ingots accepted before its registration."""

    __tablename__ = "ingot_store_cs"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    # The sequence number of the last ingot accepted before the registration,
    # or NULL when there was none.
    backfill_through_seq: MappedColumn[int | None] = mapped_column(
        BigInteger, nullable=True
    )
    # The walk passed the ingots with sequence numbers at or below this.
    backfilled_through_seq: MappedColumn[int] = mapped_column(
        BigInteger, nullable=False, default=0
    )


class IngotRow(BaseIngotStore):
    """
    A live ingot.

    Deleting the row deletes its add jobs, by cascade.
    """

    __tablename__ = "ingot_store_ig"

    # Assigned at insert and never reused: the order of acceptance, which a
    # backfill walks.
    seq: MappedColumn[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    ingot_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    incarnation_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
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

    # No foreign key to the partition's row: the purge deletes a partition's
    # ingots in bounded batches, and the drop deletes the row alone.
    __table_args__ = (
        # Refuses a UUID a live ingot of the partition holds, and serves the
        # purge's walk.
        UniqueConstraint("partition_uuid", "ingot_uuid", name="ingot_store_ig__pu_iu"),
        # Serves reads by incarnation and the add jobs' foreign key.
        UniqueConstraint(
            "partition_uuid", "incarnation_uuid", name="ingot_store_ig__pu_in"
        ),
        # SQLite would reuse the largest sequence number once its row is
        # deleted.
        {"sqlite_autoincrement": True},
    )


class AddJobRow(BaseIngotStore):
    """
    A consumer's add job: an accepted ingot it has yet to process.

    Deleted with its ingot, by cascade, and with its consumer.
    """

    __tablename__ = "ingot_store_aj"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    incarnation_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    # When a claim may take the job: at once from its write, once an open
    # claim's lease and then the backoff have passed, or once the backoff
    # after a failed claim has passed.
    claimable_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    # Claims taken, the open one included.
    attempts: MappedColumn[int] = mapped_column(Integer, nullable=False, default=0)
    # The claim holding the job, or NULL when none does: set by each claim
    # and cleared by a failure, so a renewal or an end acts only under the
    # claim that holds the job.
    claim_uuid: MappedColumn[UUID | None] = mapped_column(Uuid, nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["partition_uuid", "incarnation_uuid"],
            ["ingot_store_ig.partition_uuid", "ingot_store_ig.incarnation_uuid"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["consumer_name"],
            ["ingot_store_cs.consumer_name"],
            ondelete="CASCADE",
        ),
        # Serves the choice of a claim's partition, and the unregistration's
        # cascade.
        Index("ingot_store_aj__cn_ca", "consumer_name", "claimable_at"),
        # Serves a claim's jobs of one partition.
        Index(
            "ingot_store_aj__cn_pu_ca",
            "consumer_name",
            "partition_uuid",
            "claimable_at",
        ),
    )


class DeleteJobRow(BaseIngotStore):
    """
    A consumer's delete job: a deleted incarnation whose data it has yet to remove, in a first pass and a second.

    Deleted with its consumer.
    """

    __tablename__ = "ingot_store_dj"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    incarnation_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    ingot_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    # Whether the first pass is done and the job awaits its second.
    second_pass: MappedColumn[bool] = mapped_column(Boolean, nullable=False)
    # When a claim may take the job: at once from the deletion, once the
    # second-pass delay has passed since the first pass, once an open claim's
    # lease and then the backoff have passed, or once the backoff after a
    # failed claim has passed.
    claimable_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    # Claims taken since the last pass, the open one included.
    attempts_without_progress: MappedColumn[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    # The claim holding the job, or NULL when none does: set by each claim
    # and cleared by each end that keeps the job, so an end acts only under
    # the claim that holds the job, and once.
    claim_uuid: MappedColumn[UUID | None] = mapped_column(Uuid, nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["consumer_name"],
            ["ingot_store_cs.consumer_name"],
            ondelete="CASCADE",
        ),
        # Serves the choice of a claim's partition, and the unregistration's
        # cascade.
        Index("ingot_store_dj__cn_ca", "consumer_name", "claimable_at"),
        # Serves a claim's jobs of one partition.
        Index(
            "ingot_store_dj__cn_pu_ca",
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
            the add jobs' cascades and does not verify enforcement. It must
            also begin its transactions explicitly, set up at engine creation
            (enable_sqlite_explicit_begin): the store's write transactions
            take SQLite's write lock at BEGIN.
        metrics_factory (MetricsFactory | None):
            An instance of MetricsFactory for collecting usage metrics
            (default: None).
        second_pass_delay_seconds (int):
            Seconds from a delete job's first pass until its second comes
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
            The most claims on a job, or on a delete job since its last pass,
            after which the job is no longer claimed (default: 10).
        base_claim_retry_backoff_seconds (int):
            Seconds before a job is claimable again after a failed claim, or
            after the lease of a claim never ended, doubled for each further
            attempt (default: 30).
        max_claim_retry_backoff_seconds (int):
            The longest the claim retry backoff grows to (default: 86400).
        purge_max_rows (int):
            The most rows of one table a purge call finds and deletes. An
            ingot's add jobs are deleted with it by cascade, so a call's
            transaction scales with the registered consumers too
            (default: 10000).
    """

    engine: InstanceOf[AsyncEngine] = Field(
        ...,
        description=(
            "Async SQLAlchemy engine, on PostgreSQL or SQLite. On SQLite it "
            "must enforce foreign keys on every connection, registered at "
            "engine creation (enable_sqlite_foreign_keys): the store relies on "
            "the add jobs' cascades and does not verify enforcement. It must "
            "also begin its transactions explicitly, set up at engine creation "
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
            "Seconds from a delete job's first pass until its second comes "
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
            "The most claims on a job, or on a delete job since its last pass, "
            "after which the job is no longer claimed"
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
            "The most rows of one table a purge call finds and deletes. An "
            "ingot's add jobs are deleted with it by cascade, so a call's "
            "transaction scales with the registered consumers too"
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
        # Ingot rows are keyed by the partition's UUID, so the handle reaches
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
        # Inserted in UUID order, so adds of overlapping UUIDs wait on one
        # another's keys in one order and cannot deadlock.
        order = sorted(range(len(ingots)), key=lambda i: ingots[i].ingot_uuid)
        try:
            async with (
                self._tracker("add"),
                write_connection(self._engine) as connection,
            ):
                inserted = (
                    await connection.execute(
                        # Matched to the ingots by UUID: asking for the
                        # returned rows in the request's order makes
                        # SQLAlchemy insert one row per statement on SQLite.
                        insert(IngotRow).returning(
                            IngotRow.seq, IngotRow.ingot_uuid, IngotRow.added_at
                        ),
                        [
                            {
                                "partition_uuid": self._partition_uuid,
                                "ingot_uuid": ingots[i].ingot_uuid,
                                "incarnation_uuid": incarnation_uuids[
                                    ingots[i].ingot_uuid
                                ],
                                "content_kind": ingots[i].content_kind,
                                "content": ingots[i].content,
                                "properties": encoded_properties[i],
                            }
                            for i in order
                        ],
                    )
                ).all()
                # One add job for each inserted ingot and registered
                # consumer, built by the database.
                await connection.execute(
                    insert(AddJobRow).from_select(
                        [
                            AddJobRow.partition_uuid,
                            AddJobRow.incarnation_uuid,
                            AddJobRow.consumer_name,
                            AddJobRow.claimable_at,
                        ],
                        select(
                            IngotRow.partition_uuid,
                            IngotRow.incarnation_uuid,
                            ConsumerRow.consumer_name,
                            func.now(),
                        )
                        .join_from(IngotRow, ConsumerRow, true())
                        .where(IngotRow.seq.in_([row.seq for row in inserted])),
                    )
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
            # The partition's row is locked first, in a mode the purge's lock
            # on it conflicts with: a deletion and a purge of the partition
            # lock its ingots in different orders, and would deadlock if they
            # ran at once. A dropped partition has no row to lock, and no
            # ingots.
            await _lock_partition_rows(connection, [self._partition_uuid])

            # The ingots' rows are locked in UUID order, one lookup per key,
            # so concurrent deletions and adds of overlapping UUIDs take
            # their locks in one order and cannot deadlock, and the planner
            # chooses its plan for one key at a time. The delete then waits
            # on no other transaction. The cascade deletes each ingot's add
            # jobs.
            locked = (
                await connection.execute(
                    _restrict_to_keys(
                        select(
                            IngotRow.seq,
                            IngotRow.ingot_uuid,
                            IngotRow.incarnation_uuid,
                        )
                        .where(IngotRow.partition_uuid == self._partition_uuid)
                        .with_for_update(),
                        IngotRow.ingot_uuid,
                        ingot_uuids,
                        is_sqlite=self._is_sqlite,
                    )
                )
            ).all()
            if not locked:
                return
            seqs = [row.seq for row in locked]
            # One delete job for each locked ingot and registered consumer,
            # built by the database from the rows before they are deleted.
            await connection.execute(
                insert(DeleteJobRow).from_select(
                    [
                        DeleteJobRow.partition_uuid,
                        DeleteJobRow.incarnation_uuid,
                        DeleteJobRow.consumer_name,
                        DeleteJobRow.ingot_uuid,
                        DeleteJobRow.second_pass,
                        DeleteJobRow.claimable_at,
                    ],
                    select(
                        IngotRow.partition_uuid,
                        IngotRow.incarnation_uuid,
                        ConsumerRow.consumer_name,
                        IngotRow.ingot_uuid,
                        false(),
                        func.now(),
                    )
                    .join_from(IngotRow, ConsumerRow, true())
                    .where(IngotRow.seq.in_(seqs)),
                )
            )
            await connection.execute(delete(IngotRow).where(IngotRow.seq.in_(seqs)))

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
            rows = await connection.execute(
                _restrict_to_keys(
                    select(*_RECORD_COLUMNS).where(
                        IngotRow.partition_uuid == self._partition_uuid
                    ),
                    IngotRow.incarnation_uuid,
                    incarnation_uuids,
                    is_sqlite=self._is_sqlite,
                )
            )
            return {row.incarnation_uuid: _record_from_row(row) for row in rows}


class SQLAlchemyIngotStore(IngotStore):
    """
    An ingot store in a relational database.

    No transaction stays open while a consumer runs a batch. A claim that takes
    a job's last attempt is reported, and so is its failure. The job then
    stays unclaimed until its ingot or its partition is deleted, or an
    operator resets its attempts.
    """

    def __init__(self, params: SQLAlchemyIngotStoreParams) -> None:
        """Initialize with the provided parameters."""
        self._params = params
        self._engine = params.engine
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
            registered = (
                await connection.execute(
                    select(ConsumerRow.consumer_name).where(
                        ConsumerRow.consumer_name == consumer_name
                    )
                )
            ).scalar_one_or_none()
            if registered is not None:
                return
            # No add runs while the consumer is registered, so every ingot
            # with a later sequence number gets the consumer's add job from
            # its own add.
            await connection.execute(
                insert(ConsumerRow).values(
                    consumer_name=consumer_name,
                    backfill_through_seq=select(
                        func.max(IngotRow.seq)
                    ).scalar_subquery(),
                    backfilled_through_seq=0,
                )
            )

    @override
    async def unregister_consumer(self, consumer_name: str) -> None:
        validate_consumer_name(consumer_name)
        async with (
            self._tracker("unregister_consumer"),
            write_connection(self._engine) as connection,
        ):
            # The cascades delete the consumer's jobs.
            await connection.execute(
                delete(ConsumerRow).where(ConsumerRow.consumer_name == consumer_name)
            )

    @override
    async def backfill(self, consumer_name: str, *, limit: int) -> bool:
        if limit < 1:
            raise ValueError(f"Backfill limit {limit} must be at least 1")
        async with (
            self._tracker("backfill"),
            write_connection(self._engine) as connection,
        ):
            # The consumer's row is locked first, so backfills of one consumer
            # take turns, each from the cursor its predecessor committed.
            consumer = (
                await connection.execute(
                    select(
                        ConsumerRow.backfill_through_seq,
                        ConsumerRow.backfilled_through_seq,
                    )
                    .where(ConsumerRow.consumer_name == consumer_name)
                    .with_for_update()
                )
            ).one_or_none()
            if consumer is None:
                raise ValueError(f"No consumer is registered as {consumer_name!r}")
            through, passed = consumer
            if through is None or passed >= through:
                return False

            batch = (
                select(IngotRow.seq)
                .where(IngotRow.seq > passed, IngotRow.seq <= through)
                .order_by(IngotRow.seq)
                .limit(limit)
                .subquery()
            )
            last = (
                await connection.execute(select(func.max(batch.c.seq)))
            ).scalar_one_or_none()
            if last is None:
                # Every ingot left to pass was deleted.
                last = through
            in_batch = and_(IngotRow.seq > passed, IngotRow.seq <= last)

            # The batch's partition rows are locked before its ingot rows, in a
            # mode the purge's lock conflicts with, as a deletion locks them:
            # the purge locks a partition's ingots in an order of its own.
            # Then the ingot rows, in the order deletions lock them, so a
            # deletion running at once either deletes an ingot first or waits
            # for the backfill; a deleted ingot is skipped.
            partition_uuids = (
                await connection.execute(
                    select(IngotRow.partition_uuid).where(in_batch).distinct()
                )
            ).scalars()
            await _lock_partition_rows(connection, partition_uuids)
            await connection.execute(
                select(IngotRow.seq)
                .where(in_batch)
                .order_by(IngotRow.partition_uuid, IngotRow.ingot_uuid)
                .with_for_update(read=True, key_share=True)
            )
            await connection.execute(
                insert(AddJobRow).from_select(
                    [
                        AddJobRow.partition_uuid,
                        AddJobRow.incarnation_uuid,
                        AddJobRow.consumer_name,
                        AddJobRow.claimable_at,
                    ],
                    select(
                        IngotRow.partition_uuid,
                        IngotRow.incarnation_uuid,
                        literal(consumer_name, String(_CONSUMER_NAME_MAX_BYTES)),
                        func.now(),
                    ).where(in_batch),
                )
            )
            await connection.execute(
                update(ConsumerRow)
                .where(ConsumerRow.consumer_name == consumer_name)
                .values(backfilled_through_seq=last)
            )
            return True

    # Claims

    @override
    async def claim_add_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> AddJobBatch | None:
        if limit < 1:
            raise ValueError(f"Claim limit {limit} must be at least 1")
        async with (
            self._tracker("claim_add_jobs"),
            write_connection(self._engine) as connection,
        ):
            claim_uuid, claimed = await self._claim_batch(
                connection,
                AddJobRow,
                AddJobRow.attempts,
                consumer_name,
                limit=limit,
                lease_seconds=lease_seconds,
            )
            if not claimed:
                return None
            partition_uuid = claimed[0].partition_uuid
            # The ingots' rows exist: the claim holds their jobs' rows, which
            # a deletion of an ingot deletes by cascade.
            ingot_rows = (
                await connection.execute(
                    _restrict_to_keys(
                        select(*_RECORD_COLUMNS).where(
                            IngotRow.partition_uuid == partition_uuid
                        ),
                        IngotRow.incarnation_uuid,
                        {row.incarnation_uuid for row in claimed},
                        is_sqlite=self._engine.dialect.name == "sqlite",
                    )
                )
            ).all()
        return _SQLAlchemyAddJobBatch(
            partition_uuid=partition_uuid,
            records=[_record_from_row(row) for row in ingot_rows],
            attempts={row.incarnation_uuid: row.attempts for row in claimed},
            consumer_name=consumer_name,
            claim_uuid=claim_uuid,
            settings=self._claim_settings,
            row_ids={row.incarnation_uuid: row.row_id for row in claimed},
        )

    @override
    async def claim_delete_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> DeleteJobBatch | None:
        if limit < 1:
            raise ValueError(f"Claim limit {limit} must be at least 1")
        async with (
            self._tracker("claim_delete_jobs"),
            write_connection(self._engine) as connection,
        ):
            claim_uuid, claimed = await self._claim_batch(
                connection,
                DeleteJobRow,
                DeleteJobRow.attempts_without_progress,
                consumer_name,
                limit=limit,
                lease_seconds=lease_seconds,
            )
        if not claimed:
            return None
        return _SQLAlchemyDeleteJobBatch(
            partition_uuid=claimed[0].partition_uuid,
            jobs=[
                DeleteJob(
                    ingot_uuid=row.ingot_uuid,
                    incarnation_uuid=row.incarnation_uuid,
                    second_pass=row.second_pass,
                    attempt=row.attempts_without_progress,
                )
                for row in claimed
            ],
            consumer_name=consumer_name,
            claim_uuid=claim_uuid,
            settings=self._claim_settings,
            row_ids={row.incarnation_uuid: row.row_id for row in claimed},
        )

    async def _claim_batch(
        self,
        connection: AsyncConnection,
        table: type[AddJobRow] | type[DeleteJobRow],
        attempts: InstrumentedAttribute[int],
        consumer_name: str,
        *,
        limit: int,
        lease_seconds: int,
    ) -> tuple[UUID, Sequence[Row]]:
        """
        Claim up to `limit` of a consumer's claimable jobs of `table`, all of the partition whose claimable job came due first.

        A due job is claimable unless it has had the maximum of `attempts`.
        The claim holds its jobs for `lease_seconds` and then the backoff,
        under a freshly minted claim UUID, and returns that UUID and the
        jobs' rows as the claim left them.
        """
        dialect_name = self._engine.dialect.name
        max_claim_attempts = self._claim_settings.max_claim_attempts
        claimable = and_(
            table.consumer_name == consumer_name,
            table.claimable_at <= func.now(),
            attempts < max_claim_attempts,
        )
        # Materialized CTEs are evaluated once per statement, so the update
        # takes exactly the jobs they locked, and the claim holds no other
        # lock. SQLite drops the locking clauses; there the write transaction
        # serializes claims. Rows are named by their row identifiers, which
        # the update finds without a join that statistics could turn into a
        # scan of the table.
        row_id = literal_column(
            f"{table.__tablename__}.{'ctid' if dialect_name == 'postgresql' else 'rowid'}"
        )
        oldest = (
            select(row_id.label("row_id"), table.partition_uuid)
            .where(claimable)
            .order_by(table.claimable_at)
            .limit(1)
            .with_for_update(skip_locked=True)
            .cte("oldest")
            .prefix_with("MATERIALIZED")
        )
        # The rest of the batch is any of the partition's other claimable
        # jobs, in no order, so a claim stops at its limit however many jobs
        # the partition has due, where an order would read and sort them all.
        others = (
            select(row_id.label("row_id"))
            .select_from(table)
            .where(
                claimable,
                table.partition_uuid
                == select(oldest.c.partition_uuid).scalar_subquery(),
                row_id != select(oldest.c.row_id).scalar_subquery(),
            )
            .limit(limit - 1)
            .with_for_update(skip_locked=True)
            .cte("others")
            .prefix_with("MATERIALIZED")
        )
        batch = union_all(select(oldest.c.row_id), select(others.c.row_id))
        if dialect_name == "postgresql":
            # ARRAY(SELECT ...) makes ANY take one array, which PostgreSQL
            # matches with a TID scan. A job changed after the statement
            # began is locked but not taken, since its row identifier names a
            # version the statement does not see; it stays claimable.
            taken = row_id == any_(func.array(batch.scalar_subquery()))
        else:
            taken = row_id.in_(batch)
        claim_uuid = uuid4()
        claimed = (
            await connection.execute(
                update(table)
                .where(taken)
                .values(
                    {
                        attempts: attempts + 1,
                        table.claimable_at: _seconds_from_now(
                            dialect_name,
                            lease_seconds
                            + _claim_retry_backoff_seconds(
                                dialect_name,
                                attempts + 1,
                                base_seconds=self._claim_settings.base_claim_retry_backoff_seconds,
                                max_seconds=self._claim_settings.max_claim_retry_backoff_seconds,
                            ),
                        ),
                        table.claim_uuid: claim_uuid,
                    }
                )
                .returning(
                    *table.__table__.columns,
                    _returned_row_id(table, is_sqlite=dialect_name == "sqlite"),
                )
            )
        ).all()
        last_attempts = [
            row.incarnation_uuid
            for row in claimed
            if getattr(row, attempts.key) >= max_claim_attempts
        ]
        if last_attempts:
            logger.error(
                "A claim of consumer %r took the last attempt, %d, of %d jobs of %s "
                "in partition %s; if the claim fails or is abandoned, they are no "
                "longer claimed. Set their %s to 0 to claim them again.",
                consumer_name,
                max_claim_attempts,
                len(last_attempts),
                table.__tablename__,
                claimed[0].partition_uuid,
                attempts.key,
            )
        return claim_uuid, claimed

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
        # One transaction per call: the call purges up to the bound and
        # commits, or a raise rolls the whole call back, cursors included, so
        # a call that fails on contention is safe to repeat. Purgers of one
        # partition serialize on the partition row's lock, so each reads the
        # cursors its predecessor committed; on SQLite, which drops locking
        # clauses, the call holds the write lock from BEGIN.
        #
        # Deleting an ingot deletes its add jobs by cascade. A delete job's
        # incarnation is one key for each consumer's job, so a batch deletes
        # every consumer's job of each incarnation it finds.
        walk = (
            (IngotRow, IngotRow.ingot_uuid, PartitionRow.ingots_purged_through),
            (
                DeleteJobRow,
                DeleteJobRow.incarnation_uuid,
                PartitionRow.delete_jobs_purged_through,
            ),
        )
        async with (
            self._tracker("purge_partition"),
            write_connection(self._engine) as connection,
        ):
            partition_row = (
                await connection.execute(
                    select(*(cursor for _, _, cursor in walk))
                    .where(PartitionRow.partition_uuid == partition_uuid)
                    .with_for_update()
                )
            ).one_or_none()
            cursors = (
                [None] * len(walk) if partition_row is None else list(partition_row)
            )

            remaining = self._purge_max_rows
            passed: dict[str, UUID] = {}
            for (table, key, cursor), purged_through in zip(walk, cursors, strict=True):
                found, last = await _purge_batch(
                    connection,
                    table,
                    key,
                    partition_uuid,
                    after=purged_through,
                    limit=remaining,
                )
                if last is not None:
                    passed[cursor.key] = last
                if found >= remaining:
                    # The search found a full batch; the partition may have
                    # more rows, so record how far the walk got for the next
                    # call.
                    if partition_row is not None:
                        await connection.execute(
                            update(PartitionRow)
                            .where(PartitionRow.partition_uuid == partition_uuid)
                            .values(passed)
                        )
                    return True
                remaining -= found

            if any(purged_through is not None for purged_through in cursors):
                # The walks from the cursors reached the end of every table.
                # The next call searches from each table's first key, so a row
                # written behind a cursor is found before a call returns False.
                await connection.execute(
                    update(PartitionRow)
                    .where(PartitionRow.partition_uuid == partition_uuid)
                    .values({cursor.key: None for _, _, cursor in walk})
                )
                return True
            return bool(passed)

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        async with (
            self._tracker("drop_partition"),
            write_connection(self._engine) as connection,
        ):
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
class _SQLAlchemyAddJobBatch(AddJobBatch):
    """An add job batch whose methods write the store's tables directly."""

    consumer_name: str
    claim_uuid: UUID
    settings: _ClaimSettings = field(repr=False, compare=False)
    # The row identifier of each job the batch holds, by incarnation, as the
    # claim or the batch's last renewal left the row.
    row_ids: dict[UUID, str | int] = field(repr=False, compare=False)

    # Each statement matches the batch's claim UUID, so it acts only on the
    # jobs the batch still holds.

    @override
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        dialect_name = self.settings.engine.dialect.name
        async with (
            self.settings.tracker("renew_add_job_batch"),
            write_connection(self.settings.engine) as connection,
        ):
            # The update holds the jobs' rows, as the claim did: a deletion of
            # an ingot, which deletes its job by cascade, waits for this
            # transaction, or this update finds the job gone.
            renewed = (
                await connection.execute(
                    update(AddJobRow)
                    .where(self._held(self.row_ids))
                    .values(
                        claimable_at=_seconds_from_now(
                            dialect_name,
                            lease_seconds
                            + _claim_retry_backoff_seconds(
                                dialect_name,
                                AddJobRow.attempts,
                                base_seconds=self.settings.base_claim_retry_backoff_seconds,
                                max_seconds=self.settings.max_claim_retry_backoff_seconds,
                            ),
                        )
                    )
                    .returning(
                        AddJobRow.incarnation_uuid,
                        _returned_row_id(AddJobRow, is_sqlite=dialect_name == "sqlite"),
                    )
                )
            ).all()
        self.row_ids.clear()
        self.row_ids.update({row.incarnation_uuid: row.row_id for row in renewed})
        return set(self.row_ids)

    @override
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        incarnation_uuids = set(incarnation_uuids)
        if not incarnation_uuids:
            return
        async with (
            self.settings.tracker("complete_add_jobs"),
            write_connection(self.settings.engine) as connection,
        ):
            completed = set(
                (
                    await connection.execute(
                        delete(AddJobRow)
                        .where(self._held(incarnation_uuids))
                        .returning(AddJobRow.incarnation_uuid)
                    )
                ).scalars()
            )
        self._raise_if_stale(incarnation_uuids - completed)

    @override
    async def fail(self, errors: Mapping[UUID, Exception]) -> None:
        if not errors:
            return
        for incarnation_uuid, error in errors.items():
            error.add_note(
                f"Add job of incarnation {incarnation_uuid} for consumer "
                f"{self.consumer_name!r} in partition {self.partition_uuid}, "
                f"attempt {self.attempts.get(incarnation_uuid)}"
            )
        dialect_name = self.settings.engine.dialect.name
        async with (
            self.settings.tracker("fail_add_jobs"),
            write_connection(self.settings.engine) as connection,
        ):
            failed = (
                await connection.execute(
                    update(AddJobRow)
                    .where(self._held(errors))
                    .values(
                        claimable_at=_seconds_from_now(
                            dialect_name,
                            _claim_retry_backoff_seconds(
                                dialect_name,
                                AddJobRow.attempts,
                                base_seconds=self.settings.base_claim_retry_backoff_seconds,
                                max_seconds=self.settings.max_claim_retry_backoff_seconds,
                            ),
                        ),
                        claim_uuid=None,
                    )
                    .returning(AddJobRow.incarnation_uuid, AddJobRow.attempts)
                )
            ).all()
        _report_exhausted(
            "Add jobs",
            self.consumer_name,
            self.partition_uuid,
            failed,
            errors,
            max_claim_attempts=self.settings.max_claim_attempts,
            attempts_column="attempts",
            table=AddJobRow.__tablename__,
        )
        self._raise_if_stale(set(errors) - {row.incarnation_uuid for row in failed})

    def _held(self, incarnation_uuids: Iterable[UUID]) -> ColumnElement[bool]:
        """The jobs of the incarnations that the batch still holds."""
        return _held_jobs(
            AddJobRow,
            [self.row_ids[i] for i in incarnation_uuids if i in self.row_ids],
            self.claim_uuid,
            is_sqlite=self.settings.engine.dialect.name == "sqlite",
        )

    def _raise_if_stale(self, stale: set[UUID]) -> None:
        """Raise for the jobs the batch no longer held."""
        if stale:
            raise JobClaimStaleError(self.consumer_name, self.partition_uuid, stale)


@dataclass(frozen=True)
class _SQLAlchemyDeleteJobBatch(DeleteJobBatch):
    """A delete job batch whose methods write the store's tables directly."""

    consumer_name: str
    claim_uuid: UUID
    settings: _ClaimSettings = field(repr=False, compare=False)
    # The row identifier of each job the batch holds, by incarnation, as the
    # claim or the batch's last renewal left the row.
    row_ids: dict[UUID, str | int] = field(repr=False, compare=False)

    # Each statement matches the batch's claim UUID, and clears it or deletes
    # the job, so it acts only on the jobs the batch still holds, and once.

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
                        update(DeleteJobRow)
                        .where(self._held(incarnation_uuids))
                        .values(
                            second_pass=True,
                            claimable_at=_seconds_from_now(
                                self.settings.engine.dialect.name,
                                self.settings.second_pass_delay_seconds,
                            ),
                            attempts_without_progress=0,
                            claim_uuid=None,
                        )
                        .returning(DeleteJobRow.incarnation_uuid)
                    )
                ).scalars()
            )
        self._raise_if_stale(incarnation_uuids - progressed)

    @override
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        incarnation_uuids = set(incarnation_uuids)
        if not incarnation_uuids:
            return
        async with (
            self.settings.tracker("complete_delete_jobs"),
            write_connection(self.settings.engine) as connection,
        ):
            completed = set(
                (
                    await connection.execute(
                        delete(DeleteJobRow)
                        .where(self._held(incarnation_uuids))
                        .returning(DeleteJobRow.incarnation_uuid)
                    )
                ).scalars()
            )
        self._raise_if_stale(incarnation_uuids - completed)

    @override
    async def fail(self, errors: Mapping[UUID, Exception]) -> None:
        if not errors:
            return
        jobs = {job.incarnation_uuid: job for job in self.jobs}
        for incarnation_uuid, error in errors.items():
            job = jobs.get(incarnation_uuid)
            error.add_note(
                f"{'Second' if job is not None and job.second_pass else 'First'} "
                f"pass of the delete job of incarnation {incarnation_uuid} for "
                f"consumer {self.consumer_name!r} in partition "
                f"{self.partition_uuid}, attempt "
                f"{None if job is None else job.attempt}"
            )
        dialect_name = self.settings.engine.dialect.name
        async with (
            self.settings.tracker("fail_delete_jobs"),
            write_connection(self.settings.engine) as connection,
        ):
            failed = (
                await connection.execute(
                    update(DeleteJobRow)
                    .where(self._held(errors))
                    .values(
                        claimable_at=_seconds_from_now(
                            dialect_name,
                            _claim_retry_backoff_seconds(
                                dialect_name,
                                DeleteJobRow.attempts_without_progress,
                                base_seconds=self.settings.base_claim_retry_backoff_seconds,
                                max_seconds=self.settings.max_claim_retry_backoff_seconds,
                            ),
                        ),
                        claim_uuid=None,
                    )
                    .returning(
                        DeleteJobRow.incarnation_uuid,
                        DeleteJobRow.attempts_without_progress,
                    )
                )
            ).all()
        _report_exhausted(
            "Delete jobs",
            self.consumer_name,
            self.partition_uuid,
            failed,
            errors,
            max_claim_attempts=self.settings.max_claim_attempts,
            attempts_column="attempts_without_progress",
            table=DeleteJobRow.__tablename__,
        )
        self._raise_if_stale(set(errors) - {row.incarnation_uuid for row in failed})

    def _held(self, incarnation_uuids: Iterable[UUID]) -> ColumnElement[bool]:
        """The jobs of the incarnations that the batch still holds."""
        return _held_jobs(
            DeleteJobRow,
            [self.row_ids[i] for i in incarnation_uuids if i in self.row_ids],
            self.claim_uuid,
            is_sqlite=self.settings.engine.dialect.name == "sqlite",
        )

    def _raise_if_stale(self, stale: set[UUID]) -> None:
        """Raise for the jobs the batch no longer held."""
        if stale:
            raise JobClaimStaleError(self.consumer_name, self.partition_uuid, stale)


class _Tid(UserDefinedType):
    """PostgreSQL's row identifier type, for casts to it."""

    cache_ok = True

    def get_col_spec(self, **_kw: object) -> str:
        return "tid"


def _returned_row_id(
    table: type[AddJobRow] | type[DeleteJobRow], *, is_sqlite: bool
) -> Label[str] | Label[int]:
    """A job row's identifier, to return from a write: its location on PostgreSQL as text, its rowid on SQLite."""
    if is_sqlite:
        return literal_column(f"{table.__tablename__}.rowid").label("row_id")
    return cast(literal_column(f"{table.__tablename__}.ctid"), String).label("row_id")


def _held_jobs(
    table: type[AddJobRow] | type[DeleteJobRow],
    row_ids: list[str | int],
    claim_uuid: UUID,
    *,
    is_sqlite: bool,
) -> ColumnElement[bool]:
    """
    Match the job rows of `row_ids` that the claim of `claim_uuid` still holds, in a statement that writes `table`.

    The rows are found by their identifiers, with a TID scan on PostgreSQL
    and by rowid on SQLite, so no plan depends on the table's statistics,
    which a queue's table, often empty when analyzed, leaves misleading. The
    claim UUID, which no index covers, fences the jobs: it names one
    consumer's jobs of one partition, and a condition on an indexed column
    would give the planner a path other than the row identifiers. On
    PostgreSQL a row another transaction changed has another identifier.
    """
    if is_sqlite:
        matched = literal_column(f"{table.__tablename__}.rowid").in_(row_ids)
    else:
        matched = literal_column(f"{table.__tablename__}.ctid") == any_(
            cast(literal(row_ids, ARRAY(String)), ARRAY(_Tid()))
        )
    return and_(matched, table.claim_uuid == claim_uuid)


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
    jobs: str,
    consumer_name: str,
    partition_uuid: UUID,
    failed: Sequence[Row],
    errors: Mapping[UUID, Exception],
    *,
    max_claim_attempts: int,
    attempts_column: str,
    table: str,
) -> None:
    """Report the failed jobs that reached the maximum of attempts, which no claim takes again."""
    exhausted = [
        row.incarnation_uuid
        for row in failed
        if getattr(row, attempts_column) >= max_claim_attempts
    ]
    if exhausted:
        logger.error(
            "%s of %d incarnations for consumer %r in partition %s are no longer "
            "claimed after %d attempts; last error of the first: %r. Set their %s "
            "to 0 in %s to claim them again.",
            jobs,
            len(exhausted),
            consumer_name,
            partition_uuid,
            max_claim_attempts,
            errors[exhausted[0]],
            attempts_column,
            table,
        )


async def _lock_partition_rows(
    connection: AsyncConnection, partition_uuids: Iterable[UUID]
) -> None:
    """Lock the partitions' rows in a mode the purge's lock conflicts with and writers' locks do not, in UUID order."""
    partition_uuids = sorted(set(partition_uuids))
    if not partition_uuids:
        return
    # PostgreSQL sorts the rows before locking them, so the rows are locked
    # in UUID order.
    await connection.execute(
        select(PartitionRow.partition_uuid)
        .where(PartitionRow.partition_uuid.in_(partition_uuids))
        .order_by(PartitionRow.partition_uuid)
        .with_for_update(read=True, key_share=True)
    )


async def _purge_batch(
    connection: AsyncConnection,
    table: type[IngotRow] | type[DeleteJobRow],
    key: InstrumentedAttribute[UUID],
    partition_uuid: UUID,
    *,
    after: UUID | None,
    limit: int,
) -> tuple[int, UUID | None]:
    """
    Delete up to `limit` of a partition's rows of `table` in `key` order after `after`, and every other row of the last key found.

    Returns how many rows the batch's search found and the last key it
    found: every decision rests on what the search found, since another
    transaction may delete some of the batch first. The batch continues after
    the cursor, so it reads no row an earlier batch of its walk deleted:
    PostgreSQL keeps deleted rows in the table and its indexes until vacuum.
    A walk's first batch, from the partition's first key, steps over the rows
    earlier walks deleted.
    """
    after_cursor = [] if after is None else [key > after]
    batch = (
        select(key)
        .where(table.partition_uuid == partition_uuid, *after_cursor)
        .order_by(key)
        .limit(limit)
        .subquery()
    )
    # The batch's size and its last key, in one statement.
    row = (
        await connection.execute(
            select(batch.c[key.key], func.count().over())
            .order_by(batch.c[key.key].desc())
            .limit(1)
        )
    ).one_or_none()
    if row is None:
        return 0, None
    last, found = row
    await connection.execute(
        delete(table).where(
            table.partition_uuid == partition_uuid,
            *after_cursor,
            key <= last,
        )
    )
    return found, last


def _restrict_to_keys(
    rows: Select,
    key_column: SQLColumnExpression[UUID],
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
    rows, however many the partition holds. The keys are looked up in UUID
    order, so `rows` that lock what they select lock it in that order.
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
