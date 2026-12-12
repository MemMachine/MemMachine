"""
An ingot store in a relational database, through SQLAlchemy.

Each partition is a numbered log of changes, kept compacted. An add is a
change row, with its ingot in a row of its own while the ingot is live. A
deletion deletes the add, and its ingot with it, and writes a tombstone. A
counter on the partition's row numbers the partition's changes. Each
registered consumer reads each partition's log through a position of its own,
which every add and deletion tells of the partition's latest number. A claim
is a lease on one position, fenced by a claim generation: it takes the
position's due second passes, its due failures, and the next window of the
log. A tombstone stays until every consumer's second passes are past it.

A transaction that locks more than one of a partition's rows updates the
partition's row first, which locks it until the transaction ends, so those
transactions take turns. Every other transaction locks one position and
waits for nothing while it holds it.
"""

import json
import logging
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, NamedTuple, override
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, InstanceOf, JsonValue, field_validator
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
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
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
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

# The kinds of change.
_ADD = "add"
_DELETE = "delete"

# The most numbers one statement names in a list, well inside both
# dialects' limits on bound parameters.
_KEYS_PER_STATEMENT = 1000


class BaseIngotStore(DeclarativeBase):
    """Base class for ingot store tables."""


class PartitionRow(BaseIngotStore):
    """
    One row per created partition.

    A transaction that locks more than one of the partition's rows updates
    this row first, which locks it until the transaction ends, so those
    transactions take turns. Dropping the partition deletes the row, and its
    consumers' positions by cascade.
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

    Unregistering it deletes its positions, and their failures, by cascade.
    """

    __tablename__ = "ingot_store_cs"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )


class ChangeRow(BaseIngotStore):
    """
    A change to a partition: the add of an ingot, while the ingot is live, or a deletion's tombstone.

    A deletion deletes its ingot's add, and the add's ingot and failures by
    cascade. A tombstone stays until every consumer's second passes are past
    it and no failure references it.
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
    # When the store accepted the change, on the database clock, read in
    # the partition's turn, so the times of a partition's changes follow
    # their numbers.
    changed_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    # No foreign key to the partition's row: the purge deletes a partition's
    # changes in bounded batches, and the drop deletes the row alone.
    __table_args__ = (
        CheckConstraint("kind IN ('add', 'delete')", name="ingot_store_ch__kind"),
        # At most one add and one deletion of an incarnation. The store mints
        # incarnations at random, so they are unique without their
        # partition, and the deletion of adds names the incarnation alone.
        UniqueConstraint("incarnation_uuid", "kind", name="ingot_store_ch__in_kd"),
        # A partition's tombstones in number order, which second passes and
        # their due times read.
        Index(
            "ingot_store_ch__pu_sq_dl",
            "partition_uuid",
            "seq",
            postgresql_where=text("kind = 'delete'"),
            sqlite_where=text("kind = 'delete'"),
        ),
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
    # When the store accepted the ingot, the time of its add, kept on the
    # ingot so that a read of ingots reads one table.
    added_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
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


class PositionRow(BaseIngotStore):
    """
    A consumer's position in one partition's log.

    The consumer has ended every change numbered at or below `first_seq`:
    processed an add, or ran a tombstone's first pass, or set the change
    aside as a failure. Every tombstone numbered at or below `second_seq`
    had its second pass, was set aside, or was written before the consumer
    registered and needs none. Every add and deletion of the partition tells
    each position the partition's latest number in its own transaction.
    Deleted with its consumer, and with its partition's row.
    """

    __tablename__ = "ingot_store_ps"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    first_seq: MappedColumn[int] = mapped_column(BigInteger, nullable=False)
    second_seq: MappedColumn[int] = mapped_column(BigInteger, nullable=False)
    # The partition's latest number, as its latest add or deletion told it.
    head_seq: MappedColumn[int] = mapped_column(BigInteger, nullable=False)
    # When a claim may take the position: now while changes past
    # `first_seq` wait, else when its next second pass or failure comes due,
    # or once its claim's lease and the backoff have passed. NULL while
    # nothing waits.
    claimable_at: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Claims taken since a batch last released the position, the open one
    # included: zero under no claim.
    attempts_without_progress: MappedColumn[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    # Advanced by each claim and by the end that releases the position, so a
    # renewal or an end acts only under the claim that holds it.
    claim_generation: MappedColumn[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("0")
    )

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
        CheckConstraint(
            "first_seq <= head_seq", name="ingot_store_ps__first_behind_head"
        ),
        # Serves the adds' and deletions' updates of a partition's positions,
        # and the cascade from the partition's row.
        Index("ingot_store_ps__pu", "partition_uuid"),
        # Holds the positions with something to claim, now or later, which a
        # claim reads in due order.
        Index(
            "ingot_store_ps__cn_ca",
            "consumer_name",
            "claimable_at",
            postgresql_where=text("claimable_at IS NOT NULL"),
            sqlite_where=text("claimable_at IS NOT NULL"),
        ),
    )


class FailureRow(BaseIngotStore):
    """
    A change a consumer set aside after its processing failed, retried after a backoff.

    Read only through its position, by the consumer and partition. Deleted
    when a retry succeeds, with its change, and with its position.
    """

    __tablename__ = "ingot_store_fl"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    seq: MappedColumn[int] = mapped_column(BigInteger, primary_key=True)
    # For a tombstone, whether the pass that failed is its second.
    second_pass: MappedColumn[bool] = mapped_column(Boolean, nullable=False)
    # Claims taken since the change's last pass, the open one included. At
    # the store's maximum, no claim takes it.
    attempts: MappedColumn[int] = mapped_column(Integer, nullable=False)
    # When a claim of its position may retry it.
    claimable_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["consumer_name", "partition_uuid"],
            ["ingot_store_ps.consumer_name", "ingot_store_ps.partition_uuid"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["partition_uuid", "seq"],
            ["ingot_store_ch.partition_uuid", "ingot_store_ch.seq"],
            ondelete="CASCADE",
        ),
        # Serves the cascade from a change, and the check whether a failure
        # still references a tombstone.
        Index("ingot_store_fl__pu_sq", "partition_uuid", "seq"),
    )


class SQLAlchemyIngotStoreParams(BaseModel):
    """
    Parameters for SQLAlchemyIngotStore.

    Attributes:
        engine (AsyncEngine):
            Async SQLAlchemy engine, on PostgreSQL or SQLite. On SQLite it
            must enforce foreign keys on every connection, registered at
            engine creation (enable_sqlite_foreign_keys): the store relies on
            its cascades and does not verify enforcement. It must also begin
            its transactions explicitly, set up at engine creation
            (enable_sqlite_explicit_begin): the store's write transactions
            take SQLite's write lock at BEGIN.
        metrics_factory (MetricsFactory | None):
            An instance of MetricsFactory for collecting usage metrics
            (default: None).
        second_pass_delay_seconds (int):
            Seconds from a deletion's acceptance until its second passes come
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
            The most claims of a change since its last pass, after which no
            claim takes it (default: 10).
        base_claim_retry_backoff_seconds (int):
            Seconds before a change is claimable again after a failed claim,
            or after the lease of a claim never ended, doubled for each
            further attempt (default: 30).
        max_claim_retry_backoff_seconds (int):
            The longest the claim retry backoff grows to (default: 86400).
        purge_max_rows (int):
            The most changes a purge call finds and deletes. Each change's
            ingot and failures are deleted with it by cascade (default:
            10000).
    """

    engine: InstanceOf[AsyncEngine] = Field(
        ...,
        description=(
            "Async SQLAlchemy engine, on PostgreSQL or SQLite. On SQLite it "
            "must enforce foreign keys on every connection, registered at "
            "engine creation (enable_sqlite_foreign_keys): the store relies on "
            "its cascades and does not verify enforcement. It must also begin "
            "its transactions explicitly, set up at engine creation "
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
            "Seconds from a deletion's acceptance until its second passes come "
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
            "The most claims of a change since its last pass, after which no "
            "claim takes it"
        ),
    )
    base_claim_retry_backoff_seconds: int = Field(
        30,
        gt=0,
        description=(
            "Seconds before a change is claimable again after a failed claim, "
            "or after the lease of a claim never ended, doubled for each "
            "further attempt"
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
            "ingot and failures are deleted with it by cascade"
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

    @property
    def dialect_name(self) -> str:
        """The engine's dialect."""
        return self.engine.dialect.name

    def backoff_seconds(self, attempts: int) -> int:
        """The claim retry backoff after `attempts` attempts: the base doubled for each attempt after the first, at most the maximum."""
        seconds = self.base_claim_retry_backoff_seconds
        for _ in range(max(attempts - 1, 0)):
            if seconds >= self.max_claim_retry_backoff_seconds:
                break
            seconds *= 2
        return min(seconds, self.max_claim_retry_backoff_seconds)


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
        self._dialect_name = self._engine.dialect.name
        self._is_sqlite = self._dialect_name == "sqlite"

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
                # Taking the numbers takes the partition's turn.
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
                changed = (
                    await connection.execute(
                        insert(ChangeRow)
                        .values(changed_at=_clock(self._dialect_name))
                        .returning(ChangeRow.seq, ChangeRow.changed_at),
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
                ).all()
                added_at = {row.seq: ensure_tz_aware(row.changed_at) for row in changed}
                await connection.execute(
                    insert(IngotRow),
                    [
                        {
                            "partition_uuid": self._partition_uuid,
                            "seq": first_seq + i,
                            "ingot_uuid": ingot.ingot_uuid,
                            "incarnation_uuid": incarnation_uuids[ingot.ingot_uuid],
                            "added_at": added_at[first_seq + i],
                            "content_kind": ingot.content_kind,
                            "content": ingot.content,
                            "properties": encoded_properties[i],
                        }
                        for i, ingot in enumerate(ingots)
                    ],
                )
                await _tell_positions(
                    connection, self._partition_uuid, head_seq=last_seq
                )
        except IntegrityError as err:
            existing = await self._live_ingot_uuids(
                ingot.ingot_uuid for ingot in ingots
            )
            if existing:
                raise IngotAlreadyExistsError(existing) from err
            raise

        return [
            IngotRecord(
                ingot=ingot,
                incarnation_uuid=incarnation_uuids[ingot.ingot_uuid],
                added_at=added_at[first_seq + i],
            )
            for i, ingot in enumerate(ingots)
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
            # A dropped partition has no row, and no ingots.
            turn = await _take_turn(connection, self._partition_uuid)
            if turn is None:
                return
            last_seq = turn.last_seq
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
            # delete the adds' ingots and failures.
            await connection.execute(
                delete(ChangeRow).where(
                    _by_incarnation(set(deleted), _ADD, is_sqlite=self._is_sqlite)
                )
            )
            if not await _consumer_names(connection):
                # A tombstone stays only while a consumer owes it a pass.
                return
            await connection.execute(
                insert(ChangeRow).values(changed_at=_clock(self._dialect_name)),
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
            await _tell_positions(
                connection, self._partition_uuid, head_seq=last_seq + len(deleted)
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

    @override
    async def get_live_incarnations(
        self, incarnation_uuids: Iterable[UUID]
    ) -> set[UUID]:
        incarnation_uuids = set(incarnation_uuids)
        if not incarnation_uuids:
            return set()

        async with (
            self._tracker("get_live_incarnations"),
            self._engine.connect() as connection,
        ):
            # Looked up by incarnation alone, from the index that holds both
            # columns read, and kept only where they are the partition's.
            rows = await connection.execute(
                select(IngotRow.incarnation_uuid, IngotRow.partition_uuid).where(
                    _ingots_of(incarnation_uuids, is_sqlite=self._is_sqlite)
                )
            )
            return {
                row.incarnation_uuid
                for row in rows
                if row.partition_uuid == self._partition_uuid
            }


class SQLAlchemyIngotStore(IngotStore):
    """
    An ingot store in a relational database.

    No transaction stays open while a consumer runs a batch. A claim that
    takes a change's last attempt is reported, and so is its failure. The
    change then stays unclaimed until it or its partition is deleted, or an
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
            await self._lock_out_turns(connection)
            if await _is_registered(connection, consumer_name):
                return
            await connection.execute(
                insert(ConsumerRow).values(consumer_name=consumer_name)
            )
            # Every partition with changes gets a position at its start, which
            # its claims walk like any other. The tombstones written so far
            # end incarnations the consumer never processed, so they need no
            # passes from it. No add or deletion runs while the lock is held,
            # so every later one tells the position itself.
            await connection.execute(
                insert(PositionRow).from_select(
                    [
                        PositionRow.consumer_name,
                        PositionRow.partition_uuid,
                        PositionRow.first_seq,
                        PositionRow.second_seq,
                        PositionRow.head_seq,
                        PositionRow.claimable_at,
                    ],
                    select(
                        literal(consumer_name, String(_CONSUMER_NAME_MAX_BYTES)),
                        PartitionRow.partition_uuid,
                        literal(0, BigInteger),
                        PartitionRow.last_seq,
                        PartitionRow.last_seq,
                        _now(self._engine.dialect.name),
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
            await self._lock_out_turns(connection)
            # The tombstones the consumer still owes passes, the only ones the
            # unregistration can free: past its second passes, or set aside
            # as its failures.
            owed: dict[UUID, set[int]] = {}
            for partition_uuid, seq in await connection.execute(
                select(ChangeRow.partition_uuid, ChangeRow.seq)
                .select_from(PositionRow)
                .join(
                    ChangeRow,
                    and_(
                        ChangeRow.partition_uuid == PositionRow.partition_uuid,
                        _kind_is(ChangeRow.kind, _DELETE),
                        ChangeRow.seq > PositionRow.second_seq,
                    ),
                )
                .where(PositionRow.consumer_name == consumer_name)
            ):
                owed.setdefault(partition_uuid, set()).add(seq)
            for partition_uuid, seq in await connection.execute(
                select(FailureRow.partition_uuid, FailureRow.seq).where(
                    FailureRow.consumer_name == consumer_name
                )
            ):
                owed.setdefault(partition_uuid, set()).add(seq)
            # The cascades delete the consumer's positions and failures.
            await connection.execute(
                delete(ConsumerRow).where(ConsumerRow.consumer_name == consumer_name)
            )
            for partition_uuid, seqs in owed.items():
                await _delete_passed_tombstones(connection, partition_uuid, seqs)

    async def _lock_out_turns(self, connection: AsyncConnection) -> None:
        """
        Wait for the partitions' turns in flight, and hold off new ones until the transaction ends.

        A turn starts by updating or deleting a partition's row, which takes
        a lock on the partitions' table that this lock conflicts with. The
        caller takes this lock before any other. On SQLite the write
        transaction holds the database's write lock from BEGIN already.
        """
        if self._is_sqlite:
            return
        await connection.execute(
            text(f"LOCK TABLE {PartitionRow.__tablename__} IN SHARE ROW EXCLUSIVE MODE")
        )

    # Claims

    @override
    async def claim_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> JobBatch | None:
        if limit < 1:
            raise ValueError(f"Claim limit {limit} must be at least 1")
        settings = self._claim_settings
        # Each round leases the position that came due first. A round whose
        # position has nothing to deliver releases it, moved past what is
        # gone, and the next round leases the position due after it. Each
        # step is a transaction of its own: one that updated its position
        # twice would lock the rows the position references, for the
        # database's check of the second update.
        while True:
            async with self._tracker("claim_jobs"):
                async with write_connection(self._engine) as connection:
                    claimed = await _claim_position(
                        connection,
                        settings,
                        consumer_name,
                        limit=limit,
                        lease_seconds=lease_seconds,
                    )
                if claimed is None:
                    return None
                if isinstance(claimed, _Unclaimed):
                    async with write_connection(self._engine) as connection:
                        await _release_unclaimed(
                            connection,
                            settings,
                            consumer_name,
                            claimed.partition_uuid,
                            claim_generation=claimed.claim_generation,
                            first_seq=claimed.first_seq,
                            second_seq=claimed.second_seq,
                        )
                    continue
                if isinstance(claimed, _Stuck):
                    async with write_connection(self._engine) as connection:
                        await _set_aside_stuck(
                            connection, settings, consumer_name, claimed
                        )
                    continue
                failure_attempts: dict[int, int] = {}
                if claimed.taken.failure_rows:
                    async with write_connection(self._engine) as connection:
                        failure_attempts = await _retry_failures(
                            connection,
                            settings,
                            consumer_name,
                            claimed,
                            lease_seconds=lease_seconds,
                        )
                batch = _batch(settings, consumer_name, claimed, failure_attempts)
                if batch.items:
                    return batch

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
        # a call that fails on contention is safe to repeat. Each call takes
        # the partition's turn, so it reads the cursor its predecessor
        # committed.
        async with (
            self._tracker("purge_partition"),
            write_connection(self._engine) as connection,
        ):
            turn = await _take_turn(connection, partition_uuid)
            purged_through = None if turn is None else turn.changes_purged_through
            # Each change takes a number past every earlier change's, in the
            # partition's turn, so no change appears behind the cursor: the
            # walk ends at the first call that finds nothing after it.
            # Deleting a change deletes its ingot and its failures by cascade.
            found, last_seq = await _purge_batch(
                connection,
                partition_uuid,
                after=purged_through,
                limit=self._purge_max_rows,
            )
            if last_seq is not None and turn is not None:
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
            # The cascades delete the partition's positions and their
            # failures.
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


class _Item(NamedTuple):
    """A change a batch delivers, and how."""

    # Where the batch took it from: the window of the log past the position
    # (_WINDOW), the tombstones due for their second passes (_SECOND), or
    # the position's failures (_FAILURE).
    source: str
    seq: int
    kind: str
    # For a tombstone, whether the batch delivers its second pass.
    second_pass: bool
    attempt: int


_WINDOW = "window"
_SECOND = "second"
_FAILURE = "failure"

# The outcomes a batch's holder reports for its items.
_DONE = "done"
_FIRST_PASS_DONE = "first_pass_done"
_FAILED = "failed"


@dataclass(frozen=True)
class _SQLAlchemyJobBatch(JobBatch):
    """A claim on one position, whose methods write the store's tables directly."""

    consumer_name: str
    claim_generation: int
    settings: _ClaimSettings = field(repr=False, compare=False)
    # The numbers the batch read past the position, and the tombstones'
    # second passes it took: (start, end], each.
    first_window: tuple[int, int]
    second_window: tuple[int, int]
    items: dict[UUID, _Item] = field(repr=False, compare=False)
    # The items the batch has ended, which it no longer holds.
    ended: set[UUID] = field(default_factory=set, repr=False, compare=False)

    @override
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        settings = self.settings
        dialect_name = settings.dialect_name
        async with (
            settings.tracker("renew_job_batch"),
            write_connection(settings.engine) as connection,
        ):
            # The update locks the position's row, the transaction's one
            # lock, which a deletion's update of the partition's positions
            # waits for. So a deletion of an ingot takes effect after this
            # renewal or keeps the read below from finding the ingot.
            renewed = (
                await connection.execute(
                    update(PositionRow)
                    .where(
                        PositionRow.consumer_name == self.consumer_name,
                        PositionRow.partition_uuid == self.partition_uuid,
                        PositionRow.claim_generation == self.claim_generation,
                    )
                    .values(
                        claimable_at=_shifted(
                            dialect_name,
                            _now(dialect_name),
                            lease_seconds
                            + _claim_retry_backoff_seconds(
                                dialect_name,
                                PositionRow.attempts_without_progress,
                                base_seconds=settings.base_claim_retry_backoff_seconds,
                                max_seconds=settings.max_claim_retry_backoff_seconds,
                            ),
                        ),
                    )
                    .returning(PositionRow.partition_uuid)
                )
            ).one_or_none()
            if renewed is None:
                return set()
            held = {
                incarnation_uuid: item
                for incarnation_uuid, item in self.items.items()
                if incarnation_uuid not in self.ended
            }
            adds = {i for i, item in held.items() if item.kind == _ADD}
            live = (
                {
                    row.incarnation_uuid
                    for row in await connection.execute(
                        select(
                            IngotRow.incarnation_uuid, IngotRow.partition_uuid
                        ).where(_ingots_of(adds, is_sqlite=dialect_name == "sqlite"))
                    )
                    if row.partition_uuid == self.partition_uuid
                }
                if adds
                else set()
            )
        return live | {i for i, item in held.items() if item.kind == _DELETE}

    @override
    async def progress(self, incarnation_uuids: Iterable[UUID]) -> None:
        stale = await self._end(
            dict.fromkeys(incarnation_uuids, (_FIRST_PASS_DONE, None)),
            operation="progress_delete_jobs",
        )
        self._raise_if_stale(stale)

    @override
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        stale = await self._end(
            dict.fromkeys(incarnation_uuids, (_DONE, None)),
            operation="complete_jobs",
        )
        self._raise_if_stale(stale)

    @override
    async def fail(self, errors: Mapping[UUID, Exception]) -> None:
        for incarnation_uuid, error in errors.items():
            item = self.items.get(incarnation_uuid)
            if item is None:
                continue
            if item.kind == _ADD:
                error.add_note(
                    f"Add of incarnation {incarnation_uuid} for consumer "
                    f"{self.consumer_name!r} in partition {self.partition_uuid}, "
                    f"attempt {item.attempt}"
                )
            else:
                error.add_note(
                    f"{'Second' if item.second_pass else 'First'} pass of the "
                    f"deletion of incarnation {incarnation_uuid} for consumer "
                    f"{self.consumer_name!r} in partition {self.partition_uuid}, "
                    f"attempt {item.attempt}"
                )
        stale = await self._end(
            {i: (_FAILED, error) for i, error in errors.items()},
            operation="fail_jobs",
        )
        self._raise_if_stale(stale)

    async def _end(
        self,
        outcomes: Mapping[UUID, tuple[str, Exception | None]],
        *,
        operation: str,
    ) -> set[UUID]:
        """End the batch's items with their outcomes, move the position past every ended prefix, and release it once every item has ended; return the incarnations the batch did not hold."""
        settings = self.settings
        stale = {
            incarnation_uuid
            for incarnation_uuid, (outcome, _) in outcomes.items()
            if not self._holds(incarnation_uuid, outcome)
        }
        ending = {i: o for i, o in outcomes.items() if i not in stale}
        if not ending:
            return stale
        ended = self.ended | set(ending)
        released = all(i in ended for i in self.items)
        failed = {
            i: error for i, (outcome, error) in ending.items() if outcome == _FAILED
        }
        done = [self.items[i] for i in ending if i not in failed]
        # A done pass of a change retried from a failure, or of a tombstone's
        # second pass, clears the failure set aside for the change. The
        # window past the position holds no failures, which are at or behind
        # it.
        cleared = sorted(item.seq for item in done if item.source != _WINDOW)
        passed = {
            item.seq for item in done if item.kind == _DELETE and item.second_pass
        }
        first_seq = self._end_of(_WINDOW, ended)
        second_seq = self._end_of(_SECOND, ended)
        values: dict[str, object] = {"first_seq": first_seq, "second_seq": second_seq}
        if released:
            # A later renewal or end of this batch finds the generation
            # changed and acts on nothing.
            values.update(
                attempts_without_progress=0,
                claim_generation=self.claim_generation + 1,
            )
            # A failure the end sets aside changes when the position next
            # comes due, so a release that sets one aside schedules it after;
            # the failures the end clears are left out of the due time it
            # sets.
            if not failed:
                values["claimable_at"] = _due_time(
                    settings,
                    first_seq=literal(first_seq, BigInteger),
                    second_seq=literal(second_seq, BigInteger),
                    cleared=cleared,
                )
        async with (
            settings.tracker(operation),
            write_connection(settings.engine) as connection,
        ):
            # An end that writes failures or deletes tombstones locks more
            # rows than its position, so it takes the partition's turn first.
            # A dropped partition has no row, and no positions.
            if (failed or cleared) and (
                await _take_turn(connection, self.partition_uuid) is None
            ):
                return set(outcomes)
            # The update acts only under the batch's claim.
            held = (
                await connection.execute(
                    update(PositionRow)
                    .where(
                        self._position(),
                        PositionRow.claim_generation == self.claim_generation,
                    )
                    .values(values)
                    .returning(PositionRow.partition_uuid)
                )
            ).one_or_none()
            if held is None:
                return set(outcomes)
            exhausted = await self._apply(connection, failed, cleared)
            if released and failed:
                await _schedule_position(
                    connection, settings, self.consumer_name, self.partition_uuid
                )
            if passed:
                await _delete_passed_tombstones(connection, self.partition_uuid, passed)
        self.ended.update(ending)
        if exhausted:
            logger.error(
                "%d changes for consumer %r in partition %s are no longer "
                "claimed after %d attempts; last error of the first: %r. Set "
                "their attempts to 0 in %s to claim them again.",
                len(exhausted),
                self.consumer_name,
                self.partition_uuid,
                settings.max_claim_attempts,
                exhausted[0],
                FailureRow.__tablename__,
            )
        return stale

    async def _apply(
        self,
        connection: AsyncConnection,
        failed: Mapping[UUID, Exception | None],
        cleared: Sequence[int],
    ) -> list[Exception]:
        """Set aside the failed items, and delete the failures of the `cleared` numbers; return the errors of the failures at the maximum of attempts."""
        exhausted: list[Exception] = []
        for incarnation_uuid, error in failed.items():
            item = self.items[incarnation_uuid]
            set_aside = await self._set_aside(connection, item)
            if set_aside and item.attempt >= self.settings.max_claim_attempts and error:
                exhausted.append(error)
        for chunk in _chunks(cleared):
            await connection.execute(
                delete(FailureRow).where(
                    FailureRow.consumer_name == self.consumer_name,
                    FailureRow.partition_uuid == self.partition_uuid,
                    FailureRow.seq.in_(chunk),
                )
            )
        return exhausted

    def _position(self) -> ColumnElement[bool]:
        """The batch's position."""
        return and_(
            PositionRow.consumer_name == self.consumer_name,
            PositionRow.partition_uuid == self.partition_uuid,
        )

    def _holds(self, incarnation_uuid: UUID, outcome: str) -> bool:
        """Whether the batch holds the incarnation's item for the outcome: unended, and a first pass only for a tombstone's first pass."""
        item = self.items.get(incarnation_uuid)
        if item is None or incarnation_uuid in self.ended:
            return False
        if outcome == _FIRST_PASS_DONE:
            return item.kind == _DELETE and not item.second_pass
        return True

    def _end_of(self, source: str, ended: set[UUID]) -> int:
        """How far the position may move past its window of `source`: to the window's end once every item of it has ended, else to just before the first item still held."""
        _, end = self.first_window if source == _WINDOW else self.second_window
        held = [
            item.seq
            for incarnation_uuid, item in self.items.items()
            if item.source == source and incarnation_uuid not in ended
        ]
        return min(held) - 1 if held else end

    async def _set_aside(self, connection: AsyncConnection, item: _Item) -> bool:
        """Set an item aside as a failure, retried after the backoff; return whether the partition still holds the item's change."""
        settings = self.settings
        dialect_name = settings.dialect_name
        second_pass = item.kind == _DELETE and item.second_pass
        return await _upsert_failure(
            connection,
            dialect_name,
            consumer_name=self.consumer_name,
            partition_uuid=self.partition_uuid,
            seq=item.seq,
            second_pass=second_pass,
            attempts=item.attempt,
            claimable_at=_shifted(
                dialect_name,
                _now(dialect_name),
                settings.backoff_seconds(item.attempt),
            ),
        )

    def _raise_if_stale(self, stale: set[UUID]) -> None:
        """Raise for the items the batch no longer held."""
        if stale:
            raise JobClaimStaleError(self.consumer_name, self.partition_uuid, stale)


class _Unclaimed(NamedTuple):
    """A position a claim leased and found nothing to deliver through, and the numbers the position may move to as it is released."""

    partition_uuid: UUID
    claim_generation: int
    first_seq: int
    second_seq: int


class _Leased(NamedTuple):
    """A position a claim leased, and the changes the claim took through it."""

    partition_uuid: UUID
    claim_generation: int
    # Claims taken since a batch last released the position, this one
    # included.
    attempts: int
    first_seq: int
    second_seq: int
    taken: "_Taken"


class _Stuck(NamedTuple):
    """A position a claim leased after the maximum of claims since its last release."""

    partition_uuid: UUID
    claim_generation: int
    first_seq: int
    second_seq: int
    head_seq: int


async def _claim_position(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    *,
    limit: int,
    lease_seconds: int,
) -> _Leased | _Stuck | _Unclaimed | None:
    """
    Lease the consumer's position that came due first, and read up to `limit` changes through it.

    The transaction's one write locks that one position, without waiting
    for it, and its reads wait for no lock. The claim takes the position's
    tombstones due for their second passes, then its failures due for a
    retry, then the next window of numbers past the position. A claim that
    follows one that never ended takes one change, so a change that keeps
    its claims from ending is claimed alone. Returns None when no position is
    due.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    attempts_after = PositionRow.attempts_without_progress + 1
    # The position that came due first, locked and leased in one statement.
    # A materialized CTE is evaluated once, so the update leases exactly the
    # position it locked. SQLite drops the locking clause; there the write
    # transaction serializes claims.
    due = (
        select(PositionRow.partition_uuid)
        .where(
            PositionRow.consumer_name == consumer_name,
            PositionRow.claimable_at <= now,
        )
        .order_by(PositionRow.claimable_at)
        .limit(1)
        .with_for_update(skip_locked=True)
        .cte("due")
        .prefix_with("MATERIALIZED")
    )
    position = (
        await connection.execute(
            update(PositionRow)
            .where(
                PositionRow.consumer_name == consumer_name,
                PositionRow.partition_uuid
                == select(due.c.partition_uuid).scalar_subquery(),
            )
            .values(
                claim_generation=PositionRow.claim_generation + 1,
                attempts_without_progress=attempts_after,
                claimable_at=_shifted(
                    dialect_name,
                    now,
                    lease_seconds
                    + _claim_retry_backoff_seconds(
                        dialect_name,
                        attempts_after,
                        base_seconds=settings.base_claim_retry_backoff_seconds,
                        max_seconds=settings.max_claim_retry_backoff_seconds,
                    ),
                ),
            )
            .returning(
                PositionRow.partition_uuid,
                PositionRow.first_seq,
                PositionRow.second_seq,
                PositionRow.head_seq,
                PositionRow.attempts_without_progress,
                PositionRow.claim_generation,
            )
        )
    ).one_or_none()
    if position is None:
        return None
    partition_uuid = position.partition_uuid
    first_seq, second_seq = position.first_seq, position.second_seq
    attempts = position.attempts_without_progress
    if attempts > settings.max_claim_attempts:
        return _Stuck(
            partition_uuid=partition_uuid,
            claim_generation=position.claim_generation,
            first_seq=first_seq,
            second_seq=second_seq,
            head_seq=position.head_seq,
        )
    if attempts > 1:
        limit = 1

    async def take() -> _Taken:
        return _take(
            await _read_changes(
                connection,
                settings,
                consumer_name,
                partition_uuid,
                first_seq=first_seq,
                second_seq=second_seq,
                head_seq=position.head_seq,
                limit=limit,
            ),
            first_seq=first_seq,
            second_seq=second_seq,
            head_seq=position.head_seq,
            limit=limit,
        )

    taken = await take()
    if not taken.rows and taken.first_end < position.head_seq:
        # The window held only numbers whose changes are gone, so the claim
        # reads again from the next change the position is owed.
        first_seq = await _last_before_next_change(
            connection,
            partition_uuid,
            after=taken.first_end,
            second_seq=second_seq,
            head_seq=position.head_seq,
        )
        second_seq = taken.second_end
        taken = await take()
    if taken.rows:
        return _Leased(
            partition_uuid=partition_uuid,
            claim_generation=position.claim_generation,
            attempts=attempts,
            first_seq=first_seq,
            second_seq=second_seq,
            taken=taken,
        )
    return _Unclaimed(
        partition_uuid=partition_uuid,
        claim_generation=position.claim_generation,
        first_seq=taken.first_end,
        second_seq=taken.second_end,
    )


async def _last_before_next_change(
    connection: AsyncConnection,
    partition_uuid: UUID,
    *,
    after: int,
    second_seq: int,
    head_seq: int,
) -> int:
    """
    How far a claim may read on past numbers whose changes are gone: to just before the partition's next change past `after` that the position is owed, or to `head_seq` if it is owed none.

    A tombstone at or below the position's second passes was written before
    the consumer registered, and the position is owed no pass of it.
    """
    next_seq = (
        await connection.execute(
            select(func.min(ChangeRow.seq)).where(
                ChangeRow.partition_uuid == partition_uuid,
                ChangeRow.seq > after,
                ChangeRow.seq <= head_seq,
                ~and_(_kind_is(ChangeRow.kind, _DELETE), ChangeRow.seq <= second_seq),
            )
        )
    ).scalar_one()
    return head_seq if next_seq is None else next_seq - 1


_SECOND_CANDIDATE = "second"
_FAILURE_CANDIDATE = "failure"
_WINDOW_CANDIDATE = "window"


async def _read_changes(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    *,
    first_seq: int,
    second_seq: int,
    head_seq: int,
    limit: int,
) -> Sequence[Row]:
    """
    Read, in one statement, what a claim of a position may take: its tombstones past its second passes and not past its first, its due failures, and its next window of numbers.

    Each part is bounded by the position: up to `limit` and one more
    tombstones, each marked whether the second-pass delay has passed since
    its deletion; up to twice `limit` failures, since those the second passes
    take are dropped; and the changes numbered up to `limit` past the
    position, a range bounded by numbers, read in no order.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)

    def candidates(
        source: str, *extra: SQLColumnExpression[Any]
    ) -> list[SQLColumnExpression[Any]]:
        return [
            literal(source, String).label("source"),
            ChangeRow.seq,
            ChangeRow.kind,
            *_DELIVERY_COLUMNS,
            *extra,
        ]

    no_failure = (
        literal(None, Boolean).label("second_pass"),
        literal(None, Integer).label("attempts"),
    )
    parts = []
    if first_seq > second_seq:
        parts.append(
            select(
                *candidates(
                    _SECOND_CANDIDATE,
                    *no_failure,
                    case(
                        (
                            ChangeRow.changed_at
                            <= _shifted(
                                dialect_name, now, -settings.second_pass_delay_seconds
                            ),
                            True,
                        ),
                        else_=False,
                    ).label("due"),
                )
            )
            .select_from(ChangeRow)
            .outerjoin(IngotRow, _INGOT_OF_CHANGE)
            .where(
                ChangeRow.partition_uuid == partition_uuid,
                _kind_is(ChangeRow.kind, _DELETE),
                ChangeRow.seq > second_seq,
                ChangeRow.seq <= first_seq,
            )
            .order_by(ChangeRow.seq)
            .limit(limit + 1)
        )
    parts.append(
        select(
            *candidates(
                _FAILURE_CANDIDATE,
                FailureRow.second_pass,
                FailureRow.attempts,
                literal(None, Boolean).label("due"),
            )
        )
        .select_from(FailureRow)
        .join(
            ChangeRow,
            and_(
                ChangeRow.partition_uuid == FailureRow.partition_uuid,
                ChangeRow.seq == FailureRow.seq,
            ),
        )
        .outerjoin(IngotRow, _INGOT_OF_CHANGE)
        .where(
            FailureRow.consumer_name == consumer_name,
            FailureRow.partition_uuid == partition_uuid,
            FailureRow.claimable_at <= now,
            FailureRow.attempts < settings.max_claim_attempts,
        )
        .order_by(FailureRow.seq)
        .limit(2 * limit)
    )
    if head_seq > first_seq:
        parts.append(
            select(
                *candidates(
                    _WINDOW_CANDIDATE,
                    *no_failure,
                    literal(None, Boolean).label("due"),
                )
            )
            .select_from(ChangeRow)
            .outerjoin(IngotRow, _INGOT_OF_CHANGE)
            .where(
                ChangeRow.partition_uuid == partition_uuid,
                ChangeRow.seq > first_seq,
                ChangeRow.seq <= min(first_seq + limit, head_seq),
            )
        )
    # Each part keeps its own order and limit inside a subquery.
    subqueries = [part.subquery() for part in parts]
    return (
        await connection.execute(
            union_all(*(select(subquery) for subquery in subqueries))
        )
    ).all()


class _Taken(NamedTuple):
    """The changes a claim takes, and how far its position may move once the batch ends them."""

    second_rows: list[Row]
    second_end: int
    failure_rows: list[Row]
    window_rows: list[Row]
    first_end: int

    @property
    def rows(self) -> int:
        """How many changes the claim takes."""
        return len(self.second_rows) + len(self.failure_rows) + len(self.window_rows)


def _take(
    rows: Sequence[Row],
    *,
    first_seq: int,
    second_seq: int,
    head_seq: int,
    limit: int,
) -> _Taken:
    """
    Choose up to `limit` of the changes a claim read: the due second passes, then the failures they do not cover, then the window.

    The tombstones' times follow their numbers, so the due second passes end
    at the first that is not, and the position's second passes may move up
    to just before it. A tombstone at or below the position's second passes
    was written before the consumer registered, and needs no pass from it.
    """
    by_source: dict[str, list[Row]] = {}
    for row in sorted(rows, key=lambda row: row.seq):
        by_source.setdefault(row.source, []).append(row)
    second_rows: list[Row] = []
    second_end = second_seq
    candidates = by_source.get(_SECOND_CANDIDATE, [])
    for row in candidates:
        if not row.due:
            second_end = row.seq - 1
            break
        if len(second_rows) == limit:
            second_end = second_rows[-1].seq
            break
        second_rows.append(row)
    else:
        second_end = first_seq if len(candidates) <= limit else second_rows[-1].seq
    covered = {row.seq for row in second_rows}
    room = limit - len(second_rows)
    failure_rows = [
        row for row in by_source.get(_FAILURE_CANDIDATE, []) if row.seq not in covered
    ][:room]
    room -= len(failure_rows)
    first_end = min(first_seq + room, head_seq)
    window_rows = [
        row
        for row in by_source.get(_WINDOW_CANDIDATE, [])
        if row.seq <= first_end and not (row.kind == _DELETE and row.seq <= second_seq)
    ]
    return _Taken(
        second_rows=second_rows,
        second_end=max(second_seq, second_end),
        failure_rows=failure_rows,
        window_rows=window_rows,
        first_end=first_end,
    )


async def _retry_failures(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    leased: _Leased,
    *,
    lease_seconds: int,
) -> dict[int, int]:
    """
    Count a claim's attempt on each failure it retries, in the partition's turn; return their attempts by number.

    A claim that never ends leaves each failure claimable after the lease
    and the backoff. A failure whose change was deleted after the claim read
    it is left out, and a claim that then holds nothing releases its
    position.
    """
    dialect_name = settings.dialect_name
    taken = leased.taken
    attempts: dict[int, int] = {}
    # A dropped partition has no row, and no positions or failures.
    if await _take_turn(connection, leased.partition_uuid) is not None:
        for chunk in _chunks(sorted(row.seq for row in taken.failure_rows)):
            for row in await connection.execute(
                update(FailureRow)
                .where(
                    FailureRow.consumer_name == consumer_name,
                    FailureRow.partition_uuid == leased.partition_uuid,
                    FailureRow.seq.in_(chunk),
                )
                .values(
                    attempts=FailureRow.attempts + 1,
                    claimable_at=_shifted(
                        dialect_name,
                        _now(dialect_name),
                        lease_seconds
                        + _claim_retry_backoff_seconds(
                            dialect_name,
                            FailureRow.attempts + 1,
                            base_seconds=settings.base_claim_retry_backoff_seconds,
                            max_seconds=settings.max_claim_retry_backoff_seconds,
                        ),
                    ),
                )
                .returning(FailureRow.seq, FailureRow.attempts)
            ):
                attempts[row.seq] = row.attempts
    if not (attempts or taken.second_rows or taken.window_rows):
        await _release_unclaimed(
            connection,
            settings,
            consumer_name,
            leased.partition_uuid,
            claim_generation=leased.claim_generation,
            first_seq=taken.first_end,
            second_seq=taken.second_end,
        )
    return attempts


def _batch(
    settings: _ClaimSettings,
    consumer_name: str,
    leased: _Leased,
    failure_attempts: Mapping[int, int],
) -> _SQLAlchemyJobBatch:
    """Build a claim's batch from the changes it took: the second passes, the failures whose attempts it counted, and the window."""
    attempts = leased.attempts
    second_rows = leased.taken.second_rows
    failure_rows = [
        row for row in leased.taken.failure_rows if row.seq in failure_attempts
    ]
    window_rows = leased.taken.window_rows
    last_attempts = sum(
        1 for a in failure_attempts.values() if a >= settings.max_claim_attempts
    )
    if attempts >= settings.max_claim_attempts:
        last_attempts += len(second_rows) + len(window_rows)
    if last_attempts:
        logger.error(
            "A claim of consumer %r took the last attempt, %d, of %d changes in "
            "partition %s; if the claim fails or is abandoned, they are no "
            "longer claimed.",
            consumer_name,
            settings.max_claim_attempts,
            last_attempts,
            leased.partition_uuid,
        )
    items: dict[UUID, _Item] = {}
    records: list[IngotRecord] = []
    record_attempts: dict[UUID, int] = {}
    delete_jobs: list[DeleteJob] = []
    taken = (
        [(row, _SECOND, _DELETE, True, attempts) for row in second_rows]
        + [
            (
                row,
                _FAILURE,
                row.kind,
                row.kind == _DELETE and row.second_pass,
                failure_attempts[row.seq],
            )
            for row in failure_rows
        ]
        + [(row, _WINDOW, row.kind, False, attempts) for row in window_rows]
    )
    for row, source, kind, second_pass, attempt in taken:
        items[row.incarnation_uuid] = _Item(
            source=source,
            seq=row.seq,
            kind=kind,
            second_pass=second_pass,
            attempt=attempt,
        )
        if kind == _ADD:
            records.append(_record_from_row(row))
            record_attempts[row.incarnation_uuid] = attempt
        else:
            delete_jobs.append(
                DeleteJob(
                    incarnation_uuid=row.incarnation_uuid,
                    second_pass=second_pass,
                    attempt=attempt,
                )
            )
    return _SQLAlchemyJobBatch(
        partition_uuid=leased.partition_uuid,
        records=records,
        attempts=record_attempts,
        delete_jobs=delete_jobs,
        consumer_name=consumer_name,
        claim_generation=leased.claim_generation,
        settings=settings,
        first_window=(leased.first_seq, leased.taken.first_end),
        second_window=(leased.second_seq, leased.taken.second_end),
        items=items,
    )


async def _set_aside_stuck(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    stuck: _Stuck,
) -> None:
    """
    Set aside, with no attempts left, the first change a stuck position would deliver past its failures, and release the position, in the partition's turn.

    None of the position's claims since its last release ended, and each
    after the first took one change. A failure counts its own attempts.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    partition_uuid = stuck.partition_uuid
    # A dropped partition has no row, and no positions.
    if await _take_turn(connection, partition_uuid) is None:
        return
    second = (
        await connection.execute(
            select(ChangeRow.seq)
            .where(
                ChangeRow.partition_uuid == partition_uuid,
                _kind_is(ChangeRow.kind, _DELETE),
                ChangeRow.seq > stuck.second_seq,
                ChangeRow.seq <= stuck.first_seq,
                ChangeRow.changed_at
                <= _shifted(dialect_name, now, -settings.second_pass_delay_seconds),
            )
            .order_by(ChangeRow.seq)
            .limit(1)
        )
    ).scalar_one_or_none()
    first = None
    if second is None:
        first = (
            await connection.execute(
                select(ChangeRow.seq)
                .where(
                    ChangeRow.partition_uuid == partition_uuid,
                    ChangeRow.seq > stuck.first_seq,
                    ChangeRow.seq <= stuck.head_seq,
                    ~and_(
                        _kind_is(ChangeRow.kind, _DELETE),
                        ChangeRow.seq <= stuck.second_seq,
                    ),
                )
                .order_by(ChangeRow.seq)
                .limit(1)
            )
        ).scalar_one_or_none()
    released = await _release_unclaimed(
        connection,
        settings,
        consumer_name,
        partition_uuid,
        claim_generation=stuck.claim_generation,
        first_seq=stuck.first_seq if first is None else first,
        second_seq=stuck.second_seq if second is None else second,
    )
    set_aside = first if second is None else second
    if not released or set_aside is None:
        return
    await _upsert_failure(
        connection,
        dialect_name,
        consumer_name=consumer_name,
        partition_uuid=partition_uuid,
        seq=set_aside,
        second_pass=second is not None,
        attempts=settings.max_claim_attempts,
        claimable_at=now,
    )
    logger.error(
        "Claims of consumer %r in partition %s ended %d times without "
        "releasing its position; change %d is set aside, no longer claimed. "
        "Set its attempts to 0 in %s to claim it again.",
        consumer_name,
        partition_uuid,
        settings.max_claim_attempts,
        set_aside,
        FailureRow.__tablename__,
    )


async def _release_unclaimed(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    *,
    claim_generation: int,
    first_seq: int,
    second_seq: int,
) -> bool:
    """Move a leased position whose claim holds no changes to the numbers given, and release it; return whether the claim still held it."""
    released = (
        await connection.execute(
            update(PositionRow)
            .where(
                PositionRow.consumer_name == consumer_name,
                PositionRow.partition_uuid == partition_uuid,
                PositionRow.claim_generation == claim_generation,
            )
            .values(
                first_seq=first_seq,
                second_seq=second_seq,
                attempts_without_progress=0,
                claimable_at=_due_time(
                    settings,
                    first_seq=literal(first_seq, BigInteger),
                    second_seq=literal(second_seq, BigInteger),
                ),
            )
            .returning(PositionRow.partition_uuid)
        )
    ).one_or_none()
    return released is not None


async def _take_turn(connection: AsyncConnection, partition_uuid: UUID) -> Row | None:
    """
    Take the partition's turn; return the partition's row, or None for a partition with none.

    The caller runs it as its transaction's first statement, so the
    transaction waits for the turn holding no lock. The statement updates
    the partition's row, which locks the row until the transaction ends, and
    takes the lock on the partitions' table that a registration's lock
    conflicts with.
    """
    return (
        await connection.execute(
            update(PartitionRow)
            .where(PartitionRow.partition_uuid == partition_uuid)
            .values(last_seq=PartitionRow.last_seq)
            .returning(PartitionRow.last_seq, PartitionRow.changes_purged_through)
        )
    ).one_or_none()


async def _tell_positions(
    connection: AsyncConnection, partition_uuid: UUID, *, head_seq: int
) -> None:
    """
    Tell each registered consumer's position in the partition the partition's latest number, creating the positions the partition lacks.

    A position under no claim comes due now. One with claims since its last
    release keeps its due time: its claim's end reads the head this sets, and
    a claim that never ended leaves the position to its lease and backoff.
    """
    dialect_name = connection.dialect.name
    now = _now(dialect_name)
    dialect_insert = sqlite_insert if dialect_name == "sqlite" else postgresql_insert
    statement = dialect_insert(PositionRow).from_select(
        [
            PositionRow.consumer_name,
            PositionRow.partition_uuid,
            PositionRow.first_seq,
            PositionRow.second_seq,
            PositionRow.head_seq,
            PositionRow.claimable_at,
        ],
        # The WHERE keeps SQLite from reading ON CONFLICT as a join's ON.
        select(
            ConsumerRow.consumer_name,
            literal(partition_uuid, Uuid),
            literal(0, BigInteger),
            literal(0, BigInteger),
            literal(head_seq, BigInteger),
            now,
        ).where(true()),
    )
    await connection.execute(
        statement.on_conflict_do_update(
            index_elements=[PositionRow.consumer_name, PositionRow.partition_uuid],
            set_={
                "head_seq": statement.excluded.head_seq,
                "claimable_at": case(
                    (
                        PositionRow.attempts_without_progress > 0,
                        PositionRow.claimable_at,
                    ),
                    else_=_least(
                        dialect_name, func.coalesce(PositionRow.claimable_at, now), now
                    ),
                ),
            },
        )
    )


async def _schedule_position(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
) -> None:
    """Set a released position's due time from its numbers and its failures as they stand."""
    await connection.execute(
        update(PositionRow)
        .where(
            PositionRow.consumer_name == consumer_name,
            PositionRow.partition_uuid == partition_uuid,
        )
        .values(
            claimable_at=_due_time(
                settings,
                first_seq=PositionRow.first_seq,
                second_seq=PositionRow.second_seq,
            )
        )
    )


def _due_time(
    settings: _ClaimSettings,
    *,
    first_seq: SQLColumnExpression[int],
    second_seq: SQLColumnExpression[int],
    cleared: Sequence[int] = (),
) -> ColumnElement[Any]:
    """When a released position next comes due, at the numbers given: now if changes wait past its first passes, else when its next second pass or failure, other than the `cleared` ones, comes due, else none."""
    dialect_name = settings.dialect_name
    next_tombstone_at = (
        select(ChangeRow.changed_at)
        .where(
            ChangeRow.partition_uuid == PositionRow.partition_uuid,
            _kind_is(ChangeRow.kind, _DELETE),
            ChangeRow.seq > second_seq,
            ChangeRow.seq <= first_seq,
        )
        .order_by(ChangeRow.seq)
        .limit(1)
        .scalar_subquery()
    )
    next_failure_at = (
        select(func.min(FailureRow.claimable_at))
        .where(
            FailureRow.consumer_name == PositionRow.consumer_name,
            FailureRow.partition_uuid == PositionRow.partition_uuid,
            FailureRow.attempts < settings.max_claim_attempts,
            FailureRow.seq.not_in(cleared),
        )
        .scalar_subquery()
    )
    return _least_present(
        dialect_name,
        case((first_seq < PositionRow.head_seq, _now(dialect_name))),
        _shifted(dialect_name, next_tombstone_at, settings.second_pass_delay_seconds),
        next_failure_at,
    )


async def _upsert_failure(
    connection: AsyncConnection,
    dialect_name: str,
    *,
    consumer_name: str,
    partition_uuid: UUID,
    seq: int,
    second_pass: bool,
    attempts: int,
    claimable_at: ColumnElement[datetime],
) -> bool:
    """
    Write the failure of a change the partition holds, over any the consumer had set aside for it; return whether the partition holds the change.

    The caller holds the partition's turn, so the change is not deleted
    between the check and the write.
    """
    dialect_insert = sqlite_insert if dialect_name == "sqlite" else postgresql_insert
    statement = dialect_insert(FailureRow).from_select(
        [
            FailureRow.consumer_name,
            FailureRow.partition_uuid,
            FailureRow.seq,
            FailureRow.second_pass,
            FailureRow.attempts,
            FailureRow.claimable_at,
        ],
        select(
            literal(consumer_name, String(_CONSUMER_NAME_MAX_BYTES)),
            literal(partition_uuid, Uuid),
            literal(seq, BigInteger),
            literal(second_pass, Boolean),
            literal(attempts, Integer),
            claimable_at,
        ).where(
            exists().where(
                ChangeRow.partition_uuid == partition_uuid, ChangeRow.seq == seq
            )
        ),
    )
    written = await connection.execute(
        statement.on_conflict_do_update(
            index_elements=[
                FailureRow.consumer_name,
                FailureRow.partition_uuid,
                FailureRow.seq,
            ],
            set_={
                "second_pass": statement.excluded.second_pass,
                "attempts": statement.excluded.attempts,
                "claimable_at": statement.excluded.claimable_at,
            },
        )
    )
    return written.rowcount > 0


async def _delete_passed_tombstones(
    connection: AsyncConnection, partition_uuid: UUID, seqs: set[int]
) -> None:
    """
    Delete the partition's tombstones of the numbers that every consumer's second passes are past and no failure references.

    The caller holds the partition's turn, so of two consumers passing a
    tombstone last, the later sees the earlier's position and deletes the
    tombstone. With no position left in the partition, no consumer owes the
    tombstones a pass.
    """
    least_second_seq = (
        select(func.min(PositionRow.second_seq))
        .where(PositionRow.partition_uuid == partition_uuid)
        .scalar_subquery()
    )
    referenced = exists().where(
        FailureRow.partition_uuid == ChangeRow.partition_uuid,
        FailureRow.seq == ChangeRow.seq,
    )
    for chunk in _chunks(sorted(seqs)):
        await connection.execute(
            delete(ChangeRow).where(
                ChangeRow.partition_uuid == partition_uuid,
                _kind_is(ChangeRow.kind, _DELETE),
                ChangeRow.seq.in_(chunk),
                ChangeRow.seq <= func.coalesce(least_second_seq, ChangeRow.seq),
                ~referenced,
            )
        )


def _chunks(seqs: Sequence[int]) -> list[Sequence[int]]:
    """Split numbers into lists one statement can name."""
    return [
        seqs[i : i + _KEYS_PER_STATEMENT]
        for i in range(0, len(seqs), _KEYS_PER_STATEMENT)
    ]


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


# An add's ingot, by the add's number.
_INGOT_OF_CHANGE = and_(
    IngotRow.partition_uuid == ChangeRow.partition_uuid,
    IngotRow.seq == ChangeRow.seq,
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

# The columns a claim delivers a change from, with its ingot's for an add.
_DELIVERY_COLUMNS = (
    ChangeRow.incarnation_uuid,
    IngotRow.ingot_uuid,
    IngotRow.added_at,
    IngotRow.content_kind,
    IngotRow.content,
    IngotRow.properties,
)


def _record_from_row(row: Row) -> IngotRecord:
    """Build an ingot's record from a row that holds `_RECORD_COLUMNS`."""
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


def _now(dialect_name: str) -> ColumnElement[datetime]:
    """Now, on the database clock: the transaction's start on PostgreSQL."""
    if dialect_name == "sqlite":
        # datetime() emits CURRENT_TIMESTAMP's text form, so stored stamps
        # compare with it in time order.
        return func.datetime("now", type_=DateTime(timezone=True))
    return func.now()


def _clock(dialect_name: str) -> ColumnElement[datetime]:
    """Now, on the database clock, read when the statement runs, after the locks the transaction took before it."""
    if dialect_name == "sqlite":
        return func.datetime("now", type_=DateTime(timezone=True))
    return func.clock_timestamp(type_=DateTime(timezone=True))


def _shifted(
    dialect_name: str,
    at: ColumnElement[datetime] | ColumnElement[datetime | None],
    seconds: int | ColumnElement[int],
) -> ColumnElement[datetime]:
    """The time `seconds` after `at`, before it for a negative count; NULL for a NULL time."""
    if dialect_name == "sqlite":
        return func.datetime(
            at, func.printf("%+d seconds", seconds), type_=DateTime(timezone=True)
        )
    return at + literal(timedelta(seconds=1), Interval) * seconds


def _least(
    dialect_name: str, first: ColumnElement[datetime], second: ColumnElement[datetime]
) -> ColumnElement[datetime]:
    """The earlier of two times, neither NULL."""
    smaller = func.min if dialect_name == "sqlite" else func.least
    return smaller(first, second, type_=DateTime(timezone=True))


def _least_present(dialect_name: str, *times: ColumnElement[Any]) -> ColumnElement[Any]:
    """The earliest of the times that are not NULL, or NULL if all are."""
    if dialect_name != "sqlite":
        # PostgreSQL's least() passes over NULLs.
        return func.least(*times, type_=DateTime(timezone=True))
    # SQLite's min() of several arguments is NULL if any is: each pair is
    # compared with each standing in for the other where it is NULL.
    earliest = times[0]
    for time in times[1:]:
        earliest = func.min(
            func.coalesce(earliest, time),
            func.coalesce(time, earliest),
            type_=DateTime(timezone=True),
        )
    return earliest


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
    # overflows nor wraps however many attempts a change has had.
    max_shift = 0
    while base_seconds << max_shift < max_seconds:
        max_shift += 1
    doublings = literal(1, Integer).op("<<")(
        case((attempts > max_shift, max_shift), (attempts < 1, 0), else_=attempts - 1)
    )
    smaller = func.min if dialect_name == "sqlite" else func.least
    return smaller(base_seconds * doublings, max_seconds, type_=Integer)
