"""
An ingot store in a relational database, through SQLAlchemy.

Each partition is a numbered log of changes, kept compacted. An add is a
change row, with its ingot in a row of its own while the ingot is live. A
deletion deletes the add, and its ingot with it, and writes a tombstone. A
counter on the partition's row numbers the partition's changes. Each
registered consumer reads each partition's log through a position of its own,
which every add and deletion tells of the partition's latest number. A claim
is a lease on one position, fenced by the claim's number: it takes one kind
of the position's work, its due second passes, or one change set aside, or
the next changes of the log. A change whose call fails is set aside and
retried by itself. A tombstone stays until every consumer's second passes are
past it.

Every transaction that writes a partition's rows updates the partition's row
first, which locks it until the transaction ends, so a partition's
transactions take turns.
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
# The longest wait the store computes. It keeps a due time within a timestamp's
# range however many times its wait has been lengthened.
_LONGEST_WAIT_SECONDS = 100 * 365 * 24 * 60 * 60


class BaseIngotStore(DeclarativeBase):
    """Base class for ingot store tables."""


class PartitionRow(BaseIngotStore):
    """
    One row per created partition.

    Every transaction that writes the partition's rows updates this row
    first, which locks it until the transaction ends, so the partition's
    transactions take turns. Dropping the partition deletes the row, and its
    consumers' positions by cascade.
    """

    __tablename__ = "ingot_store_pt"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    # The number of the partition's latest change, 0 before its first. Each
    # change takes the next number.
    last_seq: MappedColumn[int] = mapped_column(BigInteger, nullable=False, default=0)
    # The number of the latest claim of any of the partition's positions, 0
    # before the first. Each claim takes the next number, so no two claims
    # of the partition share one, whichever consumers made them.
    last_claim: MappedColumn[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("0")
    )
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
        # One change of an incarnation at a time: a deletion deletes the add
        # before it writes the tombstone. The store mints incarnations at
        # random, so they are unique without their partition, and an ingot
        # references its add, and is found, by the incarnation alone.
        UniqueConstraint("incarnation_uuid", name="ingot_store_ch__in"),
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

    Keyed by its incarnation, by which it references its add: deleting the
    add deletes the ingot, by cascade.
    """

    __tablename__ = "ingot_store_ig"

    incarnation_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    ingot_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    content_kind: MappedColumn[str] = mapped_column(
        String(_CONTENT_KIND_MAX_BYTES), nullable=False
    )
    content: MappedColumn[bytes] = mapped_column(LargeBinary, nullable=False)
    properties: MappedColumn[dict[str, JsonValue]] = mapped_column(
        _JSON_AUTO, nullable=False
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["incarnation_uuid"],
            ["ingot_store_ch.incarnation_uuid"],
            ondelete="CASCADE",
        ),
        # Refuses a UUID a live ingot of the partition holds. Ingot UUIDs are
        # the caller's, so they are unique within a partition alone. It is
        # the table's one index that the partition leads.
        UniqueConstraint("partition_uuid", "ingot_uuid", name="ingot_store_ig__pu_iu"),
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
    While a call for a change on its first try has failed and none for the
    partition has succeeded since, the position is slowed: each claim takes
    one change, and each failed call for a change on its first try is
    followed by the position's wait.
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
    # When a claim may take the position: when its earliest work came or
    # comes due, and not before `held_until`. NULL while nothing waits.
    claimable_at: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Until when no claim may take the position: the end of the open claim's
    # lease, or of the wait after a failed call for changes on their first
    # try.
    held_until: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # The number the open claim's changes reach to: past `first_seq` for a
    # claim of the next changes, at or below it for one of second passes.
    # NULL under no claim, and under a claim of a change set aside.
    claim_reach_seq: MappedColumn[int | None] = mapped_column(BigInteger, nullable=True)
    # The slowed position's wait in seconds: none after the failed call that
    # slowed it, then the store's wait. NULL while the position is not
    # slowed.
    retry_wait_seconds: MappedColumn[int | None] = mapped_column(
        BigInteger, nullable=True
    )
    # The number of the open claim, which every renewal and end of its batch
    # matches. NULL under no claim.
    claim_number: MappedColumn[int | None] = mapped_column(BigInteger, nullable=True)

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
    A change a consumer set aside after its call failed, retried by itself without end.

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
    # Claims taken since the change's last pass, the open one included.
    attempts: MappedColumn[int] = mapped_column(Integer, nullable=False)
    # When a claim of its position may retry it.
    claimable_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    # The wait in seconds after its latest failed retry, lengthened by each.
    retry_wait_seconds: MappedColumn[int] = mapped_column(BigInteger, nullable=False)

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
        slowed_wait_seconds (int):
            Seconds a slowed position waits after a failed call for changes
            on their first try. The call that slows it is followed by no wait
            (default: 60).
        first_retry_wait_seconds (int):
            Seconds a change set aside waits after its second failed call in
            a row. Its first failed call is followed by no wait (default: 30).
        retry_wait_growth (float):
            The factor by which each later wait of a change set aside is
            longer than the one before it (default: 1.1).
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
    slowed_wait_seconds: int = Field(
        60,
        gt=0,
        description=(
            "Seconds a slowed position waits after a failed call for changes on "
            "their first try. The call that slows it is followed by no wait"
        ),
    )
    first_retry_wait_seconds: int = Field(
        30,
        gt=0,
        description=(
            "Seconds a change set aside waits after its second failed call in a "
            "row. Its first failed call is followed by no wait"
        ),
    )
    retry_wait_growth: float = Field(
        1.1,
        gt=1,
        description=(
            "The factor by which each later wait of a change set aside is longer "
            "than the one before it"
        ),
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
    slowed_wait_seconds: int
    first_retry_wait_seconds: int
    retry_wait_growth: float
    second_pass_delay_seconds: int

    @property
    def dialect_name(self) -> str:
        """The engine's dialect."""
        return self.engine.dialect.name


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
                await connection.execute(
                    insert(ChangeRow).values(changed_at=_clock(self._dialect_name)),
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
                await connection.execute(
                    insert(IngotRow),
                    [
                        {
                            "incarnation_uuid": incarnation_uuids[ingot.ingot_uuid],
                            "partition_uuid": self._partition_uuid,
                            "ingot_uuid": ingot.ingot_uuid,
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
                ingot=ingot, incarnation_uuid=incarnation_uuids[ingot.ingot_uuid]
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

    No transaction stays open while a consumer runs a batch. A change whose
    call fails is set aside and retried by itself, each wait longer than the
    one before it, until it or its partition is deleted.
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
            slowed_wait_seconds=params.slowed_wait_seconds,
            first_retry_wait_seconds=params.first_retry_wait_seconds,
            retry_wait_growth=params.retry_wait_growth,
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
        # Each round takes the position that came due first. A round whose
        # position has nothing to deliver releases it, moved past what is
        # gone, and the next round takes the position due after it.
        while True:
            async with (
                self._tracker("claim_jobs"),
                write_connection(self._engine) as connection,
            ):
                claimed = await _claim_position(
                    connection,
                    self._claim_settings,
                    consumer_name,
                    limit=limit,
                    lease_seconds=lease_seconds,
                )
            if not isinstance(claimed, _Again):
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
    claim_number: int
    settings: _ClaimSettings = field(repr=False, compare=False)
    # The numbers the batch read past the position, and the tombstones'
    # second passes it took: (start, end], each.
    first_window: tuple[int, int]
    second_window: tuple[int, int]
    items: dict[UUID, _Item] = field(repr=False, compare=False)
    # The items the batch has ended, which it no longer holds.
    ended: set[UUID] = field(default_factory=set, repr=False, compare=False)
    # Where the batch took the items it has failed from.
    failed_sources: set[str] = field(default_factory=set, repr=False, compare=False)

    @override
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        settings = self.settings
        dialect_name = settings.dialect_name
        async with (
            settings.tracker("renew_job_batch"),
            write_connection(settings.engine) as connection,
        ):
            # The renewal takes its turn among the partition's deletions, so
            # a deletion of an ingot takes effect after this renewal or keeps
            # the read below from finding the ingot. A dropped partition has
            # no row, and no positions.
            if await _take_turn(connection, self.partition_uuid) is None:
                return set()
            leased_until = _shifted(dialect_name, _now(dialect_name), lease_seconds)
            renewed = (
                await connection.execute(
                    update(PositionRow)
                    .where(
                        self._position(),
                        PositionRow.claim_number == self.claim_number,
                    )
                    .values(held_until=leased_until, claimable_at=leased_until)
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
            dict.fromkeys(incarnation_uuids, _FIRST_PASS_DONE),
            operation="progress_delete_jobs",
        )
        self._raise_if_stale(stale)

    @override
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        stale = await self._end(
            dict.fromkeys(incarnation_uuids, _DONE), operation="complete_jobs"
        )
        self._raise_if_stale(stale)

    @override
    async def fail(self, incarnation_uuids: Iterable[UUID]) -> None:
        stale = await self._end(
            dict.fromkeys(incarnation_uuids, _FAILED), operation="fail_jobs"
        )
        self._raise_if_stale(stale)

    async def _end(self, outcomes: Mapping[UUID, str], *, operation: str) -> set[UUID]:
        """End the batch's items with their outcomes, move the position past every ended prefix, and release it once every item has ended; return the incarnations the batch did not hold."""
        settings = self.settings
        stale = {
            incarnation_uuid
            for incarnation_uuid, outcome in outcomes.items()
            if not self._holds(incarnation_uuid, outcome)
        }
        ending = {i: o for i, o in outcomes.items() if i not in stale}
        if not ending:
            return stale
        ended = self.ended | set(ending)
        released = all(i in ended for i in self.items)
        failed = [self.items[i] for i, outcome in ending.items() if outcome == _FAILED]
        done = [self.items[i] for i, outcome in ending.items() if outcome != _FAILED]
        # A done pass of a change retried from a failure, or of a tombstone's
        # second pass, clears the failure set aside for the change. The
        # window past the position holds no failures, which are at or behind
        # it.
        cleared = sorted(item.seq for item in done if item.source != _WINDOW)
        # Every second pass the batch has ended, in this call or an earlier
        # one: the position moves past a tombstone only once those before it
        # have ended, which may be in a later call than its own.
        passed = {
            item.seq
            for incarnation_uuid, item in self.items.items()
            if incarnation_uuid in ended and item.kind == _DELETE and item.second_pass
        }
        values = self._position_values(ended, failed, done, cleared, released=released)
        async with (
            settings.tracker(operation),
            write_connection(settings.engine) as connection,
        ):
            # A dropped partition has no row, and no positions.
            if await _take_turn(connection, self.partition_uuid) is None:
                return set(outcomes)
            # The update acts only under the batch's claim.
            held = (
                await connection.execute(
                    update(PositionRow)
                    .where(
                        self._position(),
                        PositionRow.claim_number == self.claim_number,
                    )
                    .values(values)
                    .returning(PositionRow.partition_uuid)
                )
            ).one_or_none()
            if held is None:
                return set(outcomes)
            await self._apply(connection, failed, cleared)
            # A failure the end sets aside or clears changes when the
            # position next comes due, so a release that changes its
            # failures schedules it after.
            if released and (failed or cleared):
                await _schedule_position(
                    connection, settings, self.consumer_name, self.partition_uuid
                )
            if passed:
                await _delete_passed_tombstones(connection, self.partition_uuid, passed)
        self.ended.update(ending)
        self.failed_sources.update(item.source for item in failed)
        return stale

    def _position_values(
        self,
        ended: set[UUID],
        failed: Sequence[_Item],
        done: Sequence[_Item],
        cleared: Sequence[int],
        *,
        released: bool,
    ) -> dict[str, object]:
        """What an end writes to the position: where it moves to, its wait, and, for the end that releases it, its hold and when it next comes due."""
        settings = self.settings
        dialect_name = settings.dialect_name
        first_seq = self._end_of(_WINDOW, ended)
        second_seq = self._end_of(_SECOND, ended)
        values: dict[str, object] = {"first_seq": first_seq, "second_seq": second_seq}
        failed_sources = self.failed_sources | {item.source for item in failed}
        # The failed call of a change on its first try slows the position.
        # A call that succeeded, in a claim with no failed call, ends that.
        wait: SQLColumnExpression[Any] | None = PositionRow.retry_wait_seconds
        if any(item.source != _FAILURE for item in failed):
            wait = _slowed_wait(settings, PositionRow.retry_wait_seconds)
            values["retry_wait_seconds"] = wait
        elif done and not failed_sources:
            wait = None
            values["retry_wait_seconds"] = None
        if not released:
            return values
        # A later renewal or end of this batch finds the claim closed and
        # acts on nothing. A failed call for changes on their first try is
        # followed by the position's wait; a failed retry by none.
        held_until = None
        if failed_sources - {_FAILURE} and wait is not None:
            held_until = case(
                (wait.is_not(None), _shifted(dialect_name, _now(dialect_name), wait))
            )
        values.update(claim_number=None, claim_reach_seq=None, held_until=held_until)
        # An end that changes the position's failures schedules it after.
        if not failed and not cleared:
            due = _due_time(
                settings,
                first_seq=literal(first_seq, BigInteger),
                second_seq=literal(second_seq, BigInteger),
            )
            values["claimable_at"] = (
                due
                if held_until is None
                else _latest_present(dialect_name, due, held_until)
            )
        return values

    async def _apply(
        self,
        connection: AsyncConnection,
        failed: Sequence[_Item],
        cleared: Sequence[int],
    ) -> None:
        """Set aside the failed items that were on their first try, make the failed one that was a retry due after its wait, and delete the failures of the `cleared` numbers."""
        dialect_name = self.settings.dialect_name
        for second_pass in (False, True):
            first_tries = sorted(
                item.seq
                for item in failed
                if item.source != _FAILURE and (item.source == _SECOND) == second_pass
            )
            for chunk in _chunks(first_tries):
                await _set_aside(
                    connection,
                    dialect_name,
                    self.consumer_name,
                    self.partition_uuid,
                    changes=ChangeRow.seq.in_(chunk),
                    second_pass=second_pass,
                )
        retries = sorted(item.seq for item in failed if item.source == _FAILURE)
        for chunk in _chunks(retries):
            # The claim that took the retry lengthened its wait.
            await connection.execute(
                update(FailureRow)
                .where(
                    FailureRow.consumer_name == self.consumer_name,
                    FailureRow.partition_uuid == self.partition_uuid,
                    FailureRow.seq.in_(chunk),
                )
                .values(
                    claimable_at=_shifted(
                        dialect_name,
                        _now(dialect_name),
                        FailureRow.retry_wait_seconds,
                    )
                )
            )
        for chunk in _chunks(cleared):
            await connection.execute(
                delete(FailureRow).where(
                    FailureRow.consumer_name == self.consumer_name,
                    FailureRow.partition_uuid == self.partition_uuid,
                    FailureRow.seq.in_(chunk),
                )
            )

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

    def _raise_if_stale(self, stale: set[UUID]) -> None:
        """Raise for the items the batch no longer held."""
        if stale:
            raise JobClaimStaleError(self.consumer_name, self.partition_uuid, stale)


class _Again:
    """A claim's outcome when the position it took delivered nothing: the claim released it, and another may be due."""


_AGAIN = _Again()


async def _claim_position(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    *,
    limit: int,
    lease_seconds: int,
) -> "_SQLAlchemyJobBatch | _Again | None":
    """
    Claim the consumer's position that came due first, and take one kind of work through it.

    The claim takes the turn of the first due position's partition whose
    turn is free, passing over the partitions whose turns are taken. It
    takes whichever has been due the longest of: the position's tombstones
    due for their second passes, one change set aside whose retry is due,
    and the next changes past the position. It takes up to `limit` changes,
    or one from a slowed position. Returns None when no due position's turn
    is free, and `_AGAIN` when the position delivered nothing.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    # The turn of the first due position's partition, taken without waiting
    # for it. A materialized CTE is evaluated once, so the update takes the
    # turn of exactly the partition whose row it locked. SQLite drops the
    # locking clause; there the write transaction serializes claims.
    due = (
        select(PositionRow.partition_uuid)
        .join(PartitionRow, PartitionRow.partition_uuid == PositionRow.partition_uuid)
        .where(
            PositionRow.consumer_name == consumer_name,
            PositionRow.claimable_at <= now,
        )
        .order_by(PositionRow.claimable_at)
        .limit(1)
        .with_for_update(of=PartitionRow, key_share=True, skip_locked=True)
        .cte("due")
        .prefix_with("MATERIALIZED")
    )
    turn = (
        await connection.execute(
            update(PartitionRow)
            .where(
                PartitionRow.partition_uuid
                == select(due.c.partition_uuid).scalar_subquery()
            )
            .values(last_claim=PartitionRow.last_claim + 1)
            .returning(PartitionRow.partition_uuid, PartitionRow.last_claim)
        )
    ).one_or_none()
    if turn is None:
        return None
    partition_uuid, claim_number = turn.partition_uuid, turn.last_claim
    at_position = and_(
        PositionRow.consumer_name == consumer_name,
        PositionRow.partition_uuid == partition_uuid,
    )
    # The turn keeps the position as this reads it until the transaction
    # ends. The position is read only if it is still due: another claim may
    # have taken it before this one took the turn.
    position = (
        await connection.execute(
            select(
                PositionRow.first_seq,
                PositionRow.second_seq,
                PositionRow.head_seq,
                PositionRow.claim_number,
                PositionRow.claim_reach_seq,
                PositionRow.retry_wait_seconds,
            ).where(at_position, PositionRow.claimable_at <= now)
        )
    ).one_or_none()
    if position is None:
        return _AGAIN
    if position.claim_number is not None:
        await _fail_open_claim(
            connection, settings, consumer_name, partition_uuid, position
        )
        return _AGAIN
    first_seq, second_seq = position.first_seq, position.second_seq
    if position.retry_wait_seconds is not None:
        limit = 1

    taken = _take(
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
    if taken.source is None:
        await _release_unclaimed(
            connection,
            settings,
            consumer_name,
            partition_uuid,
            first_seq=taken.first_end,
            second_seq=taken.second_end,
        )
        return _AGAIN
    attempt = 1
    reach = None
    if taken.source == _FAILURE:
        attempt = await _retry_failure(
            connection,
            settings,
            consumer_name,
            partition_uuid,
            seq=taken.rows[0].seq,
            lease_seconds=lease_seconds,
        )
    elif taken.source == _WINDOW:
        reach = taken.first_end
    else:
        reach = taken.second_end
    leased_until = _shifted(dialect_name, now, lease_seconds)
    await connection.execute(
        update(PositionRow)
        .where(at_position)
        .values(
            claim_number=claim_number,
            claim_reach_seq=reach,
            held_until=leased_until,
            claimable_at=leased_until,
        )
    )
    return _batch(
        settings,
        consumer_name,
        partition_uuid,
        claim_number=claim_number,
        attempt=attempt,
        first_window=(first_seq, taken.first_end),
        second_window=(second_seq, taken.second_end),
        taken=taken,
    )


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
    Read, in one statement, what a claim of a position may take: its tombstones past its second passes and not past its first, its change set aside that came due first, and the next changes past it, each add with its ingot.

    Each part is the next rows of one index: up to `limit` and one more
    tombstones in number order, each marked whether the second-pass delay
    has passed since its deletion; the one due failure; and up to `limit`
    changes past the position in number order. Each row carries the time its
    work came due. A tombstone at or below the position's second passes was
    written before the consumer registered, and the position is owed no pass
    of it. Each change's ingot is found by the incarnation alone.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)

    def change(
        source: str, *extra: SQLColumnExpression[Any]
    ) -> list[SQLColumnExpression[Any]]:
        return [
            literal(source, String).label("source"),
            ChangeRow.seq,
            ChangeRow.kind,
            ChangeRow.incarnation_uuid,
            *extra,
        ]

    no_failure = (
        literal(None, Boolean).label("second_pass"),
        literal(None, Integer).label("attempts"),
    )
    not_due = literal(None, Boolean).label("due")
    parts = []
    if first_seq > second_seq:
        second_pass_due_at = _shifted(
            dialect_name, ChangeRow.changed_at, settings.second_pass_delay_seconds
        )
        parts.append(
            select(
                *change(
                    _SECOND_CANDIDATE,
                    *no_failure,
                    case((second_pass_due_at <= now, True), else_=False).label("due"),
                    second_pass_due_at.label("due_since"),
                )
            )
            .where(
                ChangeRow.partition_uuid == partition_uuid,
                _kind_is(ChangeRow.kind, _DELETE),
                ChangeRow.seq > second_seq,
                ChangeRow.seq <= first_seq,
            )
            .order_by(ChangeRow.seq)
            .limit(limit + 1)
        )
    # The failure that came due first, and its change, found by its number:
    # on PostgreSQL in a subquery of its own, where the planner chooses a
    # plan for that one change.
    due_failure = (
        select(
            FailureRow.partition_uuid,
            FailureRow.seq,
            FailureRow.second_pass,
            FailureRow.attempts,
            FailureRow.claimable_at,
        )
        .where(
            FailureRow.consumer_name == consumer_name,
            FailureRow.partition_uuid == partition_uuid,
            FailureRow.claimable_at <= now,
        )
        .order_by(FailureRow.claimable_at, FailureRow.seq)
        .limit(1)
        .subquery("due_failure")
    )
    of_failure = and_(
        ChangeRow.partition_uuid == due_failure.c.partition_uuid,
        ChangeRow.seq == due_failure.c.seq,
    )
    failed_columns: Sequence[SQLColumnExpression[Any]]
    if dialect_name == "sqlite":
        failed_columns = (ChangeRow.seq, ChangeRow.kind, ChangeRow.incarnation_uuid)
        failure_source = due_failure.join(ChangeRow, of_failure)
    else:
        failed = (
            select(ChangeRow.seq, ChangeRow.kind, ChangeRow.incarnation_uuid)
            .where(of_failure)
            .offset(literal_column("0"))
            .lateral("failed_change")
        )
        failed_columns = (failed.c.seq, failed.c.kind, failed.c.incarnation_uuid)
        failure_source = due_failure.join(failed, true())
    parts.append(
        select(
            literal(_FAILURE_CANDIDATE, String).label("source"),
            *failed_columns,
            due_failure.c.second_pass,
            due_failure.c.attempts,
            not_due,
            due_failure.c.claimable_at.label("due_since"),
        ).select_from(failure_source)
    )
    if head_seq > first_seq:
        parts.append(
            select(
                *change(
                    _WINDOW_CANDIDATE,
                    *no_failure,
                    not_due,
                    ChangeRow.changed_at.label("due_since"),
                )
            )
            .where(
                ChangeRow.partition_uuid == partition_uuid,
                ChangeRow.seq > first_seq,
                ~and_(_kind_is(ChangeRow.kind, _DELETE), ChangeRow.seq <= second_seq),
            )
            .order_by(ChangeRow.seq)
            .limit(limit)
        )
    # Each part keeps its own order and limit inside a subquery.
    changes = union_all(*(select(part.subquery()) for part in parts)).subquery(
        "changes"
    )
    ingot_columns = (
        IngotRow.ingot_uuid,
        IngotRow.content_kind,
        IngotRow.content,
        IngotRow.properties,
    )
    of_change = IngotRow.incarnation_uuid == changes.c.incarnation_uuid
    if dialect_name == "sqlite":
        statement = select(changes, *ingot_columns).select_from(
            changes.outerjoin(IngotRow, of_change)
        )
    else:
        # Each change's ingot is looked up in a subquery of its own, where
        # the planner chooses a plan for one incarnation. The OFFSET keeps it
        # from merging the subquery into the statement, where it would choose
        # one plan for every change's ingot from its estimate of the tables.
        # Its zero is a literal: PostgreSQL plans a Limit node for an OFFSET
        # given as a parameter.
        ingot = (
            select(*ingot_columns)
            .where(of_change)
            .offset(literal_column("0"))
            .lateral("ingot")
        )
        statement = select(changes, ingot).select_from(changes.outerjoin(ingot, true()))
    return (await connection.execute(statement)).all()


class _Taken(NamedTuple):
    """The work a claim takes, and how far its position may move once the batch ends it."""

    # Where the rows are taken from: the tombstones due for their second
    # passes (_SECOND), the position's failures (_FAILURE), or the log past
    # the position (_WINDOW). None when nothing is due.
    source: str | None
    rows: list[Row]
    first_end: int
    second_end: int


def _take(
    rows: Sequence[Row],
    *,
    first_seq: int,
    second_seq: int,
    head_seq: int,
    limit: int,
) -> _Taken:
    """
    Choose one kind of the work a claim read, whichever came due first: up to `limit` due second passes, or the one due failure, or up to `limit` changes past the position.

    The tombstones' times follow their numbers, so the due second passes end
    at the first that is not, and a claim of them may move the position's
    second passes up to just before it. A claim of the changes past the
    position may move its first passes to the last one it takes, or to the
    partition's latest number when it takes every change left. A position
    with no tombstone left to pass, or no change left past it, moves past
    the numbers whose changes are gone, whatever the claim takes.
    """
    by_source: dict[str, list[Row]] = {}
    for row in sorted(rows, key=lambda row: row.seq):
        by_source.setdefault(row.source, []).append(row)
    candidates = by_source.get(_SECOND_CANDIDATE, [])
    second_rows: list[Row] = []
    second_end = second_seq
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
    # A due second pass covers the failed first pass of its tombstone.
    covered = {row.seq for row in second_rows}
    failure_rows = [
        row for row in by_source.get(_FAILURE_CANDIDATE, []) if row.seq not in covered
    ]
    window_rows = by_source.get(_WINDOW_CANDIDATE, [])
    # The earliest due time first; among equals, a second pass before a
    # retry before the next changes.
    choices = [
        (rows_of[0].due_since, rank, source, rows_of)
        for rank, (source, rows_of) in enumerate(
            ((_SECOND, second_rows), (_FAILURE, failure_rows), (_WINDOW, window_rows))
        )
        if rows_of
    ]
    source, taken_rows = None, []
    if choices:
        _, _, source, taken_rows = min(choices, key=lambda choice: choice[:2])
    if source != _SECOND:
        # Up to just before the first tombstone still owed a second pass.
        second_end = candidates[0].seq - 1 if candidates else first_seq
    if len(window_rows) < limit and source in (_WINDOW, None):
        # The read found fewer than its limit, so nothing is left past the
        # changes the claim takes.
        first_end = head_seq
    elif source == _WINDOW:
        first_end = window_rows[-1].seq
    else:
        first_end = first_seq
    return _Taken(
        source=source,
        rows=taken_rows,
        first_end=first_end,
        second_end=max(second_seq, second_end),
    )


async def _retry_failure(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    *,
    seq: int,
    lease_seconds: int,
) -> int:
    """Count a claim's attempt on the failure it retries and lengthen the failure's wait, which leaves it due after the lease and the wait if the claim never ends; return its attempts."""
    dialect_name = settings.dialect_name
    wait = _lengthened_wait(settings, FailureRow.retry_wait_seconds)
    return (
        await connection.execute(
            update(FailureRow)
            .where(
                FailureRow.consumer_name == consumer_name,
                FailureRow.partition_uuid == partition_uuid,
                FailureRow.seq == seq,
            )
            .values(
                attempts=FailureRow.attempts + 1,
                retry_wait_seconds=wait,
                claimable_at=_shifted(
                    dialect_name, _now(dialect_name), lease_seconds + wait
                ),
            )
            .returning(FailureRow.attempts)
        )
    ).scalar_one()


def _batch(
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    *,
    claim_number: int,
    attempt: int,
    first_window: tuple[int, int],
    second_window: tuple[int, int],
    taken: _Taken,
) -> _SQLAlchemyJobBatch:
    """Build a claim's batch from the work it took, each job on the attempt given."""
    assert taken.source is not None
    items: dict[UUID, _Item] = {}
    records: list[IngotRecord] = []
    record_attempts: dict[UUID, int] = {}
    delete_jobs: list[DeleteJob] = []
    for row in taken.rows:
        second_pass = row.kind == _DELETE and (
            taken.source == _SECOND
            or (taken.source == _FAILURE and bool(row.second_pass))
        )
        items[row.incarnation_uuid] = _Item(
            source=taken.source,
            seq=row.seq,
            kind=row.kind,
            second_pass=second_pass,
            attempt=attempt,
        )
        if row.kind == _ADD:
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
        partition_uuid=partition_uuid,
        records=records,
        attempts=record_attempts,
        delete_jobs=delete_jobs,
        consumer_name=consumer_name,
        claim_number=claim_number,
        settings=settings,
        first_window=first_window,
        second_window=second_window,
        items=items,
    )


async def _fail_open_claim(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    position: Row,
) -> None:
    """
    Fail a claim that never ended: set aside the changes on their first try that it still held, and release its position past them.

    The claim's lease has passed with the claim open: its worker died, or
    ran past the lease. A claim of changes on their first try slows the
    position and is followed by its wait. A claim of a change set aside
    lengthened that change's wait when it took it.
    """
    dialect_name = settings.dialect_name
    first_seq, second_seq = position.first_seq, position.second_seq
    reach = position.claim_reach_seq
    held_until: ColumnElement[Any] | None = None
    values: dict[str, object] = {}
    if reach is not None:
        second_passes = reach <= first_seq
        if second_passes:
            held = and_(
                _kind_is(ChangeRow.kind, _DELETE),
                ChangeRow.seq > second_seq,
                ChangeRow.seq <= reach,
            )
            second_seq = reach
        else:
            held = and_(
                ChangeRow.seq > first_seq,
                ChangeRow.seq <= reach,
                ~and_(_kind_is(ChangeRow.kind, _DELETE), ChangeRow.seq <= second_seq),
            )
            first_seq = reach
        await _set_aside(
            connection,
            dialect_name,
            consumer_name,
            partition_uuid,
            changes=held,
            second_pass=second_passes,
        )
        wait = _slowed_wait(settings, PositionRow.retry_wait_seconds)
        held_until = _shifted(dialect_name, _now(dialect_name), wait)
        values.update(
            first_seq=first_seq, second_seq=second_seq, retry_wait_seconds=wait
        )
    due = _due_time(
        settings,
        first_seq=literal(first_seq, BigInteger),
        second_seq=literal(second_seq, BigInteger),
    )
    await connection.execute(
        update(PositionRow)
        .where(
            PositionRow.consumer_name == consumer_name,
            PositionRow.partition_uuid == partition_uuid,
        )
        .values(
            **values,
            claim_number=None,
            claim_reach_seq=None,
            held_until=held_until,
            claimable_at=(
                due
                if held_until is None
                else _latest_present(dialect_name, due, held_until)
            ),
        )
    )
    logger.warning(
        "A claim of consumer %r in partition %s never ended; each change it "
        "held is retried by itself.",
        consumer_name,
        partition_uuid,
    )


async def _release_unclaimed(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    *,
    first_seq: int,
    second_seq: int,
) -> None:
    """Move a due position with nothing to deliver to the numbers given, and set when it next comes due."""
    await connection.execute(
        update(PositionRow)
        .where(
            PositionRow.consumer_name == consumer_name,
            PositionRow.partition_uuid == partition_uuid,
        )
        .values(
            first_seq=first_seq,
            second_seq=second_seq,
            held_until=None,
            claimable_at=_due_time(
                settings,
                first_seq=literal(first_seq, BigInteger),
                second_seq=literal(second_seq, BigInteger),
            ),
        )
    )


async def _take_turn(connection: AsyncConnection, partition_uuid: UUID) -> Row | None:
    """
    Take the partition's turn; return the partition's row, or None for a partition with none.

    Every transaction that writes a partition's rows takes the turn in its
    first statement, so it waits for the turn holding no lock, and holds it
    until it ends. The statement updates the partition's row, which locks
    the row, and takes the lock on the partitions' table that a
    registration's lock conflicts with.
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

    A position comes due now, or once it is no longer held: at the end of
    its open claim's lease, or of its wait after a failed call.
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
    free_at = _latest_present(dialect_name, PositionRow.held_until, now)
    await connection.execute(
        statement.on_conflict_do_update(
            index_elements=[PositionRow.consumer_name, PositionRow.partition_uuid],
            set_={
                "head_seq": statement.excluded.head_seq,
                "claimable_at": _least(
                    dialect_name,
                    func.coalesce(PositionRow.claimable_at, free_at),
                    free_at,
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
    """Set a released position's due time from its numbers, its failures, and its hold as they stand."""
    await connection.execute(
        update(PositionRow)
        .where(
            PositionRow.consumer_name == consumer_name,
            PositionRow.partition_uuid == partition_uuid,
        )
        .values(
            claimable_at=_latest_present(
                settings.dialect_name,
                _due_time(
                    settings,
                    first_seq=PositionRow.first_seq,
                    second_seq=PositionRow.second_seq,
                ),
                PositionRow.held_until,
            )
        )
    )


def _due_time(
    settings: _ClaimSettings,
    *,
    first_seq: SQLColumnExpression[int],
    second_seq: SQLColumnExpression[int],
) -> ColumnElement[Any]:
    """
    When a position released now next comes due, at the numbers given, or none if no work waits.

    It is the earliest of its work's due times: now if changes wait past
    its first passes, else when its next second pass or its next failure
    comes due. Work that is already due counts as due now, so a released
    position takes its place behind the positions that came due before its
    release.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    later = func.max if dialect_name == "sqlite" else func.greatest
    next_tombstone_at = (
        select(
            later(
                _shifted(
                    dialect_name,
                    ChangeRow.changed_at,
                    settings.second_pass_delay_seconds,
                ),
                now,
                type_=DateTime(timezone=True),
            )
        )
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
        select(later(FailureRow.claimable_at, now, type_=DateTime(timezone=True)))
        .where(
            FailureRow.consumer_name == PositionRow.consumer_name,
            FailureRow.partition_uuid == PositionRow.partition_uuid,
        )
        .order_by(FailureRow.claimable_at, FailureRow.seq)
        .limit(1)
        .scalar_subquery()
    )
    return _least_present(
        dialect_name,
        case((first_seq < PositionRow.head_seq, now)),
        next_tombstone_at,
        next_failure_at,
    )


async def _set_aside(
    connection: AsyncConnection,
    dialect_name: str,
    consumer_name: str,
    partition_uuid: UUID,
    *,
    changes: ColumnElement[bool],
    second_pass: bool,
) -> None:
    """
    Set aside, for the consumer, the partition's changes that `changes` selects, each over any failure the consumer had set aside for it, with its first retry due now.

    A change the partition no longer holds is not set aside. The partition's
    turn keeps a change from being deleted between the read and the write.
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
            FailureRow.retry_wait_seconds,
        ],
        select(
            literal(consumer_name, String(_CONSUMER_NAME_MAX_BYTES)),
            ChangeRow.partition_uuid,
            ChangeRow.seq,
            literal(second_pass, Boolean),
            literal(1, Integer),
            _now(dialect_name),
            literal(0, BigInteger),
        ).where(ChangeRow.partition_uuid == partition_uuid, changes),
    )
    await connection.execute(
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
                "retry_wait_seconds": statement.excluded.retry_wait_seconds,
            },
        )
    )


async def _delete_passed_tombstones(
    connection: AsyncConnection, partition_uuid: UUID, seqs: set[int]
) -> None:
    """
    Delete the partition's tombstones of the numbers that every consumer's second passes are past and no failure references.

    Of two consumers passing a tombstone last, the later takes its turn
    after the earlier, sees its position, and deletes the tombstone. With no
    position left in the partition, no consumer owes the tombstones a pass.
    """
    least_second_seq = (
        select(func.min(PositionRow.second_seq))
        .where(PositionRow.partition_uuid == partition_uuid)
        .scalar_subquery()
    )
    referencing = select(FailureRow.seq).where(
        FailureRow.partition_uuid == ChangeRow.partition_uuid,
        FailureRow.seq == ChangeRow.seq,
    )
    if connection.dialect.name != "sqlite":
        # The OFFSET keeps the planner from turning the check into a join
        # over the partition's failures: each tombstone's failures are
        # looked up by its number.
        referencing = referencing.offset(literal_column("0"))
    referenced = referencing.exists()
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

    The condition names the incarnation, which one index serves, one probe
    per key.
    """
    return and_(
        _incarnation_in(ChangeRow.incarnation_uuid, incarnation_uuids, is_sqlite),
        _kind_is(ChangeRow.kind, kind),
    )


# The columns a record is built from.
_RECORD_COLUMNS = (
    IngotRow.ingot_uuid,
    IngotRow.incarnation_uuid,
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
    at: SQLColumnExpression[Any],
    seconds: int | SQLColumnExpression[Any],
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


def _latest_present(
    dialect_name: str, *times: SQLColumnExpression[Any]
) -> ColumnElement[Any]:
    """The latest of the times that are not NULL, or NULL if all are."""
    if dialect_name != "sqlite":
        # PostgreSQL's greatest() passes over NULLs.
        return func.greatest(*times, type_=DateTime(timezone=True))
    # SQLite's max() of several arguments is NULL if any is: each pair is
    # compared with each standing in for the other where it is NULL.
    latest: Any = times[0]
    for time in times[1:]:
        latest = func.max(
            func.coalesce(latest, time),
            func.coalesce(time, latest),
            type_=DateTime(timezone=True),
        )
    return latest


def _slowed_wait(
    settings: _ClaimSettings, wait: SQLColumnExpression[Any]
) -> ColumnElement[int]:
    """A position's wait in seconds after one more failed call for changes on their first try, computed by the database: none after the call that slows it, then the store's wait."""
    return case((wait.is_(None), 0), else_=settings.slowed_wait_seconds)


def _lengthened_wait(
    settings: _ClaimSettings, wait: SQLColumnExpression[Any]
) -> ColumnElement[int]:
    """
    A change set aside's wait in seconds after one more failed call, computed by the database.

    No wait follows the first failed call, the first wait follows the
    second, and each later wait is longer than the last by the growth
    factor, and by a second at least. The factor is applied in whole
    thousandths, so both dialects compute the same wait.
    """
    is_sqlite = settings.dialect_name == "sqlite"
    larger = func.max if is_sqlite else func.greatest
    smaller = func.min if is_sqlite else func.least
    thousandths = round(settings.retry_wait_growth * 1000)
    return case(
        (wait.is_(None), 0),
        (wait == 0, settings.first_retry_wait_seconds),
        else_=smaller(
            larger(wait + 1, (wait * thousandths) // 1000), _LONGEST_WAIT_SECONDS
        ),
    )
