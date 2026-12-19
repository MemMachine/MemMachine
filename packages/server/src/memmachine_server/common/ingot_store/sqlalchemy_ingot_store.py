"""
An ingot store in a relational database, through SQLAlchemy.

Each partition is a numbered log of changes, kept compacted. An add is a
change row, with its ingot in a row of its own while the ingot is live. A
deletion deletes the add, and its ingot with it, and writes a tombstone. A
counter on the partition's row numbers the partition's changes, of both kinds.

Each registered consumer reads each partition's adds through one position and
its tombstones through another. A position has two lines of work: the kind's
next changes in number order, and the changes set aside after a failed call.
A claim of next changes is a lease on the position, and a claim of a change
set aside is a lease on its failure, so the two run at once. A position holds
the rate at which each of its lines may start calls, which a failed call for
next changes halves and a call that succeeds raises. A tombstone stays until
every consumer's second passes are past it.

Every transaction that writes a partition's rows updates the partition's row
first, which locks it until the transaction ends, so a partition's
transactions take turns.
"""

import json
import logging
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, NamedTuple, Self, override
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    Field,
    InstanceOf,
    JsonValue,
    field_validator,
    model_validator,
)
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    ColumnElement,
    DateTime,
    Float,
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
    not_,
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
    # The partition numbers its changes of both kinds in one sequence. These
    # hold the numbers of its latest add and of its latest deletion in it,
    # each 0 before its first, and each change takes the number after the
    # larger of the two.
    last_add_seq: MappedColumn[int] = mapped_column(
        BigInteger, nullable=False, default=0
    )
    last_delete_seq: MappedColumn[int] = mapped_column(
        BigInteger, nullable=False, default=0
    )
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
    A consumer's position among one partition's changes of one kind.

    The consumer has ended every change of the kind numbered at or below
    `first_pass_through`: processed an add, or ran a tombstone's first pass, or set the
    change aside as a failure. Every add makes the adds' positions due, and
    every deletion the tombstones' positions, in its own transaction.
    The position's next changes and its failures are two lines of work, and
    each line starts calls no faster than `calls_per_minute`.
    Deleted with its consumer, and with its partition's row.
    """

    __tablename__ = "ingot_store_ps"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    kind: MappedColumn[str] = mapped_column(String(6), primary_key=True)
    first_pass_through: MappedColumn[int] = mapped_column(BigInteger, nullable=False)
    # Every tombstone numbered at or below it had its second pass, was set
    # aside, or was written before the consumer registered and needs none.
    # NULL for adds, which have one pass.
    second_pass_through: MappedColumn[int | None] = mapped_column(
        BigInteger, nullable=True
    )
    # When a claim may next take work through the position: the earlier of
    # its two lines' times. NULL while neither has any.
    claimable_at: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    calls_per_minute: MappedColumn[int] = mapped_column(Integer, nullable=False)
    # When the latest claim of each line began, from which the rate counts.
    # NULL before the line's first.
    called_at: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    retried_at: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # The open claim of next changes: its number, which every renewal and end
    # of its batch matches; the end of its lease; and the number its changes
    # reach to, past `first_pass_through` for a claim of the next changes and at or
    # below it for one of second passes. NULL under no claim.
    claim_number: MappedColumn[int | None] = mapped_column(BigInteger, nullable=True)
    leased_until: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    claimed_through: MappedColumn[int | None] = mapped_column(BigInteger, nullable=True)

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
            "(kind = 'add' AND second_pass_through IS NULL)"
            " OR (kind = 'delete' AND second_pass_through IS NOT NULL)",
            name="ingot_store_ps__kind",
        ),
        CheckConstraint(
            "second_pass_through <= first_pass_through",
            name="ingot_store_ps__second_behind_first",
        ),
        # The open claim's columns are set together.
        CheckConstraint(
            "(claim_number IS NULL) = (leased_until IS NULL)"
            " AND (claim_number IS NULL) = (claimed_through IS NULL)",
            name="ingot_store_ps__claim",
        ),
        CheckConstraint("calls_per_minute >= 1", name="ingot_store_ps__rate"),
        # Serves the adds' and deletions' updates of a partition's positions,
        # and the cascade from the partition's row.
        Index("ingot_store_ps__pu", "partition_uuid"),
        # Holds the positions with something to claim, now or later, which a
        # claim reads in due order.
        Index(
            "ingot_store_ps__cn_kd_ca",
            "consumer_name",
            "kind",
            "claimable_at",
            postgresql_where=text("claimable_at IS NOT NULL"),
            sqlite_where=text("claimable_at IS NOT NULL"),
        ),
    )


class FailureRow(BaseIngotStore):
    """
    A change a consumer set aside after its call failed, retried by itself without end.

    Read only through its position. Deleted when a retry succeeds, with its
    change, and with its position.
    """

    __tablename__ = "ingot_store_fl"

    consumer_name: MappedColumn[str] = mapped_column(
        String(_CONSUMER_NAME_MAX_BYTES), primary_key=True
    )
    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    kind: MappedColumn[str] = mapped_column(String(6), primary_key=True)
    seq: MappedColumn[int] = mapped_column(BigInteger, primary_key=True)
    # For a tombstone, whether the pass that failed is its second.
    second_pass: MappedColumn[bool] = mapped_column(Boolean, nullable=False)
    # The attempts on the change since its last progress: each failed call
    # for next changes or second passes that held it, and each claim of its
    # retry, an open one included.
    attempts_without_progress: MappedColumn[int] = mapped_column(
        Integer, nullable=False
    )
    # The wait in seconds after its latest failed retry, lengthened by each.
    retry_wait_seconds: MappedColumn[int] = mapped_column(BigInteger, nullable=False)
    # When a claim may retry it. Under an open claim, its wait after the end
    # of the claim's lease.
    claimable_at: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    # The open claim: its number, which every renewal and end of its batch
    # matches, and the end of its lease. NULL under no claim.
    claim_number: MappedColumn[int | None] = mapped_column(BigInteger, nullable=True)
    leased_until: MappedColumn[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["consumer_name", "partition_uuid", "kind"],
            [
                "ingot_store_ps.consumer_name",
                "ingot_store_ps.partition_uuid",
                "ingot_store_ps.kind",
            ],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["partition_uuid", "seq"],
            ["ingot_store_ch.partition_uuid", "ingot_store_ch.seq"],
            ondelete="CASCADE",
        ),
        # The open claim's columns are set together.
        CheckConstraint(
            "(claim_number IS NULL) = (leased_until IS NULL)",
            name="ingot_store_fl__claim",
        ),
        # An add has one pass.
        CheckConstraint(
            "kind = 'delete' OR NOT second_pass", name="ingot_store_fl__second_pass"
        ),
        CheckConstraint(
            "attempts_without_progress >= 1", name="ingot_store_fl__attempts"
        ),
        CheckConstraint("retry_wait_seconds >= 0", name="ingot_store_fl__wait"),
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
        lowest_calls_per_minute (int):
            The lowest rate at which a consumer's position starts calls. At
            it, each claim of next changes takes one (default: 1).
        highest_calls_per_minute (int):
            The highest rate at which a consumer's position starts calls, and
            the rate it begins with (default: 600).
        calls_per_minute_per_success (int):
            What each call that succeeds adds to its position's rate. A
            failed call for next changes halves it (default: 1).
        max_retries_in_flight (int):
            A claim takes a failure of a position only while fewer than this
            many of them are held under leases that have not ended
            (default: 10).
        first_retry_wait_seconds (int):
            Seconds a change set aside waits after its second failed call in
            a row. Its first failed call is followed by no wait (default: 30).
        retry_wait_growth (float):
            The factor by which each later wait of a change set aside is
            longer than the one before it. A change's retry is then due
            within the factor less one times as long as the change has been
            failing (default: 2.0).
        retry_now_max_rows (int):
            The most changes set aside that one transaction of `retry_now`
            makes due (default: 10000).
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
    lowest_calls_per_minute: int = Field(
        1,
        gt=0,
        description=(
            "The lowest rate at which a consumer's position starts calls. At it, "
            "each claim of next changes takes one"
        ),
    )
    highest_calls_per_minute: int = Field(
        600,
        gt=0,
        description=(
            "The highest rate at which a consumer's position starts calls, and "
            "the rate it begins with"
        ),
    )
    calls_per_minute_per_success: int = Field(
        1,
        gt=0,
        description=(
            "What each call that succeeds adds to its position's rate. A failed "
            "call for next changes halves it"
        ),
    )
    max_retries_in_flight: int = Field(
        10,
        gt=0,
        description=(
            "A claim takes a failure of a position only while fewer than this "
            "many of them are held under leases that have not ended"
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
        2.0,
        gt=1,
        description=(
            "The factor by which each later wait of a change set aside is longer "
            "than the one before it. A change's retry is then due within the "
            "factor less one times as long as the change has been failing"
        ),
    )
    retry_now_max_rows: int = Field(
        10_000,
        gt=0,
        description=(
            "The most changes set aside that one transaction of `retry_now` makes due"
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

    @model_validator(mode="after")
    def _validate_rates(self) -> Self:
        if self.lowest_calls_per_minute >= self.highest_calls_per_minute:
            raise ValueError(
                f"lowest_calls_per_minute ({self.lowest_calls_per_minute}) must "
                "be less than highest_calls_per_minute "
                f"({self.highest_calls_per_minute})"
            )
        return self


@dataclass(frozen=True)
class _ClaimSettings:
    """What every claim of a store needs to end itself."""

    engine: AsyncEngine = field(repr=False, compare=False)
    tracker: OperationTracker = field(repr=False, compare=False)
    lowest_calls_per_minute: int
    highest_calls_per_minute: int
    calls_per_minute_per_success: int
    max_retries_in_flight: int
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
        settings: _ClaimSettings,
    ) -> None:
        """Initialize with a partition, the store's parameters, and its claims' settings."""
        # Change rows are keyed by the partition's UUID, so the handle reaches
        # its partition's rows alone.
        self._partition_uuid = partition_uuid
        self._engine = params.engine
        self._max_ingots_per_request = params.max_ingots_per_request
        self._max_ingot_bytes = params.max_ingot_bytes
        self._max_request_bytes = params.max_request_bytes
        self._settings = settings
        self._tracker = settings.tracker
        self._dialect_name = self._engine.dialect.name
        self._is_sqlite = self._dialect_name == "sqlite"

    @override
    async def add(self, ingots: Iterable[Ingot]) -> list[IngotRecord]:
        ingots = list(ingots)
        if not ingots:
            return []
        encoded_properties = self._check_add_request(ingots)
        try:
            return await self._add(ingots, encoded_properties, refuse_live_uuids=False)
        except IntegrityError:
            # A live ingot held one of the UUIDs when the add wrote its
            # ingots. The add runs once more and looks for such UUIDs in its
            # turn, where no deletion comes between the look and the write.
            return await self._add(ingots, encoded_properties, refuse_live_uuids=True)

    async def _add(
        self,
        ingots: list[Ingot],
        encoded_properties: list[dict[str, dict[str, bool | int | float | str]]],
        *,
        refuse_live_uuids: bool,
    ) -> list[IngotRecord]:
        """
        Accept the ingots in one transaction; with `refuse_live_uuids`, raise IngotAlreadyExistsError for the UUIDs that live ingots hold, before any write of an ingot.

        Without it, a UUID that a live ingot holds fails the transaction with
        the database's error, and an add of other UUIDs runs no statement to
        look for one.
        """
        incarnation_uuids = {ingot.ingot_uuid: uuid4() for ingot in ingots}
        async with (
            self._tracker("add"),
            write_connection(self._engine) as connection,
        ):
            # Taking the numbers takes the partition's turn.
            larger = func.max if self._is_sqlite else func.greatest
            last_seq = (
                await connection.execute(
                    update(PartitionRow)
                    .where(PartitionRow.partition_uuid == self._partition_uuid)
                    .values(
                        last_add_seq=larger(
                            PartitionRow.last_add_seq,
                            PartitionRow.last_delete_seq,
                            type_=BigInteger(),
                        )
                        + len(ingots)
                    )
                    .returning(PartitionRow.last_add_seq)
                )
            ).scalar_one_or_none()
            if last_seq is None:
                raise PartitionDroppedError(self._partition_uuid)
            if refuse_live_uuids:
                existing = set(
                    (
                        await connection.execute(
                            _restrict_to_keys(
                                select(IngotRow.ingot_uuid).where(
                                    IngotRow.partition_uuid == self._partition_uuid
                                ),
                                IngotRow.ingot_uuid,
                                set(incarnation_uuids),
                                is_sqlite=self._is_sqlite,
                            )
                        )
                    ).scalars()
                )
                if existing:
                    raise IngotAlreadyExistsError(existing)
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
            await _make_positions_due(
                connection,
                self._settings,
                self._partition_uuid,
                _ADD,
                previous_seq=first_seq - 1,
            )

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
            last_seq = max(turn.last_add_seq, turn.last_delete_seq)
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
                .values(last_delete_seq=last_seq + len(deleted))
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
            await _make_positions_due(
                connection,
                self._settings,
                self._partition_uuid,
                _DELETE,
                previous_seq=last_seq,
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
    call fails is set aside and retried by itself, each wait twice the one
    before it by default, until it or its partition is deleted.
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
        self._retry_now_max_rows = params.retry_now_max_rows
        self._claim_settings = _ClaimSettings(
            engine=self._engine,
            tracker=self._tracker,
            lowest_calls_per_minute=params.lowest_calls_per_minute,
            highest_calls_per_minute=params.highest_calls_per_minute,
            calls_per_minute_per_success=params.calls_per_minute_per_success,
            max_retries_in_flight=params.max_retries_in_flight,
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
            # Every partition with changes gets a position at the start of its
            # adds. The tombstones written so far end incarnations the
            # consumer never processed, so they need no passes from it, and
            # the first deletion after them creates the position that follows
            # them. No add or deletion runs while the lock is held, so every
            # later one makes the consumer's positions due itself.
            await connection.execute(
                insert(PositionRow).from_select(
                    [
                        PositionRow.consumer_name,
                        PositionRow.partition_uuid,
                        PositionRow.kind,
                        PositionRow.first_pass_through,
                        PositionRow.calls_per_minute,
                        PositionRow.claimable_at,
                    ],
                    select(
                        literal(consumer_name, String(_CONSUMER_NAME_MAX_BYTES)),
                        PartitionRow.partition_uuid,
                        literal(_ADD, String),
                        literal(0, BigInteger),
                        literal(self._params.highest_calls_per_minute, Integer),
                        _now(self._engine.dialect.name),
                    ).where(PartitionRow.last_add_seq > 0),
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
            # The cascades delete the consumer's positions and failures.
            await connection.execute(
                delete(ConsumerRow).where(ConsumerRow.consumer_name == consumer_name)
            )
            # The tombstones that the consumer alone still owed a pass.
            await _delete_unowed_tombstones(connection)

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

    # Retries

    @override
    async def retry_now(self, consumer_name: str) -> int:
        validate_consumer_name(consumer_name)
        made_due = 0
        after: UUID | None = None
        async with self._tracker("retry_now"):
            # One pass over the partitions that hold failures of the consumer,
            # in the order of their UUIDs, a page of them at a time.
            while True:
                page = select(FailureRow.partition_uuid).where(
                    FailureRow.consumer_name == consumer_name
                )
                if after is not None:
                    page = page.where(FailureRow.partition_uuid > after)
                async with self._engine.connect() as connection:
                    partition_uuids = (
                        (
                            await connection.execute(
                                page.distinct()
                                .order_by(FailureRow.partition_uuid)
                                .limit(_KEYS_PER_STATEMENT)
                            )
                        )
                        .scalars()
                        .all()
                    )
                if not partition_uuids:
                    return made_due
                for partition_uuid in partition_uuids:
                    made_due += await self._retry_partition_now(
                        consumer_name, partition_uuid
                    )
                after = partition_uuids[-1]

    @override
    async def retry_partition_now(
        self, consumer_name: str, partition_uuid: UUID
    ) -> int:
        validate_consumer_name(consumer_name)
        async with self._tracker("retry_partition_now"):
            return await self._retry_partition_now(consumer_name, partition_uuid)

    async def _retry_partition_now(
        self, consumer_name: str, partition_uuid: UUID
    ) -> int:
        """
        Make the consumer's failures in one partition due; return how many it changed.

        Each kind's failures are walked once in number order, up to the
        number of the partition's latest change of the kind as the walk found
        it, a bounded count in each transaction. So the walk ends whatever
        fails or is set aside meanwhile, because a failure it has passed is
        not visited again, and a change accepted later has a number past the
        walk's end.
        """
        made_due = 0
        through: dict[str, int] | None = None
        for kind in (_ADD, _DELETE):
            after = 0
            while through is None or after < through[kind]:
                async with write_connection(self._engine) as connection:
                    turn = await _take_turn(connection, partition_uuid)
                    if turn is None:
                        # A dropped partition has no row, and no failures.
                        return made_due
                    if through is None:
                        through = {
                            _ADD: turn.last_add_seq,
                            _DELETE: turn.last_delete_seq,
                        }
                    after, changed = await _make_failures_due(
                        connection,
                        self._claim_settings,
                        consumer_name,
                        partition_uuid,
                        kind,
                        after=after,
                        through=through[kind],
                        last_of_kind=turn.last_add_seq
                        if kind == _ADD
                        else turn.last_delete_seq,
                        limit=self._retry_now_max_rows,
                    )
                    made_due += changed
        return made_due

    # Claims

    @override
    async def claim_add_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> AddJobBatch | None:
        claimed = await self._claim(
            consumer_name, _ADD, limit=limit, lease_seconds=lease_seconds
        )
        if claimed is None:
            return None
        claim, taken = claimed
        records = [_record_from_row(row) for row in taken.rows]
        return _SQLAlchemyAddJobBatch(
            partition_uuid=claim.partition_uuid,
            records=records,
            attempts={record.incarnation_uuid: taken.attempt for record in records},
            claim=claim,
        )

    @override
    async def claim_delete_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> DeleteJobBatch | None:
        claimed = await self._claim(
            consumer_name, _DELETE, limit=limit, lease_seconds=lease_seconds
        )
        if claimed is None:
            return None
        claim, taken = claimed
        return _SQLAlchemyDeleteJobBatch(
            partition_uuid=claim.partition_uuid,
            jobs=[
                DeleteJob(
                    incarnation_uuid=incarnation_uuid,
                    second_pass=item.second_pass,
                    attempt=taken.attempt,
                )
                for incarnation_uuid, item in claim.items.items()
            ],
            claim=claim,
        )

    async def _claim(
        self, consumer_name: str, kind: str, *, limit: int, lease_seconds: int
    ) -> "tuple[_Claim, _Taken] | None":
        """Claim the consumer's work of the kind that came due first, or None if none is claimable."""
        validate_consumer_name(consumer_name)
        if limit < 1:
            raise ValueError(f"Claim limit {limit} must be at least 1")
        if lease_seconds < 1:
            raise ValueError(f"Lease of {lease_seconds} seconds must be at least 1")
        # Each round takes the position that came due first. A round whose
        # position has nothing to deliver sets when it next comes due, and the
        # next round takes the position due after it.
        while True:
            async with (
                self._tracker("claim_jobs"),
                write_connection(self._engine) as connection,
            ):
                claimed = await _claim_position(
                    connection,
                    self._claim_settings,
                    consumer_name,
                    kind,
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
                partition_uuid, self._params, self._claim_settings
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
    """A change a claim holds."""

    seq: int
    # For a tombstone, whether the claim delivers its second pass.
    second_pass: bool


# The lines of work a claim takes from: a position's tombstones due for their
# second passes, its failures, and its kind's next changes.
_SECOND = "second"
_FAILURE = "failure"
_WINDOW = "window"


@dataclass(frozen=True)
class _Claim:
    """
    A claim on one line of one position, and what its batch does with it.

    A claim of next changes, or of second passes, is open while the position
    holds its number; a claim of a failure, while the failure does.
    """

    settings: _ClaimSettings = field(repr=False, compare=False)
    consumer_name: str
    partition_uuid: UUID
    kind: str
    number: int
    source: str
    # The numbers the claim read: (start, end]. The position's cursor moves
    # through them as the batch ends their changes. Unused for a failure.
    window: tuple[int, int]
    # The position's rate when the claim took it.
    calls_per_minute: int
    items: dict[UUID, _Item] = field(repr=False, compare=False)
    # The items the batch has ended, which it no longer holds.
    ended: set[UUID] = field(default_factory=set, repr=False, compare=False)
    # The outcomes the batch has reported, each of which changes the
    # position's rate once.
    reported: set[bool] = field(default_factory=set, repr=False, compare=False)

    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        """Extend the claim's lease; return the incarnations it still holds, and for adds only those whose ingots are live."""
        if lease_seconds < 1:
            raise ValueError(f"Lease of {lease_seconds} seconds must be at least 1")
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
            if self.source == _FAILURE:
                renewal = update(FailureRow).values(
                    leased_until=leased_until,
                    claimable_at=_shifted(
                        dialect_name, leased_until, FailureRow.retry_wait_seconds
                    ),
                )
            else:
                renewal = update(PositionRow).values(leased_until=leased_until)
            renewed = await connection.execute(
                renewal.where(self._is_open()).returning(literal(1))
            )
            if renewed.one_or_none() is None:
                return set()
            held = set(self.items) - self.ended
            if not held or self.kind == _DELETE:
                return held
            return {
                row.incarnation_uuid
                for row in await connection.execute(
                    select(IngotRow.incarnation_uuid, IngotRow.partition_uuid).where(
                        _ingots_of(held, is_sqlite=dialect_name == "sqlite")
                    )
                )
                if row.partition_uuid == self.partition_uuid
            }

    async def end(self, incarnation_uuids: Iterable[UUID], *, succeeded: bool) -> None:
        """
        End the items of the incarnations, as done or as failed.

        Raises JobClaimStaleError for those the claim did not hold, once the
        others are ended.
        """
        settings = self.settings
        asked = set(incarnation_uuids)
        ending = {i for i in asked if i in self.items and i not in self.ended}
        stale = asked - ending
        if ending:
            async with (
                settings.tracker("complete_jobs" if succeeded else "fail_jobs"),
                write_connection(settings.engine) as connection,
            ):
                turn = await _take_turn(connection, self.partition_uuid)
                # A dropped partition has no row, and no positions.
                if turn is None:
                    is_open = False
                elif self.source == _FAILURE:
                    is_open = await self._end_retry(connection, succeeded=succeeded)
                else:
                    is_open = await self._end_first_tries(
                        connection, ending, succeeded=succeeded
                    )
                if turn is not None and is_open:
                    await _schedule_position(
                        connection,
                        settings,
                        self.consumer_name,
                        self.partition_uuid,
                        self.kind,
                        last_of_kind=turn.last_add_seq
                        if self.kind == _ADD
                        else turn.last_delete_seq,
                    )
            if is_open:
                self.ended.update(ending)
                self.reported.add(succeeded)
            else:
                stale = asked
        if stale:
            raise JobClaimStaleError(self.consumer_name, self.partition_uuid, stale)

    async def _end_first_tries(
        self, connection: AsyncConnection, ending: set[UUID], *, succeeded: bool
    ) -> bool:
        """End changes on their first try of a pass, move the position past every ended prefix, and release it once every item has ended; return whether the claim was open."""
        settings = self.settings
        ended = self.ended | ending
        held = [item.seq for i, item in self.items.items() if i not in ended]
        cursor = min(held) - 1 if held else self.window[1]
        second_passes = self.source == _SECOND
        values: dict[str, object] = {
            "second_pass_through" if second_passes else "first_pass_through": cursor
        }
        if succeeded not in self.reported:
            values["calls_per_minute"] = _changed_rate(settings, succeeded=succeeded)
        if not held:
            values.update(claim_number=None, leased_until=None, claimed_through=None)
        position = (
            await connection.execute(
                update(PositionRow)
                .where(self._is_open())
                .values(values)
                .returning(PositionRow.calls_per_minute)
            )
        ).one_or_none()
        if position is None:
            return False
        seqs = sorted(self.items[i].seq for i in ending)
        if not succeeded:
            for chunk in _chunks(seqs):
                await _set_aside(
                    connection,
                    settings.dialect_name,
                    self.consumer_name,
                    self.partition_uuid,
                    self.kind,
                    changes=ChangeRow.seq.in_(chunk),
                    second_pass=second_passes,
                )
            lowest = settings.lowest_calls_per_minute
            if position.calls_per_minute <= lowest < self.calls_per_minute:
                logger.warning(
                    "Calls of consumer %r for new %s jobs of partition %s keep "
                    "failing; each runs by itself, at the lowest rate, until a "
                    "call succeeds",
                    self.consumer_name,
                    self.kind,
                    self.partition_uuid,
                )
        elif second_passes:
            # A tombstone's second pass covers its first, which may have been
            # set aside.
            for chunk in _chunks(seqs):
                await connection.execute(
                    delete(FailureRow).where(
                        _failures_of(
                            self.consumer_name, self.partition_uuid, self.kind
                        ),
                        FailureRow.seq.in_(chunk),
                    )
                )
        if second_passes:
            # Every second pass the batch has ended, in this call or an
            # earlier one: the position moves past a tombstone only once those
            # before it have ended, which may be in a later call than its own.
            await _delete_passed_tombstones(
                connection, self.partition_uuid, {self.items[i].seq for i in ended}
            )
        return True

    async def _end_retry(self, connection: AsyncConnection, *, succeeded: bool) -> bool:
        """Delete the failure a retry cleared, and raise the position's rate, or make a failed retry due after its wait; return whether the claim was open."""
        settings = self.settings
        dialect_name = settings.dialect_name
        if not succeeded:
            failed = await connection.execute(
                update(FailureRow)
                .where(self._is_open())
                .values(
                    claim_number=None,
                    leased_until=None,
                    claimable_at=_shifted(
                        dialect_name,
                        _now(dialect_name),
                        FailureRow.retry_wait_seconds,
                    ),
                )
                .returning(FailureRow.seq)
            )
            return failed.one_or_none() is not None
        cleared = (
            await connection.execute(
                delete(FailureRow)
                .where(self._is_open())
                .returning(FailureRow.seq, FailureRow.second_pass)
            )
        ).one_or_none()
        if cleared is None:
            return False
        await connection.execute(
            update(PositionRow)
            .where(
                _at_position(self.consumer_name, self.partition_uuid, self.kind),
            )
            .values(calls_per_minute=_changed_rate(settings, succeeded=True))
        )
        if cleared.second_pass:
            await _delete_passed_tombstones(
                connection, self.partition_uuid, {cleared.seq}
            )
        return True

    def _is_open(self) -> ColumnElement[bool]:
        """Match the row that holds the claim while it is open."""
        if self.source == _FAILURE:
            [item] = self.items.values()
            return and_(
                _failures_of(self.consumer_name, self.partition_uuid, self.kind),
                FailureRow.seq == item.seq,
                FailureRow.claim_number == self.number,
            )
        return and_(
            _at_position(self.consumer_name, self.partition_uuid, self.kind),
            PositionRow.claim_number == self.number,
        )


@dataclass(frozen=True)
class _SQLAlchemyAddJobBatch(AddJobBatch):
    """A claim on adds."""

    claim: _Claim = field(repr=False, compare=False)

    @override
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        return await self.claim.renew(lease_seconds=lease_seconds)

    @override
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        await self.claim.end(incarnation_uuids, succeeded=True)

    @override
    async def fail(self, incarnation_uuids: Iterable[UUID]) -> None:
        await self.claim.end(incarnation_uuids, succeeded=False)


@dataclass(frozen=True)
class _SQLAlchemyDeleteJobBatch(DeleteJobBatch):
    """A claim on tombstones."""

    claim: _Claim = field(repr=False, compare=False)

    @override
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        return await self.claim.renew(lease_seconds=lease_seconds)

    @override
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        await self.claim.end(incarnation_uuids, succeeded=True)

    @override
    async def fail(self, incarnation_uuids: Iterable[UUID]) -> None:
        await self.claim.end(incarnation_uuids, succeeded=False)


class _Again:
    """A claim round that delivered nothing, though another position may have work."""


_AGAIN = _Again()


async def _claim_position(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    kind: str,
    *,
    limit: int,
    lease_seconds: int,
) -> "tuple[_Claim, _Taken] | _Again | None":
    """
    Claim work of one line of the consumer's position of the kind that came due first.

    The claim takes the turn of the first due position's partition whose
    turn is free, passing over the partitions whose turns are taken. Of the
    position's lines that may start a call, it takes the one that has waited
    the longest. Returns None when no due position's turn is free, and
    `_AGAIN` when the position delivered nothing.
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
            PositionRow.kind == kind,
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
            .returning(
                PartitionRow.partition_uuid,
                PartitionRow.last_claim,
                (
                    PartitionRow.last_add_seq
                    if kind == _ADD
                    else PartitionRow.last_delete_seq
                ).label("last_of_kind"),
            )
        )
    ).one_or_none()
    if turn is None:
        return None
    partition_uuid, number = turn.partition_uuid, turn.last_claim
    last_of_kind = turn.last_of_kind
    at_position = _at_position(consumer_name, partition_uuid, kind)
    retries_in_flight = (
        select(func.count())
        .select_from(FailureRow)
        .where(
            _failures_of(consumer_name, partition_uuid, kind),
            FailureRow.leased_until > now,
        )
        .scalar_subquery()
    )
    # The turn keeps the position as this reads it until the transaction
    # ends. It is found by its key alone, and whether it is due is a column: a
    # condition on the due time would let a plan read the consumer's due
    # positions instead.
    position = (
        await connection.execute(
            select(
                PositionRow.first_pass_through,
                PositionRow.second_pass_through,
                PositionRow.calls_per_minute,
                PositionRow.called_at,
                PositionRow.retried_at,
                PositionRow.claim_number,
                PositionRow.claimed_through,
                (PositionRow.claimable_at <= now).label("due"),
                _is_by(now, PositionRow.leased_until).label("lease_passed"),
                _is_by(now, _paced(dialect_name, PositionRow.called_at)).label(
                    "may_call"
                ),
                and_(
                    _is_by(now, _paced(dialect_name, PositionRow.retried_at)),
                    retries_in_flight < settings.max_retries_in_flight,
                ).label("may_retry"),
            ).where(at_position)
        )
    ).one_or_none()
    # Another claim may have taken the position's work before this one took
    # the turn.
    if position is None or not position.due:
        return _AGAIN
    if position.claim_number is not None and position.lease_passed:
        await _fail_open_claim(
            connection,
            settings,
            consumer_name,
            partition_uuid,
            kind,
            position,
            last_of_kind=last_of_kind,
        )
        return _AGAIN
    if position.calls_per_minute <= settings.lowest_calls_per_minute:
        limit = 1
    taken = _take(
        await _read_changes(
            connection,
            settings,
            consumer_name,
            partition_uuid,
            kind,
            position,
            last_of_kind=last_of_kind,
            limit=limit,
        ),
        position,
        last_of_kind=last_of_kind,
        limit=limit,
    )
    values: dict[str, object] = {}
    if taken.caught_up:
        # Past the numbers whose changes are gone.
        values["first_pass_through"] = last_of_kind
    if taken.source == _FAILURE:
        attempt = await _lease_failure(
            connection,
            settings,
            consumer_name,
            partition_uuid,
            kind,
            seq=taken.rows[0].seq,
            number=number,
            lease_seconds=lease_seconds,
        )
        taken = taken._replace(attempt=attempt)
        values["retried_at"] = now
    elif taken.source is not None:
        values.update(
            called_at=now,
            claim_number=number,
            leased_until=_shifted(dialect_name, now, lease_seconds),
            claimed_through=taken.end,
        )
    if values:
        await connection.execute(update(PositionRow).where(at_position).values(values))
    await _schedule_position(
        connection,
        settings,
        consumer_name,
        partition_uuid,
        kind,
        last_of_kind=last_of_kind,
    )
    if taken.source is None:
        return _AGAIN
    return (
        _Claim(
            settings=settings,
            consumer_name=consumer_name,
            partition_uuid=partition_uuid,
            kind=kind,
            number=number,
            source=taken.source,
            window=(taken.start, taken.end),
            calls_per_minute=position.calls_per_minute,
            items={
                row.incarnation_uuid: _Item(
                    seq=row.seq,
                    second_pass=taken.source == _SECOND or bool(row.second_pass),
                )
                for row in taken.rows
            },
        ),
        taken,
    )


async def _read_changes(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    kind: str,
    position: Row,
    *,
    last_of_kind: int,
    limit: int,
) -> Sequence[Row]:
    """
    Read, in one statement, what the position's lines may deliver, each add with its ingot.

    `last_of_kind` is the number of the partition's latest change of the kind.

    The line of next changes, where it may start a call, offers the
    tombstones due for their second passes and the next changes of the kind,
    up to `limit` of each in number order. The line of failures, where it may,
    offers the one that came due first. Each row carries the time its work
    came due. Each change's ingot is found by the incarnation alone.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)

    def change(
        source: str, due_since: SQLColumnExpression[Any], *, due: ColumnElement[bool]
    ) -> Select:
        return select(
            literal(source, String).label("source"),
            ChangeRow.seq,
            ChangeRow.kind,
            ChangeRow.incarnation_uuid,
            literal(None, Boolean).label("second_pass"),
            due_since.label("due_since"),
            due.label("due"),
        ).where(
            ChangeRow.partition_uuid == partition_uuid,
            _kind_is(ChangeRow.kind, kind),
        )

    parts: list[Select] = []
    if position.claim_number is None and position.may_call:
        if (
            kind == _DELETE
            and position.first_pass_through > position.second_pass_through
        ):
            due_at = _shifted(
                dialect_name, ChangeRow.changed_at, settings.second_pass_delay_seconds
            )
            # The tombstones' times follow their numbers, so those due are
            # the first ones past the position's second passes. Whether each
            # is due is a column: as a condition it would have the read go on
            # through every tombstone that is not.
            parts.append(
                change(_SECOND, due_at, due=due_at <= now)
                .where(
                    ChangeRow.seq > position.second_pass_through,
                    ChangeRow.seq <= position.first_pass_through,
                )
                .order_by(ChangeRow.seq)
                .limit(limit)
            )
        if last_of_kind > position.first_pass_through:
            parts.append(
                change(_WINDOW, ChangeRow.changed_at, due=true())
                .where(ChangeRow.seq > position.first_pass_through)
                .order_by(ChangeRow.seq)
                .limit(limit)
            )
    if position.may_retry:
        # The failure that came due first, and its change, found by its
        # number: on PostgreSQL in a subquery of its own, where the planner
        # chooses a plan for that one change.
        failure = (
            select(
                FailureRow.partition_uuid,
                FailureRow.seq,
                FailureRow.second_pass,
                FailureRow.claimable_at,
            )
            .where(
                _failures_of(consumer_name, partition_uuid, kind),
                FailureRow.claimable_at <= now,
            )
            .order_by(FailureRow.claimable_at, FailureRow.seq)
            .limit(1)
            .subquery("failure")
        )
        of_failure = and_(
            ChangeRow.partition_uuid == failure.c.partition_uuid,
            ChangeRow.seq == failure.c.seq,
        )
        columns: Sequence[SQLColumnExpression[Any]]
        if dialect_name == "sqlite":
            columns = (ChangeRow.seq, ChangeRow.kind, ChangeRow.incarnation_uuid)
            source = failure.join(ChangeRow, of_failure)
        else:
            failed = (
                select(ChangeRow.seq, ChangeRow.kind, ChangeRow.incarnation_uuid)
                .where(of_failure)
                .offset(literal_column("0"))
                .lateral("failed_change")
            )
            columns = (failed.c.seq, failed.c.kind, failed.c.incarnation_uuid)
            source = failure.join(failed, true())
        parts.append(
            select(
                literal(_FAILURE, String).label("source"),
                *columns,
                failure.c.second_pass,
                failure.c.claimable_at.label("due_since"),
                true().label("due"),
            ).select_from(source)
        )
    if not parts:
        return []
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
    return [row for row in await connection.execute(statement) if row.due]


class _Taken(NamedTuple):
    """The work a claim takes."""

    # None when nothing is due.
    source: str | None
    rows: list[Row]
    # The numbers the rows were read from: (start, end].
    start: int
    end: int
    # Whether the position is behind its kind's latest number with no change
    # of the kind left past it.
    caught_up: bool
    attempt: int = 1


def _take(
    rows: Sequence[Row], position: Row, *, last_of_kind: int, limit: int
) -> _Taken:
    """
    Choose one of the kinds of work a claim read: the one that has waited the longest, since it came due or since its line's last claim.

    Counting from the line's last claim has the two lines take turns while
    both have work. Among equals a second pass comes first, and then a
    failure.
    """
    by_source: dict[str, list[Row]] = {}
    for row in sorted(rows, key=lambda row: row.seq):
        by_source.setdefault(row.source, []).append(row)
    caught_up = (
        position.claim_number is None
        and position.may_call
        and _WINDOW not in by_source
        and last_of_kind > position.first_pass_through
    )
    if not by_source:
        return _Taken(None, [], 0, 0, caught_up)

    def waiting_since(source: str) -> datetime:
        due_since = by_source[source][0].due_since
        last = position.retried_at if source == _FAILURE else position.called_at
        return due_since if last is None else max(due_since, last)

    source = min(
        (source for source in (_SECOND, _FAILURE, _WINDOW) if source in by_source),
        key=waiting_since,
    )
    read = by_source[source]
    taken = read[:limit]
    if source == _SECOND:
        start, end = position.second_pass_through, taken[-1].seq
    elif source == _WINDOW:
        # A read short of its limit found every change left, so the claim
        # reaches the kind's latest number.
        start = position.first_pass_through
        end = taken[-1].seq if len(read) >= limit else last_of_kind
    else:
        start = end = 0
    return _Taken(source, taken, start, end, caught_up)


async def _lease_failure(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    kind: str,
    *,
    seq: int,
    number: int,
    lease_seconds: int,
) -> int:
    """
    Lease a failure to the claim of the number, and count the claim's attempt and lengthen the failure's wait; return its attempts.

    The failure comes due again the wait after the lease, for a claim that
    never ends.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    wait = _lengthened_wait(settings, FailureRow.retry_wait_seconds)
    return (
        await connection.execute(
            update(FailureRow)
            .where(
                _failures_of(consumer_name, partition_uuid, kind),
                FailureRow.seq == seq,
            )
            .values(
                attempts_without_progress=FailureRow.attempts_without_progress + 1,
                retry_wait_seconds=wait,
                claimable_at=_shifted(dialect_name, now, lease_seconds + wait),
                claim_number=number,
                leased_until=_shifted(dialect_name, now, lease_seconds),
            )
            .returning(FailureRow.attempts_without_progress)
        )
    ).scalar_one()


async def _fail_open_claim(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    kind: str,
    position: Row,
    *,
    last_of_kind: int,
) -> None:
    """
    Fail a claim on a position that never ended, as a failed call: set aside the changes it still held, move the position past them, and halve its rate.

    The claim's lease has passed with the claim open: its worker died, or ran
    past the lease.
    """
    reach = position.claimed_through
    second_passes = kind == _DELETE and reach <= position.first_pass_through
    cursor, passed = (
        ("second_pass_through", position.second_pass_through)
        if second_passes
        else ("first_pass_through", position.first_pass_through)
    )
    await connection.execute(
        update(PositionRow)
        .where(_at_position(consumer_name, partition_uuid, kind))
        .values(
            {
                cursor: reach,
                "calls_per_minute": _changed_rate(settings, succeeded=False),
                "claim_number": None,
                "leased_until": None,
                "claimed_through": None,
            }
        )
    )
    await _set_aside(
        connection,
        settings.dialect_name,
        consumer_name,
        partition_uuid,
        kind,
        changes=and_(ChangeRow.seq > passed, ChangeRow.seq <= reach),
        second_pass=second_passes,
    )
    await _schedule_position(
        connection,
        settings,
        consumer_name,
        partition_uuid,
        kind,
        last_of_kind=last_of_kind,
    )
    logger.warning(
        "A claim of consumer %r on new %s jobs of partition %s never ended; each "
        "job it held is retried by itself",
        consumer_name,
        kind,
        partition_uuid,
    )


async def _make_failures_due(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    kind: str,
    *,
    after: int,
    through: int,
    last_of_kind: int,
    limit: int,
) -> tuple[int, int]:
    """
    Make due up to `limit` of a position's failures numbered past `after` and at most `through`, in number order; return the number the step reached and how many failures it changed.

    A failure whose retry holds it under a lease that has not ended is due
    when the lease ends, and its wait is none, so that if the retry's call
    fails, the failure is due at once and its waits start over, instead of
    the call's end setting the wait it had. Every other failure is due now,
    with its wait as it was. A failure that is so already is left as it is and
    is not counted, and the position keeps its due time if none changed.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    of_position = _failures_of(consumer_name, partition_uuid, kind)
    # The step's last number, found first, so that the update names a plain
    # range of the key.
    reached = (
        await connection.execute(
            select(FailureRow.seq)
            .where(of_position, FailureRow.seq > after, FailureRow.seq <= through)
            .order_by(FailureRow.seq)
            .offset(limit - 1)
            .limit(1)
        )
    ).scalar_one_or_none()
    if reached is None:
        reached = through
    leased = FailureRow.leased_until > now
    changed = await connection.execute(
        update(FailureRow)
        .where(
            of_position,
            FailureRow.seq > after,
            FailureRow.seq <= reached,
            case(
                (
                    leased,
                    (FailureRow.claimable_at > FailureRow.leased_until)
                    | (FailureRow.retry_wait_seconds > 0),
                ),
                else_=FailureRow.claimable_at > now,
            ),
        )
        .values(
            claimable_at=case((leased, FailureRow.leased_until), else_=now),
            retry_wait_seconds=case((leased, 0), else_=FailureRow.retry_wait_seconds),
        )
        .returning(literal(1))
    )
    count = len(changed.all())
    if count:
        await _schedule_position(
            connection,
            settings,
            consumer_name,
            partition_uuid,
            kind,
            last_of_kind=last_of_kind,
        )
    return reached, count


async def _schedule_position(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    consumer_name: str,
    partition_uuid: UUID,
    kind: str,
    *,
    last_of_kind: int,
) -> None:
    """
    Set when the position next comes due, from its row and its failures as they stand.

    Every transaction that changes either does this last. Work that is
    already due counts as due now, so the position takes its place behind
    those that came due before. `last_of_kind` is the number of the
    partition's latest change of the kind, as the transaction's turn read it.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    may_call_at = _paced(dialect_name, PositionRow.called_at)
    next_times: list[ColumnElement[Any]] = [
        case(
            (
                PositionRow.first_pass_through < last_of_kind,
                _latest_present(dialect_name, now, may_call_at),
            )
        )
    ]
    if kind == _DELETE:
        next_times.append(
            select(
                _latest_present(
                    dialect_name,
                    _shifted(
                        dialect_name,
                        ChangeRow.changed_at,
                        settings.second_pass_delay_seconds,
                    ),
                    now,
                    may_call_at,
                )
            )
            .where(
                ChangeRow.partition_uuid == partition_uuid,
                _kind_is(ChangeRow.kind, _DELETE),
                ChangeRow.seq > PositionRow.second_pass_through,
                ChangeRow.seq <= PositionRow.first_pass_through,
            )
            .order_by(ChangeRow.seq)
            .limit(1)
            .scalar_subquery()
        )
    # While a claim of next changes is open, its line comes due at the end of
    # the lease, for the claim that then fails it.
    next_changes_at = case(
        (PositionRow.claim_number.is_not(None), PositionRow.leased_until),
        else_=_least_present(dialect_name, *next_times),
    )
    # With as many failures leased as may be, the line comes due when the
    # first lease ends, or when a failure is next due if that is later.
    leased = FailureRow.leased_until > now
    retry_at = (
        select(
            _latest_present(
                dialect_name,
                case(
                    (
                        func.count().filter(leased) >= settings.max_retries_in_flight,
                        _latest_present(
                            dialect_name,
                            func.min(FailureRow.leased_until).filter(leased),
                            func.min(FailureRow.claimable_at),
                        ),
                    ),
                    else_=func.min(FailureRow.claimable_at),
                ),
                now,
                _paced(dialect_name, PositionRow.retried_at),
            )
        )
        .where(_failures_of(consumer_name, partition_uuid, kind))
        .having(func.count() > 0)
        .scalar_subquery()
    )
    await connection.execute(
        update(PositionRow)
        .where(_at_position(consumer_name, partition_uuid, kind))
        .values(claimable_at=_least_present(dialect_name, next_changes_at, retry_at))
    )


def _at_position(
    consumer_name: str, partition_uuid: UUID, kind: str
) -> ColumnElement[bool]:
    """Match the position of the key."""
    return and_(
        PositionRow.consumer_name == consumer_name,
        PositionRow.partition_uuid == partition_uuid,
        PositionRow.kind == kind,
    )


def _failures_of(
    consumer_name: str, partition_uuid: UUID, kind: str
) -> ColumnElement[bool]:
    """
    Match the failures of the position of the key.

    The key is given as values: matched to a position's columns instead, it
    would leave the planner to estimate the failures of an average position,
    and to read the whole table where one position holds most of it.
    """
    return and_(
        FailureRow.consumer_name == consumer_name,
        FailureRow.partition_uuid == partition_uuid,
        FailureRow.kind == kind,
    )


def _is_by(
    now: ColumnElement[datetime], at: SQLColumnExpression[Any]
) -> ColumnElement[bool]:
    """Whether a time has come, as no time has."""
    return func.coalesce(at <= now, true(), type_=Boolean())


def _paced(
    dialect_name: str, began_at: InstrumentedAttribute[datetime | None]
) -> ColumnElement[datetime]:
    """When a line whose latest claim began at `began_at` may start its next call, at its position's rate; NULL before its first."""
    return _shifted(
        dialect_name, began_at, literal(60.0, Float) / PositionRow.calls_per_minute
    )


def _changed_rate(settings: _ClaimSettings, *, succeeded: bool) -> ColumnElement[int]:
    """A position's rate after a call, computed by the database: a success adds to it, and a failed call for next changes halves it, between the store's lowest and highest."""
    is_sqlite = settings.dialect_name == "sqlite"
    larger = func.max if is_sqlite else func.greatest
    smaller = func.min if is_sqlite else func.least
    rate = PositionRow.calls_per_minute
    if succeeded:
        return smaller(
            settings.highest_calls_per_minute,
            rate + settings.calls_per_minute_per_success,
            type_=Integer(),
        )
    return larger(settings.lowest_calls_per_minute, rate // 2, type_=Integer())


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
            .values(last_add_seq=PartitionRow.last_add_seq)
            .returning(
                PartitionRow.last_add_seq,
                PartitionRow.last_delete_seq,
                PartitionRow.changes_purged_through,
            )
        )
    ).one_or_none()


async def _make_positions_due(
    connection: AsyncConnection,
    settings: _ClaimSettings,
    partition_uuid: UUID,
    kind: str,
    *,
    previous_seq: int,
) -> None:
    """
    Make each registered consumer's position of the kind due for the changes of it that the partition just accepted, creating the positions the partition lacks.

    A position the partition lacks starts after `previous_seq`, the
    partition's latest number before those changes, because a consumer without
    one is owed no earlier change of the kind. A position comes due as soon as
    its line of next changes may start a call.
    """
    dialect_name = settings.dialect_name
    now = _now(dialect_name)
    dialect_insert = sqlite_insert if dialect_name == "sqlite" else postgresql_insert
    statement = dialect_insert(PositionRow).from_select(
        [
            PositionRow.consumer_name,
            PositionRow.partition_uuid,
            PositionRow.kind,
            PositionRow.first_pass_through,
            PositionRow.second_pass_through,
            PositionRow.calls_per_minute,
            PositionRow.claimable_at,
        ],
        # The WHERE keeps SQLite from reading ON CONFLICT as a join's ON.
        select(
            ConsumerRow.consumer_name,
            literal(partition_uuid, Uuid),
            literal(kind, String),
            literal(previous_seq, BigInteger),
            literal(previous_seq if kind == _DELETE else None, BigInteger),
            literal(settings.highest_calls_per_minute, Integer),
            now,
        ).where(true()),
    )
    may_call_at = _latest_present(
        dialect_name,
        now,
        case(
            (PositionRow.claim_number.is_not(None), PositionRow.leased_until),
            else_=_paced(dialect_name, PositionRow.called_at),
        ),
    )
    await connection.execute(
        statement.on_conflict_do_update(
            index_elements=[
                PositionRow.consumer_name,
                PositionRow.partition_uuid,
                PositionRow.kind,
            ],
            set_={
                "claimable_at": _least_present(
                    dialect_name, PositionRow.claimable_at, may_call_at
                ),
            },
        )
    )


async def _set_aside(
    connection: AsyncConnection,
    dialect_name: str,
    consumer_name: str,
    partition_uuid: UUID,
    kind: str,
    *,
    changes: ColumnElement[bool],
    second_pass: bool,
) -> None:
    """
    Set aside, for the consumer, the partition's changes of the kind that `changes` selects, each with a retry due now.

    A second pass takes over the failure of its tombstone's first pass, which
    counts one more attempt and keeps its wait. A change that has a failure of
    the pass keeps it as it is. A change the partition no longer holds is not
    set aside. The partition's turn keeps a change from being deleted between
    the read and the write.
    """
    dialect_insert = sqlite_insert if dialect_name == "sqlite" else postgresql_insert
    statement = dialect_insert(FailureRow).from_select(
        [
            FailureRow.consumer_name,
            FailureRow.partition_uuid,
            FailureRow.kind,
            FailureRow.seq,
            FailureRow.second_pass,
            FailureRow.attempts_without_progress,
            FailureRow.retry_wait_seconds,
            FailureRow.claimable_at,
        ],
        select(
            literal(consumer_name, String(_CONSUMER_NAME_MAX_BYTES)),
            ChangeRow.partition_uuid,
            ChangeRow.kind,
            ChangeRow.seq,
            literal(second_pass, Boolean),
            literal(1, Integer),
            literal(0, BigInteger),
            _now(dialect_name),
        ).where(
            ChangeRow.partition_uuid == partition_uuid,
            _kind_is(ChangeRow.kind, kind),
            changes,
        ),
    )
    await connection.execute(
        statement.on_conflict_do_update(
            index_elements=[
                FailureRow.consumer_name,
                FailureRow.partition_uuid,
                FailureRow.kind,
                FailureRow.seq,
            ],
            set_={
                "second_pass": statement.excluded.second_pass,
                "attempts_without_progress": FailureRow.attempts_without_progress + 1,
                "claimable_at": statement.excluded.claimable_at,
                "claim_number": None,
                "leased_until": None,
            },
            where=and_(not_(FailureRow.second_pass), statement.excluded.second_pass),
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
    least_second_pass_through = (
        select(func.min(PositionRow.second_pass_through))
        .where(
            PositionRow.partition_uuid == partition_uuid,
            PositionRow.kind == _DELETE,
        )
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
                ChangeRow.seq
                <= func.coalesce(least_second_pass_through, ChangeRow.seq),
                ~referenced,
            )
        )


async def _delete_unowed_tombstones(connection: AsyncConnection) -> None:
    """
    Delete, in every partition, the tombstones that every consumer's second passes are past and no failure references.

    One statement for the whole store, so its caller holds off every
    partition's turn while it runs.
    """
    least_second_pass_through = (
        select(func.min(PositionRow.second_pass_through))
        .where(
            PositionRow.partition_uuid == ChangeRow.partition_uuid,
            PositionRow.kind == _DELETE,
        )
        .correlate(ChangeRow)
        .scalar_subquery()
    )
    referencing = select(FailureRow.seq).where(
        FailureRow.partition_uuid == ChangeRow.partition_uuid,
        FailureRow.seq == ChangeRow.seq,
    )
    if connection.dialect.name != "sqlite":
        # The OFFSET keeps the planner from turning the check into a join
        # over the failures, so each tombstone's are looked up by its number.
        referencing = referencing.offset(literal_column("0"))
    await connection.execute(
        delete(ChangeRow).where(
            _kind_is(ChangeRow.kind, _DELETE),
            ChangeRow.seq <= func.coalesce(least_second_pass_through, ChangeRow.seq),
            ~referencing.exists(),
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


# SQLite's times as text, to the millisecond, in the form of the stamps that
# SQLAlchemy stores, so that every stored time compares in time order.
_SQLITE_TIME_FORMAT = "%Y-%m-%d %H:%M:%f000"


def _now(dialect_name: str) -> ColumnElement[datetime]:
    """Now, on the database clock: the transaction's start on PostgreSQL."""
    if dialect_name == "sqlite":
        return func.strftime(_SQLITE_TIME_FORMAT, "now", type_=DateTime(timezone=True))
    return func.now()


def _clock(dialect_name: str) -> ColumnElement[datetime]:
    """Now, on the database clock, read when the statement runs, after the locks the transaction took before it."""
    if dialect_name == "sqlite":
        return func.strftime(_SQLITE_TIME_FORMAT, "now", type_=DateTime(timezone=True))
    return func.clock_timestamp(type_=DateTime(timezone=True))


def _shifted(
    dialect_name: str,
    at: SQLColumnExpression[Any],
    seconds: int | SQLColumnExpression[Any],
) -> ColumnElement[datetime]:
    """The time `seconds` after `at`, before it for a negative count, to the millisecond at least; NULL for a NULL time."""
    if dialect_name == "sqlite":
        return func.strftime(
            _SQLITE_TIME_FORMAT,
            at,
            func.printf("%+.3f seconds", seconds),
            type_=DateTime(timezone=True),
        )
    return at + literal(timedelta(seconds=1), Interval) * seconds


def _least_present(
    dialect_name: str, *times: SQLColumnExpression[Any]
) -> ColumnElement[Any]:
    """The earliest of the times that are not NULL, or NULL if all are."""
    if dialect_name != "sqlite":
        # PostgreSQL's least() passes over NULLs.
        return func.least(*times, type_=DateTime(timezone=True))
    # SQLite's min() of several arguments is NULL if any is: each pair is
    # compared with each standing in for the other where it is NULL.
    earliest: Any = times[0]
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


def _lengthened_wait(
    settings: _ClaimSettings, wait: SQLColumnExpression[Any]
) -> ColumnElement[int]:
    """
    A change set aside's wait in seconds after one more failed call, computed by the database.

    No wait follows the first failed call, the first wait follows the
    second, and each later wait is longer than the last by the growth
    factor, and by a second at least. So a wait is at most the growth factor
    less one times the waits before it, and the first wait: a retry is due
    within that share of the time its change has been failing. The factor is
    applied in whole thousandths, so both dialects compute the same wait.
    """
    is_sqlite = settings.dialect_name == "sqlite"
    larger = func.max if is_sqlite else func.greatest
    smaller = func.min if is_sqlite else func.least
    thousandths = round(settings.retry_wait_growth * 1000)
    return case(
        (wait == 0, settings.first_retry_wait_seconds),
        else_=smaller(
            larger(wait + 1, (wait * thousandths) // 1000), _LONGEST_WAIT_SECONDS
        ),
    )
