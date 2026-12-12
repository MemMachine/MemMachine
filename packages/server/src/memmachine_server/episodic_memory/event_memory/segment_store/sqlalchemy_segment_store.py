"""SQLAlchemy implementation of the SegmentStore interface."""

import json
import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta, timezone
from typing import override
from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    InstanceOf,
    JsonValue,
    field_validator,
)
from sqlalchemy import (
    JSON,
    ColumnCollection,
    ColumnElement,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    Select,
    SQLColumnExpression,
    Tuple,
    Uuid,
    bindparam,
    delete,
    func,
    insert,
    literal,
    literal_column,
    select,
    true,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    MappedColumn,
    aliased,
    mapped_column,
)
from sqlalchemy.sql.dml import Insert

from memmachine_server.common.filter.filter_parser import (
    FilterExpr,
    demangle_user_metadata_key,
    normalize_filter_field,
)
from memmachine_server.common.filter.sql_filter_util import (
    FieldEncoding,
    compile_sql_filter,
)
from memmachine_server.common.metrics_factory import (
    MetricsFactory,
    OperationTracker,
)
from memmachine_server.common.payload_codec import PayloadCodec
from memmachine_server.common.payload_codec.payload_codec_config import (
    PlaintextPayloadCodecConfig,
    decode_payload_codec_config,
    encode_payload_codec_config,
)
from memmachine_server.common.payload_codec.plaintext_payload_codec import (
    PlaintextPayloadCodec,
)
from memmachine_server.common.properties_json import (
    decode_properties,
    encode_properties,
)
from memmachine_server.common.sql import (
    validate_engine_connections,
    write_connection,
    write_session,
)
from memmachine_server.common.utils import ensure_tz_aware, utc_offset_seconds
from memmachine_server.episodic_memory.event_memory.data_types import (
    NullContext,
    Segment,
    decode_block,
    decode_context,
    encode_block,
    encode_context,
)
from memmachine_server.episodic_memory.event_memory.segment_store.data_types import (
    SegmentStorePartitionConfig,
    SegmentStorePartitionConfigMismatchError,
)
from memmachine_server.episodic_memory.event_memory.segment_store.segment_store import (
    SegmentStore,
    SegmentStorePartition,
)

logger = logging.getLogger(__name__)

_JSON_AUTO = JSON().with_variant(JSONB, "postgresql")


# A context read takes its context from at most this many segments on each
# side of a seed, matching or not.
_MAX_CONTEXT_DISTANCE = 1_000


# ORM models


class BaseSegmentStore(DeclarativeBase):
    """Base class for segment store tables."""


class PartitionRow(BaseSegmentStore):
    """One row per created partition.

    The row holds the configuration every handle on the partition uses and
    the purge's cursor, purged_through: the current purge walk passed the
    partition's segment rows keyed at or below the cursor, deleting them.
    The cursor is NULL until a walk's first full batch, and again once the
    walk reaches the end. Dropping the partition deletes the row.
    """

    __tablename__ = "segment_store_pt"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    payload_codec_config: MappedColumn[dict[str, JsonValue]] = mapped_column(
        _JSON_AUTO,
        nullable=False,
    )
    purged_through: MappedColumn[UUID | None] = mapped_column(Uuid, nullable=True)


class SegmentRow(BaseSegmentStore):
    """Persisted segment."""

    __tablename__ = "segment_store_sg"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)

    uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    event_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)
    index: MappedColumn[int] = mapped_column(Integer, nullable=False)
    offset: MappedColumn[int] = mapped_column(Integer, nullable=False)
    timestamp: MappedColumn[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    timestamp_timezone_offset: MappedColumn[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    context: MappedColumn[bytes] = mapped_column(LargeBinary, nullable=False)
    block: MappedColumn[bytes] = mapped_column(LargeBinary, nullable=False)
    properties: MappedColumn[dict[str, JsonValue]] = mapped_column(
        _JSON_AUTO, nullable=False, default=dict
    )

    # No foreign key to the partition's row: the purge deletes a partition's
    # segments in bounded batches, and the drop deletes the row alone.
    __table_args__ = (
        Index(
            "segment_store_sg__pu_ev",
            "partition_uuid",
            "event_uuid",
        ),
        Index(
            "segment_store_sg__pu_ts_ev_ix_of",
            "partition_uuid",
            "timestamp",
            "event_uuid",
            "index",
            "offset",
        ),
    )


class DerivativeLinkRow(BaseSegmentStore):
    """Maps a derivative UUID to its owning segment."""

    __tablename__ = "segment_store_dv_ln"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)

    uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    segment_uuid: MappedColumn[UUID] = mapped_column(Uuid, nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["partition_uuid", "segment_uuid"],
            [
                "segment_store_sg.partition_uuid",
                "segment_store_sg.uuid",
            ],
            ondelete="CASCADE",
        ),
        Index(
            "segment_store_dv_ln__pu_su",
            "partition_uuid",
            "segment_uuid",
        ),
    )


class ForgottenDerivativeRow(BaseSegmentStore):
    """
    A derivative UUID kept for an event whose segments were deleted.

    Kept until the event's derivatives are deleted again, which deletes the
    row.
    """

    __tablename__ = "segment_store_fd"

    partition_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    event_uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)
    uuid: MappedColumn[UUID] = mapped_column(Uuid, primary_key=True)


class SQLAlchemySegmentStorePartition(SegmentStorePartition):
    """SQLAlchemy-backed partition handle."""

    def __init__(
        self,
        partition_uuid: UUID,
        create_session: async_sessionmaker[AsyncSession],
        is_sqlite: bool,
        config: SegmentStorePartitionConfig,
        payload_codec: PayloadCodec,
        tracker: OperationTracker,
    ) -> None:
        """Initialize with a partition and the store's session factory."""
        # Data rows are keyed by the partition's UUID, so the handle reaches
        # its partition's rows alone.
        self._partition_uuid = partition_uuid
        self._config = config
        self._payload_codec = payload_codec
        self._tracker = tracker
        self._create_session = create_session
        self._is_sqlite = is_sqlite

    @override
    @property
    def config(self) -> SegmentStorePartitionConfig:
        return self._config

    # Writes

    @override
    async def add_segments(
        self,
        segments_to_derivative_uuids: Mapping[Segment, Iterable[UUID]],
    ) -> None:
        if not segments_to_derivative_uuids:
            return

        async with (
            self._tracker("add_segments"),
            write_session(self._create_session) as session,
        ):
            await self._insert_segments(session, segments_to_derivative_uuids.keys())
            await self._insert_derivative_links(session, segments_to_derivative_uuids)

    async def _insert_segments(
        self,
        session: AsyncSession,
        segments: Iterable[Segment],
    ) -> None:
        """Insert segment rows."""
        segment_row_values = [
            {
                "uuid": segment.uuid,
                "partition_uuid": self._partition_uuid,
                "event_uuid": segment.event_uuid,
                "index": segment.index,
                "offset": segment.offset,
                # Store the UTC instant; SQLite does not persist tzinfo, so the
                # original offset is recorded separately and reapplied on read.
                "timestamp": ensure_tz_aware(segment.timestamp).astimezone(UTC),
                "timestamp_timezone_offset": utc_offset_seconds(segment.timestamp),
                "context": self._payload_codec.encode(
                    json.dumps(encode_context(segment.context)).encode("utf-8")
                ),
                "block": self._payload_codec.encode(
                    json.dumps(encode_block(segment.block)).encode("utf-8")
                ),
                "properties": encode_properties(segment.properties),
            }
            for segment in segments
        ]
        if segment_row_values:
            await session.execute(
                self._insert_keeping_existing(SegmentRow), segment_row_values
            )

    async def _insert_derivative_links(
        self,
        session: AsyncSession,
        segments_to_derivative_uuids: Mapping[Segment, Iterable[UUID]],
    ) -> None:
        """Insert derivative rows."""
        derivative_row_values = [
            {
                "uuid": derivative_uuid,
                "partition_uuid": self._partition_uuid,
                "segment_uuid": segment.uuid,
            }
            for segment, derivative_uuids in segments_to_derivative_uuids.items()
            for derivative_uuid in derivative_uuids
        ]
        if derivative_row_values:
            await session.execute(
                self._insert_keeping_existing(DerivativeLinkRow), derivative_row_values
            )

    # Retrieval

    @override
    async def get_segment_contexts(
        self,
        seed_segment_uuids: Iterable[UUID],
        *,
        max_backward_segments: int = 0,
        max_forward_segments: int = 0,
        property_filter: FilterExpr | None = None,
    ) -> dict[UUID, list[Segment]]:
        seed_segment_uuids = set(seed_segment_uuids)
        if not seed_segment_uuids:
            return {}

        async with (
            self._tracker("get_segment_contexts"),
            self._create_session() as session,
        ):
            segments = SegmentRow.__table__
            seed_segments_query = select(segments).where(
                segments.c.partition_uuid == self._partition_uuid,
            )
            if property_filter is not None:
                seed_segments_query = seed_segments_query.where(
                    compile_sql_filter(
                        property_filter,
                        lambda field: (
                            SQLAlchemySegmentStorePartition._resolve_segment_field(
                                field, columns=segments.c
                            )
                        ),
                    )
                )
            seed_segment_rows = (
                (
                    await session.execute(
                        select(SegmentRow).from_statement(
                            self._restrict_to_keys(
                                seed_segments_query,
                                segments.c.uuid,
                                seed_segment_uuids,
                            )
                        )
                    )
                )
                .scalars()
                .all()
            )

            seed_segment_rows_by_uuid: dict[UUID, SegmentRow] = {
                row.uuid: row for row in seed_segment_rows
            }
            if not seed_segment_rows_by_uuid:
                return {}

            # Short-circuit: no context needed.
            if max_backward_segments <= 0 and max_forward_segments <= 0:
                return {
                    seed_segment_uuid: [
                        self._segment_from_segment_row(
                            seed_segment_row,
                        )
                    ]
                    for seed_segment_uuid, seed_segment_row in seed_segment_rows_by_uuid.items()
                }

            # Get backward/forward context rows.
            if not self._is_sqlite:
                context_rows_by_seed = await self._get_context_rows_lateral(
                    session,
                    seed_segment_rows_by_uuid,
                    max_backward_segments,
                    max_forward_segments,
                    property_filter,
                )
            else:
                context_rows_by_seed = await self._get_context_rows_loop(
                    session,
                    seed_segment_rows_by_uuid,
                    max_backward_segments,
                    max_forward_segments,
                    property_filter,
                )

            # Assemble results: [backward (reversed) + seed + forward].
            segments_by_seed: dict[UUID, list[Segment]] = {}
            for seed_uuid, seed_row in seed_segment_rows_by_uuid.items():
                backward_rows, forward_rows = context_rows_by_seed.get(
                    seed_uuid, ([], [])
                )
                segments_by_seed[seed_uuid] = [
                    self._segment_from_segment_row(row)
                    for row in [*reversed(backward_rows), seed_row, *forward_rows]
                ]

            return segments_by_seed

    async def _get_context_rows_lateral(
        self,
        session: AsyncSession,
        seed_rows_by_uuid: Mapping[UUID, SegmentRow],
        max_backward_segments: int,
        max_forward_segments: int,
        property_filter: FilterExpr | None,
    ) -> dict[UUID, tuple[list[SegmentRow], list[SegmentRow]]]:
        """Get backward/forward context using LATERAL joins (non-SQLite)."""
        seeds_subquery = self._restrict_to_keys(
            select(
                SegmentRow.uuid.label("seed_uuid"),
                SegmentRow.timestamp.label("seed_timestamp"),
                SegmentRow.event_uuid.label("seed_event_uuid"),
                SegmentRow.index.label("seed_index"),
                SegmentRow.offset.label("seed_offset"),
            ).where(SegmentRow.partition_uuid == self._partition_uuid),
            SegmentRow.uuid,
            seed_rows_by_uuid.keys(),
        ).subquery("seeds")
        seed_ordering_columns = tuple_(
            seeds_subquery.c.seed_timestamp,
            seeds_subquery.c.seed_event_uuid,
            seeds_subquery.c.seed_index,
            seeds_subquery.c.seed_offset,
        )

        async def get_context_rows_directional(
            *,
            backward: bool,
            limit: int,
        ) -> dict[UUID, list[SegmentRow]]:
            """Get context rows per seed in the specified direction."""
            # Build a LATERAL subquery that gets context rows for each seed.
            lateral_subquery = (
                self._context_rows_query(
                    seed_ordering_columns,
                    backward=backward,
                    limit=limit,
                    property_filter=property_filter,
                )
                .subquery()
                .lateral("context")
            )

            # Join each seed to its context rows via the LATERAL subquery,
            # loaded as segment rows by the ORM.
            seed_context_join_query = select(
                seeds_subquery.c.seed_uuid, aliased(SegmentRow, lateral_subquery)
            ).select_from(seeds_subquery.join(lateral_subquery, true()))

            # Group result rows by seed UUID.
            rows_by_seed: dict[UUID, list[SegmentRow]] = {
                seed_uuid: [] for seed_uuid in seed_rows_by_uuid
            }
            for seed_uuid, segment_row in (
                await session.execute(seed_context_join_query)
            ).all():
                rows_by_seed[seed_uuid].append(segment_row)
            return rows_by_seed

        backward_rows_by_seed = (
            await get_context_rows_directional(
                backward=True, limit=max_backward_segments
            )
            if max_backward_segments > 0
            else {seed_uuid: [] for seed_uuid in seed_rows_by_uuid}
        )

        forward_rows_by_seed = (
            await get_context_rows_directional(
                backward=False, limit=max_forward_segments
            )
            if max_forward_segments > 0
            else {seed_uuid: [] for seed_uuid in seed_rows_by_uuid}
        )

        return {
            seed_uuid: (
                backward_rows_by_seed[seed_uuid],
                forward_rows_by_seed[seed_uuid],
            )
            for seed_uuid in seed_rows_by_uuid
        }

    async def _get_context_rows_loop(
        self,
        session: AsyncSession,
        seed_rows_by_uuid: Mapping[UUID, SegmentRow],
        max_backward_segments: int,
        max_forward_segments: int,
        property_filter: FilterExpr | None,
    ) -> dict[UUID, tuple[list[SegmentRow], list[SegmentRow]]]:
        """Get backward/forward context per seed (SQLite fallback)."""
        # Build one statement per direction and run it for each seed, binding
        # the seed's timestamp, event UUID, index and offset. Building a
        # statement costs more CPU than SQLite spends running it, so building
        # one per seed would dominate the read.
        seed_ordering_values = tuple_(
            bindparam("seed_timestamp", type_=SegmentRow.timestamp.type),
            bindparam("seed_event_uuid", type_=SegmentRow.event_uuid.type),
            bindparam("seed_index", type_=SegmentRow.index.type),
            bindparam("seed_offset", type_=SegmentRow.offset.type),
        )

        async def get_context_rows_directional(
            *,
            backward: bool,
            limit: int,
        ) -> dict[UUID, list[SegmentRow]]:
            """Get context rows per seed in the specified direction."""
            # Loaded as segment rows by the ORM, which is cheaper than building
            # them from plain rows.
            context_rows_query = select(SegmentRow).from_statement(
                self._context_rows_query(
                    seed_ordering_values,
                    backward=backward,
                    limit=limit,
                    property_filter=property_filter,
                )
            )
            rows_by_seed: dict[UUID, list[SegmentRow]] = {}
            for seed_uuid, seed_row in seed_rows_by_uuid.items():
                seed_position = {
                    "seed_timestamp": seed_row.timestamp,
                    "seed_event_uuid": seed_row.event_uuid,
                    "seed_index": seed_row.index,
                    "seed_offset": seed_row.offset,
                }
                rows_by_seed[seed_uuid] = list(
                    (await session.execute(context_rows_query, seed_position))
                    .scalars()
                    .all()
                )
            return rows_by_seed

        backward_rows_by_seed = (
            await get_context_rows_directional(
                backward=True, limit=max_backward_segments
            )
            if max_backward_segments > 0
            else {seed_uuid: [] for seed_uuid in seed_rows_by_uuid}
        )

        forward_rows_by_seed = (
            await get_context_rows_directional(
                backward=False, limit=max_forward_segments
            )
            if max_forward_segments > 0
            else {seed_uuid: [] for seed_uuid in seed_rows_by_uuid}
        )

        return {
            seed_uuid: (
                backward_rows_by_seed[seed_uuid],
                forward_rows_by_seed[seed_uuid],
            )
            for seed_uuid in seed_rows_by_uuid
        }

    def _context_rows_query(
        self,
        seed_ordering_values: Tuple,
        *,
        backward: bool,
        limit: int,
        property_filter: FilterExpr | None,
    ) -> Select:
        """Select a seed's context on one side, nearest the seed first.

        `seed_ordering_values` is the seed's (timestamp, event_uuid, index,
        offset): bound parameters or an enclosing statement's columns.
        Context comes from at most the next _MAX_CONTEXT_DISTANCE segments.
        Unfiltered, it is the first `limit` of them. With a property filter,
        it is the first `limit` matches among them, read without the filter,
        which the planner cannot estimate, so the plan stays an ordered index
        scan.
        """
        # Built from Core columns, the table's and the window's: building from
        # the mapped class adds ORM work to every column reference, and an
        # alias of it adapts each column it hands out.
        segments = SegmentRow.__table__.c
        segment_ordering_columns = tuple_(
            segments.timestamp,
            segments.event_uuid,
            segments.index,
            segments.offset,
        )
        walk = (
            select(SegmentRow.__table__)
            .where(
                segments.partition_uuid == self._partition_uuid,
                segment_ordering_columns < seed_ordering_values
                if backward
                else segment_ordering_columns > seed_ordering_values,
            )
            .order_by(
                *SQLAlchemySegmentStorePartition._chronological_order(
                    segments, descending=backward
                )
            )
            # Refer to an enclosing statement that supplies the seed's
            # position instead of selecting from it again.
            .correlate_except(SegmentRow.__table__)
        )
        if property_filter is None:
            return walk.limit(min(limit, _MAX_CONTEXT_DISTANCE))
        window = walk.limit(_MAX_CONTEXT_DISTANCE).subquery("window")
        return (
            select(window)
            .where(
                compile_sql_filter(
                    property_filter,
                    lambda field: (
                        SQLAlchemySegmentStorePartition._resolve_segment_field(
                            field, columns=window.c
                        )
                    ),
                )
            )
            .order_by(
                *SQLAlchemySegmentStorePartition._chronological_order(
                    window.c, descending=backward
                )
            )
            .limit(limit)
        )

    @staticmethod
    def _chronological_order(
        columns: ColumnCollection[str, ColumnElement],
        *,
        descending: bool,
    ) -> list[ColumnElement]:
        """Segments' chronological order over `columns`, newest first if `descending`.

        `columns` is the segment table's columns or a subquery's.
        """
        order = [columns.timestamp, columns.event_uuid, columns.index, columns.offset]
        return [column.desc() for column in order] if descending else order

    @override
    async def get_segment_uuids_by_event_uuids(
        self,
        event_uuids: Iterable[UUID],
    ) -> dict[UUID, list[UUID]]:
        event_uuids = set(event_uuids)
        if not event_uuids:
            return {}

        async with (
            self._tracker("get_segment_uuids_by_event_uuids"),
            self._create_session() as session,
        ):
            query = self._restrict_to_keys(
                select(SegmentRow.event_uuid, SegmentRow.uuid).where(
                    SegmentRow.partition_uuid == self._partition_uuid
                ),
                SegmentRow.event_uuid,
                event_uuids,
            )
            rows = (await session.execute(query)).all()

        result: defaultdict[UUID, list[UUID]] = defaultdict(list)
        for event_uuid, segment_uuid in rows:
            result[event_uuid].append(segment_uuid)
        return dict(result)

    @override
    async def get_derivative_uuids_by_segment_uuids(
        self,
        segment_uuids: Iterable[UUID],
    ) -> dict[UUID, list[UUID]]:
        segment_uuids = set(segment_uuids)
        if not segment_uuids:
            return {}

        async with (
            self._tracker("get_derivative_uuids_by_segment_uuids"),
            self._create_session() as session,
        ):
            query = self._restrict_to_keys(
                select(DerivativeLinkRow.segment_uuid, DerivativeLinkRow.uuid).where(
                    DerivativeLinkRow.partition_uuid == self._partition_uuid
                ),
                DerivativeLinkRow.segment_uuid,
                segment_uuids,
            )
            rows = (await session.execute(query)).all()

        result: defaultdict[UUID, list[UUID]] = defaultdict(list)
        for segment_uuid, derivative_uuid in rows:
            result[segment_uuid].append(derivative_uuid)
        return dict(result)

    @override
    async def get_segment_uuids_by_derivative_uuids(
        self,
        derivative_uuids: Iterable[UUID],
    ) -> dict[UUID, UUID]:
        derivative_uuids = set(derivative_uuids)
        if not derivative_uuids:
            return {}

        async with (
            self._tracker("get_segment_uuids_by_derivative_uuids"),
            self._create_session() as session,
        ):
            # Served by the primary key, which leads on the same two columns
            # this filters: the mapping is the derivative row itself.
            query = self._restrict_to_keys(
                select(DerivativeLinkRow.uuid, DerivativeLinkRow.segment_uuid).where(
                    DerivativeLinkRow.partition_uuid == self._partition_uuid
                ),
                DerivativeLinkRow.uuid,
                derivative_uuids,
            )
            rows = (await session.execute(query)).all()

        return {row.uuid: row.segment_uuid for row in rows}

    @override
    async def get_derivative_uuids_by_event_uuids(
        self,
        event_uuids: Iterable[UUID],
    ) -> set[UUID]:
        event_uuids = set(event_uuids)
        if not event_uuids:
            return set()

        async with (
            self._tracker("get_derivative_uuids_by_event_uuids"),
            self._create_session() as session,
        ):
            linked = await session.execute(
                self._restrict_to_keys(
                    select(DerivativeLinkRow.uuid)
                    .join(
                        SegmentRow,
                        (SegmentRow.partition_uuid == DerivativeLinkRow.partition_uuid)
                        & (SegmentRow.uuid == DerivativeLinkRow.segment_uuid),
                    )
                    .where(SegmentRow.partition_uuid == self._partition_uuid),
                    SegmentRow.event_uuid,
                    event_uuids,
                )
            )
            kept = await session.execute(
                self._restrict_to_keys(
                    select(ForgottenDerivativeRow.uuid).where(
                        ForgottenDerivativeRow.partition_uuid == self._partition_uuid
                    ),
                    ForgottenDerivativeRow.event_uuid,
                    event_uuids,
                )
            )
            return set(linked.scalars()) | set(kept.scalars())

    # Deletion

    @override
    async def delete_segments(
        self,
        segment_uuids: Iterable[UUID],
    ) -> None:
        segment_uuids = set(segment_uuids)
        if not segment_uuids:
            return

        async with (
            self._tracker("delete_segments"),
            write_session(self._create_session) as session,
        ):
            # The partition's row is locked first, in a mode the purge's lock
            # on it conflicts with: a deletion and a purge of the partition
            # lock its segments in different orders, and would deadlock if
            # they ran at once. A dropped partition has no row to lock, and
            # no segments.
            await session.execute(
                select(PartitionRow.partition_uuid)
                .where(PartitionRow.partition_uuid == self._partition_uuid)
                .with_for_update(read=True, key_share=True)
            )

            # One statement per segment, in UUID order. Each locks the row
            # it deletes, so concurrent deletions of overlapping segments
            # take their locks in one order and cannot deadlock. Each also
            # names one key, so the planner chooses its plan for that key
            # alone.
            # CASCADE deletes derivatives via FK. The statements run on the
            # session's connection, which executes a DELETE once per
            # parameter set.
            await (await session.connection()).execute(
                delete(SegmentRow).where(
                    SegmentRow.partition_uuid == self._partition_uuid,
                    SegmentRow.uuid == bindparam("segment_uuid"),
                ),
                [
                    {"segment_uuid": segment_uuid}
                    for segment_uuid in sorted(segment_uuids)
                ],
            )

    @override
    async def delete_events(
        self,
        event_uuids: Iterable[UUID],
        *,
        keep_derivative_uuids: bool,
    ) -> set[UUID]:
        event_uuids = set(event_uuids)
        if not event_uuids:
            return set()

        async with (
            self._tracker("delete_events"),
            write_session(self._create_session) as session,
        ):
            # The partition's row is locked first, as for a deletion of
            # segments, so the purge of the partition takes turns with this.
            await session.execute(
                select(PartitionRow.partition_uuid)
                .where(PartitionRow.partition_uuid == self._partition_uuid)
                .with_for_update(read=True, key_share=True)
            )
            # The events' segment rows are locked in event UUID order, one
            # lookup per event, so deletions of overlapping events take their
            # locks in one order and cannot deadlock.
            segment_uuids = list(
                (
                    await session.execute(
                        self._restrict_to_keys(
                            select(SegmentRow.uuid)
                            .where(SegmentRow.partition_uuid == self._partition_uuid)
                            .with_for_update(),
                            SegmentRow.event_uuid,
                            event_uuids,
                        )
                    )
                ).scalars()
            )
            kept_before = set(
                (
                    await session.execute(
                        self._restrict_to_keys(
                            select(ForgottenDerivativeRow.uuid).where(
                                ForgottenDerivativeRow.partition_uuid
                                == self._partition_uuid
                            ),
                            ForgottenDerivativeRow.event_uuid,
                            event_uuids,
                        )
                    )
                ).scalars()
            )
            linked: set[UUID] = set()
            if segment_uuids:
                in_segments = DerivativeLinkRow.segment_uuid.in_(segment_uuids)
                linked = set(
                    (
                        await session.execute(
                            select(DerivativeLinkRow.uuid).where(
                                DerivativeLinkRow.partition_uuid
                                == self._partition_uuid,
                                in_segments,
                            )
                        )
                    ).scalars()
                )
                if keep_derivative_uuids:
                    # Built by the database from the links and their
                    # segments.
                    await session.execute(
                        self._insert_keeping_existing(
                            ForgottenDerivativeRow
                        ).from_select(
                            [
                                ForgottenDerivativeRow.partition_uuid,
                                ForgottenDerivativeRow.event_uuid,
                                ForgottenDerivativeRow.uuid,
                            ],
                            select(
                                DerivativeLinkRow.partition_uuid,
                                SegmentRow.event_uuid,
                                DerivativeLinkRow.uuid,
                            )
                            .join(
                                SegmentRow,
                                (
                                    SegmentRow.partition_uuid
                                    == DerivativeLinkRow.partition_uuid
                                )
                                & (SegmentRow.uuid == DerivativeLinkRow.segment_uuid),
                            )
                            .where(
                                DerivativeLinkRow.partition_uuid
                                == self._partition_uuid,
                                in_segments,
                            ),
                        )
                    )
                # The link-table cascade deletes the segments' links.
                await session.execute(
                    delete(SegmentRow).where(
                        SegmentRow.partition_uuid == self._partition_uuid,
                        SegmentRow.uuid.in_(segment_uuids),
                    )
                )
            if not keep_derivative_uuids and kept_before:
                await session.execute(
                    delete(ForgottenDerivativeRow).where(
                        ForgottenDerivativeRow.partition_uuid == self._partition_uuid,
                        ForgottenDerivativeRow.event_uuid.in_(event_uuids),
                    )
                )
            return linked | kept_before

    def _insert_keeping_existing(
        self,
        table: type[SegmentRow]
        | type[DerivativeLinkRow]
        | type[ForgottenDerivativeRow],
    ) -> Insert:
        """An insert into `table` that keeps a row the table holds already under the same key."""
        dialect_insert = sqlite_insert if self._is_sqlite else postgresql_insert
        return dialect_insert(table).on_conflict_do_nothing()

    # Helpers

    def _restrict_to_keys(
        self,
        rows: Select,
        key_column: SQLColumnExpression[UUID],
        keys: Iterable[UUID],
    ) -> Select:
        """Select the `rows` whose `key_column` is one of `keys`.

        `rows` selects from this partition's rows of one table. `keys` holds
        each key once.

        On PostgreSQL the statement joins each key to a subquery of that
        key's rows, so the planner chooses a plan for one key at a time.
        Given the keys as one `IN` list, the planner would choose one plan
        for the whole list, and where it estimates the partition to hold
        few rows, that plan would scan all the partition's rows, however
        many the partition holds. For one key, the planner estimates the
        lookup to cost less than the scan, so the statement's cost follows
        the number of keys, unless the planner estimates the partition to
        hold one row, in which case it estimates the same cost for both and
        may scan all the partition's rows for each key.
        """
        if self._is_sqlite:
            return rows.where(key_column.in_(keys))
        key_table = (
            func.unnest(literal(sorted(keys), ARRAY(Uuid)))
            .table_valued("key")
            .render_derived(name="keys")
        )
        # The OFFSET keeps the planner from merging the subquery into the
        # statement, where it would choose one plan for all the keys. Its
        # zero is a literal: PostgreSQL plans a Limit node for an OFFSET
        # given as a parameter.
        rows_of_key = (
            rows.where(key_column == key_table.c.key)
            .offset(literal_column("0"))
            .lateral("rows")
        )
        return select(rows_of_key).select_from(key_table.join(rows_of_key, true()))

    @staticmethod
    def _resolve_segment_field(
        field: str,
        *,
        columns: ColumnCollection[str, ColumnElement],
    ) -> tuple[ColumnElement, FieldEncoding]:
        """
        Map a filter field name to one of `columns` and its encoding.

        Raises ValueError for an unknown field.
        """
        if field == "timestamp":
            return columns.timestamp, "column"
        internal_name, is_user_metadata = normalize_filter_field(field)
        if not is_user_metadata:
            raise ValueError(f"Filter field {field!r} names no segment property.")
        key = demangle_user_metadata_key(internal_name)
        return columns.properties[key], "properties_json"

    def _segment_from_segment_row(self, row: SegmentRow) -> Segment:
        """Convert a SegmentRow into a Segment."""
        context = decode_context(json.loads(self._payload_codec.decode(row.context)))
        if context is None:
            context = NullContext()
        block = decode_block(json.loads(self._payload_codec.decode(row.block)))
        properties = decode_properties(row.properties)
        original_timezone = timezone(timedelta(seconds=row.timestamp_timezone_offset))
        timestamp = ensure_tz_aware(row.timestamp).astimezone(original_timezone)
        return Segment(
            uuid=row.uuid,
            event_uuid=row.event_uuid,
            index=row.index,
            offset=row.offset,
            timestamp=timestamp,
            context=context,
            block=block,
            properties=properties,
        )


class SQLAlchemySegmentStoreParams(BaseModel):
    """
    Parameters for constructing a SQLAlchemySegmentStore.

    Attributes:
        engine (AsyncEngine):
            Async SQLAlchemy engine. On SQLite it must enforce foreign
            keys on every connection, registered at engine creation
            (enable_sqlite_foreign_keys): the store relies on the
            link-table cascade and does not verify enforcement. It must
            also begin its transactions explicitly, set up at engine
            creation (enable_sqlite_explicit_begin): the store's write
            transactions take SQLite's write lock at BEGIN.
        metrics_factory (MetricsFactory | None):
            An instance of MetricsFactory for collecting usage metrics
            (default: None).
        purge_max_segments (int):
            Maximum number of segment rows purged per call. Their
            derivative links are deleted by cascade, so a call's
            transaction scales with the deployment's links per segment;
            size the bound with that fan-out in mind (default: 10000).
        partition_config (SegmentStorePartitionConfig):
            The configuration of each partition the store creates, recorded
            with the partition (default: plaintext payloads).
    """

    engine: InstanceOf[AsyncEngine] = Field(
        ...,
        description=(
            "Async SQLAlchemy engine. On SQLite it must enforce foreign keys "
            "on every connection, registered at engine creation "
            "(enable_sqlite_foreign_keys): the store relies on the "
            "link-table cascade and does not verify enforcement. It must "
            "also begin its transactions explicitly, set up at engine "
            "creation (enable_sqlite_explicit_begin): the store's write "
            "transactions take SQLite's write lock at BEGIN"
        ),
    )
    metrics_factory: InstanceOf[MetricsFactory] | None = Field(
        None,
        description="An instance of MetricsFactory for collecting usage metrics",
    )
    purge_max_segments: int = Field(
        10_000,
        gt=0,
        description=(
            "Maximum number of segment rows purged per call. Their "
            "derivative links are deleted by cascade, so a call's "
            "transaction scales with the deployment's links per segment; "
            "size the bound with that fan-out in mind"
        ),
    )
    partition_config: SegmentStorePartitionConfig = Field(
        default_factory=SegmentStorePartitionConfig,
        description=(
            "The configuration of each partition the store creates, recorded "
            "with the partition"
        ),
    )

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, engine: AsyncEngine) -> AsyncEngine:
        # A value judgment, not an argument-type check: pydantic turns
        # only ValueError/AssertionError into a ValidationError, so a
        # TypeError here would escape model construction raw.
        if engine.dialect.name not in ("postgresql", "sqlite"):
            raise ValueError(
                f"Engine uses the {engine.dialect.name} dialect, which the store "
                "does not support. Use PostgreSQL or SQLite."
            )
        validate_engine_connections(engine)
        return engine


class SQLAlchemySegmentStore(SegmentStore):
    """SQLAlchemy-backed SegmentStore factory."""

    def __init__(self, params: SQLAlchemySegmentStoreParams) -> None:
        """Initialize with an async SQLAlchemy engine."""
        self._engine = params.engine
        self._create_session = async_sessionmaker(self._engine, expire_on_commit=False)

        self._tracker = OperationTracker(
            params.metrics_factory,
            prefix="segment_store_sqlalchemy",
        )

        self._purge_max_segments = params.purge_max_segments
        self._partition_config = params.partition_config

        self._is_sqlite = self._engine.dialect.name == "sqlite"

    # Lifecycle

    @override
    async def prepare(self) -> None:
        async with self._tracker("prepare"), self._engine.begin() as connection:
            await connection.run_sync(BaseSegmentStore.metadata.create_all)

    @override
    async def startup(self) -> None:
        pass

    @override
    async def shutdown(self) -> None:
        pass

    # Partitions

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        config = self._partition_config
        async with self._tracker("create_partition"):
            # Materialized before the insert so an unloadable codec config
            # fails without writing a row no handle could use.
            await self._load_payload_codec(config)
            try:
                async with write_session(self._create_session) as session:
                    await session.execute(
                        insert(PartitionRow).values(
                            partition_uuid=partition_uuid,
                            payload_codec_config=encode_payload_codec_config(
                                config.payload_codec_config
                            ),
                        )
                    )
            except IntegrityError:
                # A conflicting row means a repeat creation, which succeeds
                # with the same configuration.
                partition_row = await self._get_partition_row(partition_uuid)
                if partition_row is None:
                    raise
                SQLAlchemySegmentStore._raise_if_partition_config_mismatch(
                    partition_row, config
                )

    @override
    async def get_partition(
        self, partition_uuid: UUID
    ) -> SQLAlchemySegmentStorePartition | None:
        async with self._tracker("get_partition"):
            partition_row = await self._get_partition_row(partition_uuid)
            if partition_row is None:
                return None
            config = SegmentStorePartitionConfig(
                payload_codec_config=decode_payload_codec_config(
                    partition_row.payload_codec_config
                )
            )
            return SQLAlchemySegmentStorePartition(
                partition_uuid=partition_uuid,
                create_session=self._create_session,
                is_sqlite=self._is_sqlite,
                config=config,
                payload_codec=await self._load_payload_codec(config),
                tracker=self._tracker,
            )

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        # One transaction per call: the call purges up to the bound and
        # commits, or a raise rolls the whole call back, cursor included, so
        # a call that fails on contention is safe to repeat. Purgers of one
        # partition serialize on the partition row's lock, so each reads the
        # cursor its predecessor committed; on SQLite, which drops locking
        # clauses, the call holds the write lock from BEGIN.
        async with (
            self._tracker("purge_partition"),
            write_connection(self._engine) as connection,
        ):
            partition_row = (
                await connection.execute(
                    select(PartitionRow.purged_through)
                    .where(PartitionRow.partition_uuid == partition_uuid)
                    .with_for_update()
                )
            ).one_or_none()
            purged_through = (
                None if partition_row is None else partition_row.purged_through
            )

            # The batch continues after the cursor, so it reads no row an
            # earlier batch of its walk deleted: PostgreSQL keeps deleted rows
            # in the table and its indexes until vacuum. A walk's first batch,
            # from the partition's first key, steps over the rows earlier
            # walks deleted.
            after_cursor = (
                [] if purged_through is None else [SegmentRow.uuid > purged_through]
            )
            batch = (
                select(SegmentRow.uuid)
                .where(SegmentRow.partition_uuid == partition_uuid, *after_cursor)
                .order_by(SegmentRow.uuid)
                .limit(self._purge_max_segments)
                .subquery()
            )
            # Every decision below rests on what the search found, since
            # another transaction may delete some of the batch first.
            found, last = 0, None
            batch_end = (
                await connection.execute(
                    select(batch.c.uuid, func.count().over())
                    .order_by(batch.c.uuid.desc())
                    .limit(1)
                )
            ).one_or_none()
            if batch_end is not None:
                last, found = batch_end
                # The link-table cascade deletes these segments' links.
                await connection.execute(
                    delete(SegmentRow).where(
                        SegmentRow.partition_uuid == partition_uuid,
                        *after_cursor,
                        SegmentRow.uuid <= last,
                    )
                )

            if found >= self._purge_max_segments:
                # The search found a full batch; the partition may have more
                # rows, so record how far the purge got for the next call.
                if partition_row is not None:
                    await connection.execute(
                        update(PartitionRow)
                        .where(PartitionRow.partition_uuid == partition_uuid)
                        .values(purged_through=last)
                    )
                return True

            if purged_through is not None:
                # The walk from the cursor reached the end. The next call
                # searches from the partition's first key, so a row written
                # behind the cursor is found before a call returns False.
                await connection.execute(
                    update(PartitionRow)
                    .where(PartitionRow.partition_uuid == partition_uuid)
                    .values(purged_through=None)
                )
                return True

            # Once the segments' walk finds no full batch, the derivative
            # UUIDs kept for the partition's deleted events, in a bounded
            # batch of their own.
            kept = ForgottenDerivativeRow
            kept_purged = (
                await connection.execute(
                    delete(kept).where(
                        tuple_(kept.partition_uuid, kept.event_uuid, kept.uuid).in_(
                            select(kept.partition_uuid, kept.event_uuid, kept.uuid)
                            .where(kept.partition_uuid == partition_uuid)
                            .limit(self._purge_max_segments - found)
                        )
                    )
                )
            ).rowcount
            return last is not None or kept_purged > 0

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

    # Helpers

    async def _load_payload_codec(
        self,
        config: SegmentStorePartitionConfig,
    ) -> PayloadCodec:
        """Materialize a live payload codec for a partition config."""
        match config.payload_codec_config:
            case PlaintextPayloadCodecConfig():
                return PlaintextPayloadCodec()
            case _:
                raise NotImplementedError(
                    f"Unsupported payload codec config: "
                    f"{type(config.payload_codec_config).__name__}"
                )

    async def _get_partition_row(self, partition_uuid: UUID) -> PartitionRow | None:
        """Fetch a partition's row."""
        async with self._create_session() as session:
            return (
                await session.execute(
                    select(PartitionRow).where(
                        PartitionRow.partition_uuid == partition_uuid
                    )
                )
            ).scalar_one_or_none()

    @staticmethod
    def _raise_if_partition_config_mismatch(
        partition_row: PartitionRow,
        config: SegmentStorePartitionConfig,
    ) -> None:
        """Raise if a created partition's configuration differs from the requested one."""
        existing_config = SegmentStorePartitionConfig(
            payload_codec_config=decode_payload_codec_config(
                partition_row.payload_codec_config
            )
        )
        if existing_config != config:
            raise SegmentStorePartitionConfigMismatchError(
                partition_row.partition_uuid,
                existing_config,
                config,
            )
