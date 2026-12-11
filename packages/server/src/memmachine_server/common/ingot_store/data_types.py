"""
Data types for ingot stores.

Imports nothing from this package.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from uuid import UUID

from memmachine_server.common.data_types import PropertyValue

# The longest consumer name and content kind an ingot store holds, in bytes.
_CONSUMER_NAME_MAX_BYTES = 32
_CONTENT_KIND_MAX_BYTES = 64


def validate_consumer_name(consumer_name: str) -> None:
    """Raise ValueError unless the consumer name is non-empty, at most `_CONSUMER_NAME_MAX_BYTES` bytes, and free of NUL."""
    if (
        not consumer_name
        or "\x00" in consumer_name
        or len(consumer_name.encode()) > _CONSUMER_NAME_MAX_BYTES
    ):
        raise ValueError(
            f"Consumer name {consumer_name!r} must be non-empty, at most "
            f"{_CONSUMER_NAME_MAX_BYTES} bytes, and free of NUL characters"
        )


def validate_content_kind(content_kind: str) -> None:
    """Raise ValueError unless the content kind is non-empty, at most `_CONTENT_KIND_MAX_BYTES` bytes, and free of NUL."""
    if (
        not content_kind
        or "\x00" in content_kind
        or len(content_kind.encode()) > _CONTENT_KIND_MAX_BYTES
    ):
        raise ValueError(
            f"Content kind {content_kind!r} must be non-empty, at most "
            f"{_CONTENT_KIND_MAX_BYTES} bytes, and free of NUL characters"
        )


@dataclass(frozen=True)
class Ingot:
    """
    What a caller adds to an ingot store.

    The store keeps the content without interpreting it, and the properties
    in the clear beside it.

    Attributes:
        ingot_uuid (UUID):
            The UUID the caller addresses the ingot by, unique among its
            partition's live ingots.
        content_kind (str):
            How the content is encoded, for whoever decodes it.
        content (bytes):
            The encoded content.
        properties (dict[str, PropertyValue]):
            Typed values kept beside the content (default: none).
    """

    ingot_uuid: UUID
    content_kind: str
    content: bytes
    properties: dict[str, PropertyValue] = field(default_factory=dict)


@dataclass(frozen=True)
class IngotRecord:
    """
    An ingot store's record of an ingot it accepted.

    Attributes:
        ingot (Ingot):
            The ingot as it was added.
        incarnation_uuid (UUID):
            The UUID the store minted for this acceptance alone. An ingot UUID
            added again after its deletion gets a new incarnation, so
            everything kept for one incarnation stays apart from the next.
        added_at (datetime):
            When the store accepted the ingot, on the store's clock.
    """

    ingot: Ingot
    incarnation_uuid: UUID
    added_at: datetime


@dataclass(frozen=True)
class DeleteJob:
    """
    A consumer's delete job for one deleted incarnation.

    Attributes:
        incarnation_uuid (UUID):
            The deleted incarnation.
        second_pass (bool):
            Whether the job is due for its second pass; it is due for its
            first otherwise.
        attempt (int):
            The claim's attempt number on the job since its last pass, from
            1: one more than the claims on it since, each of which failed or
            was abandoned.
    """

    incarnation_uuid: UUID
    second_pass: bool
    attempt: int


class IngotAlreadyExistsError(Exception):
    """Raised when adding ingots under UUIDs that live ingots of the partition hold."""

    def __init__(self, ingot_uuids: Iterable[UUID]) -> None:
        """Initialize with the UUIDs that live ingots hold."""
        self.ingot_uuids = frozenset(ingot_uuids)
        super().__init__(
            f"Ingots {sorted(str(ingot_uuid) for ingot_uuid in self.ingot_uuids)} "
            "already exist"
        )


class PartitionDroppedError(Exception):
    """Raised when adding ingots to a partition the store has dropped."""

    def __init__(self, partition_uuid: UUID) -> None:
        """Initialize with the dropped partition's UUID."""
        self.partition_uuid = partition_uuid
        super().__init__(f"Partition {partition_uuid} was dropped from the store")


class RequestTooLargeError(ValueError):
    """Raised when a request holds more ingots, or more bytes, than the store accepts in one request."""

    def __init__(
        self, *, unit: Literal["ingots", "bytes"], requested: int, maximum: int
    ) -> None:
        """Initialize with what the request exceeds: its size in `unit`, and the maximum."""
        self.unit = unit
        self.requested = requested
        self.maximum = maximum
        super().__init__(
            f"The request holds {requested} {unit}; the store accepts at most "
            f"{maximum} {unit} in one request"
        )


class IngotTooLargeError(ValueError):
    """Raised when adding ingots larger than the store accepts."""

    def __init__(self, ingot_uuids: Iterable[UUID], *, maximum_bytes: int) -> None:
        """Initialize with the UUIDs of the ingots that are too large, and the largest size accepted."""
        self.ingot_uuids = frozenset(ingot_uuids)
        self.maximum_bytes = maximum_bytes
        super().__init__(
            f"Ingots {sorted(str(ingot_uuid) for ingot_uuid in self.ingot_uuids)} "
            f"exceed the store's maximum of {maximum_bytes} bytes per ingot"
        )


class JobClaimStaleError(Exception):
    """Raised when ending jobs that a claim no longer holds."""

    def __init__(
        self,
        consumer_name: str,
        partition_uuid: UUID,
        incarnation_uuids: Iterable[UUID],
    ) -> None:
        """Initialize with the consumer, the partition, and the incarnations of the jobs the claim no longer holds."""
        self.consumer_name = consumer_name
        self.partition_uuid = partition_uuid
        self.incarnation_uuids = frozenset(incarnation_uuids)
        super().__init__(
            f"The claim of consumer {consumer_name!r} no longer holds the jobs of "
            f"{len(self.incarnation_uuids)} incarnations in partition "
            f"{partition_uuid}: another claim took them after the lease and "
            "backoff, the claim ended them already, or a deletion deleted them"
        )
