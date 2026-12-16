"""
Abstract base class for a segment store.

Defines an interface for adding, retrieving, and deleting segments of events.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from uuid import UUID

from memmachine_server.common.filter.filter_parser import FilterExpr
from memmachine_server.common.partition_registry import PartitionedStore
from memmachine_server.episodic_memory.event_memory.data_types import (
    Segment,
)
from memmachine_server.episodic_memory.event_memory.segment_store.data_types import (
    SegmentStorePartitionConfig,
)


class SegmentStorePartition(ABC):
    """A handle on one partition's segments in a segment store.

    Every operation reads and writes the handle's partition alone, without
    checking whether the partition was deleted.
    """

    @property
    @abstractmethod
    def config(self) -> SegmentStorePartitionConfig:
        """The configuration for this partition."""
        raise NotImplementedError

    @abstractmethod
    async def add_segments(
        self,
        segments_to_derivative_uuids: Mapping[Segment, Iterable[UUID]],
    ) -> None:
        """
        Add segments and their associated derivative UUIDs to the partition.

        Args:
            segments_to_derivative_uuids (Mapping[Segment, Iterable[UUID]]):
                A mapping from each segment to the UUIDs of its derivatives.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_segment_contexts(
        self,
        seed_segment_uuids: Iterable[UUID],
        *,
        max_backward_segments: int = 0,
        max_forward_segments: int = 0,
        property_filter: FilterExpr | None = None,
    ) -> dict[UUID, list[Segment]]:
        """
        Get a window of segments around each of the seed segments.

        An implementation may bound how far from each seed it looks for
        context, so a side can come back with fewer segments than requested
        even when more exist further away.

        Args:
            seed_segment_uuids (Iterable[UUID]):
                The UUIDs of the seed segments for which to retrieve contexts.
            max_backward_segments (int):
                The maximum number of segments to include before each seed segment (default: 0).
            max_forward_segments (int):
                The maximum number of segments to include after each seed segment (default: 0).
            property_filter (FilterExpr | None):
                An optional filter expression to apply to the segments (default: None).

        Returns:
            dict[UUID, list[Segment]]:
                A mapping from each seed segment UUID to its context segments.
                A seed that does not match the filter has no entry, and a
                context holds only segments that match it.

        Raises:
            ValueError:
                If `property_filter` names an unknown field.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_segment_uuids_by_event_uuids(
        self,
        event_uuids: Iterable[UUID],
    ) -> dict[UUID, list[UUID]]:
        """
        Get segment UUIDs associated with the events given by their UUIDs.

        Args:
            event_uuids (Iterable[UUID]):
                The UUIDs of the events for which to retrieve the UUIDs of associated segments.

        Returns:
            dict[UUID, list[UUID]]:
                A mapping from each event UUID to the UUIDs of its associated segments.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_derivative_uuids_by_segment_uuids(
        self,
        segment_uuids: Iterable[UUID],
    ) -> dict[UUID, list[UUID]]:
        """
        Get derivative UUIDs associated with the segments given by their UUIDs.

        Args:
            segment_uuids (Iterable[UUID]):
                The UUIDs of the segments for which to retrieve the UUIDs of associated derivatives.

        Returns:
            dict[UUID, list[UUID]]:
                A mapping from each segment UUID to the UUIDs of its associated derivatives.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_segment_uuids_by_derivative_uuids(
        self,
        derivative_uuids: Iterable[UUID],
    ) -> dict[UUID, UUID]:
        """
        Get the segment each of the given derivatives belongs to.

        A derivative belongs to exactly one segment.

        Args:
            derivative_uuids (Iterable[UUID]):
                The UUIDs of the derivatives whose owning segments to look up.

        Returns:
            dict[UUID, UUID]:
                A mapping from each given derivative UUID the partition holds
                to its segment's UUID.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete_segments(
        self,
        segment_uuids: Iterable[UUID],
    ) -> None:
        """
        Delete segments and their associated derivatives given by segment UUIDs.

        Args:
            segment_uuids (Iterable[UUID]):
                The UUIDs of the segments to delete.
        """
        raise NotImplementedError


class SegmentStore(PartitionedStore):
    """
    Abstract base class for a segment store.

    The store holds each partition's segments under the partition's UUID. A
    partition keeps the configuration it was created with, which every handle
    on the partition uses. Creating the partition again with a different
    configuration raises SegmentStorePartitionConfigMismatchError.
    """

    @abstractmethod
    async def prepare(self) -> None:
        """
        Create the store's durable resources, or bring them up to date.

        Starting from none, it creates what the store needs; on what an earlier
        `prepare` created, it brings that up to date through the store's lineage.
        The caller runs it before `startup`, while no other process uses the
        store. Run again on what it created, it changes nothing.
        """
        raise NotImplementedError

    @abstractmethod
    async def validate_prepared(self) -> None:
        """
        Validate that what `prepare` creates is there, and is what the store needs.

        It changes nothing, and can be called without `startup`.

        Raises:
            NotPreparedError:
                If a durable resource is missing, or is not what the store
                needs.
        """
        raise NotImplementedError

    @abstractmethod
    async def startup(self) -> None:
        """
        Start the store on the durable resources `prepare` created, creating none.

        Raises:
            NotPreparedError:
                If `validate_prepared` refuses them.
        """
        raise NotImplementedError

    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown."""
        raise NotImplementedError

    @abstractmethod
    async def get_partition(self, partition_uuid: UUID) -> SegmentStorePartition | None:
        """
        Get a handle on a created partition.

        Args:
            partition_uuid (UUID):
                The partition's UUID.

        Returns:
            SegmentStorePartition | None:
                A handle bound to the partition, or None when the store finds
                nothing under the UUID: the partition was never created, or
                was dropped.
        """
        raise NotImplementedError
