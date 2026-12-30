"""A partitioned store that keeps a purge from ending while the partition manager lacks a store."""

from collections.abc import Awaitable, Callable, Collection
from typing import override
from uuid import UUID

from .partitioned_store import PartitionedStore


class StoresMissingError(Exception):
    """Raised when a purge cannot end because the partition manager lacks stores that may hold the partition's records."""

    def __init__(self, partition_uuid: UUID, missing_names: Collection[str]) -> None:
        """Initialize with the deleted partition's UUID and the names of what has the missing stores."""
        self.partition_uuid = partition_uuid
        self.missing_names = tuple(sorted(missing_names))
        super().__init__(
            f"The purge of partition {partition_uuid} cannot end here, because "
            f"this process lacks the stores of {', '.join(self.missing_names)}"
        )


class MissingStoresGuard(PartitionedStore):
    """
    A store without records that refuses the last step of a purge while the partition manager lacks a store.

    A purge round purges only the stores its manager was given, and then
    deletes the tombstone, so a store the manager lacks would keep the
    partition's records for good. Given to the manager beside its other stores,
    the guard raises when the partition is dropped. The other stores are purged
    and dropped all the same, and the tombstone stays, to be claimed again
    after its backoff by this process or by one that has every store.

    The guard asks in each round what is missing, since that can change while
    the process runs. Whatever has stores must be recorded, where
    `find_missing_names` reads it, before a partition gets storage in them.
    """

    def __init__(
        self, find_missing_names: Callable[[], Awaitable[Collection[str]]]
    ) -> None:
        """
        Initialize with the function that finds what is missing.

        Args:
            find_missing_names (Callable[[], Awaitable[Collection[str]]]):
                Returns the names of whatever has stores that the partition
                manager was not given, such as registered memories that this
                process does not serve. Empty when nothing is missing.
        """
        self._find_missing_names = find_missing_names

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        return

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        # Raising here would fail each round before the drop, so the other
        # stores would purge one batch per backoff and never be dropped.
        return False

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        missing_names = await self._find_missing_names()
        if missing_names:
            raise StoresMissingError(partition_uuid, missing_names)
