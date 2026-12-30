"""
The interface of a store whose records are divided into partitions by UUID.

Imports nothing from this package.
"""

from abc import ABC, abstractmethod
from uuid import UUID


class PartitionedStore(ABC):
    """
    A store whose records are divided into partitions, each identified by a UUID.

    `create_partition` is called until every store of the partition has
    succeeded in one attempt, so it is also called again on a store that
    succeeded before. Once the partition is deleted, whether or not its creation
    completed, and no write to it or creation of it can be in flight,
    `purge_partition` is called repeatedly, reclaiming whatever the
    `create_partition` calls and the writes left, and
    `drop_partition` once a `purge_partition` call reports the purge finished.
    Purges and drops may repeat in any order, and a purge or drop that raises
    is retried later. Each method is safe to repeat and to run on several
    processes at once. A store that keeps a partition's records only in the
    partition's own storage has nothing to purge, and its drop removes them.
    Partitions are isolated from one another: a record written to one
    partition is visible in that partition alone.
    """

    @abstractmethod
    async def create_partition(self, partition_uuid: UUID) -> None:
        """
        Create whatever is missing of a partition's own storage.

        A call changes nothing that exists already. It can run beside another
        call for the partition, on this process or another, and can finish
        after the partition is live and has records. A call that raises may
        have created some of the storage, and a later call completes it.

        The UUID is one no other partition carries. A store whose partitions
        share all their storage has nothing to create.

        Args:
            partition_uuid (UUID):
                The partition's UUID.
        """
        raise NotImplementedError

    @abstractmethod
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        """
        Delete some or all of a deleted partition's records from storage shared with other partitions.

        Args:
            partition_uuid (UUID):
                The deleted partition's UUID.

        Returns:
            bool:
                Whether the partition's purge in this store may be
                unfinished. A call that searched all the shared storage and
                found none of the partition's records finishes the purge and
                returns False.
        """
        raise NotImplementedError

    @abstractmethod
    async def drop_partition(self, partition_uuid: UUID) -> None:
        """
        Remove a deleted partition's own storage and the records in it.

        Args:
            partition_uuid (UUID):
                The deleted partition's UUID.
        """
        raise NotImplementedError
