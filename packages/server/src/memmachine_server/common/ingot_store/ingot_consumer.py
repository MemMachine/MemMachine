"""
The interface of an ingot store's consumer: a system that keeps data of its own for each ingot.

Imports nothing from this package but its data types.
"""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from uuid import UUID

from .data_types import IngotRecord


class IngotConsumer(ABC):
    """
    A system that keeps data of its own for the ingots of an ingot store.

    Once registered, the consumer gets a job for each ingot added to the
    store and for each one deleted, and an `IngotJobRunner` claims each job
    and calls the consumer. A job may run more than once, and on several
    processes at once, so each method is safe to repeat and to run on
    several processes at once. A job's partition may have been deleted,
    since a partition's jobs run until its purge deletes them.
    """

    @abstractmethod
    async def add(
        self,
        partition_uuid: UUID,
        record: IngotRecord,
        renew: Callable[[], Awaitable[bool]],
    ) -> None:
        """
        Process an accepted ingot's record into the consumer's own data.

        The consumer keys what it keeps for the ingot by the record's
        incarnation. It awaits `renew` right before each write to its own
        stores, and writes nothing more once a renewal returns False: the
        ingot was deleted, or another run of the job took over.

        Args:
            partition_uuid (UUID):
                The UUID of the partition holding the ingot.
            record (IngotRecord):
                The ingot's record.
            renew (Callable[[], Awaitable[bool]]):
                Renews the job's claim, and returns whether it still holds.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete(self, partition_uuid: UUID, incarnation_uuid: UUID) -> None:
        """
        Remove what the consumer keeps for a deleted incarnation, as its own policy decides.

        Called once right after the deletion, and once more after the
        store's second-pass delay, which removes what writes in flight at
        the first call added.

        Args:
            partition_uuid (UUID):
                The UUID of the partition that held the ingot.
            incarnation_uuid (UUID):
                The deleted incarnation.
        """
        raise NotImplementedError
