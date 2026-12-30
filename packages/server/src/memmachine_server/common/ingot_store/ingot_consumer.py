"""
The interface of an ingot store's consumer: a system that keeps data of its own for each ingot.

Imports nothing from this package but its data types.
"""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from uuid import UUID

from .data_types import DeleteJob, IngotRecord


class IngotConsumer(ABC):
    """
    A system that keeps data of its own for the ingots of an ingot store.

    Once registered, the consumer gets a job for each ingot added to the
    store and for each one deleted. An `IngotJobRunner` claims the jobs and
    calls the consumer with jobs of one partition at a time. Calls of both
    methods may run at once, on one partition and on several processes, so a
    deletion may run while an add of its incarnation is being processed. A
    job may run again at any time while its ingot is live, so each method is
    safe to repeat: repeated work that the consumer already holds is a
    success. A job's partition may have been deleted, since a partition's
    jobs run until its purge deletes them.

    A method returns once it is done with every job it was given, with its
    writes finished, and raises otherwise. Each job of a call that raises is
    run again by itself, apart from its partition's other jobs, which go on.

    A call holds its jobs under a lease, and awaits `renew` to hold them for
    longer, so it may take as long as its work does. Nothing ends a call but
    the consumer: it sets a time limit of its own on each step of its work, so
    that the call ends or renews before its lease does. The jobs of a call
    that outlasts its lease are failed, and run again while the call still
    runs.
    """

    @abstractmethod
    async def add(
        self,
        partition_uuid: UUID,
        records: Sequence[IngotRecord],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> None:
        """
        Process accepted ingots' records into the consumer's own data.

        The consumer keys what it keeps for each ingot by the record's
        incarnation. It awaits `renew` right before each write to its own
        stores, and writes only for the incarnations the renewal returns: an
        ingot left out was deleted, or another run of its job took over.

        Args:
            partition_uuid (UUID):
                The UUID of the partition holding the ingots.
            records (Sequence[IngotRecord]):
                The ingots' records.
            renew (Callable[[], Awaitable[set[UUID]]]):
                Renews the batch's claim, and returns the incarnations whose
                jobs it still holds.

        Raises:
            Exception:
                If the consumer could not process every record. The error is
                logged, so it carries none of the records' content.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete(
        self,
        partition_uuid: UUID,
        jobs: Sequence[DeleteJob],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> None:
        """
        Remove what the consumer keeps for deleted incarnations, as its own policy decides.

        A job's first pass runs right after the deletion, and its second
        once the store's second-pass delay has passed since the deletion, to
        remove what writes in flight at the first pass added.

        Args:
            partition_uuid (UUID):
                The UUID of the partition that held the ingots.
            jobs (Sequence[DeleteJob]):
                The delete jobs, each naming a deleted incarnation and its
                pass.
            renew (Callable[[], Awaitable[set[UUID]]]):
                Renews the batch's claim, and returns the incarnations whose
                jobs it still holds.

        Raises:
            Exception:
                If the consumer could not run every job.
        """
        raise NotImplementedError
