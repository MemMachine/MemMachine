"""
The interface of an ingot store's consumer: a system that keeps data of its own for each ingot.

Imports nothing from this package but its data types.
"""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from uuid import UUID

from .data_types import DeleteJob, IngotRecord


class IngotConsumer(ABC):
    """
    A system that keeps data of its own for the ingots of an ingot store.

    Once registered, the consumer gets a job for each ingot added to the
    store and for each one deleted. An `IngotJobRunner` claims the jobs in
    batches of one partition's jobs and calls the consumer with each batch.
    A job may run more than once, and on several processes at once, so each
    method is safe to repeat and to run on several processes at once. A
    job's partition may have been deleted, since a partition's jobs run until
    its purge deletes them.

    A method names, in what it returns, each job whose failure it knows to
    be the job's own, and raises for any other failure. A named job is
    retried apart from its partition's other jobs, which go on. The jobs of
    a call that raises are run again later, one at a time at first, before
    any later job of their partition, so the partition waits until a call
    returns or the job run alone has had the store's maximum of attempts.
    """

    @abstractmethod
    async def add(
        self,
        partition_uuid: UUID,
        records: Sequence[IngotRecord],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> Mapping[UUID, Exception]:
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

        Returns:
            Mapping[UUID, Exception]:
                What processing raised, by incarnation, for each record whose
                failure is its own; empty when the consumer processed every
                one.

        Raises:
            Exception:
                If processing failed for a reason that is not one record's
                own.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete(
        self, partition_uuid: UUID, jobs: Sequence[DeleteJob]
    ) -> Mapping[UUID, Exception]:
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

        Returns:
            Mapping[UUID, Exception]:
                What the pass raised, by incarnation, for each job whose
                failure is its own; empty when the consumer ran every one.

        Raises:
            Exception:
                If the pass failed for a reason that is not one job's own.
        """
        raise NotImplementedError
