"""An ingot job runner: one consumer's jobs, claimed from an ingot store and run by the consumer."""

import logging
from collections.abc import Awaitable, Iterable
from uuid import UUID

from memmachine_server.common.metrics_factory import OperationTracker

from .data_types import JobClaimStaleError
from .ingot_consumer import IngotConsumer
from .ingot_store import IngotStore, JobBatch

logger = logging.getLogger(__name__)


class IngotJobRunner:
    """
    One consumer's jobs in an ingot store, claimed and run by calling the consumer.

    Each run claims one batch of one kind, calls the consumer with it, and
    ends the batch's jobs: completed if the call returns, failed if it
    raises. A run holds nothing between batches, so one runner may have any
    number of runs at once, as may the runners of one consumer on any number
    of processes. A canceled run leaves its jobs claimed: the store fails them
    once the lease has passed.

    The caller repeats the runs, and decides how many to have at once. Each
    kind's jobs run only while the caller runs them: `run_add_jobs` never runs
    a delete job, nor `run_delete_jobs` an add job.
    """

    def __init__(
        self,
        ingot_store: IngotStore,
        consumer_name: str,
        consumer: IngotConsumer,
        *,
        batch_size: int,
        lease_seconds: int,
        tracker: OperationTracker,
    ) -> None:
        """Initialize with the store, the name the consumer is registered under, the consumer, the most jobs a batch takes, the lease each batch holds its jobs for, and the tracker that times the runs."""
        self._ingot_store = ingot_store
        self._consumer_name = consumer_name
        self._consumer = consumer
        self._batch_size = batch_size
        self._lease_seconds = lease_seconds
        self._tracker = tracker

    async def run_add_jobs(self) -> bool:
        """
        Run a batch of the consumer's add jobs.

        The consumer's `add` gets the jobs' records and the batch's renewal.
        If it raises, the run fails the jobs and raises the error.

        Returns:
            bool:
                Whether a batch ran: False when none of the consumer's add
                jobs is claimable.
        """
        async with self._tracker("run_add_jobs"):
            batch = await self._ingot_store.claim_add_jobs(
                self._consumer_name,
                limit=self._batch_size,
                lease_seconds=self._lease_seconds,
            )
            if batch is None:
                return False

            async def renew() -> set[UUID]:
                return await batch.renew(lease_seconds=self._lease_seconds)

            await self._run(
                batch,
                [record.incarnation_uuid for record in batch.records],
                self._consumer.add(batch.partition_uuid, batch.records, renew),
                # A deletion of an ingot during the call deletes its job.
                stale_level=logging.INFO,
            )
            return True

    async def run_delete_jobs(self) -> bool:
        """
        Run a batch of the consumer's delete jobs.

        If the consumer's `delete` raises, the run fails the jobs and raises
        the error.

        Returns:
            bool:
                Whether a batch ran: False when none of the consumer's delete
                jobs is claimable.
        """
        async with self._tracker("run_delete_jobs"):
            batch = await self._ingot_store.claim_delete_jobs(
                self._consumer_name,
                limit=self._batch_size,
                lease_seconds=self._lease_seconds,
            )
            if batch is None:
                return False
            await self._run(
                batch,
                [job.incarnation_uuid for job in batch.jobs],
                self._consumer.delete(batch.partition_uuid, batch.jobs),
                stale_level=logging.WARNING,
            )
            return True

    async def _run(
        self,
        batch: JobBatch,
        incarnation_uuids: Iterable[UUID],
        call: Awaitable[None],
        *,
        stale_level: int,
    ) -> None:
        """Await the consumer's call and end the batch's jobs by its outcome, logging at `stale_level` the jobs the batch no longer held."""
        try:
            await call
        except Exception as error:
            logger.warning(
                "A call of consumer %r failed in partition %s; each of its jobs "
                "is retried by itself",
                self._consumer_name,
                batch.partition_uuid,
                exc_info=error,
            )
            await _end(batch.fail(incarnation_uuids), level=stale_level)
            raise
        await _end(batch.complete(incarnation_uuids), level=stale_level)


async def _end(end: Awaitable[None], *, level: int) -> None:
    """Await the end of jobs, logging at `level` the jobs the batch no longer held instead of raising."""
    try:
        await end
    except JobClaimStaleError as stale:
        logger.log(level, "%s; the run ended the jobs it held", stale)
