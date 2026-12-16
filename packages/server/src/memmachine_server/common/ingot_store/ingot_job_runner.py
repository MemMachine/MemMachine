"""An ingot job runner: one consumer's jobs, claimed from an ingot store in batches and run by the consumer."""

import logging
from collections.abc import Awaitable
from uuid import UUID

from memmachine_server.common.metrics_factory import OperationTracker

from .data_types import JobClaimStaleError
from .ingot_consumer import IngotConsumer
from .ingot_store import IngotStore, JobBatch

logger = logging.getLogger(__name__)


class IngotJobRunner:
    """
    One consumer's jobs in an ingot store, claimed in batches of one partition's jobs and run by calling the consumer.

    Each run claims a batch, calls the consumer, and ends the batch's jobs:
    the jobs of a call that returns are completed, or for delete jobs in
    their first pass recorded as progressed, and the jobs of a call that
    raises are failed. A run holds nothing between batches. A canceled run
    leaves its jobs claimed: the store fails them once the lease has passed.
    Ending jobs the batch no longer holds is logged. Runners of one consumer
    may run on any number of processes at once; a batch's claim keeps other
    runs off its partition while its lease holds.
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

    async def run_jobs(self) -> bool:
        """
        Run a batch of the consumer's jobs.

        The run claims the batch, calls the consumer's `delete` with the
        delete jobs and its `add` with the add jobs' records and the batch's
        renewal, then ends the jobs of each call. For a call that returns it
        records the first passes as progressed and completes the second
        passes and the records. For a call that raises it fails the call's
        jobs; the run makes the other call, then raises the first error. An
        add job whose ingot was deleted during the run is no longer held, so
        ending it is logged at info level.

        Returns:
            bool:
                Whether a batch ran: False when none of the consumer's jobs
                is claimable.
        """
        async with self._tracker("run_jobs"):
            batch = await self._ingot_store.claim_jobs(
                self._consumer_name,
                limit=self._batch_size,
                lease_seconds=self._lease_seconds,
            )
            if batch is None:
                return False
            raised: list[Exception] = []
            if batch.delete_jobs:
                try:
                    await self._run_delete_jobs(batch)
                except Exception as error:
                    raised.append(error)
            if batch.records:
                try:
                    await self._run_add_jobs(batch)
                except Exception as error:
                    raised.append(error)
            if raised:
                raise raised[0]
            return True

    async def _run_delete_jobs(self, batch: JobBatch) -> None:
        """Run the batch's delete jobs and end them."""
        try:
            await self._consumer.delete(batch.partition_uuid, batch.delete_jobs)
        except Exception as error:
            self._log_failed_call("delete", batch, len(batch.delete_jobs), error)
            await _end(
                batch.fail(job.incarnation_uuid for job in batch.delete_jobs),
                level=logging.WARNING,
            )
            raise
        await _end(
            batch.progress(
                job.incarnation_uuid for job in batch.delete_jobs if not job.second_pass
            ),
            level=logging.WARNING,
        )
        await _end(
            batch.complete(
                job.incarnation_uuid for job in batch.delete_jobs if job.second_pass
            ),
            level=logging.WARNING,
        )

    async def _run_add_jobs(self, batch: JobBatch) -> None:
        """Run the batch's add jobs and end them."""

        async def renew() -> set[UUID]:
            return await batch.renew(lease_seconds=self._lease_seconds)

        try:
            await self._consumer.add(batch.partition_uuid, batch.records, renew)
        except Exception as error:
            self._log_failed_call("add", batch, len(batch.records), error)
            await _end(
                batch.fail(record.incarnation_uuid for record in batch.records),
                level=logging.INFO,
            )
            raise
        await _end(
            batch.complete(record.incarnation_uuid for record in batch.records),
            level=logging.INFO,
        )

    def _log_failed_call(
        self, kind: str, batch: JobBatch, jobs: int, error: Exception
    ) -> None:
        """Log, with what it raised, a call of the consumer that failed its jobs."""
        logger.warning(
            "Consumer %r failed %d %s jobs in partition %s; each is retried by itself",
            self._consumer_name,
            jobs,
            kind,
            batch.partition_uuid,
            exc_info=error,
        )


async def _end(end: Awaitable[None], *, level: int) -> None:
    """Await the end of jobs, logging at `level` the jobs the claim no longer held instead of raising."""
    try:
        await end
    except JobClaimStaleError as stale:
        logger.log(level, "%s; the run ended the jobs it held", stale)
