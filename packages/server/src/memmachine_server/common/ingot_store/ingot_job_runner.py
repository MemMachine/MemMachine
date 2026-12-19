"""An ingot job runner: one consumer's jobs, claimed from an ingot store and run by the consumer."""

import logging
from collections.abc import Awaitable, Callable, Mapping
from uuid import UUID

from memmachine_server.common.metrics_factory import OperationTracker

from .data_types import JobClaimStaleError, validate_consumer_name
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
    of processes. A run sets no time limit on the consumer's call. A canceled
    run leaves its jobs claimed: the store fails them once the lease has
    passed.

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
        """
        Initialize with the store, the name the consumer is registered under, the consumer, the most jobs a batch takes, the lease each batch holds its jobs for, and the tracker that times the runs.

        Raises:
            ValueError:
                If the consumer name is invalid, or `batch_size` or
                `lease_seconds` is less than 1.
        """
        validate_consumer_name(consumer_name)
        if batch_size < 1:
            raise ValueError(f"Batch size {batch_size} must be at least 1")
        if lease_seconds < 1:
            raise ValueError(f"Lease of {lease_seconds} seconds must be at least 1")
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
            await self._run(
                batch,
                "add",
                batch.attempts,
                self._consumer.add(
                    batch.partition_uuid, batch.records, self._renewal(batch)
                ),
                # A deletion of an ingot during the call deletes its job.
                stale_level=logging.INFO,
            )
            return True

    async def run_delete_jobs(self) -> bool:
        """
        Run a batch of the consumer's delete jobs.

        The consumer's `delete` gets the jobs and the batch's renewal. If it
        raises, the run fails the jobs and raises the error.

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
                "delete",
                {job.incarnation_uuid: job.attempt for job in batch.jobs},
                self._consumer.delete(
                    batch.partition_uuid, batch.jobs, self._renewal(batch)
                ),
                stale_level=logging.WARNING,
            )
            return True

    def _renewal(self, batch: JobBatch) -> Callable[[], Awaitable[set[UUID]]]:
        """A call that renews the batch for the runner's lease."""

        async def renew() -> set[UUID]:
            return await batch.renew(lease_seconds=self._lease_seconds)

        return renew

    async def _run(
        self,
        batch: JobBatch,
        kind: str,
        attempts: Mapping[UUID, int],
        call: Awaitable[None],
        *,
        stale_level: int,
    ) -> None:
        """
        Await the consumer's call for the batch's jobs of the kind, and end them by its outcome.

        `attempts` holds each job's attempt by its incarnation. A failed call
        is logged by what identifies its jobs, never by their ingots'
        content. The jobs the batch no longer held are logged at
        `stale_level`.
        """
        try:
            await call
        except Exception as error:
            if len(attempts) == 1:
                [(incarnation_uuid, attempt)] = attempts.items()
                logger.warning(
                    "Attempt %d of the %s job of incarnation %s failed for "
                    "consumer %r in partition %s; the job is retried by itself",
                    attempt,
                    kind,
                    incarnation_uuid,
                    self._consumer_name,
                    batch.partition_uuid,
                    exc_info=error,
                )
            else:
                logger.warning(
                    "A call for %d %s jobs failed for consumer %r in partition "
                    "%s; each job is retried by itself",
                    len(attempts),
                    kind,
                    self._consumer_name,
                    batch.partition_uuid,
                    exc_info=error,
                )
            await _end(batch.fail(attempts), level=stale_level)
            raise
        await _end(batch.complete(attempts), level=stale_level)


async def _end(end: Awaitable[None], *, level: int) -> None:
    """Await the end of jobs, logging at `level` the jobs the batch no longer held instead of raising."""
    try:
        await end
    except JobClaimStaleError as stale:
        logger.log(level, "%s; the run ended the jobs it held", stale)
