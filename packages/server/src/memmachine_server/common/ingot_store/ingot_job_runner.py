"""An ingot job runner: one consumer's jobs, claimed from an ingot store in batches and run by the consumer."""

import logging
from collections.abc import Awaitable, Mapping
from uuid import UUID

from memmachine_server.common.metrics_factory import OperationTracker

from .data_types import JobClaimStaleError
from .ingot_consumer import IngotConsumer
from .ingot_store import IngotStore

logger = logging.getLogger(__name__)


class IngotJobRunner:
    """
    One consumer's jobs in an ingot store, claimed in batches of one partition's jobs and run by calling the consumer.

    Each run claims a batch, calls the consumer, and ends each job of the
    batch: the jobs the consumer ran are completed, or for delete jobs in
    their first pass recorded as progressed, and the others failed with what
    the consumer reported. A consumer call that raises fails every job of the
    batch and raises. Ending jobs the batch no longer holds is logged. A
    canceled run leaves its jobs claimed: they are claimable again once the
    lease, and then the backoff, have passed. Runners of one consumer may run
    on any number of processes at once; a batch's claim keeps other runs off
    its jobs while its lease holds.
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

        The run claims the batch, calls the consumer's `add` with the
        records and the batch's renewal, completes the jobs the consumer
        processed, and fails the others. A job whose ingot was deleted during
        the run is no longer held, so ending it is logged at info level.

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

            try:
                failures = await self._consumer.add(
                    batch.partition_uuid, batch.records, renew
                )
            except Exception as error:
                await _end(
                    batch.fail({r.incarnation_uuid: error for r in batch.records}),
                    level=logging.INFO,
                )
                raise
            await _end(
                batch.complete(
                    record.incarnation_uuid
                    for record in batch.records
                    if record.incarnation_uuid not in failures
                ),
                level=logging.INFO,
            )
            if failures:
                _log_failures(
                    "add", self._consumer_name, batch.partition_uuid, failures
                )
                await _end(batch.fail(failures), level=logging.INFO)
            return True

    async def run_delete_jobs(self) -> bool:
        """
        Run a batch of the consumer's delete jobs.

        The run claims the batch, calls the consumer's `delete` with the
        jobs, records the first passes the consumer ran as progressed,
        completes the second passes it ran, and fails the others.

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
            try:
                failures = await self._consumer.delete(batch.partition_uuid, batch.jobs)
            except Exception as error:
                await _end(
                    batch.fail({job.incarnation_uuid: error for job in batch.jobs}),
                    level=logging.WARNING,
                )
                raise
            ran = [job for job in batch.jobs if job.incarnation_uuid not in failures]
            await _end(
                batch.progress(
                    job.incarnation_uuid for job in ran if not job.second_pass
                ),
                level=logging.WARNING,
            )
            await _end(
                batch.complete(job.incarnation_uuid for job in ran if job.second_pass),
                level=logging.WARNING,
            )
            if failures:
                _log_failures(
                    "delete", self._consumer_name, batch.partition_uuid, failures
                )
                await _end(batch.fail(failures), level=logging.WARNING)
            return True


async def _end(end: Awaitable[None], *, level: int) -> None:
    """Await the end of jobs, logging at `level` the jobs the claim no longer held instead of raising."""
    try:
        await end
    except JobClaimStaleError as stale:
        logger.log(level, "%s; the run ended the jobs it held", stale)


def _log_failures(
    kind: str,
    consumer_name: str,
    partition_uuid: UUID,
    failures: Mapping[UUID, Exception],
) -> None:
    """Log the jobs of a batch that the consumer could not run, with the first one's error."""
    logger.warning(
        "Consumer %r could not run %d %s jobs in partition %s",
        consumer_name,
        len(failures),
        kind,
        partition_uuid,
        exc_info=next(iter(failures.values())),
    )
