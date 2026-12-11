"""An ingot job runner: one consumer's jobs, claimed from an ingot store in batches and run by the consumer."""

import logging
from collections.abc import Awaitable, Mapping
from uuid import UUID

from memmachine_server.common.metrics_factory import OperationTracker

from .data_types import JobClaimStaleError
from .ingot_consumer import IngotConsumer
from .ingot_store import IngotStore, JobBatch

logger = logging.getLogger(__name__)


class IngotJobRunner:
    """
    One consumer's jobs in an ingot store, claimed in batches of one partition's jobs and run by calling the consumer.

    Each run claims a batch of both kinds of job, calls the consumer, and
    ends each job of the batch: the jobs the consumer ran are completed, or
    for delete jobs in their first pass recorded as progressed, and the
    others failed with what the consumer reported. A consumer call that
    raises fails that call's jobs, and the run raises. Ending jobs the batch no longer holds is logged. A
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

    async def run_jobs(self) -> bool:
        """
        Run a batch of the consumer's jobs.

        The run claims the batch, calls the consumer's `delete` with the
        delete jobs and its `add` with the add jobs' records and the batch's
        renewal, then ends each job. It records the first passes the consumer
        ran as progressed, completes the second passes and the records it
        processed, and fails the others. A consumer call that raises fails
        that call's jobs; the run makes the other call, then raises the first
        error. An add job whose ingot was deleted during the run is no longer
        held, so ending it is logged at info level.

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
            failures = await self._consumer.delete(
                batch.partition_uuid, batch.delete_jobs
            )
        except Exception as error:
            await _end(
                batch.fail({job.incarnation_uuid: error for job in batch.delete_jobs}),
                level=logging.WARNING,
            )
            raise
        ran = [job for job in batch.delete_jobs if job.incarnation_uuid not in failures]
        await _end(
            batch.progress(job.incarnation_uuid for job in ran if not job.second_pass),
            level=logging.WARNING,
        )
        await _end(
            batch.complete(job.incarnation_uuid for job in ran if job.second_pass),
            level=logging.WARNING,
        )
        if failures:
            _log_failures("delete", self._consumer_name, batch.partition_uuid, failures)
            await _end(batch.fail(failures), level=logging.WARNING)

    async def _run_add_jobs(self, batch: JobBatch) -> None:
        """Run the batch's add jobs and end them."""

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
            _log_failures("add", self._consumer_name, batch.partition_uuid, failures)
            await _end(batch.fail(failures), level=logging.INFO)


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
