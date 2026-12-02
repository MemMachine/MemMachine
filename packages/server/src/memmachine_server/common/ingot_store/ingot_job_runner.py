"""An ingot job runner: one consumer's jobs, claimed from an ingot store and run by the consumer."""

from memmachine_server.common.metrics_factory import OperationTracker

from .ingot_consumer import IngotConsumer
from .ingot_store import IngotStore


class IngotJobRunner:
    """
    One consumer's jobs in an ingot store, each claimed and run by calling the consumer.

    Each run claims one job, calls the consumer, and ends the claim. A run
    whose consumer call raises fails the claim and raises. A canceled run
    leaves its claim open: its job is claimable again once the claim's
    lease, and then the backoff, have passed. Runners of one consumer may
    run on any number of processes at once; a job's claim keeps other runs
    off it while its lease holds.
    """

    def __init__(
        self,
        ingot_store: IngotStore,
        consumer_name: str,
        consumer: IngotConsumer,
        *,
        lease_seconds: int,
        tracker: OperationTracker,
    ) -> None:
        """Initialize with the store, the name the consumer is registered under, the consumer, the lease each claim holds its job for, and the tracker that times the runs."""
        self._ingot_store = ingot_store
        self._consumer_name = consumer_name
        self._consumer = consumer
        self._lease_seconds = lease_seconds
        self._tracker = tracker

    async def run_add_job(self) -> bool:
        """
        Run the consumer's add job that came due first.

        The run claims the job, calls the consumer's `add` with the ingot's
        record and the claim's renewal, and completes the claim once `add`
        returns.

        Returns:
            bool:
                Whether a job ran: False when none of the consumer's add jobs
                is claimable.
        """
        async with self._tracker("run_add_job"):
            claim = await self._ingot_store.claim_add_job(
                self._consumer_name, lease_seconds=self._lease_seconds
            )
            if claim is None:
                return False

            async def renew() -> bool:
                return await claim.renew(lease_seconds=self._lease_seconds)

            try:
                await self._consumer.add(claim.partition_uuid, claim.record, renew)
            except Exception as error:
                await claim.fail(error)
                raise
            await claim.complete()
            return True

    async def run_delete_job(self) -> bool:
        """
        Run the consumer's delete job that came due first.

        The run claims the job, calls the consumer's `delete` with the
        deleted incarnation, and once `delete` returns, records the job's
        first pass, or completes the job after its second.

        Returns:
            bool:
                Whether a job ran: False when none of the consumer's delete
                jobs is claimable.
        """
        async with self._tracker("run_delete_job"):
            claim = await self._ingot_store.claim_delete_job(
                self._consumer_name, lease_seconds=self._lease_seconds
            )
            if claim is None:
                return False
            try:
                await self._consumer.delete(
                    claim.partition_uuid, claim.incarnation_uuid
                )
            except Exception as error:
                await claim.fail(error)
                raise
            if claim.second_pass:
                await claim.complete()
            else:
                await claim.progress()
            return True
