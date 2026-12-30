"""A partition manager: one partition namespace's partitions, created and purged across every store that holds them."""

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Iterable, Sequence
from uuid import UUID

from memmachine_server.common.metrics_factory import OperationTracker

from .data_types import ListedPartition, TombstoneClaimStaleError
from .partition_registry import PartitionRegistry, Registration
from .partitioned_store import PartitionedStore

logger = logging.getLogger(__name__)


class PartitionManager:
    """
    The partitions of one partition namespace, in every store that holds them.

    The registry registers the namespace's partitions under the names their
    owner chooses and mints their UUIDs, and every store holds a partition's
    records under its UUID. Each step of a partition's lifecycle runs on every
    store at once, and the manager waits for every store, so the stores that
    succeed keep their progress while another is down. The manager logs each
    error and raises the error of the failing store it was given first.

    Every partition manager of a namespace, in any process, must be given the
    same stores, since any of the managers may run the namespace's purge
    rounds, and a round purges only the stores its manager was given.
    Processes that share partitions must use the same namespace, since the
    same name in two namespaces is two separate partitions.
    """

    def __init__(
        self,
        partition_registry: PartitionRegistry,
        partitioned_stores: Iterable[PartitionedStore],
        *,
        tracker: OperationTracker,
    ) -> None:
        """Initialize with the registry of the namespace, the stores that hold its partitions, and the tracker that times its operations."""
        self._partition_registry = partition_registry
        self._partitioned_stores = tuple(partitioned_stores)
        self._tracker = tracker

    async def register_partition(self, partition_name: str) -> Registration:
        """
        Register a partition under a name, live at once, calling no store.

        The partition has storage in no store yet. `create_partition_storage`
        creates it in a store before the store is first written to.

        Args:
            partition_name (str): The name of the partition.

        Returns:
            Registration: The new partition's registration.

        Raises:
            ValueError:
                If the partition name is invalid.
            PartitionAlreadyExistsError:
                If the name is taken, by a live or a pending partition.
            PartitionCreateAttemptsExhaustedError:
                If the registry gave up after repeated attempts to register
                the free name failed.
        """
        async with self._tracker("register_partition"):
            return await self._partition_registry.register(partition_name)

    async def create_partition_storage(
        self, partition_uuid: UUID, partitioned_stores: Iterable[PartitionedStore]
    ) -> Registration | None:
        """
        Create what is missing of a live partition's storage in some of the manager's stores.

        Called before the stores are written to for the partition, however
        often. A partition that is deleted while this runs may get storage all
        the same, which its purge rounds reclaim.

        Args:
            partition_uuid (UUID):
                The partition's UUID.
            partitioned_stores (Iterable[PartitionedStore]):
                The stores about to be written to, each one of the manager's.

        Returns:
            Registration | None:
                The partition's registration, once every given store has its
                storage, or None, with nothing created, when no partition of
                the namespace has the UUID, so the partition was deleted.

        Raises:
            ValueError:
                If a store is not one of the manager's, whose purge rounds
                would never reach it.
            PartitionPendingError:
                If the partition with the UUID is pending.
            Exception:
                Whatever a store raised while creating the storage.
        """
        stores = tuple(partitioned_stores)
        for store in stores:
            if not any(store is own_store for own_store in self._partitioned_stores):
                raise ValueError(
                    f"{type(store).__name__} is not one of the partition manager's stores"
                )
        async with self._tracker("create_partition_storage"):
            registration = await self._partition_registry.resolve_uuid(partition_uuid)
            if registration is not None:
                await _create_in_stores(partition_uuid, stores)
            return registration

    async def create_partition(self, partition_name: str) -> None:
        """
        Create a partition under a name: reserve the name, create the partition in every store, and confirm the reservation.

        The partition is pending, holding its name, until its reservation is
        confirmed. A creation that raises or is canceled cancels its
        reservation, freeing the name, and the partition's purge rounds
        reclaim whatever the stores created; a confirmation that committed
        before its failure or cancellation was observed stands. A partition
        whose reservation cannot be canceled stays pending until it is
        deleted.

        Args:
            partition_name (str): The name of the partition.

        Raises:
            ValueError:
                If the partition name is invalid.
            PartitionAlreadyExistsError:
                If the name is taken, by a live or a pending partition.
            PartitionCreateAttemptsExhaustedError:
                If the registry gave up after repeated attempts to reserve
                the free name failed.
            PartitionDeletedError:
                If the partition was deleted while the stores created it.
            Exception:
                Whatever a store raised while creating the partition.
        """
        async with self._tracker("create_partition"):
            reservation = await self._partition_registry.reserve(partition_name)
            try:
                await _create_in_stores(
                    reservation.partition_uuid, self._partitioned_stores
                )
                await reservation.confirm()
            except BaseException:
                # The cancel logs an unexpected failure; the creation's error is
                # raised.
                with contextlib.suppress(Exception):
                    await reservation.cancel()
                raise

    async def resolve_partition(self, partition_name: str) -> Registration | None:
        """
        Resolve a partition name to the live partition registered under it.

        Args:
            partition_name (str): The name of the partition.

        Returns:
            Registration | None:
                The live partition's registration, or None when no partition
                holds the name.

        Raises:
            ValueError:
                If the partition name is invalid.
            PartitionPendingError:
                If the partition registered under the name is pending.
        """
        async with self._tracker("resolve_partition"):
            return await self._partition_registry.resolve(partition_name)

    async def resolve_partition_uuid(self, partition_uuid: UUID) -> Registration | None:
        """
        Resolve a partition UUID to the live partition with that UUID.

        Args:
            partition_uuid (UUID): The partition's UUID.

        Returns:
            Registration | None:
                The live partition's registration, or None when no partition
                of the namespace has the UUID.

        Raises:
            PartitionPendingError:
                If the partition with the UUID is pending.
        """
        async with self._tracker("resolve_partition_uuid"):
            return await self._partition_registry.resolve_uuid(partition_uuid)

    async def list_partitions(
        self,
        *,
        limit: int,
        prefix: str = "",
        after: str | None = None,
    ) -> list[ListedPartition]:
        """
        List the namespace's partitions, pending and live, whose names start with a prefix.

        The partitions returned are those registered at a single point in
        time during the call, each with its `live` as of that time.

        Args:
            limit (int):
                Maximum number of partitions to return.
            prefix (str):
                Only partitions whose names start with this string are
                returned (default: "").
            after (str | None):
                Only partitions whose names sort after this name are
                returned. Any valid partition name is accepted, registered
                or not. If None, the result begins with the first partition
                that has the prefix (default: None).

        Returns:
            list[ListedPartition]:
                The matching partitions, in ascending order of their names'
                UTF-8 bytes. If more than `limit` match, the first `limit`
                in that order are returned.

        Raises:
            ValueError:
                If `prefix` is not empty and is not a valid partition name,
                if `after` is not a valid partition name, or if `limit` is
                negative.
        """
        async with self._tracker("list_partitions"):
            return await self._partition_registry.list_partitions(
                prefix=prefix, after=after, limit=limit
            )

    async def delete_partition(self, partition_name: str) -> None:
        """
        Delete the partition registered under a name, pending or live.

        The partition is unreachable when this returns, and purge rounds
        reclaim its records from every store once the retention has passed.
        Idempotent.

        Args:
            partition_name (str): The name of the partition.

        Raises:
            ValueError:
                If the partition name is invalid.
        """
        async with self._tracker("delete_partition"):
            await self._partition_registry.unregister(partition_name)

    async def delete_partition_uuid(self, partition_uuid: UUID) -> None:
        """
        Delete the partition of the namespace with a UUID, pending or live.

        The partition is unreachable when this returns, and purge rounds
        reclaim its records from every store once the retention has passed.
        A UUID that no partition of the namespace has deletes nothing.
        Idempotent.

        Args:
            partition_uuid (UUID): The partition's UUID.
        """
        async with self._tracker("delete_partition_uuid"):
            await self._partition_registry.unregister_uuid(partition_uuid)

    async def run_purge_round(self) -> bool:
        """
        Run one purge round on the claimable tombstone that came due first.

        The round claims the tombstone, purges the deleted partition from every
        store and, once its purge is finished in every store, drops it from
        every store, then records on the claim whether the purge is finished or
        needs another round. A round that raises fails the claim and raises. An end of a
        claim that has gone stale is logged, since a later claim decides the
        tombstone. A canceled round leaves its claim open: its tombstone is
        claimable again once the claim's lease, and then the backoff, have
        passed.

        Returns:
            bool:
                Whether a round ran: False when no tombstone is claimable.
        """
        async with self._tracker("run_purge_round"):
            claim = await self._partition_registry.claim_tombstone()
            if claim is None:
                return False
            try:
                found_records = await self._purge_partition(claim.partition_uuid)
            except Exception as error:
                await _end_claim(claim.fail(error))
                raise
            await _end_claim(claim.progress() if found_records else claim.complete())
            return True

    async def _purge_partition(self, partition_uuid: UUID) -> bool:
        """Purge a deleted partition from every store and, once its purge is finished in every store, drop it from every store; return whether the purge needs another round."""
        found = await _on_every_store(
            "purge",
            partition_uuid,
            [
                partitioned_store.purge_partition(partition_uuid)
                for partitioned_store in self._partitioned_stores
            ],
        )
        if any(found):
            return True
        await _on_every_store(
            "drop",
            partition_uuid,
            [
                partitioned_store.drop_partition(partition_uuid)
                for partitioned_store in self._partitioned_stores
            ],
        )
        return False


async def _create_in_stores(
    partition_uuid: UUID, partitioned_stores: Iterable[PartitionedStore]
) -> None:
    """Create a partition's storage in every given store at once."""
    await _on_every_store(
        "create",
        partition_uuid,
        [
            partitioned_store.create_partition(partition_uuid)
            for partitioned_store in partitioned_stores
        ],
    )


async def _end_claim(end: Awaitable[None]) -> None:
    """Await the end of a tombstone claim, logging the end of a stale claim instead of raising."""
    try:
        await end
    except TombstoneClaimStaleError as stale:
        logger.warning("%s; the purge round ended no claim", stale)


async def _on_every_store[T](
    step: str, partition_uuid: UUID, calls: Sequence[Awaitable[T]]
) -> list[T]:
    """Run one step of a partition's lifecycle on every store at once; once every store has finished, log each error and raise the first in the order of the calls."""
    values: list[T] = []
    errors: list[BaseException] = []
    for result in await asyncio.gather(*calls, return_exceptions=True):
        if isinstance(result, BaseException):
            errors.append(result)
        else:
            values.append(result)
    for error in errors:
        logger.error(
            "A store failed to %s partition %s",
            step,
            partition_uuid,
            exc_info=error,
        )
    if errors:
        raise errors[0]
    return values
