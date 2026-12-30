"""
Abstract base classes for a partition registry, its reservations, creation claims, registrations, and tombstone claims.

A partition registry is the catalog of one partition namespace. A partition
has a name, free for a later partition once the partition is deleted, and a
UUID, which the registry mints for it alone. The registry records each
partition's name, its UUID, and whether it is pending or live. Its calls are
arbitrated across every process sharing it: a registration mints a UUID no
registered or queued partition carries, a deletion makes the partition
unreachable when it returns, and a claim holds a pending partition's creation
job, or a deleted partition's tombstone, under a lease.

Registering a name makes a pending partition, which is a creation job until it
is confirmed or deleted. A creation claim holds the job for one attempt, whose
holder ends it with `confirm` or `fail`.

A reservation holds a new partition's name until the reservation is
confirmed or canceled. Resolving a name or a UUID returns a `Registration`,
whose `require_current` checks that the partition is still registered. A
tombstone claim holds a deleted partition's tombstone until its holder ends it
with `complete`, `progress`, or `fail`. Each acts on one partition alone.
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from uuid import UUID

from .data_types import (
    ListedPartition,
    PartitionAlreadyConfirmedError,
    PartitionDeletedError,
    validate_partition_name,
)

logger = logging.getLogger(__name__)

# The tasks canceling reservations, each held until done so the garbage
# collector cannot drop a task whose caller stopped awaiting it.
_reservation_cancellations: set[asyncio.Task[None]] = set()


@dataclass(frozen=True)
class Reservation(ABC):
    """
    A pending partition's hold on its name.

    The partition is pending until the reservation is confirmed. `confirm`
    and `cancel` act only on a pending partition. A cancel may follow a
    confirmation that raised after it committed, and may race a deletion.
    """

    partition_name: str
    partition_uuid: UUID

    @abstractmethod
    async def confirm(self) -> None:
        """
        Confirm this reservation, marking the pending partition live.

        A concurrent deletion of the partition either follows the
        confirmation or makes this call raise.

        Raises:
            PartitionAlreadyConfirmedError:
                If the reservation was confirmed already.
            PartitionDeletedError:
                If the partition was deleted.
        """
        raise NotImplementedError

    async def cancel(self) -> None:
        """
        Cancel this reservation, unregistering its pending partition and queuing the partition's UUID for purge.

        The partition is unreachable when this returns. A partition reserved
        since under the same name is another partition and stays.

        The cancellation runs to completion in a shielded task of its own,
        even if the caller is canceled, and the task logs any failure other
        than PartitionAlreadyConfirmedError and PartitionDeletedError, since a
        canceled caller stops awaiting it.

        Raises:
            PartitionAlreadyConfirmedError:
                If the reservation was confirmed. The live partition stays
                registered.
            PartitionDeletedError:
                If the partition was canceled already or deleted.
            Exception:
                Whatever else `_cancel` raised. A partition whose cancellation
                committed nothing stays pending until it is deleted.
        """
        cancellation = asyncio.create_task(self._cancel())
        _reservation_cancellations.add(cancellation)

        def finish(task: asyncio.Task[None]) -> None:
            _reservation_cancellations.discard(task)
            if task.cancelled():
                return
            error = task.exception()
            if error is not None and not isinstance(
                error, (PartitionAlreadyConfirmedError, PartitionDeletedError)
            ):
                logger.error(
                    "Could not cancel the reservation of partition %r; it stays "
                    "pending until deleted",
                    self.partition_name,
                    exc_info=error,
                )

        cancellation.add_done_callback(finish)
        await asyncio.shield(cancellation)

    @abstractmethod
    async def _cancel(self) -> None:
        """
        Unregister this reservation's partition while it is pending, and queue its UUID for purge, atomically.

        Called by `cancel`, in a task of its own. Conditional on the
        partition being pending under this reservation's UUID, so a confirmed
        partition, or one reserved since under the same name, stays. A call
        that fails for a reason not listed below either committed both writes
        or neither.

        Raises:
            PartitionAlreadyConfirmedError:
                If the reservation's partition is live.
            PartitionDeletedError:
                If no partition holds the reservation's UUID.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class CreationClaim(ABC):
    """
    A creation round's claim on a pending partition's creation job, held under a lease.

    Each claim is one attempt to create the partition in every store. Its
    holder ends it with `confirm` once every store has created the partition,
    or with `fail` and the error if the attempt raised. A claim never ended
    keeps its attempt, and the job is claimable again once the claim's lease,
    and then the backoff, have passed. So an attempt that outlasts its lease can
    run beside a later one on the same partition.

    Attributes:
        partition_name (str):
            The name the partition is registered under.
        partition_uuid (UUID):
            The partition's UUID.
        lease_seconds (int):
            How long the claim holds the job. An attempt should end within it.
    """

    partition_name: str
    partition_uuid: UUID
    lease_seconds: int

    @abstractmethod
    async def confirm(self) -> None:
        """
        Mark the partition live, now that every store has created it.

        Succeeds under a claim whose lease has passed, and if another attempt
        confirmed the partition already.

        Raises:
            PartitionDeletedError:
                If the partition was deleted.
        """
        raise NotImplementedError

    @abstractmethod
    async def fail(self, error: Exception) -> None:
        """
        Record that the attempt raised.

        The job is claimable again after a backoff that grows with each
        attempt, up to the registry's maximum backoff. Changes nothing if the
        partition is no longer pending or a later attempt has begun. An
        implementation may note the attempt on the error.

        Args:
            error (Exception):
                What the attempt raised.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class Registration(ABC):
    """
    A live partition's registration.

    Its fields are fixed as the partition was resolved; `require_current`
    checks that the partition is still registered.
    """

    partition_name: str
    partition_uuid: UUID

    @abstractmethod
    async def require_current(self) -> None:
        """
        Raise if this partition was deleted.

        Raises:
            PartitionDeletedError:
                If the partition was deleted, whether or not another was
                registered under the name since.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class TombstoneClaim(ABC):
    """
    A purge round's claim on a deleted partition's tombstone, held under a lease.

    The tombstone is due: the retention has passed since the partition's
    deletion. Its holder ends it with `complete` when the partition's purge is
    finished in every store, `progress` when it is not yet finished, or `fail`
    with a raised round's error. An end takes effect only while the claim is the
    latest on its tombstone and has not ended; any other end changes nothing.
    Each claim counts an attempt without progress on the tombstone. A claim
    never ended keeps its attempt, and its tombstone is claimable again once
    the claim's lease, and then the backoff, have passed, so a tombstone may
    be claimed again while an earlier round on it runs.
    """

    partition_uuid: UUID

    @abstractmethod
    async def complete(self) -> None:
        """
        Record that the partition's purge is finished in every store.

        The registry deletes the tombstone, freeing the partition's UUID.

        Raises:
            TombstoneClaimStaleError:
                If the claim is not the tombstone's latest, unended claim.
        """
        raise NotImplementedError

    @abstractmethod
    async def progress(self) -> None:
        """
        Record that the round ended without error and the partition's purge is not yet finished in every store.

        The tombstone stays due and is claimable at once, with its attempts
        without progress reset.

        Raises:
            TombstoneClaimStaleError:
                If the claim is not the tombstone's latest, unended claim.
        """
        raise NotImplementedError

    @abstractmethod
    async def fail(self, error: Exception) -> None:
        """
        Record that the round raised.

        The tombstone is claimable again after a backoff that grows with each
        attempt without progress, up to the registry's maximum backoff. An
        implementation may note the round's attempt on the error.

        Args:
            error (Exception):
                What the round raised.

        Raises:
            TombstoneClaimStaleError:
                If the claim is not the tombstone's latest, unended claim.
        """
        raise NotImplementedError


class PartitionRegistry(ABC):
    """
    The partition registry of one partition namespace.

    A deleted partition's UUID waits on a queue as a tombstone, which comes
    due once the registry's retention has passed since the deletion. The
    registry deletes the tombstone, freeing its UUID, once a purge round
    finishes the partition's purge in every store.
    """

    @abstractmethod
    async def prepare(self) -> None:
        """
        Create the registry's durable resources, starting from none.

        The caller runs it before `startup`, while no other process uses the
        registry. Run again on what it created, it changes nothing. One call
        serves every registry object over the same resources.
        """
        raise NotImplementedError

    @abstractmethod
    async def startup(self) -> None:
        """Start the registry on the durable resources `prepare` created."""
        raise NotImplementedError

    async def register(self, partition_name: str) -> UUID:
        """
        Register a new pending partition under a name, as a creation job that is claimable at once.

        The partition becomes live once a creation round has created it in
        every store.

        Args:
            partition_name (str): The name of the partition.

        Returns:
            UUID: The new partition's UUID.

        Raises:
            ValueError:
                If the partition name is invalid.
            PartitionAlreadyExistsError:
                If the name is taken, by a live or a pending partition.
            PartitionCreateAttemptsExhaustedError:
                If the registry gave up after repeated attempts to register
                the free name failed.
        """
        validate_partition_name(partition_name)
        return await self._register(partition_name)

    @abstractmethod
    async def _register(self, partition_name: str) -> UUID:
        """
        Register a new pending partition under a name, as a creation job that is claimable at once.

        Called by `register` with a valid name, concurrently with any other
        call on any process. The partition and its job are written atomically.
        The partition name is arbitrated across processes, and the UUID is one
        no registered or queued partition carries.

        Args:
            partition_name (str): The name of the partition.

        Returns:
            UUID: The new partition's UUID.

        Raises:
            PartitionAlreadyExistsError:
                If the partition name is taken, by a live or a pending
                partition.
            PartitionCreateAttemptsExhaustedError:
                If the registry gave up after repeated attempts to register
                the free partition name failed.
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_creation(self) -> CreationClaim | None:
        """
        Claim the namespace's creation job that came due first.

        A pending partition's job is due once it is registered, once its latest
        claim's lease and then the backoff have passed, or once the backoff
        after a failed attempt has passed. A partition pending under a
        `Reservation` has no job. Safe to call from several processes at once.

        Returns:
            CreationClaim | None:
                The claim, or None when no job is due.
        """
        raise NotImplementedError

    async def reserve(self, partition_name: str) -> Reservation:
        """
        Reserve a partition name for a new pending partition under a freshly minted UUID.

        Args:
            partition_name (str): The name of the partition.

        Returns:
            Reservation: The new partition's reservation.

        Raises:
            ValueError:
                If the partition name is invalid.
            PartitionAlreadyExistsError:
                If the name is taken, by a live or a pending partition.
            PartitionCreateAttemptsExhaustedError:
                If the registry gave up after repeated attempts to reserve
                the free name failed.
        """
        validate_partition_name(partition_name)
        return await self._reserve(partition_name)

    @abstractmethod
    async def _reserve(self, partition_name: str) -> Reservation:
        """
        Reserve a partition name for a new pending partition under a freshly minted UUID.

        Called by `reserve` with a valid name, concurrently with any other
        call on any process. The partition name is arbitrated across
        processes, and the UUID is one no registered or queued partition
        carries.

        Args:
            partition_name (str): The name of the partition.

        Returns:
            Reservation: The new partition's reservation.

        Raises:
            PartitionAlreadyExistsError:
                If the partition name is taken, by a live or a pending
                partition.
            PartitionCreateAttemptsExhaustedError:
                If the registry gave up after repeated attempts to reserve
                the free partition name failed.
        """
        raise NotImplementedError

    async def resolve(self, partition_name: str) -> Registration | None:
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
        validate_partition_name(partition_name)
        partition_uuid = await self._resolve(partition_name)
        if partition_uuid is None:
            return None
        return self._registration(partition_name, partition_uuid)

    @abstractmethod
    async def _resolve(self, partition_name: str) -> UUID | None:
        """
        Resolve a partition name to the UUID of the live partition registered under it, or None when no partition holds the name.

        Called by `resolve` with a valid name, concurrently with any other
        call on any process.

        Args:
            partition_name (str): The name of the partition.

        Returns:
            UUID | None:
                The live partition's UUID, or None when no partition holds
                the name.

        Raises:
            PartitionPendingError:
                If the partition registered under the name is pending.
        """
        raise NotImplementedError

    async def resolve_uuid(self, partition_uuid: UUID) -> Registration | None:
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
        partition_name = await self._resolve_uuid(partition_uuid)
        if partition_name is None:
            return None
        return self._registration(partition_name, partition_uuid)

    @abstractmethod
    async def _resolve_uuid(self, partition_uuid: UUID) -> str | None:
        """
        Resolve a partition UUID to the name of the live partition with that UUID, or None when no partition of the namespace has it.

        Called by `resolve_uuid`, concurrently with any other call on any
        process.

        Args:
            partition_uuid (UUID): The partition's UUID.

        Returns:
            str | None:
                The live partition's name, or None when no partition of the
                namespace has the UUID.

        Raises:
            PartitionPendingError:
                If the partition with the UUID is pending.
        """
        raise NotImplementedError

    @abstractmethod
    def _registration(self, partition_name: str, partition_uuid: UUID) -> Registration:
        """
        Build the registration of a live partition.

        Args:
            partition_name (str): The name the partition is registered under.
            partition_uuid (UUID): The partition's UUID.

        Returns:
            Registration: The partition's registration.
        """
        raise NotImplementedError

    async def list_partitions(
        self,
        *,
        limit: int,
        prefix: str = "",
        after: str | None = None,
    ) -> list[ListedPartition]:
        """
        List the registered partitions, pending and live, whose names start with a prefix.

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
        # Any non-empty string that a partition name starts with is itself a
        # valid partition name, so this rejects only a prefix that no name
        # can start with.
        if prefix:
            validate_partition_name(prefix)
        if after is not None:
            validate_partition_name(after)
        if limit < 0:
            raise ValueError(f"Limit {limit} must not be negative")
        if limit == 0:
            return []
        return await self._list_partitions(prefix, after, limit)

    @abstractmethod
    async def _list_partitions(
        self, prefix: str, after: str | None, limit: int
    ) -> list[ListedPartition]:
        """
        List the registered partitions, pending and live, whose names start with a prefix.

        Called by `list_partitions` with validated arguments: a prefix that
        is empty or a valid partition name, an `after` that is None or a
        valid partition name, and a limit of at least 1. It is called
        concurrently with any other call on any process. The partitions
        returned are those registered at a single point in time, which
        reflects every reservation, confirmation, and deletion committed
        before the call. Names are compared and sorted by their UTF-8 bytes.
        It only reads, so a call that raises changes nothing.

        Args:
            prefix (str):
                Only partitions whose names start with this string are
                returned.
            after (str | None):
                Only partitions whose names sort after this name are
                returned. If None, the result begins with the first
                partition that has the prefix.
            limit (int):
                Maximum number of partitions to return.

        Returns:
            list[ListedPartition]:
                The matching partitions, in ascending order of their names'
                UTF-8 bytes. If more than `limit` match, the first `limit`
                in that order are returned.
        """
        raise NotImplementedError

    async def unregister(self, partition_name: str) -> None:
        """
        Delete the partition registered under a name, pending or live, and queue its UUID for purge.

        The partition is unreachable when this returns: confirming its
        reservation and calling its registrations' `require_current` raise
        PartitionDeletedError. Idempotent.

        Args:
            partition_name (str): The name of the partition.

        Raises:
            ValueError:
                If the partition name is invalid.
        """
        validate_partition_name(partition_name)
        await self._unregister(partition_name)

    @abstractmethod
    async def _unregister(self, partition_name: str) -> None:
        """
        Unregister the partition under a name, pending or live, and queue its UUID for purge, atomically.

        Called by `unregister` with a valid name, concurrently with any other
        call on any process. The tombstone comes due once the retention has
        passed since the deletion. Idempotent: racing deletions of one
        partition queue one tombstone, and a name no partition holds is left
        as it is. A call that raises either committed both writes or neither.

        Args:
            partition_name (str): The name of the partition.
        """
        raise NotImplementedError

    async def unregister_uuid(self, partition_uuid: UUID) -> None:
        """
        Delete the partition of the namespace with a UUID, pending or live, and queue its UUID for purge.

        The partition is unreachable when this returns: confirming its
        reservation and calling its registrations' `require_current` raise
        PartitionDeletedError. A UUID that no partition of the namespace has
        deletes nothing. Idempotent.

        Args:
            partition_uuid (UUID): The partition's UUID.
        """
        await self._unregister_uuid(partition_uuid)

    @abstractmethod
    async def _unregister_uuid(self, partition_uuid: UUID) -> None:
        """
        Unregister the partition of the namespace with a UUID, pending or live, and queue its UUID for purge, atomically.

        Called by `unregister_uuid`, concurrently with any other call on any
        process. The tombstone comes due once the retention has passed since
        the deletion. Idempotent: racing deletions of one partition queue one
        tombstone, and a UUID no partition of the namespace has is left as it
        is. A call that raises either committed both writes or neither.

        Args:
            partition_uuid (UUID): The partition's UUID.
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_tombstone(self) -> TombstoneClaim | None:
        """
        Claim the claimable tombstone that came due first.

        A tombstone is due once the retention has passed since its partition's
        deletion. A due tombstone is claimable when it has never been claimed,
        once its latest claim's lease and then the backoff have passed, once
        the backoff after a round that raised has passed, or at once after a
        claim records progress. Safe to call from several processes at once.

        Returns:
            TombstoneClaim | None:
                The claim, or None when no tombstone is claimable.
        """
        raise NotImplementedError
