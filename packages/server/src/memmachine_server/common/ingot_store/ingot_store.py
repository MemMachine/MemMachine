"""
Abstract base classes for an ingot store, its partitions, and its job claims.

An ingot store accepts ingots and delivers each one to every registered
consumer. An add accepts or refuses its ingots in one transaction, on the
ingots alone, and writes one add job for each ingot and each registered
consumer. A deletion deletes its ingots in one transaction, so reads stop
returning them when it commits, and writes one delete job for each deleted
incarnation and each registered consumer. Each consumer claims its own jobs
under leases: an add job hands it an ingot's record, and a delete job an
incarnation whose data it removes, once right after the deletion and once
more after the store's second-pass delay.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from uuid import UUID

from memmachine_server.common.partition_registry import PartitionedStore

from .data_types import Ingot, IngotRecord


@dataclass(frozen=True)
class AddJobClaim(ABC):
    """
    A consumer's claim on its add job for one ingot, held under a lease.

    The consumer processes the ingot's record, renewing the claim right
    before each of its writes, and the claim's holder then ends it with
    `complete`, or with `fail` and what the processing raised. A renewal or
    an end takes effect only while the claim is the latest on its job; any
    other changes nothing. Each claim counts an attempt on the job. A claim
    never ended keeps its attempt, and its job is claimable again once the
    claim's lease, and then the backoff, have passed.

    Attributes:
        partition_uuid (UUID):
            The UUID of the partition holding the ingot.
        record (IngotRecord):
            The ingot's record.
        attempt (int):
            The claim's attempt number on the job, from 1: one more than the
            claims on it before, each of which failed or was abandoned.
    """

    partition_uuid: UUID
    record: IngotRecord
    attempt: int

    @abstractmethod
    async def renew(self, *, lease_seconds: int) -> bool:
        """
        Hold the job for `lease_seconds` more, if the claim still holds.

        The claim holds while it is the latest on its job and the job exists.
        A deletion of the ingot deletes the job, so the deletion either takes
        effect after a renewal that returned True, or makes the renewal
        return False.

        Args:
            lease_seconds (int):
                Seconds from now the claim holds its job.

        Returns:
            bool:
                Whether the claim held and was renewed.
        """
        raise NotImplementedError

    @abstractmethod
    async def complete(self) -> None:
        """
        Delete the job, once the consumer has processed the record, if the claim is the latest on its job.

        A claim that outlasted its lease and was taken over deletes nothing,
        and the claim that took over processes the record again.
        """
        raise NotImplementedError

    @abstractmethod
    async def fail(self, error: Exception) -> None:
        """
        End a claim whose processing raised, if the claim is the latest on its job.

        The job is claimable again after a backoff that grows with each
        attempt. After the store's maximum of attempts, it is no longer
        claimed, and the store reports it. An implementation may note the
        claim's attempt on the error.

        Args:
            error (Exception):
                What the processing raised.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class DeleteJobClaim(ABC):
    """
    A consumer's claim on its delete job for one deleted incarnation, due for its first or second pass, held under a lease.

    The consumer removes what it keeps for the incarnation, and the claim's
    holder then ends the claim with `progress` after a first pass, with
    `complete` after a second, or with `fail` and what the removal raised.
    An end takes effect only while the claim is the latest on its job and
    has not ended; any other end changes nothing. Each claim counts an
    attempt on the job since its last pass. A claim never ended keeps its
    attempt, and its job is claimable again once the claim's lease, and then
    the backoff, have passed.

    Attributes:
        partition_uuid (UUID):
            The UUID of the partition that held the ingot.
        ingot_uuid (UUID):
            The UUID the deleted ingot was addressed by.
        incarnation_uuid (UUID):
            The deleted incarnation.
        second_pass (bool):
            Whether the claim is for the job's second pass; it is for its
            first otherwise.
        attempt (int):
            The claim's attempt number since the job's last pass, from 1: one
            more than the claims on it since, each of which failed or was
            abandoned.
    """

    partition_uuid: UUID
    ingot_uuid: UUID
    incarnation_uuid: UUID
    second_pass: bool
    attempt: int

    @abstractmethod
    async def progress(self) -> None:
        """
        Record the job's first pass as done.

        The job comes due for its second pass once the store's second-pass
        delay has passed since this record, with its attempts reset.
        """
        raise NotImplementedError

    @abstractmethod
    async def complete(self) -> None:
        """Record the job's second pass as done, deleting the job."""
        raise NotImplementedError

    @abstractmethod
    async def fail(self, error: Exception) -> None:
        """
        Record that the claim's pass raised.

        The job is claimable again after a backoff that grows with each
        attempt since its last pass. After the store's maximum of attempts,
        it is no longer claimed, and the store reports it. An implementation
        may note the claim's attempt on the error.

        Args:
            error (Exception):
                What the pass raised.
        """
        raise NotImplementedError


class IngotStorePartition(ABC):
    """
    A handle on one partition's ingots in an ingot store.

    Every operation reads and writes the handle's partition alone, without
    checking whether the partition was deleted.
    """

    @abstractmethod
    async def add(self, ingots: Iterable[Ingot]) -> list[IngotRecord]:
        """
        Accept ingots, or refuse them all, in one transaction.

        The request is decided on the ingots alone. An ingot's size is its
        content's bytes and its properties' encoded bytes. Each accepted
        ingot gets a freshly minted incarnation and one add job for each
        registered consumer.

        Args:
            ingots (Iterable[Ingot]):
                The ingots to add, each under a UUID of its own.

        Returns:
            list[IngotRecord]:
                The records of the accepted ingots, in the order given.

        Raises:
            ValueError:
                If two ingots share a UUID, or an ingot's content kind or
                properties are invalid.
            RequestTooLargeError:
                If the request holds more ingots, or more bytes, than the
                store accepts in one request.
            IngotTooLargeError:
                If ingots are larger than the store accepts.
            IngotAlreadyExistsError:
                If live ingots of the partition hold some of the UUIDs.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete(self, ingot_uuids: Iterable[UUID]) -> None:
        """
        Delete the live ingots under the UUIDs, in one transaction.

        Reads stop returning the ingots when the transaction commits, and
        their add jobs are deleted with them. Each deleted incarnation gets
        one delete job for each registered consumer. A UUID no live ingot
        holds is skipped.

        Args:
            ingot_uuids (Iterable[UUID]):
                The UUIDs of the ingots to delete.

        Raises:
            RequestTooLargeError:
                If the request holds more UUIDs than the store accepts in one
                request.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_by_incarnation(
        self, incarnation_uuids: Iterable[UUID]
    ) -> dict[UUID, IngotRecord]:
        """
        Get the records of live ingots by their incarnations.

        One read decides the outcome. An incarnation that was deleted, or
        that the partition never held, has no entry.

        Args:
            incarnation_uuids (Iterable[UUID]):
                The incarnations to look up.

        Returns:
            dict[UUID, IngotRecord]:
                A mapping from each live incarnation's UUID to its record.
        """
        raise NotImplementedError


class IngotStore(PartitionedStore):
    """
    An ingot store: each partition's ingots, under the partition's UUID, and its registered consumers' jobs.

    The registered consumers are durable state of the store, written while
    no other process uses the store, so every add and deletion writes jobs
    for the same consumers, whichever process runs it.
    """

    @abstractmethod
    async def prepare(self) -> None:
        """
        Create the store's durable resources, starting from none.

        The caller runs it before `startup`, while no other process uses the
        store. Run again on what it created, it changes nothing.
        """
        raise NotImplementedError

    @abstractmethod
    async def startup(self) -> None:
        """Start the store on the durable resources `prepare` created."""
        raise NotImplementedError

    @abstractmethod
    async def register_consumer(self, consumer_name: str) -> None:
        """
        Register a consumer, which gets a job for each ingot added or deleted from then on.

        The caller runs it after `prepare`, while no other process uses the
        store. The ingots accepted before the registration reach the
        consumer through `backfill`. Registering a registered consumer
        changes nothing.

        Args:
            consumer_name (str):
                The consumer's name.

        Raises:
            ValueError:
                If the consumer name is invalid.
        """
        raise NotImplementedError

    @abstractmethod
    async def unregister_consumer(self, consumer_name: str) -> None:
        """
        Unregister a consumer, deleting its jobs.

        The caller runs it after `prepare`, while no other process uses the
        store. Whatever the consumer keeps stays: it gets no delete job for
        it. Unregistering a name no consumer holds changes nothing.

        Args:
            consumer_name (str):
                The consumer's name.

        Raises:
            ValueError:
                If the consumer name is invalid.
        """
        raise NotImplementedError

    @abstractmethod
    async def backfill(self, consumer_name: str, *, limit: int) -> bool:
        """
        Write a consumer's add jobs for up to `limit` more of the ingots accepted before its registration.

        The backfill walks those ingots in the order they were accepted,
        from where the last call stopped, and writes an add job for each one
        still live. Safe to call from several processes at once.

        Args:
            consumer_name (str):
                The consumer's name.
            limit (int):
                The most ingots the call passes, at least 1.

        Returns:
            bool:
                Whether the call advanced the walk: False once the walk has
                passed every ingot accepted before the registration.

        Raises:
            ValueError:
                If no consumer is registered under the name, or `limit` is
                less than 1.
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_add_job(
        self, consumer_name: str, *, lease_seconds: int
    ) -> AddJobClaim | None:
        """
        Claim a consumer's add job that came due first.

        An add job is due once written. It is claimable then unless a claim
        on it holds its lease, or its last claim failed and its backoff has
        not passed, or it has had the store's maximum of attempts. The store
        reports a claim that takes a job's last attempt. A deleted
        partition's jobs are claimed like any other until the partition's
        purge deletes them. A claim holds its job for `lease_seconds`. Safe
        to call from several processes at once.

        Args:
            consumer_name (str):
                The consumer's name.
            lease_seconds (int):
                Seconds the claim holds its job.

        Returns:
            AddJobClaim | None:
                The claim, or None if none of the consumer's add jobs is
                claimable.
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_delete_job(
        self, consumer_name: str, *, lease_seconds: int
    ) -> DeleteJobClaim | None:
        """
        Claim a consumer's delete job that came due first.

        A delete job is due for its first pass once its deletion commits, and
        for its second once the store's second-pass delay has passed since
        its first pass was recorded. A due job is claimable unless a claim on
        it holds its lease, or its last claim failed and its backoff has not
        passed, or it has had the store's maximum of attempts since its last
        pass. The store reports a claim that takes a job's last attempt. A
        deleted partition's jobs are claimed like any other until the
        partition's purge deletes them. A claim holds its job for
        `lease_seconds`. Safe to call from several processes at once.

        Args:
            consumer_name (str):
                The consumer's name.
            lease_seconds (int):
                Seconds the claim holds its job.

        Returns:
            DeleteJobClaim | None:
                The claim, or None if none of the consumer's delete jobs is
                claimable.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_partition(self, partition_uuid: UUID) -> IngotStorePartition | None:
        """
        Get a handle on a created partition.

        Args:
            partition_uuid (UUID):
                The partition's UUID.

        Returns:
            IngotStorePartition | None:
                A handle bound to the partition, or None when the store finds
                nothing under the UUID: the partition was never created, or
                was dropped.
        """
        raise NotImplementedError
