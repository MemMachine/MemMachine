"""
Abstract base classes for an ingot store, its partitions, and its claims on jobs.

An ingot store accepts ingots and delivers each one to every registered
consumer. An add accepts or refuses its ingots in one transaction, on the
ingots alone. A deletion deletes its ingots in one transaction, so reads stop
returning them when it commits. Each registered consumer gets each accepted
ingot as an add job, and each deleted incarnation as a delete job, in the
order the partition accepted them. Each consumer claims its own jobs under
leases, in batches of one partition's jobs of both kinds: an add job hands it
an ingot's record, and a delete job an incarnation whose data it removes,
once after the deletion and once more after the store's second-pass delay.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from uuid import UUID

from memmachine_server.common.partition_registry import PartitionedStore

from .data_types import DeleteJob, Ingot, IngotRecord


@dataclass(frozen=True)
class JobBatch(ABC):
    """
    A consumer's claim on jobs of one partition, of both kinds, held under a lease.

    An add job hands the consumer an ingot's record to process. A delete job
    hands it a deleted incarnation whose data it removes, in a first pass
    after the deletion and a second once the store's second-pass delay has
    passed since the deletion. The consumer processes the records, renewing
    the batch right before each of its writes and writing only for the
    incarnations the renewal returns, and removes the deleted incarnations'
    data. The batch's holder then ends each job: with `complete` once an add
    job's record is processed or a delete job's second pass is done, with
    `progress` once a delete job's first pass is done, or with `fail` and
    what the job raised. A renewal or an end acts only on the jobs the batch
    still holds. A job stops being held when the batch ends it, or when
    another claim takes the batch's jobs after its lease and the backoff
    have passed. Each claim counts an attempt on each of its jobs since the
    job's last pass. A job the batch never ended keeps its attempt, and is
    claimable again once the lease, and then the backoff, have passed. A
    batch never holds both jobs of one incarnation.

    Attributes:
        partition_uuid (UUID):
            The UUID of the partition the jobs' changes belong to.
        records (list[IngotRecord]):
            The records of the add jobs' ingots.
        attempts (dict[UUID, int]):
            Each add job's attempt number, by incarnation, from 1: one more
            than the claims on it before, each of which failed or was
            abandoned.
        delete_jobs (list[DeleteJob]):
            The delete jobs.
    """

    partition_uuid: UUID
    records: list[IngotRecord]
    attempts: dict[UUID, int]
    delete_jobs: list[DeleteJob]

    @abstractmethod
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        """
        Hold the jobs the batch still holds for `lease_seconds` more.

        A deletion of an ingot either takes effect after a renewal that
        returned the ingot's incarnation, or keeps the renewal from returning
        it.

        Args:
            lease_seconds (int):
                Seconds from now the batch holds its jobs.

        Returns:
            set[UUID]:
                The incarnations of the jobs the batch still holds.
        """
        raise NotImplementedError

    @abstractmethod
    async def progress(self, incarnation_uuids: Iterable[UUID]) -> None:
        """
        Record the first passes of delete jobs as done.

        Each job comes due for its second pass once the store's second-pass
        delay has passed since its deletion.

        Args:
            incarnation_uuids (Iterable[UUID]):
                The incarnations whose delete jobs' first passes are done.

        Raises:
            JobClaimStaleError:
                If the batch no longer holds some of the delete jobs. The
                jobs it holds are recorded.
        """
        raise NotImplementedError

    @abstractmethod
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None:
        """
        Delete the jobs of incarnations the consumer is done with: add jobs whose records it processed, and delete jobs whose second passes it ran.

        Args:
            incarnation_uuids (Iterable[UUID]):
                The incarnations whose jobs are done.

        Raises:
            JobClaimStaleError:
                If the batch no longer holds some of the jobs. The jobs it
                holds are deleted.
        """
        raise NotImplementedError

    @abstractmethod
    async def fail(self, errors: Mapping[UUID, Exception]) -> None:
        """
        End jobs whose processing raised.

        Each job is claimable again after a backoff that grows with each
        attempt since its last pass. After the store's maximum of attempts, a
        job is no longer claimed, and the store reports it. An implementation
        may note each job's attempt on its error.

        Args:
            errors (Mapping[UUID, Exception]):
                What each job's processing raised, by incarnation.

        Raises:
            JobClaimStaleError:
                If the batch no longer holds some of the jobs. The jobs it
                holds are ended.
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
        ingot gets a freshly minted incarnation, and reaches each registered
        consumer as an add job.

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
            PartitionDroppedError:
                If the store has dropped the partition.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete(self, ingot_uuids: Iterable[UUID]) -> None:
        """
        Delete the live ingots under the UUIDs, in one transaction.

        Reads stop returning the ingots when the transaction commits. Each
        deleted incarnation reaches each registered consumer as a delete job;
        a consumer that had not claimed the ingot's add job never gets it. A
        UUID no live ingot holds is skipped.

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

    @abstractmethod
    async def get_live_incarnations(
        self, incarnation_uuids: Iterable[UUID]
    ) -> set[UUID]:
        """
        Find which incarnations are of live ingots, without reading the ingots.

        One read decides the outcome, as `get_by_incarnation`'s does. An
        incarnation that was deleted, or that the partition never held, is
        left out.

        Args:
            incarnation_uuids (Iterable[UUID]):
                The incarnations to look up.

        Returns:
            set[UUID]:
                The incarnations of the partition's live ingots among them.
        """
        raise NotImplementedError


class IngotStore(PartitionedStore):
    """
    An ingot store: each partition's ingots, under the partition's UUID, and its registered consumers' jobs.

    The registered consumers are durable state of the store, written by
    registrations that wait for the adds and deletions in flight and hold off
    new ones until they commit, so every add and deletion reaches the same
    consumers, whichever process runs it.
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

        The caller runs it after `prepare`. It waits for the adds and
        deletions in flight, and holds off new ones until it commits, so other
        processes may use the store meanwhile. The ingots accepted before the
        registration reach the consumer like the later ones: its claims walk
        each partition's changes from the first. The deletions accepted
        before it need no passes from it. Registering a registered consumer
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

        The caller runs it after `prepare`. It waits for the adds and
        deletions in flight, and holds off new ones until it commits, so other
        processes may use the store meanwhile. Whatever the consumer keeps
        stays: it gets no delete job for it. Unregistering a name no consumer
        holds changes nothing.

        Args:
            consumer_name (str):
                The consumer's name.

        Raises:
            ValueError:
                If the consumer name is invalid.
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> JobBatch | None:
        """
        Claim up to `limit` of a consumer's claimable jobs, of both kinds, all of one partition.

        The partition is the one whose claimable jobs came due first. A
        partition's jobs come in the order the partition accepted their
        changes. An add job is due once its ingot is accepted. A delete job
        is due for its first pass once its deletion commits, and for its
        second once the store's second-pass delay has passed since the
        deletion. A due job is claimable unless a claim holds its partition's
        jobs under its lease, or its last claim failed and its backoff has
        not passed, or it has had the store's maximum of attempts since its
        last pass. The store reports a claim that takes a job's last attempt.
        The claim after one of the partition's that never ended takes one
        job, so a job that keeps its claims from ending runs out of attempts
        alone. A deleted partition's jobs are claimed like any other until the
        partition's purge deletes them. A claim holds its jobs for
        `lease_seconds`. An implementation may pass over a partition while
        another operation writes it, so a claim made then may return None
        with that partition's jobs still claimable. Safe to call from several
        processes at once.

        Args:
            consumer_name (str):
                The consumer's name.
            limit (int):
                The most jobs the claim takes, at least 1.
            lease_seconds (int):
                Seconds the claim holds its jobs.

        Returns:
            JobBatch | None:
                The claim, or None if none of the consumer's jobs is
                claimable.

        Raises:
            ValueError:
                If `limit` is less than 1.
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
