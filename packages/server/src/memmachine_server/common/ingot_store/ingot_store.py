"""
Abstract base classes for an ingot store, its partitions, and its claims on jobs.

An ingot store accepts ingots and delivers each one to every registered
consumer. An add accepts or refuses its ingots in one transaction, on the
ingots alone. A deletion deletes its ingots in one transaction, so reads stop
returning them when it commits. Each registered consumer gets each accepted
ingot as an add job, and each deleted incarnation as a delete job. Each
consumer claims its own jobs under leases, in batches of one partition's jobs
of one kind: an add job hands it an ingot's record, and a delete job an
incarnation whose data it removes, once after the deletion and once more
after the store's second-pass delay. Add jobs and delete jobs are claimed
apart, and neither waits for the other.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from uuid import UUID

from memmachine_server.common.partition_registry import PartitionedStore

from .data_types import DeleteJob, Ingot, IngotRecord


@dataclass(frozen=True)
class JobBatch(ABC):
    """
    A consumer's claim on jobs of one partition, held under a lease.

    The batch's holder renews the batch to hold its jobs for longer, and ends
    all of them at once, with `complete` once the work of every job is done
    or with `fail` when the call that held them failed. The batch stops
    holding its jobs when it ends them, or when its lease has passed and
    another claim takes them. A job that failed, or that its batch never
    ended, is claimed again by itself, each wait longer than the one before
    it, without end, or sooner once `IngotStore.retry_now` is called. A batch
    holds jobs on their first try, or one job being retried.

    Attributes:
        partition_uuid (UUID):
            The UUID of the partition the jobs' changes belong to.
    """

    partition_uuid: UUID

    @abstractmethod
    async def renew(self, *, lease_seconds: int) -> set[UUID]:
        """
        Hold the jobs the batch still holds for `lease_seconds` more.

        Args:
            lease_seconds (int):
                Seconds from now the batch holds its jobs, at least 1.

        Returns:
            set[UUID]:
                The incarnations of the jobs the batch still holds.

        Raises:
            ValueError:
                If `lease_seconds` is less than 1.
        """
        raise NotImplementedError

    @abstractmethod
    async def complete(self) -> None:
        """
        End the batch's jobs, whose work the consumer is done with.

        Raises:
            JobClaimStaleError:
                If the batch no longer holds its jobs.
        """
        raise NotImplementedError

    @abstractmethod
    async def fail(self) -> None:
        """
        End the batch's jobs, whose call failed.

        Each job is claimed again by itself: a job that was on its first
        try at once, and a job that was being retried after a wait longer
        than its last. While jobs on their first try fail, the partition's
        jobs of the kind are claimed at a falling rate, and at the lowest one
        by one; each batch that is done raises it.

        Raises:
            JobClaimStaleError:
                If the batch no longer holds its jobs.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class AddJobBatch(JobBatch):
    """
    A claim on add jobs, each of which hands the consumer an ingot's record to process.

    The consumer renews the batch right before each of its writes, and writes
    only for the incarnations the renewal returns. Deleting an ingot ends its
    job: the deletion either takes effect after a renewal that returned the
    ingot's incarnation, or keeps the renewal from returning it, and a batch
    that retried the job alone no longer holds it.

    Attributes:
        records (list[IngotRecord]):
            The records of the jobs' ingots.
        attempts (dict[UUID, int]):
            Each job's attempt number, by incarnation, from 1: one more than
            the claims on it before, each of which failed.
    """

    records: list[IngotRecord]
    attempts: dict[UUID, int]


@dataclass(frozen=True)
class DeleteJobBatch(JobBatch):
    """
    A claim on delete jobs, each of which hands the consumer a deleted incarnation whose data it removes.

    A deletion's job runs twice: in a first pass after the deletion, and in a
    second once the store's second-pass delay has passed since the deletion.
    Completing the batch ends the pass it holds each job for. A second pass
    that is done covers a first pass that failed.

    Attributes:
        jobs (list[DeleteJob]):
            The jobs.
    """

    jobs: list[DeleteJob]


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
        each partition's adds from the first. The deletions accepted
        before it need no passes from it, because a consumer is new when it is
        registered and keeps nothing yet, under a name used before too (see
        `unregister_consumer`). Registering a registered consumer changes
        nothing.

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
        Unregister a consumer for good, deleting its jobs.

        The caller runs it after `prepare`. It waits for the adds and
        deletions in flight, and holds off new ones until it commits, so other
        processes may use the store meanwhile. A renewal of a batch claimed
        before returns nothing from then on, but a write the consumer began
        after an earlier renewal may still land. Unregistering a name no
        consumer holds changes nothing.

        The store does not reach what the consumer keeps, and gives it no
        delete job any more, neither for the deletions it had yet to apply nor
        for later ones. So the caller clears that data, once no write of the
        consumer can still land. A consumer registered later is a new one,
        under the same name too, and data left from before would keep what the
        consumer derived from ingots deleted since.

        Args:
            consumer_name (str):
                The consumer's name.

        Raises:
            ValueError:
                If the consumer name is invalid.
        """
        raise NotImplementedError

    @abstractmethod
    async def retry_now(self, consumer_name: str) -> int:
        """
        Make each of a consumer's failed jobs claimable now, in every partition.

        A failed job waits longer before each retry, up to as long again as
        it has been failing. Once what failed a consumer's jobs is put right,
        this has them retried without those waits. Nothing else about a job
        changes: a job that fails again waits as long as it would have, and
        jobs are still claimed no faster than their partitions' rates. A job
        whose retry is running is claimable again when that retry ends, and
        if it failed, its waits start over.

        Each job is visited once, partition by partition, so a job that
        fails while the call runs may be left waiting, and the call ends
        whatever fails meanwhile. Each call is one more attempt for every job
        that still fails. Safe to repeat, to stop part way, and to call from
        several processes at once.

        Args:
            consumer_name (str):
                The consumer's name.

        Returns:
            int:
                The number of failed jobs it made claimable sooner.

        Raises:
            ValueError:
                If the consumer name is invalid.
        """
        raise NotImplementedError

    @abstractmethod
    async def retry_partition_now(
        self, consumer_name: str, partition_uuid: UUID
    ) -> int:
        """
        Make each of a consumer's failed jobs of one partition claimable now.

        `retry_now` for one partition's jobs.

        Args:
            consumer_name (str):
                The consumer's name.
            partition_uuid (UUID):
                The partition's UUID.

        Returns:
            int:
                The number of failed jobs it made claimable sooner.

        Raises:
            ValueError:
                If the consumer name is invalid.
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_add_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> AddJobBatch | None:
        """
        Claim up to `limit` of a consumer's claimable add jobs, all of one partition.

        The partition is the one whose claimable add jobs came due first. A
        job is due once its ingot is accepted. A job that failed is due again
        at once, and after each further failure once a wait longer than its
        last has passed. A claim takes the partition's jobs on their first
        try, in the order the partition accepted their ingots, or one job
        that failed. One claim at a time holds a partition's jobs on their
        first try, and others may hold its failed jobs meanwhile. Claims of a
        partition start no faster than a rate that falls while its jobs on
        their first try fail. A claim whose lease passes before its end fails
        the jobs it held. A deleted partition's jobs are claimed like
        any other until the partition's purge deletes them. An implementation
        may pass over a partition while another operation writes it, so a
        claim made then may return None with that partition's jobs still
        claimable. Safe to call from several processes at once.

        Args:
            consumer_name (str):
                The consumer's name.
            limit (int):
                The most jobs the claim takes, at least 1.
            lease_seconds (int):
                Seconds the claim holds its jobs, at least 1.

        Returns:
            AddJobBatch | None:
                The claim, or None if none of the consumer's add jobs is
                claimable.

        Raises:
            ValueError:
                If the consumer name is invalid, or `limit` or `lease_seconds`
                is less than 1.
        """
        raise NotImplementedError

    @abstractmethod
    async def claim_delete_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> DeleteJobBatch | None:
        """
        Claim up to `limit` of a consumer's claimable delete jobs, all of one partition.

        A job is due for its first pass once its deletion commits, and for
        its second once the store's second-pass delay has passed since the
        deletion. Delete jobs are claimed, retried, and paced as
        `claim_add_jobs` claims add jobs, and apart from them: neither kind's
        claims, failures, or rate affect the other's. A claim takes jobs of
        one pass.

        Args:
            consumer_name (str):
                The consumer's name.
            limit (int):
                The most jobs the claim takes, at least 1.
            lease_seconds (int):
                Seconds the claim holds its jobs, at least 1.

        Returns:
            DeleteJobBatch | None:
                The claim, or None if none of the consumer's delete jobs is
                claimable.

        Raises:
            ValueError:
                If the consumer name is invalid, or `limit` or `lease_seconds`
                is less than 1.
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
