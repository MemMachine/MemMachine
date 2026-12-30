# Partition registry: one identity and lifecycle for a memory system's tenants

## Problem

A memory system keeps each tenant's records in several stores, and the
backends of some stores hold records and nothing that can arbitrate a change of
more than one record between processes. Qdrant and Milvus have no transactions
and no unique constraints. A Qdrant upsert can carry a condition, but it
decides one point at a time, and it returns no error when it skips a point (see
[isolation](vector_store_isolation.md)). A catalog of partitions, each holding
one tenant's records, cannot decide anything across processes when it is kept
inside such a backend with process-local locks around it:

- **Creation races.** Create is a read, then a write. Two processes creating
  the same name both succeed: Qdrant's upsert lets the last writer win, and
  Milvus's `insert` does not enforce primary-key uniqueness, so it keeps two
  live entries.
- **Deletion does not end a partition.** When the name is the tenant
  discriminator on every record, a handle held in one process keeps writing
  into a partition that another process deleted and created again under the
  same name. This needs no race: it happens with the calls in sequence.
- **Deletion races with writes.** A write in flight during a filter-delete by
  name lands after the delete and outlives it.

With a catalog in a relational database, each store is safe on its own. But
when each store keeps its own catalog of partitions and mints, in a retry loop
of its own, an identifier for each partition created under a name, a memory
system whose tenants span several stores composes the stores' partitions by
name. Event memory, for example, keeps the segments of its events and the
segments' derivative links in a [segment
store](segment_store_shared_tables.md#design), and the derivatives' vectors in
a vector store, and further derived indexes (text, a graph) would add more
stores. Composing the stores' partitions by name has these consequences:

- **Deleting is not one step.** The memory deletes each store's partition in
  turn, so a process that stops between the deletes leaves the tenant half
  deleted, and nothing durable records the rest of the work.
- **Creating again can inherit the old partition.** A name created again
  while one store's old partition survives opens that partition, records and
  all, beside the other stores' new ones.
- **The order of the stores' steps carries the correctness.** Creation that
  makes one store's partition before another's, so that every segment store
  partition has a vector store partition, puts correctness in that order, and
  a deletion that stops between its steps leaves the stores out of step.
- **Every derived index adds a catalog, a mint loop, and an ordering rule.**

## Design

A tenant's catalog entry lives where a primary key and a transaction can
arbitrate it: a relational database, reached through SQLAlchemy. Each
partition namespace (see [Terms](#terms)) has one registry, which holds the
catalog of the tenants of the namespace's *owner*, the memory system. A
partition has a *name*, which the owner chooses and may reuse, and a *UUID*,
which the registry mints for that partition alone; deleting a name and
creating it again makes a new partition with a new UUID. Every store of the
owner holds a partition's records under its UUID. Stores mint nothing and
hold no names; a store may keep a row for each partition it created, as the
segment store does in `segment_store_pt`. Partitions are isolated from one
another, including partitions created under the same name: a record written
to one partition is visible in that partition alone, so a name created again
starts empty in every store.

### Terms

- A *partition namespace* is a scope of partition names with one registry,
  shared by every process that serves the namespace.
- A partition is *live* from its registration until it is deleted. If its name
  was reserved instead, it is *pending* until the reservation is confirmed,
  and live from then on (see [Creation](#creation)). A pending partition holds
  its name, and a lookup of it raises `PartitionPendingError`.
- Deleting a partition queues its *tombstone*, an entry holding the
  partition's UUID until the partition's records are purged.
- The *retention* is how long a tombstone waits after its partition's
  deletion. The tombstone is *due* once the retention has passed.
- A *purge round* takes a *claim* on one due tombstone, purges the
  partition's records from every store, and records the outcome on the
  claim.
- A claim holds its tombstone for a *lease*. A *backoff*, which grows with
  each attempt without progress, up to a maximum, delays the tombstone's
  next claim after a failed round, or after the lease of a claim that its
  round did not end.
- A store's purge of a partition is *finished* once a purge call has
  searched all the storage the partition shares with other partitions and
  found none of its records. A round records *progress* when it ends without
  error and the purge is not yet finished in every store, so another round
  follows.
- A *fence* is an owner's check that its partition is still registered
  (`require_current`), made before or after an operation.
- A *handle* is an object bound to one partition. The registry returns three
  kinds, `Reservation`, `Registration`, and `TombstoneClaim` (see
  [Handles](#handles)), and a store may return its own handle on a UUID.

### Roles

- **The registry** belongs to one partition namespace, whose name it is given
  when it is built. It registers partitions and arbitrates their names,
  returns a live partition's registration by its name or its UUID, lists the
  namespace's partitions by name prefix, deletes a partition by its name or
  its UUID in one transaction that queues its tombstone, and hands out claims
  on due tombstones under leases, with backoff. It is the catalog: it holds
  partition names, UUIDs, and tombstones, has no reference to the stores,
  calls no owner code, and holds none of the owner's resources, so an owner
  may partition stores or any other resource by its partitions' UUIDs.
  `PartitionRegistry` (`common/partition_registry/`) is the ABC: its methods
  that take a name or a listing's arguments validate them. `prepare`,
  `startup`, and `claim_tombstone` are an implementation's own, and every
  other public method calls a step an implementation supplies.
  `SQLAlchemyPartitionRegistry` is its one implementation. It supports
  PostgreSQL and SQLite 3.35 or newer (for `RETURNING`), and its params refuse
  any other dialect or an older SQLite.
- **The partition manager** (`PartitionManager`) manages a namespace's
  partitions in every store that holds them. It registers partitions, creates
  their storage, resolves and deletes them by name or by UUID, lists them by
  name prefix, and runs purge rounds (see [Creation](#creation) and [Deletion
  and purge](#deletion-and-purge)). Each step runs on every store at once, and
  the manager waits for every store, so the stores that succeed keep their
  progress while another is down. The manager logs each error and raises one:
  the error of the failing store that comes first in the order the manager was
  given its stores. The owner's manager creates, resolves, and deletes the
  owner's partitions; in the server, the namespace's purge rounds run on
  another manager over the same stores, run by the registry's builder.
- **The owner** is the memory system. It holds its stores and the
  namespace's registry, builds its partition manager over them, creates,
  gets, and deletes partitions through the manager, reaches a live partition's
  records in its stores under the UUID of the partition's registration, and
  fences its operations.
- **A store** is a `PartitionedStore`: it holds records under partition
  UUIDs, creates the storage a partition keeps for itself, purges a deleted
  partition's records from storage shared with other partitions, and drops
  the partition's own storage, each when a partition manager calls it. How a
  partition's records are read and written is the store's own: the segment store
  and the vector stores each return a handle on a UUID. Nothing in the registry
  assumes how a backend lays records out. Qdrant and Milvus keep every partition
  of a store in one native collection, so a partition has no storage of its own
  to create or drop. The SQLite vector stores create tables for each partition
  when they create it and drop the tables when they drop it. A store on a
  backend with a unit per tenant (a Pinecone or turbopuffer namespace, a
  Chroma collection, or a Weaviate tenant) would make the partition's unit
  when it creates the partition, named by the UUID the reservation minted,
  and remove the unit when it drops the partition.
- **`Reservation`, `Registration`, and `TombstoneClaim`** are the registry's
  handles on one partition (see [Handles](#handles)).
- **The registry's builder** owns the registry's lifecycle. It calls the
  registry's `prepare` when it prepares storage, and the registry's `startup`
  before the registry serves; a registry built to prepare storage is not
  started. It hands the registry to the owner, or to whoever builds the owner.
  In the server, the builder is the server's resource manager, and it also
  runs the namespace's purge rounds on a partition manager of its own over the
  owner's stores. The owner does not start the registry it is given.

A registry is given its namespace when it is built, and an owner takes a
registry that is already built, so a library user may give several owners
namespaces of their own, such as several event memories per tenant. The
registries of every namespace share two tables (see [Tables](#tables)), so
several owners keep their registries in one database, and two registry
objects under one namespace on one database are one registry.

Any partition manager of a namespace, in any process, may run the namespace's
purge rounds, and a round purges only the stores its manager was given, so a
round leaves the records in any store its manager lacks, and once it completes
the tombstone, no later round removes them. Every manager of a namespace must
therefore be given the same stores. Where the stores can differ between
processes, such as while a deployment adds a memory, each manager is also
given a `MissingStoresGuard`, which keeps its rounds from completing a
tombstone while it lacks a store (see [Deletion and
purge](#deletion-and-purge)). Processes that share partitions use the same
namespace, because the same name in two namespaces is two separate partitions.
The registry checks neither the managers' stores nor the processes'
namespaces, because a namespace kept apart on purpose looks the same as a
misconfigured one, and checking the stores would mean keeping in the registry
the ids that the configuration gives them, which are not stable. A store that
names a native resource, such as a vector store's collection, names it with a
store name of its own, independent of the namespace.

### Interface

```python
class PartitionRegistry(ABC):
    async def prepare(self) -> None: ...
    async def startup(self) -> None: ...
    async def register(self, partition_name: str) -> Registration: ...
    async def reserve(self, partition_name: str) -> Reservation: ...
    async def resolve(self, partition_name: str) -> Registration | None: ...
    async def resolve_uuid(self, partition_uuid: UUID) -> Registration | None: ...

    async def list_partitions(
        self, *, limit: int, prefix: str = "", after: str | None = None
    ) -> list[ListedPartition]: ...
    async def unregister(self, partition_name: str) -> None: ...
    async def unregister_uuid(self, partition_uuid: UUID) -> None: ...
    async def claim_tombstone(self) -> TombstoneClaim | None: ...

    # Supplied by an implementation, with prepare, startup, and
    # claim_tombstone.
    async def _register(self, partition_name: str) -> UUID: ...
    async def _reserve(self, partition_name: str) -> Reservation: ...
    async def _resolve(self, partition_name: str) -> UUID | None: ...
    async def _resolve_uuid(self, partition_uuid: UUID) -> str | None: ...
    def _registration(
        self, partition_name: str, partition_uuid: UUID
    ) -> Registration: ...
    async def _list_partitions(
        self, prefix: str, after: str | None, limit: int
    ) -> list[ListedPartition]: ...
    async def _unregister(self, partition_name: str) -> None: ...
    async def _unregister_uuid(self, partition_uuid: UUID) -> None: ...


class Reservation:  # partition_name, partition_uuid
    async def confirm(self) -> None: ...
    async def cancel(self) -> None: ...

    # Supplied by an implementation, with confirm.
    async def _cancel(self) -> None: ...


class Registration:  # partition_name, partition_uuid
    async def require_current(self) -> None: ...


class ListedPartition:  # partition_name, partition_uuid, live
    ...


class TombstoneClaim:  # partition_uuid
    async def complete(self) -> None: ...
    async def progress(self) -> None: ...
    async def fail(self, error: Exception) -> None: ...


class PartitionedStore(ABC):
    async def create_partition(self, partition_uuid: UUID) -> None: ...
    async def purge_partition(self, partition_uuid: UUID) -> bool: ...
    async def drop_partition(self, partition_uuid: UUID) -> None: ...


class PartitionManager:
    def __init__(
        self,
        partition_registry: PartitionRegistry,
        partitioned_stores: Iterable[PartitionedStore],
        *,
        tracker: OperationTracker,
    ) -> None: ...
    async def register_partition(self, partition_name: str) -> Registration: ...
    async def create_partition_storage(
        self, partition_uuid: UUID, partitioned_stores: Iterable[PartitionedStore]
    ) -> Registration | None: ...
    async def create_partition(self, partition_name: str) -> None: ...
    async def resolve_partition(self, partition_name: str) -> Registration | None: ...
    async def resolve_partition_uuid(
        self, partition_uuid: UUID
    ) -> Registration | None: ...

    async def list_partitions(
        self, *, limit: int, prefix: str = "", after: str | None = None
    ) -> list[ListedPartition]: ...
    async def delete_partition(self, partition_name: str) -> None: ...
    async def delete_partition_uuid(self, partition_uuid: UUID) -> None: ...
    async def run_purge_round(self) -> bool: ...


class MissingStoresGuard(PartitionedStore):
    def __init__(
        self, find_missing_names: Callable[[], Awaitable[Collection[str]]]
    ) -> None: ...
```

A store's side of the lifecycle is addressed by a partition's UUID.
`create_partition` creates what is missing of the storage a partition keeps for
itself, raising on failure, and changes nothing that exists. It is safe to repeat
at any time, on two processes at once, and when the partition has records.
`purge_partition` deletes some or all of a
deleted partition's records from storage the partition shares with other
partitions, is safe to repeat and to run on two processes at once, and returns
`False` if the purge is finished in that store (see [Terms](#terms)), and `True`
otherwise. `drop_partition` removes the storage the partition keeps for itself,
with any records still in it, and is idempotent. A store that keeps a
partition's records in storage of the partition's own finds nothing to purge and
removes them when it drops the partition. The segment store and the vector
stores also each return a handle on a partition's UUID, typed for the store,
which reads and writes that partition's records and checks nothing about whether
the partition is live: the segment store returns `None` when it has no such
partition, and the vector stores return a handle without checking.

A store deletes a partition's records and storage when a purge round calls
it, after the retention, which is chosen to outlast any write in flight (see
[Fencing](#fencing)), so a write still in flight at the deletion lands
before the purge and is reclaimed by it, even on a backend that creates
storage on first write.

### Names and UUIDs

A caller chooses a partition's name, and the registry maps the name to the
partition's UUID, so a caller can address its partitions by names of its own
choosing without keeping that mapping itself. The registry mints the UUID, so
a caller never has to choose one that no other partition holds or held, nor
handle a refused one. The stores key a partition's records by its UUID alone,
so it must be unique across every namespace and every partition's lifetime.
Callers address partitions by name or by UUID; a store addresses its
partitions by UUID.

- **By name.** `reserve`, `resolve`, and `unregister` take a name, and
  `list_partitions` takes a name prefix and a name to continue after. The
  registry refuses an invalid name with `ValueError` before reading or
  writing anything, so no backend sees one, and a caller's identifier that
  is a valid name can be the name as it is.
- **By UUID.** `resolve_uuid` and `unregister_uuid` take a UUID. A UUID
  selects at most one partition of the registry's namespace: a deleted
  partition's UUID, another namespace's, and an unknown one find and delete
  nothing. `resolve_uuid` lets work that holds a partition's UUID and no
  name, such as work over records a store keeps under the UUID, check that
  the partition is live and get a handle on it.

`unregister` deletes whichever partition holds the name when it runs.
`unregister_uuid` deletes the partition with the UUID, pending or live, and
leaves a partition registered under the same name later alone, since that
partition carries another UUID. A caller that reuses names and deletes a
partition it found deletes it with `unregister_uuid`, by the UUID it found:
`Registration.partition_uuid` from a lookup,
`ListedPartition.partition_uuid` from a listing, or
`PartitionPendingError.partition_uuid` from a lookup of a pending partition.

No operation renames a partition; one may be added when an owner wants it. A
reservation or a registration holds the partition's name as of the call that
returned it, and `confirm` and `require_current` match on the name as well as
the UUID, so adding a rename that leaves existing handles valid would mean
matching them on the UUID alone.

Names are compared and sorted by their UTF-8 bytes, so the names that start
with the same string are adjacent in that order. An owner can therefore
group its partitions by giving every partition of a group a name that starts
with the group's prefix: a string that the names of no other group start
with. One way to build such prefixes is a group key followed by a delimiter,
a character that no group key contains. The owner lists a group's partitions
by the group's prefix (see [`list_partitions`](#operations)).

A setting that belongs to one partition is kept by the store that reads it:
the segment store records its payload codec configuration with each
partition it creates. Keeping such settings with the stores keeps the
registry to names, UUIDs, and tombstones, so it serves any owner.

### Tables

The registries of every namespace share two tables, each with a
`partition_namespace` column and, like the segment store's tables, defined
once at module level. One table pair with a namespace column, rather than a
table pair per namespace, keeps the schema static.

`partition_registry_pt`, the registered partitions, pending or live:

| Column | Type | Role |
|---|---|---|
| `partition_namespace`, `partition_name` | string, primary key | The name the partition is registered under, in its namespace. The primary key arbitrates creation, and `list_partitions` reads a contiguous run of it. `partition_name` is sorted by its UTF-8 bytes: PostgreSQL needs the `C` collation on the column and a database whose encoding is UTF8 for that, and SQLite's default collation already compares bytes. |
| `partition_uuid` | UUID, unique | The partition registered under the name. Every store holds the partition's records under it, and `resolve_uuid` and `unregister_uuid` find the partition by it. |
| `live` | boolean | Whether the partition's reservation is confirmed. A pending partition holds its name; `resolve` and `resolve_uuid` return a registration for a live partition and raise `PartitionPendingError` for a pending one, and `list_partitions` returns both. |
| `registered_at` | timestamp | When the partition was registered, on the database clock. An operator finds a partition stuck pending by it, and `PartitionPendingError` carries it. |

`partition_registry_gc`, the purge queue, one row per deleted partition (its
tombstone; see [purge](vector_store_purge.md)):

| Column | Type | Role |
|---|---|---|
| `partition_uuid` | UUID, primary key | The deleted partition whose records remain. |
| `partition_namespace` | string | The namespace whose purge rounds claim the tombstone. |
| `enqueued_at` | timestamp | The database's `now()` in the deleting transaction (on PostgreSQL, the time the transaction started). The retention is measured from it. |
| `attempts_without_progress` | integer | Claims taken since a claim last recorded progress, the open claim included. |
| `claimable_at` | timestamp, nullable | When a claim may next take the tombstone, on the database clock: the open claim's lease end plus the backoff, or the end of the backoff after a failed round. Null before the first claim and after a claim records progress. |
| `claim_generation` | integer | Advanced by each claim and by each end of a claim that keeps the tombstone (`progress`, `fail`); each end of a claim is conditioned on it. |

Index `partition_registry_gc__ns_ea` on (`partition_namespace`,
`enqueued_at`) serves the purge claim, which reads one namespace's
tombstones in the order of their deletion.

A tombstone holds what a purge round reads: the deleted partition's UUID,
which locates the partition's records, since every store holds them under
it, and the columns that schedule the rounds.

### Operations

**`register(partition_name) -> Registration`** (`_register`). Registers a
partition that is live at once. It is `reserve`'s transaction (below), with the
same errors, except that the row is live from the start, so nothing is left to
confirm.

**`reserve(partition_name) -> Reservation`** (`_reserve`). Mints a random
UUID (version 4) and inserts the partition's row, pending, with
`registered_at` set to the database's `now()`. In the same transaction,
*after* the insert, a locking read checks that the UUID is not waiting in
the purge queue. After the insert, a concurrent deletion that moved a row
with the same UUID to the queue has already committed, because the insert
waited on it. After the check, no queue row for this UUID can appear before
commit, because the only row carrying the UUID is this uncommitted one. When
the insert fails on a constraint, the registry looks for a row under the
name. If a row, live or pending, holds the name, the reservation raises
`PartitionAlreadyExistsError`. If no row holds it, either another partition
carries the UUID, or the partition that held the name was deleted after the
insert failed. In both of those cases, and when a tombstone carries the UUID,
the registry tries again with a newly minted UUID, a bounded number of times,
after which the reservation raises `PartitionCreateAttemptsExhaustedError`.

**`Reservation.confirm()`** marks the row live with an `UPDATE` conditional
on the reservation's name and UUID and on the row being pending. When the
update matches nothing, a read in the same transaction tells a live
partition, for which `confirm` raises `PartitionAlreadyConfirmedError`, from
a deleted one, for which it raises `PartitionDeletedError`. A creation whose
partition was deleted while the stores created it matches nothing, so it
cannot confirm a partition reserved under the name later.

**`Reservation.cancel()`** deletes the reservation's partition while it is
pending and queues its tombstone, in one transaction like `unregister`'s
(below), matched on the reservation's UUID and on the row being pending. On
a live partition it raises `PartitionAlreadyConfirmedError` and leaves the
partition registered, including when the confirmation committed but its
result was lost. On a deleted partition it raises `PartitionDeletedError`. A
partition reserved under the same name later carries another UUID, so the
cancel leaves it. The transaction runs in a task of its own, shielded from
task cancellation of the cancel's caller, and the task logs any failure
other than those two errors, since a caller whose task was canceled stops
awaiting it.

The table gives what a reservation's `confirm` and `cancel` do in each
state of its partition. Both follow one rule: each acts on a pending
partition, and in any other state changes nothing and raises the error for
that state:

| Reservation's partition | `confirm` | `cancel` |
|---|---|---|
| pending | marks it live | deletes it and queues its tombstone |
| live | `PartitionAlreadyConfirmedError` | `PartitionAlreadyConfirmedError` |
| deleted, by its cancel or by an unregistration | `PartitionDeletedError` | `PartitionDeletedError` |

**`resolve(partition_name)`** reads the row under the name once (`_resolve`)
and returns by the row's state: a `Registration` for a live partition, and
`None` when no row holds the name. For a pending partition it raises
`PartitionPendingError`, which carries the partition's UUID and its
`registered_at`. An owner gets a handle this way: the name is resolved to a
live partition's UUID once, when the handle is built, and the owner then
reaches its stores' records under the UUID. The stores create a partition
before it is confirmed, so if a store finds nothing under a UUID that
`resolve` returned, the partition was deleted after the read and dropped
from that store. The owner then returns `None`, since no partition held the
name once the deletion committed.

**`resolve_uuid(partition_uuid)`** reads the row that carries the UUID in
the registry's namespace once (`_resolve_uuid`), with the same outcomes as
`resolve`: a `Registration` for a live partition, `None` when no row of the
namespace carries the UUID, and `PartitionPendingError` for a pending
partition. A UUID is carried by one partition from its reservation to its
deletion, so a deleted partition's UUID resolves to `None` even when a
partition has been registered under its name later.

**`Registration.require_current()`** reads the row under the registration's
name and raises `PartitionDeletedError` if no row holds the name or the row
carries another UUID. Owners fence their handles with it (see
[Fencing](#fencing)).

**`unregister(partition_name)`** (`_unregister`) is one transaction of two
statements: `DELETE ... RETURNING` the row under the name, pending or live,
then insert the partition's tombstone with `enqueued_at` set to the
database's `now()`. The partition is unreachable once the transaction
commits. Racing deleters of one partition serialize: on PostgreSQL on the
row's write lock, which the `DELETE` takes, and on SQLite on the database's
write lock, which the transaction takes at `BEGIN IMMEDIATE`. The later one
finds no row and deletes nothing, so a deletion is idempotent and queues one
tombstone.

**`unregister_uuid(partition_uuid)`** (`_unregister_uuid`) is the same
transaction for the row that carries the UUID in the registry's namespace,
pending or live. A partition registered under the same name later carries
another UUID, so the call leaves it; a UUID that no row of the namespace
carries deletes nothing.

**`list_partitions(*, limit, prefix, after) -> list[ListedPartition]`**
(`_list_partitions`). Returns the namespace's registered partitions, pending
and live, whose names start with `prefix`, sorted by their names' UTF-8
bytes. When `after` is given, only partitions whose names sort after it are
returned. When more than `limit` partitions qualify, the first `limit` in
that order are returned. Each `ListedPartition` holds a partition's name,
its UUID, and whether the partition was live at the moment of the call's
read.

A call reads the registry at most once. Sorted by their bytes, the names that
start with a prefix are one contiguous range of the primary key, which this
document calls the prefix's range. The range begins at the prefix. It stops
before the prefix's range end: the first string that sorts after every string
starting with the prefix. A prefix that is empty, or that consists only of the
highest code point, has no range end, and its range runs to the namespace's last
name. The read selects the names of the range, or those of them that sort after
`after`, in order, and stops at `limit` of them.

`prefix` is the empty string or a string that is valid as a partition name.
Every name starts with the empty string, so the empty prefix selects every
partition. Every non-empty string that a partition name starts with is
itself valid as a partition name, so the registry validates a non-empty
prefix as a partition name. A name has a maximum length, which a group's
prefix and the rest of the name share, and the owner decides how long its
prefixes are.

`limit` has no default. A call raises `ValueError`, before it reads
anything, when `limit` is negative, when `prefix` is neither empty nor valid
as a partition name, or when `after` is not valid as a partition name.

A caller that wants more partitions than its limit makes a *listing*: a
sequence of calls with the same prefix and a positive limit, in which each
call passes the last name the previous call returned as `after`. That name
is the listing's cursor. The registry keeps nothing between calls, so a
cursor has no expiry, and it works after the partition it names is deleted.
A caller can begin a listing with any valid name as `after`. A listing has
ended once a call returns fewer partitions than its limit.

Each call returns the registry as it was at one moment, and two calls of a
listing can see different moments. Take a partition whose name has the
prefix and sorts after the first call's `after`. If it stays registered from
the listing's first call to its last call, exactly one of the calls returns
it. If it is registered or deleted between two of the listing's calls, the
listing may or may not return it.

**`claim_tombstone()`** and the claim's `complete`, `progress`, and `fail`
are described in [Deletion and purge](#deletion-and-purge) and
[purge](vector_store_purge.md).

### Handles

A handle's operations are later steps of a sequence that an earlier call
began: `confirm` and `cancel` finish the creation that `reserve` began,
`require_current` checks the partition that a lookup found, and `complete`,
`progress`, and `fail` end the purge round that `claim_tombstone` began. The
handle carries what the earlier call produced. The registry's methods stand
alone and take whatever identifies their target: a name, a UUID, or a
prefix. Deletion is one of them, since any caller may delete a partition at
any time, and `claim_tombstone` takes the oldest claimable tombstone of the
namespace's queue.

| Object | Operations | Returned by | Carries |
|---|---|---|---|
| `PartitionRegistry` | `register`, `reserve`, `resolve`, `resolve_uuid`, `list_partitions`, `unregister`, `unregister_uuid`, `claim_tombstone` | | |
| `Reservation` | `confirm`, `cancel` | `reserve` | the name and the minted UUID |
| `Registration` | `require_current` | `register`, `resolve`, `resolve_uuid` | the name and the UUID that the call registered or found |
| `TombstoneClaim` | `complete`, `progress`, `fail` | `claim_tombstone` | the partition's UUID and the claim's generation |

- **Why handles.** Each later step needs what its earlier call produced:
  `confirm` and `cancel` need the minted UUID, `require_current` needs the name
  and the UUID the lookup found, and ending a claim needs the claim's
  generation. As registry methods, each would take what its earlier call
  produced as arguments, and every caller would carry what one call returned
  into later calls, where any value fits: another partition's, a deleted
  partition's, or another registry's. On a handle, what the earlier call
  produced is bound once, when the registry returns the handle, and no call
  takes it again. A standalone operation is correct for whichever partition its
  argument identifies, so it takes the name, the UUID, or the prefix directly; a
  UUID selects at most one partition of the registry's namespace (see [Names and
  UUIDs](#names-and-uuids)).
- **Why one type per holder.** What may be done with a partition depends on
  which call its holder made. The creation, holding the reservation,
  confirms or cancels it; a purge round, holding the claim, ends the claim;
  a registration is checked with `require_current`, and its partition is
  deleted through the registry, by name or by UUID. With one type, a
  registration would offer `confirm` and `cancel`, which on a live partition
  could only raise. With one type per holder, each type offers its holder's
  operations, and a wrong call is a type error.
- **Why the manager holds the reservation and the claim.** Creation (see
  [Creation](#creation)) and the purge round (see [Deletion and
  purge](#deletion-and-purge)) are written once, in the partition manager,
  for every owner, so an owner that creates and purges through its manager
  cannot confirm a partition its stores never created, skip a cancel, or end
  a claim with the wrong outcome.
- **Why role names, not state names.** A partition moves from pending to
  live through its reservation's `confirm`, and any caller can delete it at
  any time, without notice to whoever holds its reservation or
  registration. A name that states the partition's state ("pending",
  "live") is true as of when the handle was returned; a name that states
  the holder's role stays true, and after a deletion the handle's methods
  raise. The words follow known patterns: Try-Confirm/Cancel for the
  creation (reserve, then confirm or cancel), the stale handle for
  everyone else (`require_current`, `PartitionDeletedError`), and a leased
  work queue for a purge round (claim, then complete, progress, or fail).
- **Why no state fields.** A handle holds the partition's UUID, and a
  reservation and a registration also hold the partition's name as of the
  call that returned them. Whether the partition is pending, live, or
  deleted changes under every holder: a `live` field would be a snapshot,
  made stale by the creation's own `confirm`. The state is conveyed instead
  by the outcome of each call. `resolve` and `resolve_uuid` return a
  registration or `None`, or raise `PartitionPendingError`, and
  `require_current` raises `PartitionDeletedError` once the partition is
  deleted. `resolve`, `resolve_uuid`, and `require_current` each read the
  registry once, so getting a partition takes one registry call, and each
  fence check takes another.
- **What the owner gains.** An owner's handle on a tenant is built from one
  registration, whose UUID every store's records are under, and its fence is one
  call.

### Creation

An owner creates a partition in one of two ways:

- **It registers the partition, and each store's part is created when it is
  first needed.** The partition is live at once, and no process can leave it
  unfinished. The projects of the v3 API are to be created this way.
- **It reserves the name, creates the partition in every store, and confirms.**
  Nobody finds the partition before every store has it. The v2 API's projects,
  event memory's partitions, and semantic memory's partition are created this
  way.

#### Registered, with storage created when needed

`register_partition(partition_name)` is the registry's `register`: one
transaction, which calls no store.

`create_partition_storage(partition_uuid, partitioned_stores)` prepares some of
the manager's stores for being written to. It looks the partition up by its UUID.
If the partition is live, it runs the given stores' `create_partition` and
returns the registration. If no partition has the UUID, it creates nothing and
returns `None`. The owner calls it before it writes to those stores for the
partition, however often. One rule therefore serves a new partition, a store that
is added when partitions exist already, and a creation that stopped partway.

- **Nothing records which stores have a partition's storage.** Such a record
  could be wrong. Creating what is missing cannot. A repeated call costs a read of
  the registry, and in each store a read or a statement that changes nothing.
- **A partition without storage has no records yet, and is not a deleted one.** A
  store finds nothing in both cases, so the owner asks the registry which it is:
  `create_partition_storage` returns `None` for a deleted partition alone. A read
  of a live partition without storage answers that it is empty, and creates
  nothing. Work that took it for deleted would be skipped, and nothing would show
  it.
- **Each given store must be one of the manager's,** or the call raises
  `ValueError`: purge rounds would never reach another store.
- **A partition can be deleted between the check and the creation.** The storage
  that is then created is like a write that lands late, and the purge removes it
  (see [Fencing](#fencing)).

#### Reserved, then confirmed

The manager's `create_partition(partition_name)` reserves the name, which
mints the UUID and leaves the partition pending, creates the partition in
every store, and confirms the reservation, which makes the partition live.
When a store or the confirmation raises, or the creating task is canceled,
the manager cancels the reservation and raises the creation's own error; it
suppresses any error of the cancel, and the cancel's task logs an unexpected
one. A lookup of the partition before the confirmation raises
`PartitionPendingError`; the owner gets the partition by name afterward.

- The registry's primary key is the one arbiter: a racing creator on any
  process loses at the reservation, with `PartitionAlreadyExistsError`,
  before any store is called.
- A pending partition holds its name: `resolve` raises `PartitionPendingError`,
  which carries the partition's UUID and when it was reserved, and a creation
  under the name raises `PartitionAlreadyExistsError`. `None` from `resolve`
  means that no partition holds the name.
- A confirmation that committed before its failure was observed stands: the
  cancel raises `PartitionAlreadyConfirmedError` on a live partition and
  leaves it registered. The cancel runs in a shielded task, so task
  cancellation of the creation does not cut it short. A partition whose
  cancel fails, or whose creating process stopped, stays pending until it is
  deleted like any other, unless the cancel had committed.
- A partition is confirmed after every store has created it, so a partition
  whose storage cannot be created does not become live. Whatever a failed or
  interrupted creation leaves is recoverable: the partition's purge rounds
  reclaim it once the reservation is canceled or the partition is deleted.
  Every creation makes a new partition under a new UUID, so no storage is
  deleted and created again in place. The storage a store's partitions share
  is created by the store's `prepare`, each step idempotent, so a preparation
  that failed partway is completed by the next (the
  [Qdrant](qdrant_vector_store.md) and [Milvus](milvus_vector_store.md)
  documents say how).
- A partition deleted while the stores create it is not marked live, since
  the mark is conditional on its UUID: the creation raises
  `PartitionDeletedError`.

Getting and creating are separate calls. Getting reads the registry: a live
partition is returned, and a pending one is reported with
`PartitionPendingError`. A creation that stopped partway, with its process,
leaves its partition pending until the partition is deleted. Whether and
when to give up on a creation is its caller's decision: the caller deletes
the pending partition with `unregister_uuid`, by the UUID
`PartitionPendingError` carries, and creates the name again. If the creation
that the caller gave up on is still running, its `confirm`, conditional on its
own UUID, raises `PartitionDeletedError`. Deleting by the UUID leaves alone a
partition that another caller registered under the name later.

A caller that gets a name and creates the partition when none holds it
composes the two itself, as read-then-create retried a bounded number of
times. A live partition is returned. A pending one is another creator's, so
the caller waits for it rather than creating. No partition means create,
then read again. The caller tries again when a creation finds the name taken
by a racing creator, or the partition deleted by a racing deleter while the
stores created it, and when the read after a creation finds no partition
because the partition was deleted after the creation. Once the attempts run
out, it raises `PartitionPendingError` if the last attempt found the
partition pending, and `PartitionCreateAttemptsExhaustedError` otherwise.

### Fencing

A handle is bound to the partition whose registration it was built from.
Every operation on the handle with valid arguments that begins after that
partition is deleted raises `PartitionDeletedError`, and a partition created
again under the same name is a new partition the old handle cannot reach.

The owner fences each of its operations with the partition's registration.

- A handle reaches the registry through its registration.
- A deleted partition's records stay until a purge round claims its tombstone,
  after the retention, so a read in flight when the deletion commits still
  finds the partition's records and returns what it would have returned had
  the partition not been deleted, and no state partway through a deletion.
- Stores, SQL ones included, check nothing themselves. No lock on the
  registry, and no lock within a process, is held across a store's call or
  transaction.

A write can still land in a deleted partition, when the deletion commits while
the write is in flight, and so can the creation of its storage in a store. What
follows holds for both. No store refuses it, and no query begun after the
deletion returns it, so the purge reclaims it, which is why a tombstone waits
out a retention before its purge starts. The retention is chosen to exceed how
long a write can be in flight after the owner's check that admits it. That
time has three parts: the operation's own work before it writes, such as
segmenting, deriving, and embedding an encode's events; the time the client
allows the write, such as a remote store's request timeout or, on PostgreSQL,
the driver's `command_timeout`; and the time a backend can take, after the
client stops waiting, to apply a write it has received (see
[purge](vector_store_purge.md#tombstones)). The server's configuration checks
the retention against one of these parts, a Qdrant or Milvus store's request
timeout (see [Event memory on the registry](#event-memory-on-the-registry));
that the retention also exceeds the other parts is assumed. A process paused,
or an event loop stalled, between its check and its send or commit is outside
this design.

### Deletion and purge

The manager's `delete_partition(partition_name)` is the registry's
`unregister`, and its `delete_partition_uuid(partition_uuid)` is
`unregister_uuid`: one registry call, after which the partition is
unreachable and its tombstone is queued. A creation under the name mints a
new UUID at once, so a re-created tenant starts empty.

The retention is a parameter of the namespace's registry, measured on the
database clock from the tombstone's `enqueued_at`. The manager's
`run_purge_round()` claims the claimable tombstone that came due first
(`claim_tombstone`) and works through its stores in two steps. It runs every
store's `purge_partition`. While the purge is not finished in every store, it
records the claim's `progress`, and the tombstone stays due and is claimable
at once. Once the purge is finished in every store, it runs every store's
`drop_partition` and records the claim `complete`, and the registry deletes
the tombstone. When a store raises, the round records the claim's `fail`, so
the registry's backoff applies, and raises the store's error. The SQL registry
retries without end a tombstone whose rounds keep failing, at most the longest
backoff after each failure, and `reserve` rejects the tombstone's UUID until a
round completes it. When a round's task is canceled, or its process dies,
before the round ends its claim, the claim stays as it is: its attempt counts,
and the tombstone is claimable again once the lease and then the backoff have
passed. A store keeps whatever progress its purge needs between calls in
storage that its drop removes, such as the segment store's cursor in the
partition's row of `segment_store_pt`.

A tombstone's lease and backoff are stored as one `claimable_at`, the
earliest time a claim may take it again: a claim sets it to the claim's
lease end plus the backoff for its attempt, a failure sets it to the end of
the backoff, and progress clears it. The retention stays its own condition,
computed from `enqueued_at` when the claim runs, so a change to it reaches
every queued tombstone and no retry schedule can shorten it. The index on
(`partition_namespace`, `enqueued_at`) lets the claim read one range, oldest
deletion first; the claim skips tombstones whose `claimable_at` has not
passed.

After a tombstone's insert, its writes are the claims on it and the ends of
those claims. A claim advances `claim_generation`. Each end of a claim is
matched on the claim's generation and advances it (`progress`, `fail`) or
deletes the tombstone (`complete`), so an end takes effect once, and only
under the latest claim; any other end raises `TombstoneClaimStaleError`,
which the partition manager logs (see
[purge](vector_store_purge.md#the-lease)). The protocol depends on every
write to a tombstone after its insert advancing `claim_generation` or
deleting the tombstone: a write that left the generation as it was would
let an earlier claim's end take effect after it.

**A round on a manager that lacks a store** would delete the tombstone, and leave
the partition's records in that store for good. A `MissingStoresGuard`, given to
the manager as one more store, prevents that. It is built with a function that
finds the names of whatever has stores that the manager was not given, such as
registered memories that the process does not serve.

- Its purge has nothing to do, so rounds go on until every other store is empty.
- Its drop raises `StoresMissingError` while anything is missing. The other
  stores' drops run all the same. The round fails like any round in which a store
  raises, so the tombstone stays and backs off.
- A later round completes the tombstone, on this process once nothing is missing,
  or on one that has every store.

The guard asks in each round, since a memory can be registered while the process
runs. That misses nothing if a memory is registered before it creates any
storage. A store that holds records of the partition then belongs to a memory
that was registered before the partition was deleted, and so before the round.

### Event memory on the registry

- Event memory takes a partition registry and two stores, the segment store
  and the vector store, and builds its partition manager over both. Every
  session's event memory partition is in that registry's namespace. Each store
  holds a tenant's records under the partition's UUID. The segment store keeps
  one row per partition in `segment_store_pt`, with its payload codec
  configuration and, during its purge, its cursor, and no name.
- Event memory's `create_partition`, `get_partition`, and
  `delete_partition` address its partitions by name through its manager.
  `get_partition` resolves the name and gets each store's handle on the
  registration's UUID; it returns `None` when either store finds nothing
  under the UUID, since a purge round drops a deleted partition from both
  stores and one store's drop may land before the other's. Event memory's
  handle on the partition pairs the two stores' handles with the
  registration that fences it.
- The server's resource manager builds a registry object on each call of its
  `get_partition_registry`. On the first such call for a namespace in a
  database, it starts that object and runs the namespace's purge rounds
  (`_run_purge_rounds_forever`) on a separate `PartitionManager` over the
  stores passed to that call, in a background task, until the resource manager
  closes. Later calls return objects that are not started; each is the same
  registry as the first, and the SQL registry's `startup` does nothing.
- The service locator builds event memory over the deployment's two stores,
  gives the resource manager the same two stores for the namespace's purge
  rounds, and gets a session's partition by get-or-create (see
  [Creation](#creation)). It names a session's partition by the session id
  when the id is a valid name, and by the id's hash otherwise. Preparing
  storage (`prepare_event_memory_storage`) builds the namespace's registry
  with `build_partition_registry` and calls its `prepare`; that registry is
  not started and runs no purge rounds.
- Event memory's deployment configuration
  (`episodic_memory.long_term_memory`) names the registry's database
  (`partition_registry`, required for the event backend) and sets the
  retention (`tombstone_retention_seconds`). Every session's partition is
  registered in that database and has that retention. When the deployment's
  vector store is Qdrant or Milvus, the configuration refuses a retention
  below a floor computed from that store's request timeout (see
  [purge](vector_store_purge.md#tombstones)). It checks no other part of how
  long a write can be in flight (see [Fencing](#fencing)).
- A further derived index is a further store in event memory's manager and
  handle, with no schema change and no change to the registry.

Semantic memory's vector-store backend keeps one partition, which it does
not delete. It gets the partition named `semantic_memory` in the namespace
`semantic_memory` through a manager over its vector store, by get-or-create
(see [Creation](#creation)), and builds its storage on the vector store's
handle on the registration's UUID. Semantic memory's resource manager gets
the registry from the server's resource manager, which runs the namespace's
purge rounds over the same store. When semantic memory's resource manager
prepares storage, it creates the partition through a manager over the
registry it prepared, which is not started and runs no purge rounds. The
registry is in the SQL database that semantic memory's vector backend uses,
so semantic memory takes no registry setting. The namespace's tombstones
are those of failed or canceled creations, since its one partition is not
deleted, and its retention is fixed in semantic memory's code.

### Other owners

The registry knows nothing of what owns a namespace or what it keeps, so any
component that keeps its tenants' data under partition UUIDs, in stores or
in any other resource it partitions by them, owns a namespace the same way:
it builds a partition manager over the namespace's registry and its stores.

### Comparison with a catalog in the stores' database

A catalog kept in the same SQL database as the records it catalogs can fence
a write in the write's own transaction: the write holds the partition's
catalog row under a shared lock, and a deletion, which locks the row
exclusively, waits for the write. Such a catalog has a bounded mint loop, a
locking re-check of the purge queue in the reserving transaction, an
idempotent deletion that queues a tombstone, and a purge claim under `FOR
UPDATE SKIP LOCKED` on PostgreSQL, and so does the registry. The registry
differs where a store is remote:

- Deletion is `DELETE ... RETURNING` followed by the queue insert. No write
  to a remote store holds the partition's row, so the deletion does not wait
  for such writes.
- A write is fenced by the owner's reads of the registry, since the write is
  not in the registry's database and no lock can span it.
- The purge works on one tombstone per call, and each store deletes in the
  way that measured best on its backend.
- The purge claim is a lease, committed before the round, rather than the
  round's own transaction, since the round's work is remote.
- A tombstone waits out a retention, since a remote write can land after
  the deletion.

## Decisions

- **One identity per partition, minted by the registry.** Every store holds
  a partition's records under its UUID, so what one store still holds of a
  deleted partition belongs to no other partition, and no order between
  stores matters.
- **The partition manager runs the lifecycle; the registry is the catalog.**
  Creation and the purge round are written once, in the manager, for every
  owner, so owners do not repeat them or their task-cancellation handling, and
  an owner that creates and purges through its manager cannot miss or reorder a
  step. The registry holds names, UUIDs, and tombstones and calls no owner
  code, so it serves any owner whose resources are partitioned by UUID, stores
  or not. By the stores' contract, a round that finds the purge finished in
  every store proves the partition's records gone from shared storage, so the
  registry tracks no per-store progress.
- **The manager takes the owner's stores as one iterable.** Each step runs
  on every store in it, so a manager cannot skip one of its stores in a step,
  and the rule for running a step on several stores is written once. Where a
  store returns a handle, the owner gets it itself, on a registration's UUID,
  since each store's handle has its own type (see "The manager returning typed
  handles" under [Handles and lookups](#handles-and-lookups)).
- **A later step of a sequence that an earlier call began is a method of the
  handle that call returned.** The handle carries what the earlier call
  produced, so a caller cannot hand a UUID or a claim's generation to the
  wrong partition or registry. Standalone operations, deletion among them,
  are registry methods and take a name, a UUID, or a prefix. The reasons are
  in [Handles](#handles).
- **The registry is given its namespace, and the owner is given its registry.**
  Event memory takes its registry already bound to a namespace, so a library
  user can run several event memories side by side.
- **Purge and drop are separate steps.** A purge deletes records from
  storage the partition shares with other partitions, over one call or many,
  until the purge is finished; a drop removes the storage the partition keeps
  for itself. A purge round drops once the purge is finished in every store,
  so the drop removes the last of the partition from every store.
- **The owner fences each operation by its registration.** One liveness and
  late-write mechanism serves every store, the registry can live in a database
  apart from the stores', and an operation checks its registration the same
  way whatever number of stores it calls.
- **Lookup and deletion each take a name or a UUID** (see [Names and
  UUIDs](#names-and-uuids)).
  - By name, a caller that holds only a name deletes in one registry call,
    and the name is resolved to its partition's UUID inside the deleting
    transaction.
  - By UUID, a caller that found a partition and worked on it before
    deleting it deletes that partition. Deleting by name after a lookup lets
    a deletion and a re-creation of the name, both committed between the
    caller's lookup and its deletion, turn the caller's deletion onto the
    newer partition. Minting a fresh name for each partition avoids that for
    callers that choose their names; a caller whose names come from its
    users reuses them.
  - `PartitionPendingError` carries the pending partition's UUID, so a
    caller that met a pending partition deletes that one. The lookup reads
    the UUID with the row's state, so reporting it costs no extra read.
  - Lookup by UUID serves work that holds a partition's UUID and no name
    (see [Names and UUIDs](#names-and-uuids)). `resolve_uuid` returns the
    same handle `resolve` returns, so the UUID is bound once there too.
  - Deletion through the registration handle is weighed under [Handles and
    lookups](#handles-and-lookups).
- **Getting reads; creating is a separate call.** A lookup of a pending
  partition does no work on it, and a caller that gets or creates waits for
  it (see [Creation](#creation)). The registry cannot tell a running
  creation from a stopped one, so a creation that stopped partway stays
  pending until a caller deletes it: the registry offers the deletion and
  holds no policy on when to give up.
- **A partition whose stores can be created later is registered live.** A pending
  state would say that every store has the partition, which stops being true when
  a store is added. It would also need something to finish the creations that
  stopped. Without it, there is nothing to finish.
- **A guard among the stores ends no purge early, and the registry stays as it
  is.** The registry knows no stores, and a round that raises already keeps its
  tombstone and backs off. The guard raises in the drop, not in the purge. A raise
  in the purge would fail every round, so the other stores would purge one batch
  per backoff and never be dropped.
- **`list_partitions` selects partitions by name prefix.**
  - The registry records every registered partition. The transaction that
    reserves a name writes the partition's row, and the transaction that
    deletes the partition deletes the row. `list_partitions` reads those
    rows, so it can return every registered partition, pending or live. An
    index of the partitions kept anywhere else is written in a transaction
    of its own, so it can differ from the registry. [Listing](#listing)
    describes two such indexes: one that a store of the namespace keeps, and
    one that each owner keeps on top of the registry.
  - A prefix is a string the owner chooses, so the registry needs no
    knowledge of what a name means, and `list_partitions` works for any
    owner's way of grouping by name.
  - Selecting by something other than the name, such as an attribute that
    an owner keeps for each partition, would put owner data in the registry,
    and keeping each call bounded by its limit would need an index on that
    field. An owner with that need keeps a table of that data and calls
    `resolve` with each name it finds there.
- **`list_partitions` returns pending partitions as well as live ones.** A
  pending partition keeps its name until it is deleted. The caller that
  started the creation, or an operator, decides whether the creation was
  abandoned, and then deletes the partition with `unregister_uuid`, by
  `ListedPartition.partition_uuid`, which leaves a partition registered
  under the name later alone. `list_partitions` is where they find it.
- **A hierarchy of partitions needs no operation of its own from the
  registry.** Suppose an owner wants groups of partitions that it deletes as
  a unit. It can register each group as a partition in one namespace, and
  register the group's members in a second namespace, under names that start
  with the text of the group partition's UUID. Every UUID's text has the
  same length, so that text is the group's prefix as it is. A request would
  reach a member by resolving the group's name to the group's UUID and
  building the member's name from it. Unregistering the group's name is one
  transaction. After it, resolving the group's name finds no partition, so no
  request that begins by resolving it reaches a member. The owner would fence
  its operations on a member with the group's registration as well, so that a
  request that resolved the group before the deletion fails too. The members
  would be deleted by a store of the groups' namespace. When a purge round
  purges a group's UUID from that store, the store would call `list_partitions`
  on the members' namespace with the UUID's text as the prefix, delete each
  member returned with `unregister_uuid`, by its `partition_uuid`, and repeat
  until a call returns no members. Every call would start at the prefix, so the
  store would also find a member whose creation was running when the group was
  deleted. A group created again under the same name gets a different UUID,
  so the store's calls for the old UUID would return none of the new
  group's members. A deeper hierarchy repeats the same arrangement, and the
  registry stores nothing about it.
- **A call's result is bounded by its limit.** Every call passes a limit and
  returns at most that many partitions. The read asks for names inside the
  prefix's range, in the order of the primary key, so the database can
  serve it from the primary key without reading the rest of the namespace.
  The database's planner chooses how to run the read. When a call returns fewer
  partitions than its limit, no partitions remain in its range after the ones
  it returned.
- **The order of names is declared on the name column.** `list_partitions`
  computes a prefix's range in the order of the names' UTF-8 bytes and reads
  that range from the primary key, so the primary key has to be in that
  order. On PostgreSQL the column is declared with the `C` collation, and
  the primary key's index and every comparison of names use it. On a name
  column whose collation sorts names in another order, such as `en_US.utf8`,
  the names with a prefix are not always one range of the primary key, and
  `list_partitions` can return wrong results. `prepare` leaves a table that
  exists as it is.
- **A `ListedPartition` is data, not a handle.** It reports whether the
  partition was live at the moment of the read that listed it, and it has no
  operations. Acting on a listed partition starts from its UUID, which the
  caller holds, so the operations are registry methods (see
  [Handles](#handles)): `resolve_uuid` returns the partition's registration,
  and `unregister_uuid` deletes it and leaves a partition registered under
  the name later alone.
- **Whether a partition is live is a boolean**, in `partition_registry_pt` and
  in a `ListedPartition`. It records one fact: whether the partition's
  reservation has been confirmed. A registered partition is pending before the
  confirmation and live after it. Unregistering a partition is one
  transaction, so no read sees a partition partway through its deletion, and
  no third value is needed for one. How to represent further states is left
  until one is needed.
- **`prepare` creates the registry's tables when missing**, as a store's
  `prepare` creates its own durable resources idempotently; `startup`
  creates nothing.

## Alternatives considered

### Catalog placement

- **Keep the catalog in the backend.** Neither Qdrant nor Milvus has a
  transaction, so neither can delete a partition's entry and queue its
  tombstone in one step.
- **Process-local locks.** They serialize within one process, and any
  process may serve any partition.
- **Each store keeps its own catalog.** Each store is safe on its own, and a
  memory spanning several composes them by name, with the problems above.
- **The segment store mints for the other stores.** It is the same design
  one level down: the segment store would take the registry's operations,
  with a purge round that calls back into its owner for the other stores.
  The registry would then live inside one data store, which drives its
  peers' deletion; the remote-safe purge (leases, retention, backoff), which
  the segment store's single-transaction purge lacks, would be built again
  there; and a memory system without a segment store could not use it.
- **Keeping a partition's name beside its UUID in each store's records**, as a
  Kubernetes owner reference keeps an owner's name and UID, and Kubernetes'
  garbage collector reads the owner by name and compares UIDs. Every store
  would then hold names, and every caller would have to compare the UUIDs
  after looking the partition up by name, and one that did not would act on a
  later partition registered under the same name.
- **The UUID as the only identifier**, with names resolved elsewhere. Every
  caller would then keep a mapping of its own from names to UUIDs and keep
  its names unique, or a layer above would keep the mapping and need pending
  and deleting states and recovery of its own, repeating the registry's
  lifecycle.

### Lifecycle

- **Each owner sequences creation and purge itself**, holding the
  reservation and the claim. Every owner then repeats both sequences and the
  cancel after a failed or canceled creation, and one that misses or
  reorders a step, such as confirming before every store has created the
  partition, leaves the stores out of step.
- **The registry runs the owner's steps**, taking the owner's creation and
  purge round as callbacks on each call, or bound once when it is built. The
  registry then calls out to owner code, and, with callbacks on each call,
  its methods that create and purge differ from the others by taking a
  callback. A callback bound at construction closes over the owner's stores,
  which the owner also holds, with nothing able to check that the two match.
- **The registry over the owner's store.** The registry is built over one
  `PartitionedStore`, runs its steps itself, and carries the store's handle
  in each registration; an owner with several stores composes them into one
  store. The owner then reaches its stores through the registry, which wraps
  them, a composite store exists for the registry alone, and an owner that
  reads anything else from its stores, such as the vector store's schema,
  depends on the store and on the registry over it.
- **A composite store per owner**, running each step on the owner's stores,
  under a manager of one store. Each owner with several stores writes the
  fan-out again, and each of its methods can leave a store out, where the
  manager runs every step on every store it was given.
- **Stores register their creation and purge handlers with the registry, which
  tracks each store's progress.** The registry would have to know the stores,
  and record each one's progress for each partition. A purge is safe to
  repeat, so a round can ask every store again, and the record would save only
  the calls to stores that have finished.
- **One purge step that also removes the partition's own storage.** Each
  store's purge would delete its records and then, once none remain, its
  own storage. One call then does two kinds of work, and one store's own
  storage is removed while another store's purge is not yet finished.
- **A release for the claim of a round whose task is canceled**, taking its
  attempt back and leaving the tombstone claimable at once. Without it, such
  a round counts its attempt and delays its tombstone like a round whose
  process died (see [Deletion and purge](#deletion-and-purge)), so one rule
  covers every claim left unended. Nothing important rests on the release,
  since a round is safe to repeat, and it can be added later on the same
  columns, with no schema change.
- **A background job that finishes pending partitions**, claimed under a lease as
  a tombstone is. It would finish what a stopped creation left. A partition would
  still have to wait for the slowest of its stores, its callers would have to
  handle one that is not ready, and a store added later would need another
  mechanism.
- **Storage first, registry last**, with no pending state. A creation that
  stops before it registers, or that loses the race for the name and stops
  before it drops what it made, would leave storage that nothing records, so
  nothing would purge it. The costs of reserving first are the confirmation's
  write to the registry and the pending row that a crash leaves, whose
  partition is deleted like any other.
- **An in-transaction fence in the SQL stores.** A SQL store would check
  liveness in the same statement as each read and, while it writes, hold a
  lock that a deletion of the partition waits for, so no SQL write would land
  late. With the registry's tables in the same database, the store would do so
  through a predicate the registry supplies. It would prevent late SQL writes,
  at the cost of placing the registry in that database. It cannot cover a
  store outside that database, so an owner with such a store would need both
  mechanisms (see [Comparison with a catalog in the stores'
  database](#comparison-with-a-catalog-in-the-stores-database)).
- **Namespaces fixed by each memory system.** A library user could then run
  no more than one owner of each memory system per registry database.
- **The owner checking its registry's namespace.** The mistake to catch is
  that two processes meant to share partitions use different namespaces, and
  an owner cannot see the namespace that another process uses. A namespace
  kept apart on purpose also looks the same as a misconfigured one.

### Handles and lookups

- **The manager returning typed handles**, taking a tuple of stores and
  returning a tuple of their handles. Python's types cannot map a store's
  handle type over a variable number of stores, so it needs an overload per
  number of stores and a cast or an implicit `Any` inside.
- **Tombstone claims as plain data**, ended by registry methods that take
  the claim. The registry returns handles for reservations and
  registrations, so the registry's callers would learn two patterns, and a
  claim could be handed back to another registry.
- **Records in place of handles**: a lookup returning one record type with
  the partition's state as a field, and `mark_live(partition_uuid)` in place
  of the reservation's `confirm`. Lookups that report a resource's state as
  a field of one record type are common: DynamoDB's `DescribeTable` returns
  a `TableStatus` such as `CREATING`, `ACTIVE`, or `DELETING`, and a Spanner
  instance's state is `CREATING` until it is `READY`, while the creator holds
  the separate `Operation` that `instances.create` returned, as a creation
  here holds its reservation. Confirmation stays with the creation, which
  confirms after every store has created the partition; a `mark_live` any
  caller can call with a UUID could make live a partition whose storage was
  never created. A state field on a registration would add nothing, since the
  registration's type already says what the lookup found; a state field would
  carry information if the reservation and the registration both became
  records. The lookup's outcome, a registration or `PartitionPendingError`,
  is a snapshot just as a field would be.
- **One handle type for every state**, returned by `reserve` and by the
  lookups alike. It would offer `confirm` and `cancel` on a live partition,
  and need a state field or an extra read to tell the two apart.
- **Handle types named by state** (`PendingRegistration`,
  `LiveRegistration`). A state name stops being true once someone deletes
  the partition; a role name stays true.
- **Getting by a lookup and a separate liveness read.** Getting would take
  two reads of the registry instead of one.
- **Deletion through the registration handle**, a `Registration` method in
  place of the registry's deletions. A caller that holds only a name would
  look the partition up first, which makes two registry calls instead of one,
  and a pending partition, for which a lookup raises `PartitionPendingError`
  and returns no handle, would have no handle to delete through. For the
  handle's method to cover a pending partition, a lookup would have to return
  that partition's reservation, whose `cancel` deletes it, and that is
  rejected too (the next alternative). Keeping deletion by name on the
  registry beside the handle's method saves the lookup but splits one
  operation across two objects: the handle for a partition the caller found,
  and the registry for a name alone.
- **A lookup that returns a pending partition's reservation**, so that
  another process can finish or cancel a creation whose process stopped.
  Deleting the pending partition with `unregister_uuid`, by the UUID
  `PartitionPendingError` carries, and creating it again does the same: a
  lookup of a partition before its confirmation raises, so a pending
  partition holds only what its creation wrote. The retry loses the UUID,
  which nothing depends on, and what the first creation wrote, in place of
  which the new creation writes its own. Returning the reservation would also
  need guarantees the registry does not give:
  - The registry cannot tell a creation that is running from one that
    stopped, so a second holder of the reservation would act beside a
    creation that may still be running. A creation's own `confirm` could
    then find its partition already confirmed by the other holder, an
    outcome no creation meets while the reservation has one holder.
  - Confirming is correct after every store has created the partition, so
    the reservation could be returned only inside the partition manager, by
    an operation that runs every store's `create_partition` again before
    confirming. A store's contract already requires `create_partition` to be
    safe to repeat and to run on several processes at once; the manager would
    no longer call it once per partition.
  - A lookup would return a reservation or a registration, or a separate
    method would return the reservation alone, for a capability that
    deletion and creation already give.

  A stopped multipart upload in S3 is given up the same way: a client with
  permission aborts it by its upload ID. S3 also lets another client complete
  the upload, and PostgreSQL lets a session other than the one that prepared a
  transaction commit it, because S3 keeps the uploaded parts and PostgreSQL the
  prepared transaction's work; a pending partition holds no such record of its
  stores' creations.

### Listing

- **Returning the whole namespace, with no prefix, cursor, or limit.** Every
  call would read every name of the namespace, even when its caller wants a
  few of them, and the caller could not bound the size of the result.
- **An index that a store of the namespace keeps.** The store would write a
  partition's entry in its create step and delete the entry in its drop, so
  the index would be created and deleted by the same steps as the rest of
  the partition's data. A store's create step runs after the registry has
  reserved the partition's name. The entry cannot be written earlier: the
  registry mints the partition's UUID in the reservation, and a store is
  called with that UUID. A creation that stops between the reservation and
  that step leaves a pending partition that has no entry. No read of the
  index returns that partition, although the partition keeps its name until
  it is deleted, so the caller or operator who would delete it cannot find
  it there. In a hierarchy, the store that deletes a group's members would
  not find that member, and the member would outlive its group.
- **An index that each owner keeps on top of the registry:** a table of its
  partitions' names that the owner writes itself, apart from the partition
  manager's steps. Such a table can be kept complete and accurate with three
  mechanisms, if it has a row for each creation and not for each name. With
  one row per name, a deletion that removes its row late removes the row of
  a partition created since under the same name. The owner writes a
  creation's row before it reserves the partition's name, so that the table
  has pending partitions. The owner checks every row against the registry on
  each read, so that a read returns registered partitions alone. The owner
  deletes a row after its partition is deleted. The table can also hold
  whatever else the owner selects by, such as an attribute or a creation
  time, which a name prefix cannot express. Every owner that lists its
  partitions would build the table and all three mechanisms. In a hierarchy,
  every level would build them, and the store that deletes a group's members
  would find the members in that table, so a member that the table lacks
  would outlive its group. A registry operation that resolves many names in
  one call would reduce the number of registry reads such an owner makes on
  each read of its table. The owner would build and maintain the table all
  the same. `list_partitions` gives an owner that selects by name a complete
  list without the table or its mechanisms, and an owner that selects by
  something else can keep such a table beside it.
- **A group column beside the namespace**, with partitions listed by
  equality on it. This needs no prefix matching. It gives every owner
  exactly one level of grouping, whereas a prefix supports any number of
  levels without a column.
- **Matching the prefix with a pattern** (`LIKE`). PostgreSQL turns a prefix
  pattern into a range of the primary key, as `list_partitions` does itself,
  if the column has the `C` collation and the planner knows the pattern's
  value. A prepared statement's generic plan does not know the value, so it
  has no range to read and checks the names of the namespace one at a time.
  On SQLite a pattern matches ASCII letters without regard to case, so it
  returns names that do not start with the prefix. A pattern also needs the
  wildcard characters in the caller's prefix escaped. Selecting the range
  directly gives the same result on both databases under every plan.
- **Naming the collation in each query** (`partition_name COLLATE "C"`),
  with the column left in the database's collation. Every comparison in the
  query would then be by bytes, whatever collation the column has. The
  primary key's index is in the column's collation, so PostgreSQL cannot use
  it to read a range in another one.
- **An opaque continuation token in place of `after`.** A token could carry
  more than a name, for example a position after the last member of a
  group, or the snapshot to read, and the registry could change what a
  token contains without a change to callers. The registry needs none of
  these, so a token would carry a name alone. A name as the cursor has no
  expiry, and a caller can begin a listing after any name.
- **A cap on the limit, set where the registry is built.** Every call already
  passes a limit, so the caller bounds each call. How many partitions a call
  should return at once depends on what the caller does with them. A cap would
  be a bound chosen by code that does not know the caller's use.
- **A default limit.** A service that enforces a maximum on its callers can
  use that maximum as the default. The registry enforces no maximum, so a
  default would be an arbitrary number. Passing the limit also tells the
  caller when a listing has ended: at a call that returns fewer partitions
  than the limit. A caller that did not know the limit would need one more
  call, which returns none.
- **A negative limit treated as zero.** A negative limit is a mistake in the
  caller. An empty result would look like a prefix with no partitions, and
  the mistake would go unnoticed. Raising reports it.
- **A delimiter argument that collapses names into groups**, so that a call
  returns each group once in place of each of the group's members. It is left
  until an owner needs it, since it can be added without a change to the
  tables. Every member of a group sorts before the string made from the
  group's prefix by replacing its final delimiter with the character whose
  code point is one higher, so one read on the primary key that begins at that
  string returns the first name after the group.
- **Returning each listed partition's registration time, or how long it has
  been pending.** It is left until a caller needs it; the error for a pending
  partition already gives the time it has been pending since. A call that
  returned the duration would compute it in its own read, from the database's
  clock, which also sets `registered_at` when the name is reserved, because a
  caller that subtracts `registered_at` from its own clock's time gets a
  duration that includes the difference between the two clocks.

## Consequences

- A fenced operation reads the registry once, or twice when it writes,
  however many stores it calls; getting a partition reads it once. Each of
  these reads is one indexed read on the registry's database.
- A deleted tenant's records stay in the stores until its purge, after the
  retention; they are unreachable from the deletion's commit.
- A registered partition is live, and can lack storage in any store. Whoever reads
  a store for it treats that as empty.
- A purge waits, without limit, while its manager lacks a store that the guard
  reports. The stores it has are emptied meanwhile.
- A store's partitions are created by its owner's partition manager, purged
  and dropped by the purge rounds of a manager over the same stores, and
  read and written by its owner.
- Stores address partitions by UUID.
- A call to `list_partitions` reads the registry at most once and returns at
  most `limit` partitions from the prefix's range of the primary key. A
  listing of more partitions than one call's limit is several calls, each a
  separate read.
- Since no operation renames a partition, a partition whose group is part of
  its name is in that group from its creation to its deletion.
