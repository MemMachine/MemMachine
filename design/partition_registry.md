# Partition registry: one identity and lifecycle for a memory system's tenants

## Problem

A memory system keeps each tenant's records in several stores, and some of
those backends hold records and nothing that can arbitrate between
processes. Qdrant and Milvus have no transactions, no unique constraints, and,
until Qdrant 1.16, no conditional writes. A catalog kept inside such a
backend, with process-local locks around it, cannot decide anything across
processes:

- **Creation races.** Create is a read, then a write. Two processes creating
  the same name both succeed: Qdrant's upsert lets the last writer win, and
  Milvus's `insert` does not enforce primary-key uniqueness, so it keeps two
  live entries.
- **Deletion does not end a partition.** When the name is the tenant
  discriminator on every record, a handle held in one process keeps writing
  into a partition another process deleted and created again under the same
  name (#1563, reproducible sequentially, without a race).
- **Deletion races with writes.** A filter-delete by name is outlived by a
  write in flight during it.

With a catalog in a relational database, each store is safe on its own. But
when each store keeps its own catalog of partitions and mints, in its own
loop, an identifier for each partition created under a name, a memory system
whose tenants span several stores composes the stores' partitions by name.
Event memory keeps events, segments, and derivative links in the
segment store and the derivatives' vectors in a vector store, and further
derived indexes (text, a graph) would add more stores. Composed by name:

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
arbitrate it: a relational database, reached through SQLAlchemy. One
registry per partition namespace holds the catalog of its owner's tenants. A
partition has a *name*, which the memory chooses and may reuse, and a *UUID*,
which the registry mints for that partition alone; deleting a name and
creating it again makes a new partition with a new UUID. Every store of the
memory holds a partition's records under its UUID. Stores keep no catalog of
their own and mint nothing, and a backend keeps only records, each carrying
the UUID of the partition that wrote it. Partitions are isolated from one
another, including partitions created under the same name: records written
to one are never read from another, so a name created again starts empty in
every store.

Each partition's lifecycle is run by a partition manager, which the
namespace's owner builds over the namespace's registry and the stores that
hold its partitions. The manager creates a partition in every store between
reserving its name and confirming it, and purges a deleted partition from
every store under a claim on its tombstone. The registry is the catalog
alone: it holds names, UUIDs, and tombstones, calls no other code, and holds
none of the owner's resources, so an owner may partition stores or any other
resource by its UUIDs. The registry addresses partitions by name, except
`resolve_uuid` and `unregister_uuid`, which look a live partition up and
delete a partition by its UUID, and the stores address them by UUID.

### Roles

- **The registry** belongs to one *partition namespace*: a scope of partition
  names, chosen by whoever builds the namespace's owner and shared by every
  process serving it. It arbitrates creation, answers a live partition's
  registration by its name or its UUID, lists the namespace's partitions by name
  prefix, makes deletion by name or by UUID one transaction, queues each
  deleted partition as a tombstone, and hands out claims on due tombstones
  under leases, with backoff.
  It knows partition names, UUIDs, and tombstones, and nothing of the stores.
  `PartitionRegistry` (`common/partition_registry/`) is the ABC; its by-name
  methods check the name and run the catalog steps an implementation supplies,
  and `SQLAlchemyPartitionRegistry` is its one implementation. It supports
  PostgreSQL and SQLite 3.35 or newer (for `RETURNING`), and its params refuse
  any other dialect or an older SQLite.
- **The partition manager** (`PartitionManager`) is a namespace's partitions in
  every store that holds them. It creates a partition (reserve, create in every
  store, confirm or cancel), resolves and deletes partitions by name or by
  UUID, lists them by name prefix, and runs purge rounds (claim a
  tombstone, purge from every store, drop once no store finds records, and end
  the claim). Each step runs on every store at once: every store finishes, each
  error is logged, and the first is raised, so the stores that answer keep their
  progress while another is down.
- **The owner** is the memory system. It holds its stores and the
  namespace's registry, builds its partition manager over them, creates,
  gets, and deletes partitions through the manager, builds its handle
  on a live partition from the partition's registration and its stores'
  handles on the registration's UUID, and fences its operations.
- **A store** is a `PartitionedStore`: it holds records under partition UUIDs,
  creates the storage a partition keeps for itself, purges a deleted
  partition's records from storage shared with other partitions, and drops
  the partition's own storage, each when a partition manager calls it. How a
  partition's records are read and written is the store's own: the segment
  store and the vector stores each answer their own handle on a UUID. Nothing
  in the registry assumes how a backend lays records out. Qdrant and Milvus
  keep every partition of a store in its one native collection, so a
  partition has no storage of its own to create or drop. A store on a
  backend with a unit per tenant, such as a Pinecone or turbopuffer
  namespace, a Chroma collection, or a Weaviate tenant, makes the
  partition's unit when it creates the partition, after the reservation has
  minted the UUID that names the unit, and removes the unit when it drops
  the partition.
- **`Reservation`, `Registration`, and `TombstoneClaim`** are handles on one
  partition (see [Handles](#handles)).
- **Whoever builds the registry owns its lifecycle.** That builder starts the
  registry, runs its purge rounds through a partition manager over the
  owner's stores, and hands the registry over, started, to whoever builds the
  owner over the same stores. The resource manager does this for event
  memory and semantic memory: it answers every request with a registry of the
  namespace the request names, and starts a namespace's registry, with purge
  rounds over the request's stores, on the first request for it. The owner
  never starts or stops it: an owner that started a registry it was given
  would own a lifecycle it does not control.

A namespace is chosen by whoever builds its owner, not fixed by the memory
system, so a library user may give several owners namespaces of their own,
such as several event memories per tenant. The server fixes its own in its
wiring, beside its vector stores' names: `event_memory` for every session's
event memory partition, and `semantic_memory` for semantic memory's one
partition. The registries of every namespace share two tables (see
[Tables](#tables)), so several owners keep their registries in one database,
and two registry objects under one namespace on one database are one
registry.

Every partition manager of a namespace, in any process, must be given the
same stores. Any of them may run the namespace's purge rounds, and a round
removes a deleted partition's records only from the stores it was given, so
records in a store that the others lack would never be removed. Processes
that should share partitions must use the same namespace: the same name in
two namespaces is two separate partitions. Neither is checked: a namespace
kept apart on purpose looks the same as a misconfigured one, and checking the
stores would mean recording configured resources in the registry. Stores that
name native resources, such as a vector store's collection, keep their own
name for that alone.

### Interface

```python
class PartitionRegistry(ABC):
    async def prepare(self) -> None: ...
    async def startup(self) -> None: ...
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
    ) -> None: ...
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
```

A store's side of the lifecycle is addressed by a partition's UUID, since
stores hold no names. `create_partition` creates the storage a partition
keeps for itself, raising on failure, and is safe to repeat.
`purge_partition` deletes some or all of a deleted partition's records from
storage the partition shares with other partitions, is safe to repeat and to
run on two processes at once, and returns False only when it finds none
there. `drop_partition` removes the storage the partition keeps for itself,
with any records still in it, and is idempotent. A store that keeps a
partition's records only in storage of its own finds nothing to purge and
removes them when it drops the partition. Each store also answers its own
handle on a partition's UUID, typed for the store, which reads and writes the
partition's records alone and checks nothing about whether the partition is
live: the segment store answers `None` when it has no such partition, and
the vector stores always answer a handle.

Deletion is the registry's, and a store deletes a partition's storage only in
a purge round, after the retention, so a write still in flight cannot land
after the deletion and outlive it, even on a backend that creates storage on
first write.

### Handles

The registry is addressed by partition name, except `resolve_uuid` and
`unregister_uuid`, which look a live partition up and delete a partition by its
UUID. What acts on one partition is a handle bound to
its UUID: the reservation a creation holds, a registration, or the claim a purge
round holds.

| Object | Operations | Answered by |
|---|---|---|
| `PartitionRegistry` | `reserve`, `resolve`, `unregister` (by name), `resolve_uuid`, `unregister_uuid` (by UUID), `list_partitions` (by name prefix), `claim_tombstone` | |
| `Reservation` | `confirm`, `cancel` | `reserve` |
| `Registration` | `require_current` | `resolve`, `resolve_uuid` |
| `TombstoneClaim` | `complete`, `progress`, `fail` | `claim_tombstone` |

- **Why handles.** Every operation on one partition needs its UUID:
  confirming it, canceling it, checking that it was not deleted, and ending
  a purge round's claim on it. As methods of the registry, each would take
  the UUID, or the claim's data, as an argument. The registry would then have
  two addressing schemes, names and UUIDs, and every caller would carry what
  a call answered back into later calls, where any value fits: another
  partition's, a deleted partition's, or another registry's. On a
  handle, the UUID is bound once, when the registry answers the handle, and
  no call takes it again. Lookup and deletion are the exceptions, taking a
  UUID as they take a name: a UUID selects at most one partition of the
  registry's namespace, so a deleted partition's UUID or another registry's
  finds and deletes nothing.
- **Why one type per holder.** What may be done with a partition depends on
  who holds it. Only its creation, holding the reservation, confirms or
  cancels it; only a purge round, holding the claim, ends the claim; a
  registration is checked, and its partition is deleted through the registry,
  by name or by UUID. With one type, a registration would offer `confirm`,
  which could only fail, and `cancel`, which would delete a live partition
  outside the registry's deletions. With one type per holder, each offers its
  holder's operations and nothing else, and the wrong call is a type error.
- **Why the manager holds the reservation and the claim.** Creation is
  reserve, create in every store, then confirm, or cancel when a step fails; a
  purge round is claim, purge and drop, then complete or progress, or fail
  when a step raises. Both sequences are written once, in the partition
  manager, for every owner, so no owner can confirm a partition its stores
  never created, skip a cancel, or end a claim with the wrong outcome. A claim
  left unended, by a canceled round or by a purger that died, keeps its
  attempt, and its tombstone is claimable again once the lease and then the
  backoff pass.
- **Why role names, not state names.** A partition moves from pending to
  live only through its reservation's own `confirm`, but any caller can
  delete it at any time, behind the back of whoever holds its reservation or
  registration. A name that states the partition's state ("pending",
  "live") is only true as of when the handle was answered; a name that
  states the holder's role stays true, and a deletion shows as the handle's
  methods raising. The words follow known
  patterns: Try-Confirm/Cancel for the creation (reserve, then confirm or
  cancel), the stale handle for everyone else (`require_current`,
  `PartitionDeletedError`), and a leased work queue for a purge round (claim,
  then complete, progress, or fail).
- **Why no state fields.** A handle's fields (partition name and UUID) belong to
  its partition and never change. Whether the partition is pending, live, or
  deleted changes under every holder: a `live` field would be a snapshot, made
  stale by the creation's own `confirm`. The state is conveyed instead by the
  outcome of each call. `resolve` and `resolve_uuid` answer a registration or
  `None`, or raise when the partition is pending, and `require_current` raises
  once it is deleted. `resolve`, `resolve_uuid`, and `require_current` each read
  the registry once, so getting a partition takes one round trip to the
  registry, and each fence check takes another.
- **What each part gains.** The registry's public operations on a partition are
  addressed by name, except `resolve_uuid` and `unregister_uuid`. An owner's
  handle on a tenant is built from one registration and its stores' handles on
  the registration's UUID, and its fence is one call.

### Names and UUIDs

Callers address partitions by name, and only the registry holds names; a
store addresses its partitions by UUID. The registry's by-name operations
refuse an invalid name with `ValueError` before reading or writing anything,
so no backend sees one. A caller's identifier, such as a session id, can be
the partition name as it is; the server hashes a session id that is not a
valid name. Work that holds a partition's UUID and no name, such as work over
records a store keeps under the UUID, checks that the partition is live with
`resolve_uuid`.

Deletion is by name or by UUID. `unregister` removes whichever partition holds
the name when it runs. `unregister_uuid` removes the partition with the UUID,
pending or live: a caller that reuses names deletes the partition it resolved,
by the UUID its registration carries or `PartitionPendingError` reports, and a
partition registered under the name since carries another UUID and stays.

Names are compared and sorted by their UTF-8 bytes, so the names that start with
the same string are adjacent in that order. An owner can therefore group its
partitions by giving every partition of a group a name that starts with the
group's prefix: a string that the names of no other group start with. One way to
build such prefixes is a group key followed by a delimiter, a character that no
group key contains. The owner lists a group's partitions by the group's prefix
(see [`list_partitions`](#operations)).

A setting that belongs to one partition is kept by the store that reads it,
and the registry stores none: the segment store records its payload codec
with each partition it creates.

### Tables

The registries of every namespace share two tables, keyed by
`partition_namespace` and, like the segment store's, defined once at module
level. One table pair with a namespace column, rather than a table pair per
namespace, keeps the schema static.

`partition_registry_pt`, the registered partitions, pending or live:

| Column | Type | Role |
|---|---|---|
| `partition_namespace`, `partition_name` | string, primary key | The name's place. The primary key arbitrates creation, and `list_partitions` reads a contiguous run of it. `partition_name` is sorted by its UTF-8 bytes: PostgreSQL needs the `C` collation on the column for that, and SQLite's default collation already compares bytes. |
| `partition_uuid` | UUID, unique | The partition registered under the name. Its records carry it, and `resolve_uuid` and `unregister_uuid` find the partition by it. |
| `live` | boolean | Whether the partition's reservation is confirmed. A pending partition holds its name; `resolve` and `resolve_uuid` answer only a live one, and `list_partitions` returns both. |
| `registered_at` | timestamp | When the partition was registered, on the database clock. An operator finds a partition stuck pending by it, and getting a pending partition reports it. |

`partition_registry_gc`, the purge queue, one row per deleted partition (its
*tombstone*; see [purge](vector_store_purge.md)):

| Column | Type | Role |
|---|---|---|
| `partition_uuid` | UUID, primary key | The deleted partition whose records remain. |
| `partition_namespace` | string | Whose purge claims the tombstone. |
| `enqueued_at` | timestamp | When the deletion committed, on the database clock. |
| `attempts_without_progress` | integer | Purge rounds claimed since a round last found records and deleted them, the open one included. |
| `claimable_at` | timestamp, nullable | When a claim may next take the tombstone, on the database clock: once the open claim's lease and the backoff pass, or the backoff after a raise; null until a claim sets it, and again after progress. |
| `claim_generation` | integer | Incremented by each claim; a round's writes that end its claim are conditioned on it. |

Index `partition_registry_gc__ns_ea` on (`partition_namespace`, `enqueued_at`)
bounds the purge claim, equality before order.

A deleted partition's UUID alone locates its records, since the store holds
them under it. A tombstone holds only what the purge reads.

### Operations

**`reserve(partition_name) -> Reservation`** (`_reserve`). Mints a random UUID
(version 4) and inserts the partition's row, pending. In the same
transaction, *after* the insert, a locking read checks that the UUID is not
waiting in the purge queue. After the insert, a concurrent deletion that moved
a colliding row to the queue has already committed, because the insert waited
on it. After the check no queue row for this UUID can appear before commit,
because the only row carrying it is this uncommitted one. A primary-key
violation with a row under the name, live or pending, raises
`PartitionAlreadyExistsError`. A rejected UUID (unique violation, or queued)
is re-minted a bounded number of times, after which the reservation raises
`PartitionCreateAttemptsExhaustedError`.

**`Reservation.confirm()`** marks the row live with an `UPDATE` conditional on
the reservation's UUID, which is unique, and on the row being pending; when it
matches nothing, it raises `PartitionAlreadyConfirmedError` for a live row and
`PartitionDeletedError` for a gone one (see the table below). A creation whose
partition was deleted while the stores created it matches nothing, so it
cannot confirm a partition reserved under the name since.

**`resolve(partition_name)`** reads the partition's row once (`_resolve`) and
answers by its state: a `Registration` for a live partition and `None` when
no row holds the name; for a pending partition it raises
`PartitionPendingError`, which carries the partition's UUID and when it was
reserved. It is
how an owner gets a handle: callers address partitions by name, and the name
is resolved to a live partition's UUID once, when the handle is built. The
owner then gets its stores' handles on the UUID. A store finds nothing under
the UUID only when the partition was deleted after the read and dropped from
that store; the owner then answers `None`, since no partition held the name
once the deletion committed.

**`resolve_uuid(partition_uuid)`** reads the row that carries the UUID in the
registry's namespace once (`_resolve_uuid`) and answers as `resolve` does: a
`Registration` for a live partition, `None` when no row of the namespace carries
the UUID, and `PartitionPendingError` for a pending partition. A UUID is carried
by one partition from its reservation to its deletion, so the UUID of a deleted
partition resolves to `None` even when a partition has been registered under its
name since. It is how work that holds a partition's UUID and no name checks that
the partition is live and gets a handle on it.

**`Registration.require_current()`** reads the row under the registration's
name and raises `PartitionDeletedError` unless it carries the registration's
UUID. It is how a handle is fenced (see [Fencing](#fencing)).

**`unregister(partition_name)`** is one transaction (`_unregister`):
`DELETE ... RETURNING` the partition's row, pending or live, then insert its
tombstone with `enqueued_at = now()`. The partition is unreachable when it
commits. **`Reservation.cancel()`** does the same for the row carrying the
reservation's UUID, while that row is pending. A creation whose stores raised
takes back its own reservation this way. The cancel never removes a partition
reserved under the name since, nor its own partition once confirmed, even
when the confirmation committed but its answer was lost: only `unregister` or
`unregister_uuid` ends a live partition. Racing deleters serialize on the
row's write lock and the loser deletes nothing, on PostgreSQL and SQLite
alike, so a deletion is idempotent and queues one tombstone.

**`unregister_uuid(partition_uuid)`** is the same transaction
(`_unregister_uuid`) for the row that carries the UUID in the registry's
namespace, pending or live. A partition registered under the same name since
carries another UUID, so the call leaves it; a UUID no row of the namespace
carries deletes nothing.

A reservation's `confirm` and `cancel` act only on its pending partition. In
any other state they raise, so a repeat or a late call is never mistaken for
the first:

| Reservation's partition | `confirm` | `cancel` |
|---|---|---|
| pending | marks it live | deletes it and queues its tombstone |
| live | `PartitionAlreadyConfirmedError` | `PartitionAlreadyConfirmedError` |
| gone: canceled, or deleted | `PartitionDeletedError` | `PartitionDeletedError` |

When the conditional write matches nothing, a read in the same transaction
tells a live partition from a gone one.

**`list_partitions(*, limit, prefix, after) -> list[ListedPartition]`**
(`_list_partitions`). Returns the namespace's registered partitions, pending and
live, whose names start with `prefix`, sorted by their names' UTF-8 bytes. When
`after` is given, only partitions whose names sort after it are returned. When
more than `limit` partitions qualify, the first `limit` in that order are
returned. Each `ListedPartition` holds a partition's name, its UUID, and whether
the partition was live at the moment of the call's query.

A call runs one query. Sorted by their bytes, the names that start with a prefix
are one contiguous range of the primary key, which this document calls the
prefix's range. The range begins at the prefix. It stops before the prefix's
range end: the first string that sorts after every string starting with the
prefix. A prefix that is empty, or that consists only of the highest code point,
has no range end, and its range runs to the namespace's last name. The query
selects the names of the range, or only those that sort after `after`, in order,
and stops at `limit` of them.

`prefix` is the empty string or a string that is valid as a partition name.
Every name starts with the empty string, so the empty prefix selects every
partition. Every non-empty string that a partition name starts with is itself
valid as a partition name, so the registry validates a non-empty prefix as a
partition name. A name has a maximum length, which a group's prefix and the rest
of the name share, and the owner decides how long its prefixes are.

`limit` has no default. A call raises `ValueError`, before it runs its query,
when `limit` is negative, when `prefix` is neither empty nor valid as a
partition name, or when `after` is not valid as a partition name.

A caller that wants more partitions than its limit makes a listing: a sequence
of calls with the same prefix and a positive limit, in which each call passes
the last name the previous call returned as `after`. That name is the listing's
cursor. The registry keeps nothing between calls, so a cursor has no expiry, and
it works after the partition it names is deleted. A caller can begin a listing
with any valid name as `after`. A listing has ended once a call returns fewer
partitions than its limit.

Each call returns the registry as it was at one moment, and two calls of a
listing can see different moments. Take a partition whose name has the prefix
and sorts after the first call's `after`. If it stays registered from the
listing's first call to its last call, exactly one of the calls returns it. If
it is registered or deleted between two of the listing's calls, the listing may
or may not return it.

**`claim_tombstone()`** and the claim's `complete`, `progress`, and `fail` are
described in [Deletion and purge](#deletion-and-purge) and
[purge](vector_store_purge.md).

### Creation

The manager's `create_partition(partition_name)` is *reserved, created, then
confirmed*. It reserves the name, which mints the UUID and leaves the
partition pending, creates the partition in every store, and confirms the
reservation, which makes the partition live. When a store raises, the
manager cancels the reservation and raises the store's own exception.
Nothing gets the partition before it is confirmed: the owner gets it by name
afterwards.

- The registry's primary key is the one arbiter: a racing creator on any
  process loses at the reservation, never in a backend.
- A pending partition holds its name but is not answered: `resolve` raises
  `PartitionPendingError`, which carries its UUID and says since when it has
  been pending, and a
  creation under the name raises `PartitionAlreadyExistsError`. `None` from
  `resolve` means only that no partition holds the name.
- A store or confirmation that raises, or is canceled, cancels the
  reservation, which frees the name and queues the partition's tombstone; a
  confirmation that committed before its failure was observed stands, since
  the cancel acts only on a pending partition and raises
  `PartitionAlreadyConfirmedError`, which the manager suppresses like every
  other error of the cancel. The reservation's cancellation is shielded, so a
  cancellation of the creation does not cut it short. A partition whose cancel
  fails, or whose creator crashed, stays pending until it is deleted like any
  other.
- A partition is confirmed only once every store has created it, so storage
  that cannot be created never goes live. Whatever a failed or interrupted
  creation leaves is recoverable: the partition's purge rounds reclaim it
  once the reservation is canceled or the partition is deleted. Every
  creation makes a new partition under a new UUID, so nothing deletes and
  creates storage in place. The storage a store's partitions share is
  created by `prepare`, each step idempotent, so a preparation that failed
  part way is completed by the next (the
  [Qdrant](qdrant_vector_store.md) and [Milvus](milvus_vector_store.md)
  documents say how).
- A partition deleted while the stores create it is not marked live, since
  the mark is conditional on its UUID: the creation raises
  `PartitionDeletedError`.

Only creation creates. Getting a name reads the registry: a live partition is
answered, and a pending one is reported as pending, which a caller that gets
or creates waits out a bounded number of times. A creation that stopped part
way, with its process, leaves its partition pending until the name is deleted.
Whether and when to give up on a creation is its caller's decision: the caller
deletes the name and creates it again, and the stopped creation's `confirm`,
conditional on its own UUID, then fails.

A caller that gets a name and creates the partition when none holds it
composes the two itself, as read-then-create retried a bounded number of
times: a live partition is answered; a pending one is another creator's, so
the caller waits for it rather than creating; no partition means create, then
read again. The caller tries again when a creation finds the name taken by a
racing creator, or the partition deleted by a racing deleter while the stores
created it, and when the read after a creation finds no partition: it was
deleted since. Once the attempts run out it raises `PartitionPendingError` if
the last lookup found the partition pending, and
`PartitionCreateAttemptsExhaustedError` otherwise. The server's service
locator gets a session's event memory partition this way, and semantic
memory's resource manager gets its one partition the same way.

### Fencing

A handle is bound to the partition whose registration it was built from. After
that partition is deleted, every operation on the handle raises
`PartitionDeletedError`, and a partition created again under the same name is
a new partition the old handle cannot reach.

The owner fences each of its operations with the partition's registration:
an operation that writes checks `require_current` before and after it, one
that reads checks before it, and one that deletes checks after it. For event
memory, an ingest writes, a query reads, and a forget deletes.

- The check before an operation runs once its inputs are validated; an
  operation with nothing to send (no records, no query vectors) checks too.
- The check after a write makes a write that completed to a partition deleted
  meanwhile raise instead of reporting success.
- A delete checks once, after it runs: it adds nothing a purge must reclaim,
  and a stale handle's delete reaches only its own partition.
- A handle reaches the registry through its registration alone.
- A read is not checked afterwards. A deleted partition's records stay until
  a purge round claims its tombstone, so a read in flight when the deletion
  commits returns a snapshot from before it, never a state halfway through a
  deletion: the answer it would have given had it run a moment earlier.
- Stores, SQL ones included, check nothing themselves. No lock spans a
  store's call or transaction, on the registry or in a process.

A write can still land in a deleted partition: between its two checks, or
after its process died before the second check. No store refuses it and no
handle reads it, so the purge reclaims it, which is why a tombstone waits out
a retention before its purge starts. Every write lands within a bound, well
under the retention, of the check before it. The bound is the operation's own
work before it writes, such as segmenting, deriving, and embedding an
encode's events, plus the client's bound on the write, for SQL and remote
stores alike: a remote store's request timeout and, on PostgreSQL, the
driver's `command_timeout`. Checking before that work saves it for an
operation on a deleted partition. A process paused, or an event loop
stalled, between its check and its send or commit is outside this design,
like a paused remote writer.

### Deletion and purge

The manager's `delete_partition(partition_name)` is the registry's
`unregister`, one transaction: the name is free and the partition unreachable
when it commits, and its tombstone is queued. A creation under the name mints
a new UUID at once, so a re-created tenant starts empty.

A tombstone comes due once the namespace's retention has passed since the
deletion. The manager's `run_purge_round()` claims it (`claim_tombstone`)
under a lease and works through its stores in two steps. It runs every store's
`purge_partition`; when any finds records, it records the claim's
`progress`, and the tombstone stays due. Once none finds any, it runs every
store's `drop_partition` and records the claim `complete`, and the registry
deletes the tombstone. A round that raises fails the claim, so the
registry's backoff applies. A tombstone whose rounds keep failing is retried
without end, at most the longest backoff after each failure, and its UUID
stays reserved until a round completes it. A canceled round, like a purger that died, ends
no claim: its attempt counts, and the tombstone is claimable again once the
lease and then the backoff pass. A store keeps whatever progress its purge
needs between calls, such as the segment store's cursor, in the partition's
own storage, which the drop removes.

A tombstone's lease and backoff are stored as one `claimable_at`, the earliest
time a claim may take it again: a claim sets it to the claim's lease end plus
the backoff for its attempt, a failure sets it to the end of the backoff, and
progress clears it. The retention stays its own condition, computed from
`enqueued_at` when the claim runs, so a change to it reaches every queued
tombstone and no retry schedule can shorten it. The claim keeps its one index
range, oldest deletion first, and skips tombstones whose `claimable_at` has
not passed. Every write after a tombstone's insert is a claim's. Each write
that ends a claim is matched on `claim_generation` and advances it, or
deletes the tombstone, so it takes effect once, and only under the latest
claim; any other end raises `TombstoneClaimStaleError`, which the partition
manager logs (see [purge](vector_store_purge.md#the-lease)).

The retention is the namespace's. Event memory's configuration names its
registry's database and its retention, and checks the retention's floor
against its remote vector store's request timeout; semantic memory's
retention is fixed in its code.

### Event memory on the registry

- Event memory takes the registry of its namespace and two stores, the
  segment store and the vector store, and builds its partition manager over
  both. Each store holds a tenant's records under the partition's UUID. The
  segment store keeps one row per partition, with its payload
  codec configuration and, during its purge, its cursor, and no name.
- Event memory's `create_partition`, `get_partition`, and `delete_partition`
  address its partitions by name through its manager. `get_partition`
  resolves the name and gets each store's handle on the registration's UUID;
  it answers `None` when either store finds nothing under the UUID, since a
  purge round drops a deleted partition from both stores and one store's drop
  may land before the other's. Event memory's handle on the partition pairs
  the two stores' handles with the registration that fences it.
- The service locator builds event memory over the deployment's two stores,
  gives the resource manager the same two stores for the namespace's purge
  rounds, and gets a session's partition, creating it when no partition holds
  the name.
- Event memory's deployment configuration (`episodic_memory.long_term_memory`)
  names the registry's database (`partition_registry`, required for the
  event backend) and the retention (`tombstone_retention_seconds`), one of
  each for every session's partition.
- A further derived index is a further store in event memory's manager and
  handle, with no schema change and no change to the registry.

Semantic memory's vector-store backend keeps one partition, which it never
deletes. It gets the partition named `semantic_memory` in the namespace
`semantic_memory` through a manager over its vector store, creating the
partition when no partition holds the name, the same way the service locator
gets a session's partition, and builds its storage on the vector store's
handle on the registration's UUID. The resource manager runs the namespace's
purge rounds over the same store. The registry is in the SQL database
semantic memory's vector backend uses, and the partition is never deleted, so
semantic memory takes no registry setting, and the namespace's retention is
fixed in its code.

### Other owners

The registry knows nothing of what owns a namespace or what it keeps, so any
component that keeps its tenants' data under partition UUIDs, in stores or in
any other resource it partitions by them, owns a namespace the same way: it
builds a partition manager over the namespace's registry and its stores.

### Differences from a catalog beside the data

A catalog kept in the same SQL database as its data can fence a write in the
write's own transaction. The registry has that design's bounded mint loop,
its in-transaction locking re-check of the queue, its idempotent deletion
that queues a tombstone, and its claim under `FOR UPDATE SKIP LOCKED`. It
differs where a store is remote:

- deletion is `DELETE ... RETURNING` then the queue insert, since there is no
  write fence to pin the row with;
- a write is fenced by a registry lookup before and after it (a read by one
  before, a delete by one after), not by a row lock held across the write,
  since the write is not in the registry's database;
- the purge is one tombstone per call, each backend deleting the way it
  measured best;
- the purge claim is a lease, committed before the round, rather than the
  round's own transaction, since the round's work is remote;
- a tombstone waits out a retention, since a remote write can land after the
  deletion.

## Decisions

- **One identity per partition, minted by the registry.** Every store holds
  a partition's records under its UUID, so no store's partition can outlive
  or predate another's, and no order between stores matters.
- **The partition manager runs the lifecycle; the registry is the catalog.**
  Creation (reserve, create in every store, confirm or cancel) and the purge
  round (claim, purge and drop in every store, then complete, progress, or
  fail)
  are written once, in the manager, for every owner, so no owner repeats them
  or their cancellation handling, and no owner can miss or reorder a step. The
  registry holds names, UUIDs, and tombstones and calls no other code, so it
  serves any owner whose resources are partitioned by UUID, stores or not. A
  round that finds nothing in any store proves the partition gone, so the
  registry tracks no per-store progress.
- **The manager takes the owner's stores as one iterable.** Each step runs on
  every store in it, so no owner can leave a store out of one step, and the
  rule for running a step on several stores is written once. The manager
  answers no store's handle, since each store's handle has its own type: the
  owner gets each one on a registration's UUID.
- **Everything that acts on one partition is a handle.** The reservation, the
  registration, and the tombstone claim each bind the partition's UUID and
  their registry once, so a caller cannot hand a UUID or a claim to the wrong
  partition or registry.
- **The namespace is chosen by whoever builds the owner.** A memory system
  takes its registry already bound to a namespace, so a library user can run
  several owners side by side; the server fixes its own namespaces in its
  wiring.
- **Purge and drop are separate steps.** A purge deletes records from
  storage the partition shares with other partitions, over one call or many,
  until a call finds none; a drop removes the storage the partition keeps for
  itself. A purge round drops only after no store's purge finds records, so a
  round that drops proves the partition gone from every store.
- **The owner fences each operation by its registration.** One liveness and
  late-write mechanism serves every store, the registry can live in a database
  apart from the stores', and an operation pays one check before and one after
  its writes, whatever number of stores it calls.
- **Deletion is by name or by UUID, as lookup is.** `unregister` and
  `unregister_uuid` on the registry, and `delete_partition` and
  `delete_partition_uuid` on the manager, mirror `resolve` and `resolve_uuid`:
  one operation in two addressings, on the same objects.
  - By name, a caller that holds only a name deletes in one round trip, and
    the name is resolved to its partition's UUID inside the deleting
    transaction.
  - By UUID, a caller that resolved a partition and worked on it before
    deleting it deletes that partition. Deleting by name after a lookup lets a
    deletion and a re-creation of the name, both committed between the
    caller's lookup and its deletion, turn the caller's deletion onto the
    newer partition. Minting a fresh name for each partition avoids that only
    for callers that choose their names; a caller whose names come from its
    users reuses them.
  - `PartitionPendingError` carries the pending partition's UUID, so a caller
    that met a pending partition deletes that one. The lookup reads the UUID
    with the row's state, so reporting it costs nothing.
  - A UUID selects at most one partition of the registry's namespace, as a
    name does: another namespace's UUID, a deleted partition's, and an unknown
    one delete nothing.
  - Deleting through the registration handle instead was weighed. It would
    put deletion on two objects, the handle for a resolved partition and the
    registry for a name alone; a caller holding only a name would look the
    partition up first, two round trips where one does; and a pending
    partition, which a lookup answers with an error and no handle, could not
    be deleted that way.
- **Lookup by UUID.** Work that holds a partition's UUID and no name, such as
  work over records a store keeps under the UUID, needs to know whether that
  partition is live. `resolve_uuid` answers the same handle `resolve` answers,
  so the UUID is bound once there too.
- **Only creation creates.** Getting a pending partition does no work on it: a
  caller that gets or creates waits for it. A creation that stopped part way
  stays pending until a caller deletes it: the registry offers the deletion
  and holds no policy on when to give up.
- **`list_partitions` selects partitions by name prefix, and by nothing else.**
  The registry is the one place that records every registered partition. The
  transaction that reserves a name writes the partition's row, and the
  transaction that unregisters the name deletes the row. `list_partitions` reads
  those rows, so it can return every registered partition, pending or live. An
  index of the partitions that is kept anywhere else is written in a transaction
  of its own, so it can differ from the registry.
  [Alternatives considered](#alternatives-considered) describes two such
  indexes: one that a store of the namespace keeps, and one that each owner
  keeps on top of the registry. A prefix is a string the owner chooses, so the
  registry needs no knowledge of what a name means, and `list_partitions` works
  for any owner's way of grouping. Selecting by something other than the name,
  such as an attribute that an owner keeps for each partition, needs data the
  registry does not hold. An owner with that need would keep a table of that
  data and call `resolve` with each name it finds there.
- **`list_partitions` returns pending partitions as well as live ones.** A
  pending partition keeps its name reserved until it is deleted. The caller that
  started the creation, or an operator, decides whether the creation was
  abandoned, and then deletes the partition. Deleting it takes its name, and
  `list_partitions` is where they find the name.
- **A hierarchy of partitions would need only `list_partitions` from the
  registry.** Suppose an owner wants groups of partitions that it deletes as a
  unit. It can register each group as a partition in one namespace, and register
  the group's members in a second namespace, under names that start with the
  text of the group partition's UUID. Every UUID's text has the same length, so
  that text is the group's prefix as it is. A request would reach a member by
  resolving the group's name to the group's UUID and building the member's name
  from it. Unregistering the group's name is one transaction. After it,
  resolving the group's name finds no partition, so no request can build a
  member's name, and every member is unreachable at once. The members would then
  be deleted by a store of the groups' namespace. When a purge round purges a
  group's UUID from that store, the store would call `list_partitions` on the
  members' namespace with the UUID's text as the prefix, delete each member
  returned, and repeat until a call returns no members. Every call would start
  at the prefix, so the store would also find a member whose creation was
  running when the group was deleted. A group created again under the same name
  gets a different UUID, so the store's calls for the old UUID would return none
  of the new group's members. A deeper hierarchy repeats the same arrangement,
  and the registry stores nothing about it.
- **A call's result is bounded by its limit.** Every call passes a limit and
  returns at most that many partitions. The query asks only for names inside the
  prefix's range, in the order of the primary key, so the database can answer it
  from the primary key without reading the rest of the namespace. The database's
  planner chooses how to run the query. Measured on PostgreSQL 18 with 600,000
  to 800,000 partitions, it read the first `limit` rows of the range in order,
  or, when it expected the range to hold few rows, the whole range, which it
  then sorted. A call returns fewer partitions than its limit only when no
  partitions remain in its range after the ones it returned.
- **The order of names is declared on the name column.** `list_partitions`
  computes a prefix's range in the order of the names' UTF-8 bytes and reads
  that range from the primary key, so the primary key has to be in that order.
  On PostgreSQL the column is declared with the `C` collation, and the primary
  key's index and every comparison of names use it. On a name column that has
  another collation, the names with a prefix are not one range of the primary
  key, and `list_partitions` returns wrong results. Measured on PostgreSQL 18
  with the column in the database's collation, `en_US.utf8`, one call returned
  none of the names with its prefix, and another returned a name without its
  prefix. `prepare` leaves a table that exists as it is.
- **A `ListedPartition` is data, not a handle.** It reports whether the
  partition was live at the moment of the query that read it, and it has no
  operations. A caller that acts on a listed partition passes the partition's
  name to the registry's other operations.
- **Whether a partition is live is a boolean**, in the table and in a
  `ListedPartition`. It records one fact: whether the partition's reservation
  has been confirmed. A registered partition is pending before the confirmation
  and live after it. Unregistering a partition is one transaction, so no query
  sees a partition part way through its deletion, and no third value is needed
  for one. How available a live partition is, for example suspended or moved to
  colder storage, would be a different fact with a column and a field of its
  own.
- **`prepare` creates the registry's tables when missing**, as every store's
  `prepare` creates its own durable resources idempotently; `startup`
  creates nothing.

## Alternatives considered

- **Keep the catalog in the backend.** Neither Qdrant nor Milvus can
  arbitrate a create, a delete, or a claim.
- **Process-local locks.** They serialize one process only; the goal is any
  process serving any partition.
- **A lock or coordination service** (etcd, ZooKeeper). It would arbitrate,
  but it would add a stateful dependency for a problem the deployment's
  relational database, which every SQL-backed component already requires,
  solves with a primary key.
- **Each store keeps its own catalog.** Each store is safe on its own, and a
  memory spanning several composes them by name, with the problems above.
- **The segment store mints for the other stores.** It is the same design
  one level down: the segment store would take the registry's operations,
  with a purge round that calls back into its owner for the other stores.
  The registry then lives inside one data store, which drives its peers'
  deletion; the remote-safe purge (leases, retention, backoff), which the
  segment store's single-transaction purge lacks,
  would be built again there; and a memory system without a segment store
  could not use it.
- **Each owner sequences creation and purge itself**, holding the reservation
  and the claim. Every owner then repeats both sequences and their shielded
  cancellation, and one that misses or reorders a step, such as confirming
  before every store has created the partition, leaves the stores out of step.
- **The registry runs the owner's steps**, taking the owner's creation and
  purge round as callbacks on each call, or bound once when it is built. The
  registry then calls out to owner code, and its create method differs from
  every other method by taking a callback. A callback bound at construction
  closes over the owner's stores, which the owner also holds, with nothing
  able to check that the two match.
- **The registry over the owner's store.** The registry is built over one
  `PartitionedStore`, runs its steps itself, and carries its handle in each
  registration; an owner with several stores composes them into one store.
  The owner then reaches its stores through the registry, which wraps them,
  a composite store exists for the registry alone, and an owner that reads
  anything else from its stores, such as the vector store's schema, depends
  on the store and on the registry over it.
- **A composite store per owner**, running each step on the owner's stores,
  under a manager of one store. Each owner with several stores writes the
  fan-out again, and each of its methods can leave a store out, where the
  manager runs every step on every store it was given.
- **The manager answering typed handles**, taking a tuple of stores and
  answering a tuple of their handles. Python's types cannot map a store's
  handle type over a variable number of stores, so it needs an overload per
  number of stores and a cast or an implicit `Any` inside.
- **Tombstone claims as plain data**, ended by registry methods that take the
  claim. The registry answers handles for reservations and registrations, so
  the registry's callers would learn two patterns, and a claim could be
  handed back to another registry.
- **A release for a canceled round's claim**, taking its attempt back and
  leaving the tombstone claimable at once, on the same columns. A canceled
  round otherwise counts one attempt and delays
  its tombstone by the lease and the backoff, like a purger that died, so one
  rule covers every claim left unended.
- **Namespaces fixed by each memory system.** A library user could then run
  only one owner of each memory system per registry database.
- **The owner checking its registry's namespace.** It cannot see other
  processes, where pairing goes wrong, and a namespace kept apart on purpose
  looks the same as a misconfigured one.
- **Stores register handlers that the registry tracks per store.** The
  registry would record each store's progress for each partition. A round
  that finds nothing in any store already ends the partition, so per-store
  progress adds state nothing reads.
- **One purge step that also removes the partition's own storage.** Each
  store's purge would delete its records and then, once none remain, its
  own storage. One call then does two kinds of work, and one store's own
  storage is removed while another store's purge may still find records.
- **An in-transaction fence in the SQL stores.** A SQL store would check
  liveness in the same statement as each read and hold the partition's
  catalog row under a shared lock while it writes, so a deletion would wait
  out its writes and no SQL write would land late. With the registry's
  tables in the same database, the store would do so through a predicate
  the registry supplies. It saves the check after a write and the late SQL
  write, at the cost of a second liveness mechanism and of placing the
  registry in that database.
- **Storage first, registry last**, with no pending state. Storage named by a
  partition's UUID cannot be made before the registry mints the UUID, so a
  partition's own storage is created after its reservation, and the storage
  a store's partitions share is created by `prepare`. The cost is a pending
  row a crash leaves, deleted like any other.
- **Records in place of handles**: a lookup answering one record type with
  the partition's state as a field, and `mark_live(partition_uuid)` in place
  of the reservation's `confirm`. Lookups that report a resource's state as a
  field of one record type are common: DynamoDB's `DescribeTable` answers a
  `TableStatus` of `CREATING`, `ACTIVE`, or `DELETING`, and a Spanner
  instance reads `CREATING` until it becomes `READY`, while the creator holds
  the separate `Operation` that `instances.create` answered, as a creation
  here holds its reservation. Here confirmation must stay with the creation,
  which confirms only after every store created the partition; a
  `mark_live` any caller can call with a UUID could make live a partition
  whose storage was never created. A state field on a registration would add
  nothing, since the registration's type already says what the lookup found;
  a state field would carry information only if the reservation and the
  registration both became records. The lookup's outcome, a registration or
  `PartitionPendingError`, is a snapshot just as a field would be.
- **A lookup that answers a pending partition's reservation**, so that another
  process can finish or cancel a creation whose process stopped. Deleting the
  pending partition, by name or by the UUID `PartitionPendingError` reports,
  and creating it again does the same: nothing gets a partition before it is
  confirmed, so a pending partition holds no records, and the retry loses
  only the UUID, which nothing depends on. Answering the reservation would
  also need guarantees the registry does not give:
  - The registry cannot tell a creation that is running from one that
    stopped, so a second holder of the reservation would act beside a
    creation that may still be running. A creation's own `confirm` could then
    find its partition already confirmed by the other holder, an outcome no
    creation meets while the reservation has one holder.
  - Confirming is correct only after every store created the partition, so
    the reservation could be answered only inside the partition manager, by
    an operation that runs every store's `create_partition` again before
    confirming. Stores already accept a repeated `create_partition` on
    several processes at once; the manager would no longer call it once per
    partition.
  - A lookup would answer a reservation or a registration, or a separate
    method would answer the reservation alone, for a capability that
    deletion and creation already give.

  S3 handles stopped multipart uploads the same way: a client with permission
  lists incomplete uploads and aborts them by upload id, and a lifecycle rule
  aborts those not completed within a number of days. PostgreSQL lets any
  session commit a prepared transaction, because the prepared transaction
  holds all of its work durably; a pending partition holds no such record of
  its stores' creations.
- **One handle type for every state**, answered by the reservation and the
  lookup alike. It would offer `confirm` and `cancel` on a live partition, and
  need a state field or an extra read to tell the two apart.
- **Handle types named by state** (`PendingRegistration`, `LiveRegistration`).
  A state name stops being true once someone deletes the partition; a role
  name does not.
- **Getting by a lookup and a separate liveness read.** Getting would take
  two reads of the registry instead of one.
- **Keeping a partition's name beside its UUID in each store's records**, as a
  Kubernetes owner reference keeps an owner's name and UID, and the garbage
  collector reads the owner by name and compares UIDs. Every store would then
  hold names, which stores otherwise never do, and would keep them only for this
  check.
- **The UUID as the only identifier**, with names resolved elsewhere. Callers
  address partitions by name, so the name lookup has to be arbitrated
  somewhere; the primary key on `(partition_namespace, partition_name)` is that
  place.
- **Returning the whole namespace, with no prefix, cursor, or limit.** Every
  call would read every name of the namespace, even when its caller wants a few
  of them, and the caller could not bound the size of the result.
- **An index that a store of the namespace keeps.** The store would write a
  partition's entry in its create step and delete the entry in its drop, so the
  index would be created and deleted by the same steps as the rest of the
  partition's data. A store's create step runs after the registry has reserved
  the partition's name. The entry cannot be written earlier: the registry mints
  the partition's UUID in the reservation, and a store is called with that UUID.
  A creation that stops between the reservation and that step leaves a pending
  partition that has no entry. No read of the index returns that partition,
  although the partition keeps its name reserved until it is deleted, so the
  caller or operator who would delete it cannot find its name there. In a
  hierarchy, the store that deletes a group's members would not find that
  member, and the member would outlive its group.
- **An index that each owner keeps on top of the registry:** a table of its
  partitions' names that the owner writes itself, apart from the partition
  manager's steps. Such a table can be kept complete and accurate, with three
  mechanisms. The owner writes a partition's row before it reserves the
  partition's name, so that the table has pending partitions. The owner checks
  every row against the registry on each read, so that a read returns only
  registered partitions. The owner deletes a row after its partition is deleted.
  The table can also hold whatever else the owner selects by, such as an
  attribute or a creation time, which a name prefix cannot express. Every owner
  that lists its partitions would build the table and all three mechanisms. In a
  hierarchy, every level would build them, and the store that deletes a group's
  members would find the members in that table, so a member that the table lacks
  would outlive its group. A registry operation that resolves many names in one
  call would reduce the number of registry reads such an owner makes on each
  read of its table. The owner would build and maintain the table all the same.
  `list_partitions` gives an owner that selects by name a complete list without
  the table or its mechanisms, and an owner that selects by something else can
  keep such a table beside it.
- **A group column beside the namespace**, with partitions listed by equality on
  it. This needs no prefix matching. It gives every owner exactly one level of
  grouping, whereas a prefix supports any number of levels without a column.
- **A cursor that pins a snapshot**, so that every call of a listing sees the
  registry as it was at the same moment. The registry would keep the old version
  of every row that changes for as long as a listing can continue, and a cursor
  would stop working when the registry discards those versions.
- **Matching the prefix with a pattern** (`LIKE`). PostgreSQL turns a prefix
  pattern into a range of the primary key, as `list_partitions` does itself, but
  only when the column has the `C` collation and the planner knows the pattern's
  value. A prepared statement's generic plan does not know the value. Measured
  on PostgreSQL 18, the database then filtered the names of the namespace one at
  a time until it had `limit` matches, which for a group smaller than `limit` is
  every name of the namespace. On SQLite a pattern matches ASCII letters without
  regard to case, so it returns names that do not start with the prefix. A
  pattern also needs the wildcard characters in the caller's prefix escaped.
  Selecting the range directly gives the same result on both databases under
  every plan.
- **Naming the collation in each query** (`partition_name COLLATE "C"`), with
  the column left in the database's collation. Every comparison in the query
  would then be by bytes, whatever collation the column has. The primary key's
  index is in the column's collation, so PostgreSQL cannot use it to read a
  range in another one. Measured on PostgreSQL 18 with 100,000 names in the
  namespace, such a query read every row and sorted the ones that matched.
- **An opaque continuation token in place of `after`.** A token could carry more
  than a name, for example a position after the last member of a group, or the
  snapshot to read, and the registry could change what a token contains without
  a change to callers. `list_partitions` sorts one way and reads no snapshot, so
  a token would carry only a name. A name as the cursor has no expiry, and a
  caller can begin a listing after any name.
- **A cap on the limit, set where the registry is built.** Every call already
  passes a limit, so the caller bounds each call. How many partitions a call
  returns at once depends on what the caller does with them. The registry has no
  maximum of its own, so a cap would be a second bound, chosen by code that does
  not know the caller's use.
- **A default limit.** A service that enforces a maximum on its callers can use
  that maximum as the default. The registry enforces no maximum, so a default
  would be an arbitrary number. A caller that makes a listing also has to know
  each call's limit, because a call that returns fewer partitions than its limit
  is how the caller learns that the listing has ended.
- **A negative limit treated as zero.** A negative limit comes from a mistake in
  the caller's arithmetic. An empty result would look like a prefix with no
  partitions, and the mistake would go unnoticed. Raising reports it.
- **A delimiter argument that collapses names into groups**, so that a call
  returns each group once in place of each of the group's members. Nothing in
  this design depends on it, and it could be added without a change to the
  tables. Every member of a group sorts before the string made from the group's
  prefix by replacing its final delimiter with the character whose code point is
  one higher. One query on the primary key that begins at that string returns
  the first name of the next group.
- **Returning each listed partition's registration time.** The time is the
  database clock's. A caller that subtracts it from its own clock's time gets a
  duration that includes the difference between the two clocks. A call that
  reported how long a partition has been pending would have the database compute
  that duration in the call's query, from the database's clock alone.
- **A state with several values in place of the boolean**, as a string in a
  `ListedPartition` or a column in the table. A single state would hold both
  whether a partition is live and how available a live partition is. A live
  partition would then have one of several values, and every reader of the state
  would have to know which values mean live.

## Consequences

- An operation reads the registry once, or twice when it writes, however many
  stores it calls; getting a tenant's partition reads it once. Each of
  these reads is one indexed read on the registry's database.
- A deleted tenant's records stay physically until its purge, after the
  retention; they are unreachable from the deletion.
- A store's partitions are created, purged, and dropped by its owner's
  partition manager, and read and written through the handles its owner gets
  from the store.
- Stores address partitions by UUID, not by name.
- A call to `list_partitions` is one query, which returns at most `limit`
  partitions from the prefix's range of the primary key. A listing that returns
  more partitions than one call's limit is several calls, and each call is a
  separate query.
- A partition's group is part of its name, so a partition is in the same group
  from its creation to its deletion.
