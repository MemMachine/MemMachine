# Ingot store: accepting and deleting raw input once for every memory system

## Problem

The episode store and the memory systems built from its episodes share no
transaction, and nothing records which of them still owes work on an
episode:

- An add writes the episode store and each memory system in parallel, and
  raises if any write fails (#1738). An episode the store accepted can be
  missing from a memory system, a retry stores the content again under new
  ids, and a delete that races an add can leave a memory system holding the
  deleted episode's content.
- Whether an add succeeds depends on what each memory system derives from it
  and on the limits those outputs meet: a statement's bound parameters, a
  statement's timeout, an embedder's request size. A request can fail late,
  for a reason a caller cannot see in what it sent.
- A caller cannot address an episode by an id of its own (#1919).

### Today

- **The store.** One table, `episodestore`, keyed by the episode's `uid`
  alone and scoped by a `session_key` string (`org/project`). It holds the
  content and the episode's fields, and nothing about which memory systems
  have processed an episode. A session key deleted and used again reaches
  every row still stored under it.
- **Ids.** `MemMachine.add_episodes` mints a `uuid4` for every episode; a
  caller's id is dropped by the API's validation (#1919). Memory systems key
  what they derive by the episode's id: event memory's event UUID is a
  `uuid5` of it, declarative memory's node id and semantic memory's history
  id are its string.
- **Adding.** One request writes the store, episodic memory (short-term and
  long-term), and semantic memory's history rows concurrently, waits for all,
  and raises the first failure. Nothing compensates, and the caller never
  learns the ids of what was written. Nothing limits a request's number of
  episodes or their size.
- **Deleting episodes.** Semantic memory's history and citations first, then
  episodic memory and the store concurrently. Features derived from the
  episodes stay.
- **Deleting a session.** The request marks the session deleted; a
  background worker, under a lease, deletes its episodes in batches by
  `session_key`, deletes its episodic memory (event memory deletes its
  partition), and deletes its semantic feature sets.
- **How memory systems receive episodes.** Short-term memory keeps them in an
  in-process deque, filled only by adds and never reloaded. Long-term memory,
  declarative or event, receives them in the request. Semantic memory
  receives their ids in the request, as history rows with an ingested flag,
  and a background worker reads their content from the store.
- **Reads that check the store.** Event-backed search reads each hit's
  episode from the store and drops hits whose episode is missing. Declarative
  search, short-term memory, and semantic search do not.

## Requirements

- **One point of acceptance.** A request is accepted or refused once, in one
  transaction, on what it carries alone. Nothing a memory system derives
  later can refuse it.
- **Delivery to every memory system.** An input the store accepted reaches
  every registered memory system, whatever fails afterwards. A failure is
  retried, and one that keeps failing is reported.
- **Deletion.** An accepted deletion takes effect for every read when it
  commits, never partially. Each memory system removes what it derived from
  the input as its own policy decides, in the background.
- **Caller-supplied ids, no inheritance.** An input is addressed by a UUID
  its caller supplies. A UUID deleted and added again names a new input, and
  nothing of the earlier one is read, processed, or deleted as the new one's.
- **Independent of what an input holds.** The store keeps the content
  without interpreting it, so the content's model can change without
  changing the store.
- **No noticeable cost** on the reads and writes of memory systems.

## Design

An *ingot* is one unit of raw input: content the store keeps without
interpreting it, typed properties kept beside it, and a UUID its caller
chooses. An ingot store accepts ingots and delivers each to every registered
*consumer*: a system that keeps data of its own for each ingot. Each
partition is a numbered log of *changes*. An add accepts or refuses its
ingots in one transaction, on the ingots alone, and records one change for
each ingot. A deletion deletes its ingots in one transaction, so reads stop
returning them when it commits, and records one change for each deleted
ingot. Each consumer reads each partition's log through a *position* of its
own, and gets each change as a *job*: an add's ingot to process, or a
deletion to apply. Each consumer works through its own jobs in batches of
one partition's jobs, under leases, on any process.

### Roles

- **The store** (`IngotStore`, `common/ingot_store/`) holds each partition's
  changes, its registered consumers, and their positions, and hands out
  claims on jobs. It calls no consumer. `SQLAlchemyIngotStore` is its one
  implementation, on PostgreSQL and SQLite 3.35 or newer.
- **A consumer** (`IngotConsumer`) processes an ingot's record into data of
  its own, and removes that data for a deleted incarnation as its own policy
  decides.
- **The job runner** (`IngotJobRunner`) is one consumer's jobs in one store.
  Each run claims a batch of jobs, calls the consumer with the batch, and
  ends each job. The claim protocol is written once, in the runner, for
  every consumer.
- **Whoever builds the store** prepares it, registers the deployment's
  consumers, and runs each consumer's runner.

### Interface

```python
class IngotStore(PartitionedStore):
    async def prepare(self) -> None: ...
    async def startup(self) -> None: ...
    async def register_consumer(self, consumer_name: str) -> None: ...
    async def unregister_consumer(self, consumer_name: str) -> None: ...
    async def claim_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> JobBatch | None: ...
    async def get_partition(
        self, partition_uuid: UUID
    ) -> IngotStorePartition | None: ...

    # create_partition, purge_partition, drop_partition from PartitionedStore


class IngotStorePartition(ABC):
    async def add(self, ingots: Iterable[Ingot]) -> list[IngotRecord]: ...
    async def delete(self, ingot_uuids: Iterable[UUID]) -> None: ...
    async def get_by_incarnation(
        self, incarnation_uuids: Iterable[UUID]
    ) -> dict[UUID, IngotRecord]: ...
    async def get_live_incarnations(
        self, incarnation_uuids: Iterable[UUID]
    ) -> set[UUID]: ...


class JobBatch:  # partition_uuid, records, attempts by incarnation, delete_jobs
    async def renew(self, *, lease_seconds: int) -> set[UUID]: ...
    async def progress(self, incarnation_uuids: Iterable[UUID]) -> None: ...
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None: ...
    async def fail(self, errors: Mapping[UUID, Exception]) -> None: ...


class IngotConsumer(ABC):
    async def add(
        self,
        partition_uuid: UUID,
        records: Sequence[IngotRecord],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> Mapping[UUID, Exception]: ...
    async def delete(
        self, partition_uuid: UUID, jobs: Sequence[DeleteJob]
    ) -> Mapping[UUID, Exception]: ...


class IngotJobRunner:
    def __init__(
        self,
        ingot_store: IngotStore,
        consumer_name: str,
        consumer: IngotConsumer,
        *,
        batch_size: int,
        lease_seconds: int,
        tracker: OperationTracker,
    ) -> None: ...
    async def run_jobs(self) -> bool: ...
```

`Ingot` holds `ingot_uuid`, `content_kind`, `content`, and `properties`.
`IngotRecord` is the store's record of an accepted ingot: the `ingot` and the
`incarnation_uuid` the store minted for it. What the store assigns belongs
to the record, never to the ingot.

A `DeleteJob` holds a delete job's `incarnation_uuid`, `second_pass`, and
`attempt`. A `JobBatch` holds a partition's jobs of both kinds, a job being
one change's delivery to one consumer: the add jobs' `records` with their
`attempts`, and the `delete_jobs`. It follows the partition registry's
`TombstoneClaim`: `complete` ends jobs with the work done, `progress` records
a delete job's first pass done with its second to come, `fail` ends jobs with
their errors, and `renew` fences the consumer's writes. An end on jobs a batch
no longer holds raises one error, `JobClaimStaleError`, which names them; the
jobs it still holds are ended.

### Identity

An ingot is addressed by its partition and its ingot UUID, which the caller
supplies and which is unique among the partition's live ingots. The store
mints an *incarnation* UUID for each ingot it accepts, a new one each time an
ingot UUID is accepted again. Everything kept for one ingot is keyed by its
incarnation: its changes, and whatever each consumer derives from it. A UUID
deleted and added again is a new incarnation, so work still running for the
old one neither reads nor deletes the new one's data.

This is the identity scheme of partitions (see the
[partition registry](partition_registry.md#names-and-uuids)): a name the
caller chooses, and an identity minted for each life under it.

### Changes

A counter on each partition's row numbers the partition's changes: each
takes the next number, adds and deletions alike, so the numbers order the
partition's history. The log is kept compacted. An add is a change whose
ingot is kept, while live, in a row of its own that references the add by
the incarnation. A
deletion deletes the add, and its ingot with it, and records a *tombstone*,
a change with no ingot. Each change records when the store accepted it, read
on the database clock in the partition's turn, so the times of a
partition's changes follow their numbers. A tombstone stays until every
consumer's second passes are past it and no failure references it. So the log holds an add for each live ingot, and the
deletions that consumers have yet to finish.

Every add and deletion of a partition takes the partition's turn (see
[Locking](#locking)), so its numbers follow the order in which its changes
commit.

### Acceptance

An add is checked on its ingots alone, then accepted in one transaction:

1. The request holds at most the store's maximum of ingots, no two under one
   UUID, each with a valid content kind and properties of supported types.
   Each ingot is at most the store's maximum size, its content's bytes and
   its properties' encoded bytes, and the request at most the store's
   maximum of bytes.
2. The partition's counter gives the ingots its next numbers. Each ingot's
   add is stored, its partition, number, incarnation, and the time of
   acceptance, then the ingot under its incarnation: its partition, ingot
   UUID, content kind, content, and properties. A UUID a live ingot of the
   partition holds refuses the request whole.
3. Each registered consumer's position in the partition is told the
   partition's latest number.

The request is accepted when the transaction commits. A refused request
writes nothing, and its error says what to change: `RequestTooLargeError`
(split the request; it names the unit and the maximum), `IngotTooLargeError`
(names the ingots), or `IngotAlreadyExistsError` (names the UUIDs). An add to
a partition the store has dropped raises `PartitionDroppedError`.

### Delivery

Each registered consumer has a *position* in each partition with changes:
the consumer is done with every change numbered at or below it, having
processed it or set it aside as a failure. Each add and deletion tells the
partition's positions its latest number, in its own transaction. A position
is due while changes wait past it, and when one of its second passes or
failures comes due.

A claim takes the consumer's position that came due first and holds it under
a lease. Through it, the claim takes up to its limit of changes: the
position's due second passes, then its due failures, then the next changes
past it in number order, whose adds come as records and whose tombstones as
first passes. So a consumer gets a partition's changes in the order the
partition accepted them. A claim takes one partition's changes. A held position is not claimed
again until its batch ends or its lease and backoff pass, whatever the
partition accepts meanwhile. A claim passes over a partition that another
transaction is writing, so claims running at once take different
partitions' positions. A position released with changes still waiting past it comes due
at once, behind the positions that came due before it, so the partitions
with work are claimed in rotation. The runner hands the consumer the batch's
delete jobs, then its records and a renewal, a call for each. Where some job
of a call succeeded, it completes the jobs the consumer processed, records
the first passes it ran, and fails the others with the errors the consumer
reported.

The consumer renews the batch right before each write to its own stores and
writes only for the incarnations the renewal returns. The renewal reads which
of the batch's ingots are live, so a deletion either takes effect after a
renewal that returned the ingot's incarnation, or keeps the renewal from
returning it. Each claim gives its position a claim generation, one more than
the position's last, and every renewal and end matches it: a batch that
outlasted its lease and was taken over changes nothing, its ends raise
`JobClaimStaleError`, and the claim that took over processes the changes
again.

Ending a batch moves the position past every prefix of the changes it took
past the position that the batch has ended, so a batch ended in parts moves
it as it goes. A consumer's call names, in what it returns, each change
whose failure it knows to be the change's own, and raises for any other
failure. A named change is set aside as a failure, retried through its
position after a backoff that doubles from a base up to a maximum, so a
change at fault never holds up its partition. A failure that has had the
store's maximum of attempts since its last pass is no longer retried.

A call that raises ends none of its jobs: the runner leaves them claimed. A
claim that never ends, as this one, or one whose consumer a change brought
down, leaves its position to its lease and backoff. The claim after it takes
one change, and so does each claim until one ends, so the claims that go on
failing to end hold the same change alone. When a position has had the maximum of
claims since a batch last released it, the store sets aside, with no
attempts left, the second pass or the change past the position that its next
claim would take, and the rest move on. A failure counts each claim's
attempt on it, so one that keeps its claims from ending runs out of attempts
by its own count. The store reports the claim that takes a change's last
attempt, and the failure of a change at the maximum. Changes may be
delivered more than once, so a consumer processes an incarnation
idempotently.

An ingot is fully delivered to a consumer once the consumer's position is
past its add and no failure holds it.

### Deletion

A deletion is one transaction: it deletes the adds of its ingots, which
deletes the ingots, and any failures of their adds, by cascade; records a
tombstone for each deleted incarnation; and tells the partition's positions.
With no consumer registered, it records no tombstone. Reads stop returning
the ingots when it commits; their content is gone from the store with them.

Each consumer runs each tombstone twice, and its `delete` removes what it
keeps for the incarnation. The first pass comes when the consumer's position
reaches the tombstone. The second comes once the store's second-pass delay
has passed since the deletion. A consumer's write for the incarnation can
still be in flight when the deletion commits, after a renewal that ran
before it, and the first pass can miss what the write adds; the second
removes it. Such a write began before the deletion committed, so it lands
within the longest a write can be in flight after its renewal: the delay
must exceed that by a wide margin, and one delay serves every consumer,
whenever each one's first pass ran. A position's second passes trail its
first: they take the tombstones its first passes are past, once due, and a
second pass also covers a first pass that failed. A tombstone is deleted
once every consumer's second passes are past it and no failure references
it.

An ingot's deletion is fully applied to a consumer once the consumer's
second passes are past its tombstone and no failure holds it. What a
consumer removes for a deleted incarnation is its own policy. A consumer may
keep data derived from many ingots and offer its own deletion for it.

### Reads

`get_by_incarnation` answers the live records of a set of incarnations in
one read. A consumer's read path maps its hits to incarnations, reads them
here, and drops every hit whose incarnation is missing, so a deleted ingot
leaves every result at once, whatever its consumers have yet to remove. The
same read hydrates the hits with the ingots' content.
`get_live_incarnations` answers which incarnations are live without reading
the ingots, for a read path that returns derived data alone.

### Consumers

The registered consumers are the store's own durable state.
`register_consumer` and `unregister_consumer` lock the partitions' table in
a mode that a turn's first statement conflicts with: they wait for the adds
and deletions in flight, and hold off new ones until they commit. So every add
and deletion tells the positions of the consumers registered when it takes
its turn, whichever process runs it, and a registration may run while other
processes use the store.

A consumer registered after ingots were accepted gets a position at the
start of each partition with changes, and its claims walk each partition's
log as any consumer's do. The tombstones recorded before the registration
end incarnations it never processed, so they need no passes from it: its
second passes start past them, and its first passes skip them. No add or
deletion runs while the registration holds the lock, so every later one
tells the new positions itself.

Unregistering a consumer deletes its positions and its failures, and the
tombstones that no other consumer still owes a pass. What it keeps stays,
since it gets no delete job for it.

### Partitions

The store keeps every partition's changes, ingots, positions, and failures
under the partition's UUID, and is a `PartitionedStore`: its owner's
partition manager creates, purges, and drops its partitions with the
owner's other stores. A purge walks the partition's changes in number
order, in bounded batches from a cursor on the partition's row; deleting a
change deletes its ingot and its failures by cascade. Each change takes a
number past every earlier change's in the partition's turn, so none appears
behind the cursor, and the walk ends at the first call that finds nothing
after it. Dropping the partition deletes its row, and its positions by
cascade. A deleted partition's changes are delivered like any other's until
its purge deletes them.

### Tables

`ingot_store_pt`, one row per created partition:

| Column | Type | Role |
|---|---|---|
| `partition_uuid` | UUID, primary key | The partition. A turn updates the row, which locks it. Its positions reference it and cascade from it. |
| `last_seq` | integer | The number of the partition's latest change, 0 before its first. |
| `changes_purged_through` | integer, nullable | How far the purge's walk got. |

`ingot_store_cs`, the registered consumers:

| Column | Type | Role |
|---|---|---|
| `consumer_name` | string, primary key | The consumer. Its positions reference it and cascade from it. |

`ingot_store_ch`, the changes:

| Column | Type | Role |
|---|---|---|
| `partition_uuid`, `seq` | UUID, integer; primary key | The change's number in its partition, unique across both kinds. Serves the purge's walk and the claims' reads of the next changes. |
| `kind` | string | `add` or `delete`, by a check. An index on (`partition_uuid`, `seq`) of the tombstones alone serves second passes and their due times. |
| `incarnation_uuid` | UUID | The incarnation the change starts or ends. Unique: one change of an incarnation at a time, since a deletion deletes the add before it writes the tombstone. An ingot references its add by it, and the deletion of adds finds them by it. |
| `changed_at` | timestamp | When the store accepted the change, on the database clock, in the partition's turn. A tombstone's starts the second-pass delay. |

`ingot_store_ig`, the live ingots:

| Column | Type | Role |
|---|---|---|
| `incarnation_uuid` | UUID, primary key | The incarnation, by which the ingot references its add and cascades from it. Serves reads by incarnation, renewals, and the claims' reads of each change's ingot. |
| `partition_uuid`, `ingot_uuid` | UUID, UUID | The partition, and the caller's address in it. (`partition_uuid`, `ingot_uuid`) is unique, which refuses a UUID a live ingot holds, and is the table's one index led by the partition. |
| `content_kind`, `content`, `properties` | string, bytes, JSON | The ingot. |

`ingot_store_ps`, the consumers' positions:

| Column | Type | Role |
|---|---|---|
| `consumer_name`, `partition_uuid` | string, UUID; primary key | The position. Each references its row and cascades from it; an index on `partition_uuid` serves the partition's adds and deletions, and its cascade. |
| `first_seq` | integer | The consumer is done with every change at or below it, or set it aside. |
| `second_seq` | integer | Every tombstone at or below it had its second pass, was set aside, or was recorded before the consumer registered. |
| `head_seq` | integer | The partition's latest number, as its latest add or deletion told the position. A check keeps `first_seq` at or below it. |
| `claimable_at` | timestamp, nullable | When a claim may take the position: now while changes wait past it, else when its next second pass or failure comes due, or once a claim's lease and backoff have passed; NULL while nothing waits. (`consumer_name`, `claimable_at`), over the positions with a time, serves claims. |
| `attempts_without_progress` | integer | Claims since a batch last released the position: zero under no claim. An add or deletion leaves the due time of a position with claims as it is. |
| `claim_generation` | integer | The generation of the claim that holds the position: advanced by each claim and by the end that releases it. |

`ingot_store_fl`, the changes consumers set aside:

| Column | Type | Role |
|---|---|---|
| `consumer_name`, `partition_uuid`, `seq` | string, UUID, integer; primary key | The change a consumer set aside, read only through its position. References the position and the change, and cascades from each; an index on (`partition_uuid`, `seq`) serves the change's cascade and the check whether a failure still references a tombstone. |
| `second_pass` | boolean | For a tombstone, whether the pass that failed is its second. |
| `attempts` | integer | Claims since the change's last pass. At the store's maximum, no claim takes it. |
| `claimable_at` | timestamp | When a claim of its position may retry it. |

### Locking

On PostgreSQL every transaction that writes a partition's rows takes the
partition's *turn* first: its first statement updates the partition's row,
which locks the row until the transaction ends. So one transaction at a
time holds locks on a partition's rows, whichever rows it locks and in
whatever order, and none relies on the order in which another takes its
locks.

- **Adds, deletions, purge batches, renewals, and batch ends** wait for
  their partition's turn. A drop takes the turn by deleting the row.
- **A claim** takes the turn of the first due position's partition whose
  turn is free, and passes over the partitions whose turns are taken. So
  claims running at once take different partitions, and a claim waits for
  no turn.
- **A registration or unregistration** takes every partition's turn at
  once: it locks the partitions' table, as its first lock, in a mode that
  conflicts with an update or deletion of any of its rows, and with itself.
  It waits for the turns in flight and holds off new ones.

A deadlock is a cycle of transactions that each hold a lock while waiting
for the next one's. A transaction waits for its turn holding no lock. Once
it has the turn, every row it locks is its partition's, which no other
transaction locks meanwhile, or a consumer's row, which it locks in a
shared mode and only an unregistration locks otherwise. So a transaction
that holds a lock waits for none, and no cycle forms.

On SQLite every write transaction takes the database's write lock at
`BEGIN`, so writers take turns.

### Interface boundaries

Each store is its own interface and may use its own backend and database.
The rule: **a boundary between two interfaces sits only where no transaction
and no single read must span them, and every operation that crosses one
follows a named protocol.**

| Crossing | Protocol |
|---|---|
| A consumer processing an ingot | Its claim through its position, renewed before each write |
| A deletion reaching a consumer's stores | Its claims of the tombstone, in two passes |
| A read of a consumer | The incarnations of its hits, read from the store |
| A partition's lifecycle and every store | The partition registry's fencing and purge |

Data that must change in one transaction, or be read in one statement, sits
behind one interface: the changes, the consumers' positions and failures,
and the registered consumers are all the store's.

## Decisions

- **Acceptance decides on the ingots alone.** Derived data is written by
  consumers after acceptance, so no limit a consumer meets can refuse a
  request, and a request's transaction is bounded by its own size.
- **A partition is a numbered, compacted log of changes.** Adds and
  deletions are both changes to a partition at a point in its history, so
  they take numbers from one counter, and the numbers order the history
  whatever the change. The log keeps an add while its ingot is live and a
  tombstone while a consumer needs it, as a compacted Kafka topic keeps the
  latest record of each key, and a tombstone until its consumers have read
  it. Every reader of the order reads the same numbers: consumers'
  positions, an online move's catch-up of adds and deletions alike, and a
  consumer that needs acceptance order. Numbering adds alone would leave
  deletions with no record any of them could read.
- **Each consumer reads each partition's log through a position.** A position
  is one row per consumer and partition that stays as the consumer catches up,
  so the table claims search always holds a row for each, and the planner
  never takes it for empty. At worst, a claim's search reads the consumer's
  positions that have something due, one per partition, never its changes. A
  claim's other reads are bounded by the position: the next changes past
  it, its failures, and the tombstones up to its first passes. An add or
  deletion tells one position per consumer, however many ingots it holds, and
  a batch's claim, renewal, and end each write one position. A position
  delivers its partition's changes in number order, which a consumer that
  needs acceptance order relies on.
- **A change the consumer names is set aside.** The consumer names a change
  only when it knows the failure to be the change's own. The change gets a
  row of its own, retried through its position after a backoff, so the
  position moves on and the change never holds up its partition, alone in
  its call or not. A partition that accepts one change at a time delivers
  each alone, so a change at fault there is alone in its call.
- **A call that raises leaves its batch unfinished.** A consumer raises for
  every failure it does not know to be one change's own, a service it
  depends on being unavailable among them. Nothing is set aside: the
  position stays, the changes are claimed again after the lease and a
  backoff that doubles, one at a time, and the first claim that ends puts
  the position back to full batches. While a service is unavailable each
  partition waits at its position, each retry costs one change's work, and
  the log holds what is owed. A raise is not taken to mean that no change
  is at fault: a change whose calls keep raising is the one claimed alone,
  and is set aside at the maximum of attempts, its partition waiting until
  then. So a consumer in doubt raises. The backoff's maximum bounds how
  long after the service returns a partition resumes, and the maximum of
  attempts bounds how long a service may be unavailable before a change
  that was not at fault is set aside.
- **A claim after one that never ended takes one change.** A claim that
  never ends reports nothing, so the store cannot tell which of its changes
  kept it from ending. Taking one change at a time from then on means that
  the claims that go on failing to end all hold the same change, and it is
  the one set aside when they reach the maximum of attempts. A consumer
  that was only restarted mid-batch pays one small batch. An add or
  deletion leaves the position to its lease and backoff, so a partition
  that keeps accepting changes does not hurry the attempts.
- **Changes have kinds.** The changes of both kinds share a table, so one
  primary key makes their numbers unique across kinds, and a position reads
  one sequence. A table per kind of change would leave the shared numbering
  undeclared.
- **Every change keeps its time.** A tombstone's time starts the second-pass
  delay. An add's time is read by nothing in the store, and is kept so that
  the changes' table has no column that only one kind fills, and for a
  reader that comes to need when an ingot was accepted.
- **Live ingots in a table of their own.** A tombstone is a change with no
  ingot, as a Kafka tombstone is a record with no value, so the ingots sit
  beside the changes, each referencing its add by the incarnation. Every
  column of both tables is required, and reads of ingots name no kind. Each
  add costs a second row, and the database does not require an add's ingot:
  the add writes both in one transaction. An ingot carries what a read of
  it returns, so reads never join the changes.
- **A partition's writes take turns.** The counter's lock orders a
  partition's changes as they commit, so no number is passed by a later
  commit, and a position can pass a number knowing nothing will appear
  behind it. Concurrent adds to one partition run one at a time, which a
  partition's usual rate of writes leaves far from binding. A write that
  stalls holds up its partition's writes, not its reads or other partitions.
- **One locking rule.** Every transaction that writes a partition's rows
  takes the partition's turn first, so ruling out deadlocks needs no account
  of which rows each transaction locks, or in what order. The rule
  costs each claim, renewal, and batch end a statement, and puts each
  consumer's batches of a partition in line with the partition's writes;
  other partitions are unaffected, and a consumer's own work on a batch runs
  outside any turn. A claim passes over a partition whose turn is taken
  instead of waiting for it, so claimers spread over the partitions with
  work. On PostgreSQL 18, with four writers adding to one partition without
  pause, claims delivered 98.8% of the ingots while the writes went on.
- **A batch holds one position's changes.** A batch of one partition is
  checked for liveness once and written through one partition's handles.
  Ending it moves the position past the prefix the batch has ended, so a
  batch ended in parts makes progress as it goes.
- **A claim takes the position that came due first.** A position comes due
  when changes arrive past it, and again when its batch ends with more
  waiting, so the partitions with work are claimed in rotation, in the order
  they came due, and a bulk import's partition is claimed among the others.
- **The second pass is due a delay after the deletion.** The writes it
  guards against began before the deletion committed, so the delay bounds
  them from the deletion, whenever each consumer's first pass ran. One delay
  covers every consumer, so no consumer keeps a schedule of its own, and a
  tombstone's time is all its second passes need.
- **Statements find rows by keys an index leads.** The planner estimates a
  partition's rows from the average partition, while a bulk import's
  partition holds far more, and a prepared statement's generic plan cannot
  see which partition it serves. So a claim searches positions, which stay,
  by consumer and due time; it reads the next changes past the position
  through the changes' primary key, in number order, and each change's
  ingot by the incarnation alone, in a subquery of its own; renewals and
  ends find the batch's position by its key; reads and the deletion of adds
  find ingots and changes by incarnation alone; and the purge walks a
  partition's changes by number. On PostgreSQL 18, with one partition of
  250,000 changes among 200,000 partitions of one, a claim of 100 changes
  took at most 12 ms, a read of 100 ingots 8 ms, the deletion of 100 ingots
  14 ms, and a purge of 10,000 changes 90 ms, in each of four states of the
  tables' statistics: never analyzed, freshly analyzed, analyzed before the
  large partition arrived, and recording the tables empty while they held
  these rows.
  Ingot UUIDs are the caller's, unique within a partition alone, so a lookup
  of them looks each key up within the partition by itself, through the one
  index of the ingots' table that the partition leads. Each lookup by itself,
  of a caller's UUID or of a change's ingot, is a subquery kept apart from
  its statement by an `OFFSET` of zero, as the segment store's lookups by a
  list of keys are: PostgreSQL's planner leaves such a subquery unmerged,
  which its reference does not state, and merged it returns the same rows
  by a plan chosen once for them all. With the tables' statistics recording
  them empty, that plan read the ingots' whole index for each change, and a
  claim of 100 changes took 2 to 4 s.
- **The caller's identifiers are scoped by their partition; the store's
  are not.** An ingot UUID is the caller's, unique only where the caller
  keeps it unique, so its key holds its partition. The store mints
  incarnations at random, unique without their partition, so their keys
  hold them alone, and a lookup by one names it alone: where the caller
  supplies the incarnations, a read keeps the partition's rows of those it
  finds. A condition on the partition would let a plan read the partition,
  or a whole index that holds it, instead. An ingot references its add by
  the incarnation for the same reason. Referencing it by the partition and
  the add's number gave the ingots' table two indexes led by the partition,
  which the planner prices alike where it estimates a partition at one row,
  and it then read the partition's ingots once for each change. On
  PostgreSQL 18, with statistics from before a partition of 250,000 changes
  arrived among 200,000 partitions of one, a claim of 100 changes took up to
  2.6 s, the deletion of 100 ingots 6.3 s, and a purge of 10,000 changes more
  than five minutes. By the incarnation they took 6 ms, 10 ms, and 72 ms. A partition moved to another
  database keeps its incarnations, which consumers' data is keyed by, and
  the database refuses one that another partition there holds, which random
  UUIDs make vanishingly rare.
- **Consumers are registered in the store.** Every process tells the same
  consumers' positions, whatever its configuration. A registration holds off
  the partitions' writes while it creates the consumer's position in each
  partition with changes, so each position starts from a head no write can
  pass meanwhile. The pause lasts as long as the longest write in flight and
  the registration itself, which grows with the number of partitions.
- **The claim protocol lives in the runner.** Every consumer gets the same
  claim, renewal, completion, and failure handling, and implements only
  `add` and `delete`.
- **A claim generation fences a batch.** Each claim gives its position a
  generation, one more than the position's last, and the end that releases
  the position advances it again. Every renewal and end matches it, so a
  batch taken over, or a batch already ended, acts on nothing. A claim UUID
  would fence as well, unique only by chance, as the partition registry's
  tombstone claims are fenced by a generation on the row. The cost is
  repeated processing when a batch outlasts its lease, which a lease longer
  than the processing keeps rare.
- **An end on jobs a batch no longer holds raises.** One error,
  `JobClaimStaleError`, names them, as the partition registry's tombstone
  claims raise one error, and the jobs the batch still holds are ended.
- **Properties beside opaque content.** They are typed values kept in the
  clear, so a filter can read them without decoding the content, and the
  content can change its model without changing them.

## Alternatives considered

- **A pending marker on the input** (#1738, #1965's first approach). The add
  stores the input as pending, writes every memory system in the request,
  and marks the input committed; a sweeper redrives pending inputs. The
  memory systems' writes stay in the request, so their outputs can still
  refuse it late.
- **Each memory system storing its own copy of the input** (#1965's fourth
  approach). The content is stored once per memory system, and each still
  needs a way to receive every input.
- **One transaction across the store and every memory system.** The memory
  systems' stores include remote vector stores, which share no transaction
  with SQL.
- **Consumers listed in each process's configuration.** An add on a process
  that does not list a consumer tells it nothing, and nothing finds the
  ingots it missed.
- **A cache of recent deletions in each process**, instead of reading
  incarnations. A deletion would reach reads only after the cache's refresh.
- **Deleting from every memory system in the deletion's request.** A memory
  system whose delete fails would keep returning the input.
- **Numbers from one sequence for the whole store.** A sequence hands out
  numbers as rows are inserted, not as they commit, so a reader cannot pass a
  number without the store quiet, and its numbers are its database's own, so
  a moved partition would be renumbered.
- **A job row per change and consumer**, claimed by consumer and due time.
  Each ingot would cost a row per consumer, written and deleted again, and
  claims would search a table that fills and drains. When the table drains
  while in use, VACUUM cannot shrink it, and its statistics record no rows
  on its remaining pages: the planner then estimates every statement on it
  at one row until autovacuum analyzes it again, and a claim may read and
  sort a consumer's whole backlog, through any index that holds the
  consumer, or through its own index read whole.
- **The store analyzing the job table when it refills**, so its statistics
  never record it empty while it holds rows. Postgres-backed queues leave
  their tables' statistics to the operator, and a role that serves without
  owning the table may not analyze it.
- **Keeping finished jobs for a while**, as queues that keep them for
  history and de-duplication do. Claims would name a finished condition,
  whose statistics can record nothing pending as a table's can record it
  empty, and each job would be written twice more.
- **An agreed order in which transactions lock positions, failures, and
  changes.** Each transaction would have to keep the order, with nothing to
  refuse one that stops keeping it.
- **Turns only for the transactions that lock several rows.** A claim's
  lease, a renewal, and a batch end that only moves its position each lock
  one row, and need no turn if each is one statement that waits for nothing
  while it holds the row. That saves each a statement, and turns the rule
  into one with an exception to keep: a claim that also writes failures
  splits into several transactions, and a second update of a position in
  one transaction locks the rows the position references, for the
  database's check of its foreign keys.
- **Setting aside every change of a call that raises**, as a job row for
  each change counted each claim's attempt on it. A change at fault that
  the consumer raised for would never hold up its partition. A service
  being unavailable would set aside every change delivered meanwhile, each
  retried by itself at the cost of its work, and each out of attempts once
  the service stayed unavailable past its retries.
- **Leaving unfinished a call whose every change the consumer names**, so
  that a consumer that names changes for a service being unavailable sets
  none aside. A change at fault that is alone in its call would hold its
  partition for the maximum of attempts though the consumer had named it.
- **Handing a batch whose call raised back to be claimed again whole, with
  no attempt counted**, taking the raise to mean that no change is at
  fault. A partition would resume sooner after the service returns, for a
  call more on a batch and each retry costing the whole batch's work. A
  consumer that raised for one change's fault would hold that change's
  partition where it is for good.
- **Setting aside the first change of a batch whose claims never end.** A
  batch holds many changes, and the first is the cause no more often than
  any other, so changes that were never at fault would be set aside one
  after another until the one at fault came first.
- **Setting aside every change of such a batch**, as a job row per change
  would count each claim's attempt on each. The partition moves on after one
  round of attempts, with every change that shared the batch set aside.
- **One change per claim until the position is past the whole batch that
  never ended.** A change at fault late in the batch would be reached with
  fewer claims that never end, for a column more on each position, and a
  consumer restarted mid-batch would work through the batch one change at a
  time.
- **A limit on the positions one claim releases with nothing to deliver.**
  The claim would answer that nothing is claimable while positions were
  due.
- **A window of numbers past the position**, read in no order, in place of
  the next changes in number order, so that no plan could read and sort a
  position's backlog. No plan did, in any state of the tables' statistics
  measured. A window whose changes are gone needs a search for the next
  change, and a window of low numbers is estimated at a large share of the
  changes, since every partition's numbers start at one: on PostgreSQL 18 a
  claim at the start of a large partition, planned for its values, took 268
  ms scanning the ingots' table.
- **The time of acceptance on each ingot's record.** No consumer reads it.
  Each change keeps its time, so a record can carry it once one does, for a
  join of the ingot with its add or a second copy on the ingot: on
  PostgreSQL 18, with a million ingots in memory, a read of 100 ingots took
  0.96 ms with the join and 0.76 ms without.
- **A single pass after the delay.** Cheaper by a pass, but every
  deletion's derived data would stay in consumers' stores for the whole
  delay, not only a write that was in flight.
- **One table of changes holding the ingots.** Each add would be one row,
  and write less. A tombstone's ingot columns would be null, with a check
  tying them to the kind and a partial index for the live UUIDs, and every
  read of ingots would name the kind.
- **Keys of incarnations scoped by their partition**, so no two partitions
  could hold the same one in any database. Every lookup by one would name
  the partition as well, and a plan could read a partition, or an index that
  ends with the partition, instead.

## Consequences

- An ingot is readable from the store once its add commits, and reflected in
  a consumer once that consumer has processed it.
- A request fails only on what it carries: its size, its ingots' sizes and
  shapes, or a UUID already live.
- Each ingot costs an add and an ingot row; each add or deletion request
  tells one position per consumer. Each deletion costs a tombstone, which
  each consumer passes twice.
- A partition's writes, and its consumers' claims, renewals, and batch
  ends, take turns. The consumers' own work on a batch runs outside any
  turn.
- After a claim that never ended, its position's next claim holds one
  change.
- While a consumer's calls raise, nothing is set aside: each partition
  waits at its position and is tried one change at a time, at a wait that
  doubles up to the backoff's maximum.
- A change at fault that the consumer raises for holds its partition until
  it is set aside at the maximum of attempts.
- A consumer that names changes for a failure that is not theirs sets each
  aside.
- Every read of a consumer includes one read of its hits' incarnations.
- Registering a consumer holds off the store's writes while it creates a
  position in each partition with changes; the consumer then walks every
  partition's log from the start.
- A change past the maximum of attempts stays set aside, unclaimed, until it
  or its partition is deleted or an operator resets its attempts.
