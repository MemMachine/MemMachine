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
  retried for as long as it fails, and its attempts are counted.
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
ingot. Each consumer reads each partition's log through two *positions* of
its own, one for the adds and one for the deletions, and gets each change as
a *job*: an add's ingot to process, or a
deletion to apply. Each consumer works through its own jobs in batches of
one partition's jobs of one kind, under leases, on any process.

### Roles

- **The store** (`IngotStore`, `common/ingot_store/`) holds each partition's
  changes, its registered consumers, and their positions, and hands out
  claims on jobs. It calls no consumer. `SQLAlchemyIngotStore` is its one
  implementation, on PostgreSQL and SQLite 3.35 or newer.
- **A consumer** (`IngotConsumer`) processes an ingot's record into data of
  its own, and removes that data for a deleted incarnation as its own policy
  decides.
- **The job runner** (`IngotJobRunner`) is one consumer's jobs in one store.
  Each run claims a batch of add jobs, or of delete jobs, calls the consumer
  with the batch, and ends each job by the call's outcome. The claim protocol
  is written once, in the runner, for every consumer.
- **Whoever builds the store** prepares it, registers the deployment's
  consumers, and repeats each consumer's runs of both kinds. How many runs of
  each kind to have at once, on which processes, and how long to wait once a
  run finds nothing are theirs to decide. A kind of job that nobody runs is
  never done.

### Interface

```python
class IngotStore(PartitionedStore):
    async def prepare(self) -> None: ...
    async def startup(self) -> None: ...
    async def register_consumer(self, consumer_name: str) -> None: ...
    async def unregister_consumer(self, consumer_name: str) -> None: ...
    async def retry_now(self, consumer_name: str) -> int: ...
    async def retry_partition_now(
        self, consumer_name: str, partition_uuid: UUID
    ) -> int: ...
    async def claim_add_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> AddJobBatch | None: ...
    async def claim_delete_jobs(
        self, consumer_name: str, *, limit: int, lease_seconds: int
    ) -> DeleteJobBatch | None: ...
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


class JobBatch(ABC):  # partition_uuid
    async def renew(self, *, lease_seconds: int) -> set[UUID]: ...
    async def complete(self) -> None: ...
    async def fail(self) -> None: ...


class AddJobBatch(JobBatch):  # records, attempts by incarnation
    ...


class DeleteJobBatch(JobBatch):  # jobs
    ...


class IngotConsumer(ABC):
    async def add(
        self,
        partition_uuid: UUID,
        records: Sequence[IngotRecord],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> None: ...
    async def delete(
        self,
        partition_uuid: UUID,
        jobs: Sequence[DeleteJob],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> None: ...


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
    async def run_add_jobs(self) -> bool: ...
    async def run_delete_jobs(self) -> bool: ...
```

`Ingot` holds `ingot_uuid`, `content_kind`, `content`, and `properties`.
`IngotRecord` is the store's record of an accepted ingot: the `ingot` and the
`incarnation_uuid` the store minted for it. What the store assigns belongs
to the record, never to the ingot.

A `DeleteJob` holds a delete job's `incarnation_uuid`, `second_pass`, and
`attempt`. A `JobBatch` holds jobs of one partition and one kind, a job being
one change's delivery to one consumer: an `AddJobBatch` holds add jobs'
`records` with their `attempts`, and a `DeleteJobBatch` delete `jobs`.
`renew` holds a batch's jobs for longer, and for add jobs fences the
consumer's writes. `complete` ends every job of the batch as done, and `fail`
ends every job as failed. An end of a batch that no longer holds its jobs
raises `JobClaimStaleError`, which names them.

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

Each partition's row holds the number of its latest add and of its latest
deletion, and each change takes the number after the larger, adds and
deletions alike, so the numbers order the partition's history. The log is
kept compacted. An add is a change whose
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
2. The ingots take the partition's next numbers. Each ingot's
   add is stored, its partition, number, incarnation, and the time of
   acceptance, then the ingot under its incarnation: its partition, ingot
   UUID, content kind, content, and properties. A UUID a live ingot of the
   partition holds refuses the request whole.
3. Each registered consumer's position among the partition's adds comes due.

The request is accepted when the transaction commits. A refused request
writes nothing, and its error says what to change: `RequestTooLargeError`
(split the request; it names the unit and the maximum), `IngotTooLargeError`
(names the ingots), or `IngotAlreadyExistsError` (names the UUIDs). An add to
a partition the store has dropped raises `PartitionDroppedError`.

### Delivery

Each registered consumer has two *positions* in a partition: one among its
adds, and one among its deletions. The consumer has ended every change of the
position's kind numbered at or below the position: it is done with the
change, or has set it aside as a *failure* after a call that failed. Each add
and deletion makes the positions of its kind due, in its own transaction, and
creates the positions the partition lacks. A position has next changes while
it is behind the number of the partition's latest change of its kind.

A position has two lines of work:

- **The next changes** past the position, in number order. One claim at a
  time holds them, since the position moves through them in order. The line of
  a deletions' position also holds the second passes that are due (see
  [Deletion](#deletion)).
- **The failures**, each claimed by itself. A claim takes one only while fewer
  of the position's failures than the store's limit on retries in flight are
  held under leases that have not ended.

So a partition's adds, deletions, and failures of both run at the same time,
and none of them waits for another's call.

A claim is for one kind of change, and takes work from one line of one
position: the next changes or the due second passes, up to the claim's
limit, or one failure. The adds come as records. The position is the
consumer's one of that kind that came due first. Of its lines that may start
a call, the claim takes the one that has waited the longest, counted from
when its work came due or from its own last claim, whichever is later. A
claim passes over a partition that another transaction is writing, so claims
running at once take different partitions. A position that still has work
after a claim or an end comes due again no earlier than that transaction,
behind the positions that came due before it, so the partitions with work
are claimed in rotation, whatever work each holds.

The consumer renews a batch of adds right before each write to its own stores
and writes only for the incarnations the renewal returns. The renewal reads
which of the batch's ingots are live, so a deletion either takes effect after
a renewal that returned the ingot's incarnation, or keeps the renewal from
returning it. Each claim takes the next number from a counter on its
partition, and every renewal and end matches it: a batch whose jobs another
claim has taken changes nothing, and its ends raise `JobClaimStaleError`.

A call holds its jobs under a lease, and renews to hold them for longer, for
adds and deletions alike, so a call may take as long as its work does. Nothing
ends a call but the consumer: it sets a time limit of its own on each step of
its work, so that the call ends or renews before its lease does.

A call of the consumer returns once the consumer is done with every change it
was given, its writes finished, and raises otherwise. Four rules follow:

1. **A call returns.** Its changes are done, and ending the batch moves the
   position past them.
2. **A call raises.** Each of its changes is set aside as a failure, a row of
   its own, and the position moves past them as past the changes that are
   done. A failure is retried by itself: at once after the call that set it
   aside, then after a wait that starts at the store's first retry wait and
   after each failed retry is longer by the store's growth factor, twice as
   long by default. It is retried
   for as long as it fails, an add and a deletion alike, and its row counts
   the claims.
3. **Each line starts calls no faster than its position's rate.** The rate is
   in calls per minute, and sets the least time between the starts of two
   calls of a line. It begins at the store's highest rate. A failed call for
   next changes halves it, down to the store's lowest rate. A call that
   returns adds the store's step to it, whether it was for next changes or
   for a failure. A failed retry leaves it as it is.
4. **At the lowest rate, a claim of next changes takes one.**

A claim whose lease passes before it ends, its worker having died or its call
having outlasted the lease, counts as a call that raised, and its jobs are run
again while such a call still runs. The next claim that takes a position
whose claim of next changes ran out sets aside the changes the claim still
held, and halves the rate. A failure's attempt is counted, and its wait
lengthened, when a claim takes it: a retry that never ends is due again once
its lease and then that wait have passed.

So a change at fault costs its partition one failed call, and a retry at a
rate that falls for as long as it fails. While a service the consumer depends
on is unavailable, each position with changes halves its rate with each failed
call for next changes, until its lines start calls at the lowest rate and its
next changes are taken one at a time, and its log holds the rest. Once the service returns, the first call
that returns puts the position back to full batches, and each further one
raises its rate. The store logs a warning when a position reaches its lowest
rate.

`retry_now` makes each of a consumer's failures due at once, for use once
what failed them is put right. It changes when failures are due and nothing
else: a failure that fails again waits as long as it would have, and each
line still starts calls no faster than its rate. A failure whose retry holds
it under a lease that has not ended is due when that lease ends, and if the
retry fails, at once, with its waits starting over. A failure that is due
already keeps its due time, and the call returns how many it made due sooner.
The call visits each failure once: the partitions that hold failures of the
consumer in the order of their UUIDs, and within each, the failures of each
kind in number order up to the number of the partition's latest change of the
kind as the call found it, a bounded count in each transaction. `retry_partition_now` does the same for one partition.

Changes may be delivered more than once, so each call is safe to repeat: work
the consumer already holds is a success. Calls for adds, and calls for
deletions, of one partition may run at once.

An ingot is fully delivered to a consumer once the consumer's position is past
its add and no failure holds it.

### Deletion

A deletion is one transaction: it deletes the adds of its ingots, which
deletes the ingots, and any failures of their adds, by cascade; records a
tombstone for each deleted incarnation; and makes the consumers' positions
among the partition's deletions due.
With no consumer registered, it records no tombstone. Reads stop returning
the ingots when it commits; their content is gone from the store with them.

An add whose ingot is deleted before a claim takes it is never delivered, and
a deletion needs no order against the adds. Each consumer runs each tombstone
twice, and its `delete` removes what it keeps for the incarnation. The first
pass comes when the consumer's position among the deletions reaches the
tombstone. The second comes once the store's second-pass delay has passed
since the deletion. A consumer's write for the incarnation can still be in
flight when the deletion commits, after a renewal that ran before it, and the
first pass can miss what the write adds; the second removes it. Such a write began before the deletion committed, so it lands
within the longest a write can be in flight after its renewal: the delay
must exceed that by a wide margin, and one delay serves every consumer,
whenever each one's first pass ran. A position's second passes trail its
first: they take the tombstones its first passes are past, once due, and a
second pass also covers a first pass that failed. A second pass that fails
takes over that first pass's failure, which counts one more attempt and
keeps its wait. A tombstone is deleted once every consumer's second passes
are past it and no failure references it.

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
and deletion makes due the positions of the consumers registered when it takes
its turn, whichever process runs it, and a registration may run while other
processes use the store.

A consumer registered after ingots were accepted gets a position among the
adds of each partition with changes, at their start, and its claims walk each
partition's adds as any consumer's do. The tombstones recorded before the
registration end incarnations it never processed, so they need no passes from
it: the first deletion in a partition after the registration creates its
position among the deletions, past them. No add or deletion runs while the
registration holds the lock, so every later one makes the new positions due
itself.

Unregistering a consumer is permanent. It deletes the consumer's positions and
its failures, and the tombstones that no other consumer still owes a pass. The
consumer gets no job from then on, neither for the deletions it had yet to
apply nor for later ones, and the store does not reach what it keeps. So
whoever unregisters it clears that data, once no write of the consumer can
still land. A consumer registered later is a new one, under the same name too:
it keeps nothing yet, its claims walk every partition's adds from the start,
and it owes no earlier deletion a pass.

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
| `last_add_seq`, `last_delete_seq` | integer, integer | The partition numbers its changes of both kinds in one sequence. These hold the numbers of its latest add and of its latest deletion in it, each 0 before its first, and each change takes the number after the larger of the two. |
| `changes_purged_through` | integer, nullable | How far the purge's walk got. |
| `last_claim` | integer | The number of the partition's latest claim, 0 before its first. Each claim, of any consumer, takes the next. |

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
| `consumer_name`, `partition_uuid`, `kind` | string, UUID, string; primary key | The position, among the partition's changes of the kind. The consumer and the partition each reference their row and cascade from it; an index on `partition_uuid` serves the partition's adds and deletions, and its cascade. |
| `first_pass_through` | integer | Every change of the kind numbered at or below it has had its first pass from the consumer, or was set aside. An add has one pass, and a deletion two. |
| `second_pass_through` | integer, nullable | Every tombstone at or below it had its second pass, was set aside, or was recorded before the consumer registered. NULL among adds, by a check. A check keeps it at or below `first_pass_through`. |
| `claimable_at` | timestamp, nullable | When a claim may next take work from one of the position's lines; NULL while neither has any. (`consumer_name`, `kind`, `claimable_at`), over the positions with a time, serves claims. |
| `calls_per_minute` | integer | The rate at which each of the position's lines may start calls, at least 1 by a check. |
| `called_at`, `retried_at` | timestamp, nullable | When the latest claim of the next changes, and of a failure, began, from which the rate counts; NULL before the line's first. |
| `claim_number` | integer, nullable | The number of the claim that holds the next changes or second passes, which every renewal and end of its batch matches; NULL under none. |
| `leased_until` | timestamp, nullable | The end of that claim's lease; NULL under none. |
| `claimed_through` | integer, nullable | The number that claim's changes reach to: past `first_pass_through` for the next changes, at or below it for second passes; NULL under none. A check keeps the claim's three columns set together. |

`ingot_store_fl`, the changes consumers set aside:

| Column | Type | Role |
|---|---|---|
| `consumer_name`, `partition_uuid`, `kind`, `seq` | string, UUID, string, integer; primary key | The change a consumer set aside, read only through its position. References the position and the change, and cascades from each; an index on (`partition_uuid`, `seq`) serves the change's cascade and the check whether a failure still references a tombstone. |
| `second_pass` | boolean | For a tombstone, whether the pass that failed is its second. A check keeps it false for an add. |
| `attempts_without_progress` | integer | The attempts on the change since its last progress: each failed call for next changes or second passes that held it, and each claim of its retry, an open one included. |
| `retry_wait_seconds` | integer | The wait after its latest failed retry. |
| `claimable_at` | timestamp | When a claim may retry it: under an open claim, its wait after the end of the lease. |
| `claim_number` | integer, nullable | The number of the claim that holds it, which every renewal and end of its batch matches; NULL under none. |
| `leased_until` | timestamp, nullable | The end of that claim's lease; NULL under none. A check keeps the two set together. |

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
| A consumer processing an ingot | Its claim of the add, renewed before each write |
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
  they share one numbering, and the numbers order the history
  whatever the change. The log keeps an add while its ingot is live and a
  tombstone while a consumer needs it, as a compacted Kafka topic keeps the
  latest record of each key, and a tombstone until its consumers have read
  it. Every reader of the order reads the same numbers: consumers'
  positions, an online move's catch-up of adds and deletions alike, and a
  consumer that needs acceptance order. Numbering adds alone would leave
  deletions with no record any of them could read.
- **Each consumer reads each partition's log through positions.** A position
  is one row per consumer, partition, and kind of change that stays as the
  consumer catches up, so the table claims search always holds a row for each,
  and the planner never takes it for empty. At worst, a claim's search reads
  the consumer's positions of one kind that have something due, one per
  partition, never its changes. A claim's other reads are bounded by the
  position: the next changes past it, its failures, and the tombstones up to
  its first passes. An add or deletion writes one position per consumer,
  however many ingots it holds. A position's next changes are delivered in
  number order.
- **The number of a partition's latest add, and of its latest deletion, is on
  the partition's row.** The number is the same for every consumer, and the
  kinds are fixed, so two columns of the partition's row hold it once. Both
  are numbers of the partition's one sequence, in which a change of either
  kind takes the number after the larger of the two. A
  position holds its consumer's progress alone. Every transaction that reads
  the number has taken the partition's turn, which updates that row.
- **Adds and deletions have positions of their own.** A consumer's adds and
  deletions can depend on different services: event memory's adds use an
  embedder, and its deletions use its stores alone. With one position for both,
  a deletion waits behind the adds before it for as long as their calls fail.
  In a simulation of 300 partitions with 0.8 changes a second each, one in 50
  a deletion, in which every call holding an add failed for an hour, after a
  second each, deletions waited up to 47 minutes in one position with the adds,
  and up to 0.4 seconds in their own (400 runs at once, each failed retry's wait
  a tenth longer than the last, one simulation of each).
  A deletion needs no order against adds: its request deletes the add and the
  add's failures, and its second pass removes what a write in flight added.
  Adds and deletions stay changes of one log, under one numbering. The
  positions of both kinds share a table, since one column alone belongs to one
  kind: `second_pass_through`, NULL among adds, with a check that ties it to the
  kind. A copy of the first position in its place would be one more value to
  keep in step, a constant would mean nothing, and a table for each kind would
  repeat every other column.
- **Failures are claimed beside the next changes.** Each failure's claim is a
  lease on the failure, and the position's own lease is for its next changes
  alone. Under one lease on the position, a failure whose call takes a minute
  to fail would hold up its partition's next changes, and its other failures,
  for that minute. Claims hold a limited number of a position's failures at
  once, so that one partition's failures cannot hold every run the consumer
  has.
- **A call returns or raises.** A consumer reports nothing else: which of a
  failed call's changes is at fault, or whether any is. A consumer can tell
  that only by a second call without the change, or from an error whose
  type every service it depends on gets right, and a store that trusted
  either would turn a consumer's mistake into a change lost or a partition
  held. So the store decides on what it sees: the call, and whether it
  returned.
- **Every change of a failed call is set aside, and retried by itself.** A
  change at fault never holds up its partition, whichever of its call's
  changes it is, and a retry by itself separates the change at fault from
  the changes that shared its call: those succeed on their first retry,
  which is due at once.
- **A failure is retried for as long as it fails.** A change set aside is
  work the consumer still owes, a deletion's above all, so the store never
  stops retrying one. Each failed retry lengthens the wait before the next
  by a factor, so the retries of a change that cannot succeed cost
  less the longer it fails, with no limit to choose. The first retry is due
  at once, for the changes that only shared a failed call. The row's count of
  claims shows which changes are not finishing.
- **A second pass that fails takes over its first pass's failure.** No pass
  of the tombstone completed between the two failures, so the failure's
  count of attempts without progress goes on, and its wait stays as its
  retries left it. Its retry is due at once, as after every failed call for
  next changes or second passes.
- **A change that no call can finish is MemMachine's defect.** The store
  accepts a change on what it carries, so a change that stays among the
  failures because no call can finish it is MemMachine's fault, however its
  calls fail, and most likely a defect of the consumer. It is as grave as an
  outage of what the consumer depends on. The aim is to remove such cases, not
  to serve a partition well while they pile up. So the design loses nothing,
  shows which change it is, and limits what it costs other partitions; it
  makes no rule to keep a partition with a steady share of such changes fast.
  That partition falls behind until the defect is fixed, as in an outage. In a
  simulation of partitions with 0.8 changes a second each in requests of 10, in which a share
  of the changes failed every call for 24 hours and none after, with
  `retry_now` called then, the last change from before was done 3.8 minutes
  later where the share was 1%, and 1.9 hours later where it was 10% (one
  simulation of each).
- **Each failed retry doubles its change's wait, whatever else succeeds.**
  The rule reads nothing but the change's own retries, so its two bounds hold
  for every pattern of failures: a retry is due within as long again as its
  change has been failing, and the first wait, and a change is claimed 13
  times in its first day and 22 in its first year. Doubling is the usual form
  of a growing wait, one factor for every change keeps the logic simple, and
  the retries of changes that no call can finish hold few runs. Those runs are
  the rate at which such changes arrive, times the length of a failed call,
  times the tries each has made. In a simulation of 300 partitions with 0.8
  changes a second each, in which 1 in 1,000 adds failed every call after 60
  seconds, with 400 runs of add jobs at once, 251 runs were busy late in a
  36-hour run and the 99th percentile of the adds' wait was 48 seconds; with
  waits a tenth longer each time, every run was busy from the second hour and
  that percentile was 1.1 hours (one simulation of each). The two bounds pull
  against each other for any rule that reads only the change's own history: a
  retry due within a share f of the time failing costs about ln(T) / f tries.
  Doubling takes the fewer tries, and leaves the wait after a long failure to
  `retry_now`.
- **An operator's call makes failures due at once.** A change at fault is
  done only once its consumer is fixed, and then there are people at work on
  it who can make the call; after an outage they can as well. In simulations
  of 290 busy partitions and 10 with a change an hour, the last change was
  done 4.7 minutes after a 5-hour outage with the call made when the outage
  ended, and 4.1 to 4.2 hours after it with no call (two simulations of
  each). The call changes due times alone, so that a call made after a fix
  that fixed nothing costs one more round of tries: in the simulation of 300
  partitions above, with about 20,500 failures made due at once after a day
  and nothing fixed, the 99th percentile of the adds' wait was 41 minutes in
  the hour of the call and 50 seconds in the next; with every wait also put
  back to the first, it was 1.3 hours in that hour and 39 minutes to 1.2 hours
  in the eight that followed (one simulation of each). A retry that is running
  is the exception: its wait is put to none, since its failure would otherwise
  set the long wait again, and it left 22 of those failures waiting after a
  fix that worked, against none. The call is not atomic: it only moves due
  times earlier, every step of it is safe to repeat, and a part of it is a
  valid state. So it takes one partition's turn at a time, as every write
  does, and holds off no other partition's writes. It visits each failure
  once and keeps nothing but its place: a call that went on until no failure
  waited would not end where a fix had fixed nothing. On PostgreSQL 18 a step
  of 10,000 failures took 151 to 225 ms in four states of the tables'
  statistics and plans (medians of 10). The store does not make the call
  itself when a process starts: a change that brought its process down would
  then be retried at each restart.
- **A call's time is the consumer's.** The consumer knows how long each step
  of its work may take, so it sets those limits, and renews for as long as the
  work goes on. The runner sets none: a consumer whose work needed longer than
  a limit the runner set would have to queue that work itself, which is what
  the store is for. Both kinds of batch renew, since a lease that passes counts
  as a failed call for deletions as for adds.
- **A position's calls are paced by a rate, which failed calls halve and calls
  that return raise by a step.** A raise comes from a change at fault, from an
  unavailable service, and from a service given more than it can take, and
  nothing tells the store which, so one rule covers the three. Halving the
  rate backs off within a few failed calls, and raising it by a step lets it
  settle near what a service can take instead of overshooting, as TCP's
  congestion control does. The rate is the least time between the starts of
  calls, so it needs no measure of how long a call takes. In a simulation of
  300 partitions with 0.8 changes a second each, one in 50 a deletion, with
  400 runs of add jobs and 20 of delete jobs at once, and failed calls of one
  second:

  | | With the rate, at the store's defaults | Without it |
  |---|---|---|
  | Every call fails for 5 hours: failed calls | 368,000 | 7,600,000 |
  | The same: changes set aside | 206,000 | 4,400,000 |
  | The same: until every change from before is done, once calls succeed again | 4.8 minutes | 1.0 to 1.1 hours |
  | For two hours, calls for adds past the first 100 of each second fail: 99th percentile of the adds' wait | 3.9 to 4.3 minutes | 1.4 hours |

  (Three simulations with the rate, and one without it. In these partitions
  the third row was the same with `retry_now` called when the calls succeeded
  again and without it. The partitions that wait hours without the call are
  those with few changes, in the decision on the operator's call.)
- **At the lowest rate, next changes are taken one at a time.** Every change of
  a failed call is set aside and then retried by itself. With full batches at
  the lowest rate, the simulated five hours of failures set aside 4.4 million
  changes, and the last change from before was done 1.1 hours after the calls
  succeeded again; one at a time, 206,000 and 4.8 minutes (one simulation with
  full batches, and three one at a time).
- **A position's next changes and its failures share a rate.** The rate stands
  for how fast the services behind a kind's calls can take them, and both lines
  use the same ones. Failures without a rate would repeat an outage's failed
  calls, and the simulated five hours made 1.4 million, against 368,000 (one
  simulation, and three).
- **A failed retry leaves the rate as it is.** A failure is a change whose call
  already failed, so its failing again says little about the service. If it
  lowered the rate, a few changes that never succeed would slow the retries of
  the changes that only shared their calls. A retry that succeeds shows that
  the service works, so it raises the rate as any call does. A position with
  failures alone keeps the rate its last next changes left it, and each
  failure's own growing wait slows its retries during an outage.
- **The rate begins at a highest value that a working consumer does not
  notice.** At 600 calls a minute, a line may start a call every 0.1 seconds,
  each with a full batch. Nine failed calls take it from there to one a minute.
  The higher the rate begins, the more changes at fault in a row it passes
  before it is low: after 1,000 of them, with calls that fail after a second,
  the simulated changes behind them waited up to 3.2 minutes from a highest rate
  of 600, and up to 6.7 hours from one of 60 (three simulations of each).
- **A claim takes the line that has waited the longest**, counting from its last
  claim, so where few runs serve a partition, neither its next changes nor its
  failures keep the other waiting.
- **A released position comes due no earlier than its release.** The
  positions with work are claimed in rotation. Ranking a released position
  by its oldest work would put a partition with overdue failures ahead of
  every other partition's work for as long as it had them.
- **All of it is state in the store.** A position's rate, the leases, and a
  failure's wait are columns, so any number of runs on any number of
  processes behave as one, and a restart changes nothing.
- **Add jobs and delete jobs are claimed and run by separate methods.** Each
  kind has runs of its own, so calls for adds that hang on a service that
  answers nothing cannot hold every run while deletions wait. How many runs
  each kind gets is left to whoever builds the store, which alone knows the
  processes and the services they share.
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
- **A partition's writes take turns.** The lock on the partition's row orders
  a partition's changes as they commit, so no number is passed by a later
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
  work. On PostgreSQL 18, with four writers adding one ingot at a time to one
  partition without pause for 30 seconds, and four claimers, claims delivered
  98.9% and 99.5% of the ingots while the writes went on (two runs). With ten
  ingots an add they delivered 11% (one run): the partition's turn was free
  for three to four claims a second.
- **A batch holds one position's changes.** A batch of one partition's adds is
  checked for liveness once and written through one partition's handles.
- **A batch ends whole.** A call returns or raises, so its changes share one
  outcome, and one end records it for all of them.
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
  250,000 changes among 200,000 partitions of one, the median of 15 runs was
  at most 9.4 ms for a claim of 100 adds, 9.1 ms for a claim of 100
  deletions, 2.4 ms for a read of 100 ingots, and 8.4 ms for the deletion of
  100 ingots, and the median of 5 runs at most 65 ms for a purge of 10,000
  changes, over three repetitions. That held in each of four states of the
  tables' statistics, never analyzed, freshly analyzed, analyzed before the
  large partition arrived, and recording the tables empty while they held these
  rows, with plans made for each call's values and with generic plans.
  A statement names its position's key as values. Matched to a position's
  columns instead, the key leaves the planner to estimate the failures of an
  average position: with 100,000 failures in one position and the tables
  analyzed, it read the whole failures' table in each claim of any partition,
  and a claim of another partition's one change took 15 ms, against 6 ms with
  the key as values (medians of 60 claims).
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
- **Consumers are registered in the store.** Every process makes the same
  consumers' positions due, whatever its configuration. A registration holds
  off the partitions' writes while it creates the consumer's position in each
  partition with changes, so every write commits before the registration reads
  the partitions or finds the consumer registered. The pause lasts as long as
  the longest write in flight and the registration itself, which grows with
  the number of partitions. An unregistration pauses the writes in the same
  way while one statement deletes the tombstones that the consumer alone still
  owed a pass, which grows with the tombstones the store holds.
- **An unregistration is permanent.** A consumer that came back to the data it
  had kept would have missed the changes in between, the deletions above all,
  and nothing would remove what it had derived from the ingots deleted
  meanwhile. Its reads would drop the hits on those ingots, and the data would
  stay. So its data is cleared, and it is registered as a new consumer.
- **A consumer is registered for every partition.** No memory system is used
  for some partitions alone, so nothing would register one for them.
- **The claim protocol lives in the runner.** Every consumer gets the same
  claim, renewal, completion, and failure handling, and implements only
  `add` and `delete`. The runner logs a failed call by its jobs' incarnations
  and attempts, never by an ingot's content, which may be private.
- **A claim number fences a batch.** Each claim takes the next number from a
  counter on its partition's row, and its position holds the number while
  the claim is open. Every renewal and end matches it, so a batch whose
  position another claim took, or a batch already ended, acts on nothing. A
  number per position would repeat once a consumer is unregistered and
  registered again, and the earlier registration's batch would end the
  later one's claim. A claim UUID would fence as well, unique only by
  chance. The cost is repeated processing when a batch outlasts its lease,
  which a lease longer than the processing keeps rare.
- **An end of a batch that no longer holds its jobs raises.** One error,
  `JobClaimStaleError`, names them, as the partition registry's tombstone
  claims raise one error.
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
- **A consumer that resumes after it was unregistered.** The store would keep
  its positions, its failures, and the tombstones it owes while it was away, or
  refuse its name until someone cleared them. Either is a state of a consumer
  between registered and gone, kept for as long as nobody ends it.
- **Consumers registered for some partitions alone.** A registration would take
  one partition's turn, where it holds off every partition's writes, and
  delivery would stay as it is, since a position belongs to one partition. An
  unregistration would leave the consumer's data for a partition that lives on,
  so each consumer would need a way to clear one partition's data.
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
- **Ending a batch in parts**, a call for some of its jobs at a time. The
  position would move as each earliest part ended. The claim would keep which
  of its jobs had ended and which outcomes had changed the rate, and a lease
  that passed after a part had ended would set those jobs aside again, and
  lower the rate a second time for a call that failed.
- **A consumer that names the changes that failed**, with only those set
  aside, the rest done, and the rate lowered by the share of the call that
  failed. A partition with any share of changes that never succeed would stay
  fast: in a simulation of partitions with 0.8 changes a second, 10% of them
  failing every call, 4% of the good adds were done after 12 hours, and all of
  them where a consumer named the changes that failed (three simulations of
  each). Such a change is a defect to remove, not a case to serve, and a
  consumer whose service fails a whole request for one change cannot name it
  without finding it first.
- **A rate that falls more slowly**, by a larger step for each call that
  returns or by halving only on two failed calls in a row, so that a partition
  with a steady share of failing changes stays fast. The first failure of such
  a change looks the same as a call an overloaded service refused, so the rate
  stays high through both. With a service that took 100 calls a second, calls
  were sent at 146 to 161 a second, against 118 (two simulations of each), and
  the 99th percentile of the adds' wait was 39 minutes to 1.2 hours, against 3.9
  to 4.3 minutes (three of each).
- **A wait a tenth longer after each failed retry.** A retry would be due
  within a tenth of the time its change has been failing, so recovery would
  need no call: after the simulated 5-hour outage the last change was done 21
  to 30 minutes later with no call made (two simulations). A change would be
  claimed 62 times in its first day, and the retries of changes that no call
  can finish would hold every run in the simulation above.
- **A wait that doubles for a change that fails while other calls of its
  position succeed, and is a tenth longer where none has succeeded since it
  last failed.** It would keep the recovery after an outage, where nothing
  succeeds, and the few runs for changes that no call can finish: 21 to 30
  minutes, and 253 runs busy, in the same simulations. It needs a column, a
  second factor, and a comparison of times across rows, where one factor
  needs none. With a service that took 100 calls a second for two hours, the
  99th percentile of the adds' wait was 4.4 to 13.4 minutes, against 3.9 to
  6.3 with every wait doubling (six simulations of each).
- **A wait set by the number of retries in another way**, the square of the
  number times the first wait. It reads only the change's own history, so it
  trades the same two bounds: after the simulated outage the last change was
  done 59 minutes to 1.1 hours later, and with 1 in 1,000 adds failing every
  call after 60 seconds every run was busy by the end of 36 hours (two
  simulations, and one).
- **`retry_now` in one transaction for the whole store.** It would have to
  hold off every partition's writes while it ran, as a registration does.
- **`retry_now` as a durable job**, or with a stored place to resume from.
  Nothing is lost when a call stops part way: the failures it did not reach
  keep their waits, and the call is made again. A stored place would have a
  later call resume a walk that was given up.
- **The runner canceling a call at its lease's end.** A call that hangs would
  hold its run for one lease at most. A consumer whose work needs longer than
  the limit would have to queue it itself.
- **The number of the kind's latest change on each position.** Each
  consumer's position would hold a copy of a number that is the partition's,
  and a position that a registration creates would hold the partition's
  latest number of either kind in its place.
- **A limit on a failure's attempts.** A change past the limit would stay
  set aside until an operator acted, and a deletion among them would stay
  unapplied.
- **A failure that starts over when its tombstone's second pass fails.** Its
  count would show one attempt for a deletion that earlier calls had failed
  to apply, and its waits would begin again at the first.
- **Leaving a failed call's changes at the position**, claimed again after a
  wait, with one set aside only after a number of attempts. Nothing would
  be set aside during an outage. A change at fault would hold its partition
  for every one of those attempts.
- **A fixed wait after each failed call for next changes**, one change per
  wait, until a call returns. An outage would cost one failed call per
  partition and wait, and a partition's next changes would be back at full
  speed with its first call that returns. A run of changes at fault would hold
  the partition for one wait for each, and an overloaded service would get
  full speed again after every call it answered.
- **A wait that grows with each failed call for next changes.** A position's
  failed calls during an outage would fall off as the outage went on. A run of
  changes at fault would hold its partition, and the changes behind the run,
  for a time exponential in the run's length.
- **Raising the rate by a factor with each call that returns.** A position
  would be back at full speed within a few calls of an outage's end, and an
  overloaded service would get more than it can take again as soon.
- **A rate for each line.** The failures' line would be slowed by its own failed
  retries, so changes that never succeed would keep those that only shared
  their calls waiting.
- **One rate for both kinds of change.** A kind whose service works would be
  slowed by the other's, and its calls that return would raise the rate of the
  kind that fails.
- **Testing the service with the partition's last change that succeeded**, run
  again while calls fail, so that a change at fault is told from an outage. A
  consumer that already holds the change's data may answer without calling the
  service, and the test would pass during an outage.
- **Taking a partition's newest change while calls fail**, past a run of
  changes at fault. Where the newest changes are at fault as well, the changes
  between are reached later than in number order.
- **A pause kept by the runner**, or a signal shared across partitions,
  that stops claims while every call fails. An outage would cost few calls.
  The behavior would depend on which runners had seen the failures, and a
  store with one partition would have no other partition's success to tell
  an outage from a change at fault.
- **Splitting a failed batch in halves**, to find the change at fault in a
  logarithmic number of calls. A partition that mixes changes at fault into
  its batches would get that many calls for each, and the position would
  need the split's state.
- **Several failures per claim.** A partition's due failures would drain in
  fewer claims, and a failed call would no longer be one change's own.
- **Indexes of each position's failures by due time and by lease**, so that a
  claim and an end do not read the position's other failures, and do not cost
  more as those grow. On PostgreSQL 18, with 100,000 failures in one position, a
  claim of a failure took 48 ms and its end 19 ms, and with the two indexes 6 to
  11 ms and 3 to 7 ms. With 1,000 failures a claim took 6 ms without them. (Each
  is the middle of twelve medians of 15 runs, over six states of the tables'
  statistics, with plans made for each call's values and with generic plans.)
  But the database deletes a deleted change's failures by a lookup of its own,
  on the partition and the number, which the index by due time holds as well,
  and the store cannot keep that lookup from it. With the failures' table
  recorded empty while it held these rows, and the two indexes created after the
  one that serves the lookup, the planner took the index by due time. The
  deletion of 1,000 ingots then took 1.9 to 2.4 s, against 41 to 53 ms without
  the indexes, and a purge of 10,000 changes 19 to 21 s, against 60 to 71 ms.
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
- **A foreign key from an ingot to its add on the incarnation and the
  partition**, so that the database refuses an ingot whose partition differs
  from its add's. The database deletes an add's ingot by a lookup of its own,
  which would then name the partition as well, and the store cannot keep that
  lookup apart from its statement as it does its own. On PostgreSQL 18, with
  statistics from before a partition of 250,000 changes arrived among 200,000
  partitions of one, the lookup was planned through the index that the
  partition leads, with the incarnation as a filter, so it read the
  partition's ingots for each deleted change, and a purge of 10,000 changes
  had run for more than seven minutes when it was stopped, against 50 to 70
  ms (the one run observed).
- **A foreign key from a failure to its change on the partition, the number,
  and the kind**, so that the database refuses a failure whose kind differs
  from its change's. The changes' table would hold one more unique index,
  written by every add and deletion, to guard a value that the statement
  which sets a change aside copies from the change's own row. With this key
  and the one above, an add wrote 235 to 241 more bytes of WAL for each
  ingot, beside 1,057 to 1,324 (PostgreSQL 18, full-page images off, one run
  of each).

## Consequences

- An ingot is readable from the store once its add commits, and reflected in
  a consumer once that consumer has processed it.
- A request fails only on what it carries: its size, its ingots' sizes and
  shapes, or a UUID already live.
- Each ingot costs an add and an ingot row; each add or deletion request
  writes one position per consumer. Each deletion costs a tombstone, which
  each consumer passes twice.
- A partition's writes, and its consumers' claims, renewals, and batch
  ends, take turns. The consumers' own work on a batch runs outside any
  turn.
- A change whose call fails is retried by itself until it succeeds or is
  deleted, at a rate that falls for as long as it fails.
- While a partition's calls for the next changes of a kind fail, it starts
  that kind's calls at a falling rate, and at the lowest rate with one change
  each. At the lowest rate, the changes behind a run of changes at fault wait
  one interval for each.
- While a service a consumer depends on is unavailable, each position with
  changes starts calls at the lowest rate, for its next changes and for its
  failures, and sets aside one change per failed call for next changes.
- After a service returns, a position reaches its highest rate only after as
  many calls that return as the steps between the two rates.
- A partition's adds, deletions, and failures of both run at the same time, so a
  consumer gets calls for one partition in no order but that of each position's
  next changes.
- A deployment runs both kinds of job. A kind that nobody runs is never done.
- A call that outlasts its lease is failed and its jobs run again while it
  still runs, so a consumer renews before its lease ends and limits the time
  of each step of its work.
- A partition with a steady share of changes that no call can finish falls
  behind until the defect is fixed.
- After a failure that lasted long, a change is retried only within as long
  again, until `retry_now` is called.
- Every read of a consumer includes one read of its hits' incarnations.
- Registering a consumer holds off the store's writes while it creates a
  position in each partition with changes; the consumer then walks every
  partition's log from the start.
