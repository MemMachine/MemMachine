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
ingot. Each change gets one *job* for each consumer, in the change's
transaction. Each consumer works through its own jobs in batches of one
partition's jobs, under leases, on any process.

### Roles

- **The store** (`IngotStore`, `common/ingot_store/`) holds each partition's
  changes, its registered consumers, and their jobs, and hands out claims on
  jobs. It calls no consumer. `SQLAlchemyIngotStore` is its one
  implementation, on PostgreSQL and SQLite 3.35 or newer.
- **A consumer** (`IngotConsumer`) processes an ingot's record into data of
  its own, and removes that data for a deleted incarnation as its own policy
  decides.
- **The job runner** (`IngotJobRunner`) is one consumer's jobs in one store.
  Each run claims a batch of jobs, calls the consumer with the batch, and
  ends each job. The claim protocol is written once, in the runner, for
  every consumer.
- **Whoever builds the store** prepares it, registers the deployment's
  consumers, and runs each consumer's runner and backfill.

### Interface

```python
class IngotStore(PartitionedStore):
    async def prepare(self) -> None: ...
    async def startup(self) -> None: ...
    async def register_consumer(self, consumer_name: str) -> None: ...
    async def unregister_consumer(self, consumer_name: str) -> None: ...
    async def backfill(self, consumer_name: str, *, limit: int) -> bool: ...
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
`IngotRecord` is the store's record of an accepted ingot: the `ingot`, the
`incarnation_uuid` the store minted for it, and `added_at`. What the store
assigns belongs to the record, never to the ingot.

A `DeleteJob` holds a delete job's `incarnation_uuid`, `second_pass`, and
`attempt`. A `JobBatch` holds a partition's jobs of both kinds: the add
jobs' `records` with their `attempts`, and the `delete_jobs`. It follows the
partition registry's `TombstoneClaim`: `complete` ends jobs with the work
done, `progress` records a delete job's first pass done with its second to
come, `fail` ends jobs with their errors, and `renew` fences the consumer's
writes. An end on jobs a batch no longer holds raises one error,
`JobClaimStaleError`, which names them; the jobs it still holds are ended.

### Identity

An ingot is addressed by its partition and its ingot UUID, which the caller
supplies and which is unique among the partition's live ingots. The store
mints an *incarnation* UUID for each ingot it accepts, a new one each time an
ingot UUID is accepted again. Everything kept for one ingot is keyed by its
incarnation: its jobs, and whatever each consumer derives from it. A UUID
deleted and added again is a new incarnation, so work still running for the
old one neither reads nor deletes the new one's data.

This is the identity scheme of partitions (see the
[partition registry](partition_registry.md#names-and-uuids)): a name the
caller chooses, and an identity minted for each life under it.

### Changes

A counter on each partition's row numbers the partition's changes: each takes
the next number, adds and deletions alike, so the numbers order the
partition's history. The log is kept compacted. An add is a change whose ingot
is kept, while live, in a row of its own under the add's number. A deletion
deletes the add, and its ingot with it, and records a *tombstone*, a change
with no ingot. A tombstone stays while a job references it, and is deleted
with the last such job, or when that job's consumer is unregistered. So the
log holds an add for each live ingot, and the deletions that consumers have
yet to finish.

Every add, deletion, and purge batch of a partition locks the partition's row
first, in the mode the counter's update takes, so the partition's writes take
turns, and its numbers follow the order in which they commit.

### Acceptance

An add is checked on its ingots alone, then accepted in one transaction:

1. The request holds at most the store's maximum of ingots, no two under one
   UUID, each with a valid content kind and properties of supported types.
   Each ingot is at most the store's maximum size, its content's bytes and
   its properties' encoded bytes, and the request at most the store's
   maximum of bytes.
2. The partition's counter gives the ingots its next numbers. Each ingot's
   add is stored, its partition, number, and incarnation, then the ingot
   under the add's number: its ingot UUID, incarnation, the time of
   acceptance, content kind, content, and properties. A UUID a live ingot of
   the partition holds refuses the request whole.
3. One add job is stored for each ingot and each registered consumer.

The request is accepted when the transaction commits. A refused request
writes nothing, and its error says what to change: `RequestTooLargeError`
(split the request; it names the unit and the maximum), `IngotTooLargeError`
(names the ingots), or `IngotAlreadyExistsError` (names the UUIDs). An add to
a partition the store has dropped raises `PartitionDroppedError`.

### Delivery

A consumer's job is due once written. A claim takes up to its limit of a
consumer's claimable jobs, of both kinds, all of one partition: the
partition of the claimable job that came due first. The claim takes that job
and others of the partition, in no order. Every job is stamped with the time
its change was accepted, so the partitions of concurrent requests interleave
in the order they were accepted. A batch never holds both jobs of one
incarnation, since a deletion deletes the incarnation's add job, so nothing
in a batch waits on anything else in it. The runner hands the consumer the
batch's delete jobs, then its records and a renewal; it completes the jobs
the consumer processed, records the first passes it ran, and fails the
others with the errors the consumer reported.

The consumer renews the batch right before each write to its own stores and
writes only for the incarnations the renewal returns. A batch holds a job
until it ends the job, until another claim takes the job after its lease and
the backoff, or until a deletion of the ingot deletes the job. So a deletion
either takes effect after a renewal that returned the ingot's incarnation,
or keeps the renewal from returning it. Each claim gives its jobs one claim
generation, one more than the largest among them, and every renewal and end
matches it: a batch that outlasted its lease and was taken over changes
nothing, its ends raise `JobClaimStaleError`, and the claim that took over
processes the records again.

A failed job backs off, doubling from a base up to a maximum. A job a batch
never ended keeps its attempt, and is claimable again once the lease and the
backoff have passed. A job that has had the store's maximum of attempts
since its last pass is no longer claimed. The store reports the claim that
takes jobs' last attempt, so jobs whose claims are abandoned, by a process
that stops, are reported too, and it reports the failure of jobs at the
maximum with their errors. Jobs may run more than once, so a consumer
processes an incarnation idempotently.

An ingot is fully delivered to a consumer when its add job is gone.

### Deletion

A deletion is one transaction: it deletes the adds of its ingots, which
deletes the ingots and their add jobs by cascade, records a tombstone for each
deleted incarnation, and stores one delete job for each tombstone and each
registered consumer. With no consumer registered, it records no tombstone.
Reads stop returning the ingots when it commits; their content is gone from
the store with them.

A delete job has two passes. A claim takes a partition's due delete jobs,
first and second passes alike, with its add jobs, and the runner calls the
consumer's `delete` with them. It removes what the consumer keeps for each
incarnation. The batch's `progress` then makes each job of a first pass due
again once the store's second-pass delay has passed. The second pass calls
`delete` again and completes the job; the last of a tombstone's jobs to
complete deletes the tombstone. A consumer's add claim renewed before the
deletion committed can still be writing after it, so the first pass can miss
what that write adds; the second pass removes it. One delay serves every
consumer: it must exceed, by a wide margin, the longest any consumer's write
can be in flight after the renewal before it.

A delete job's ends are fenced like a tombstone claim's: each matches the
claim generation its claim wrote, and advances it or deletes the job, so it
takes effect once, and only under the claim that holds the job. An ingot's
deletion is fully applied to a consumer when its delete job is gone.

What a consumer removes for a deleted incarnation is its own policy. A
consumer may keep data derived from many ingots and offer its own deletion
for it.

### Reads

`get_by_incarnation` answers the live records of a set of incarnations in
one read. A consumer's read path maps its hits to incarnations, reads them
here, and drops every hit whose incarnation is missing, so a deleted ingot
leaves every result at once, whatever its consumers have yet to remove. The
same read hydrates the hits with the ingots' content.

### Consumers and backfill

The registered consumers are the store's own durable state.
`register_consumer` and `unregister_consumer` lock the partitions' table in
a mode that a partition's write conflicts with: they wait for the adds and
deletions in flight, and hold off new ones until they commit. So every add
and deletion writes jobs for the consumers registered when it takes its
turn, whichever process runs it, and a registration may run while other
processes use the store.

A consumer registered after ingots were accepted gets jobs for them through
`backfill`. Registration records, for each partition with changes, the
partition's latest number. No add runs while it holds the lock, so every
later add writes the consumer's job itself, and every ingot numbered up to
that number needs one from the backfill. Each `backfill` call takes one of
the consumer's partitions that no other call holds, locks the partition's
row in a shared mode, which the partition's writes and its purge wait for
and which waits for them, writes an add job for each live ingot among the
partition's next numbers up to the call's limit, and records how far it got.
A partition's record is deleted when its walk passes the end. Calls running
at once walk different partitions. An ingot deleted since the registration
has no add and is passed over; its deletion wrote the consumer a delete job,
which finds nothing to remove. Called only when the consumer has no add job
due, `backfill` adds jobs only as the consumer keeps up.

Unregistering a consumer deletes its jobs and its backfills, and the
tombstones no other job references. What it keeps stays, since it gets no
delete job for it.

### Partitions

The store keeps every partition's changes and jobs under the partition's UUID,
and is a `PartitionedStore`: its owner's partition manager creates, purges,
and drops its partitions with the owner's other stores. A purge walks the
partition's changes in number order, in bounded batches from a cursor on the
partition's row; deleting a change deletes its ingot and its jobs by cascade.
Each change takes a number past every earlier change's under the row's lock,
so none appears behind the cursor, and the walk ends at the first call that
finds nothing after it. Dropping the partition deletes its row, and its
backfills by cascade. A deleted partition's jobs are claimed like any other
until its purge deletes them.

### Tables

`ingot_store_pt`, one row per created partition:

| Column | Type | Role |
|---|---|---|
| `partition_uuid` | UUID, primary key | The partition. Its writes and purge batches lock the row in the mode an update takes, its backfill batches in a shared mode. |
| `last_seq` | integer | The number of the partition's latest change, 0 before its first. |
| `changes_purged_through` | integer, nullable | How far the purge's walk got. |

`ingot_store_cs`, the registered consumers:

| Column | Type | Role |
|---|---|---|
| `consumer_name` | string, primary key | The consumer. Its jobs and backfills reference it and cascade from it. |

`ingot_store_bf`, one row per consumer and partition while that backfill is
unfinished:

| Column | Type | Role |
|---|---|---|
| `consumer_name`, `partition_uuid` | string, UUID; primary key | The backfill. Each references its row and cascades from it; an index on `partition_uuid` serves the partition's cascade. |
| `through_seq` | integer | The partition's latest number at the registration, where the walk ends. |
| `walked_seq` | integer | How far the walk got. A check keeps it below `through_seq`. |

`ingot_store_ch`, the changes:

| Column | Type | Role |
|---|---|---|
| `partition_uuid`, `seq` | UUID, integer; primary key | The change's number in its partition, unique across both kinds. Serves the purge's walk. |
| `kind` | string | `add` or `delete`, by a check. |
| `incarnation_uuid` | UUID | The incarnation the change starts or ends. (`incarnation_uuid`, `kind`) is unique: at most one add and one deletion of an incarnation. Serves the deletion of adds, tombstone lookups, and the jobs' foreign key. |

`ingot_store_ig`, the live ingots:

| Column | Type | Role |
|---|---|---|
| `partition_uuid`, `seq` | UUID, integer; primary key | The number of the ingot's add, which it references and cascades from. Serves the backfill's ranges. |
| `ingot_uuid` | UUID | The caller's address. (`partition_uuid`, `ingot_uuid`) is unique, which refuses a UUID a live ingot holds. |
| `incarnation_uuid` | UUID | The incarnation: unique, and serves reads by incarnation. |
| `added_at` | timestamp | When the store accepted the ingot, on the database clock. |
| `content_kind`, `content`, `properties` | string, bytes, JSON | The ingot. |

`ingot_store_jb`, the jobs:

| Column | Type | Role |
|---|---|---|
| `job_uuid` | UUID, primary key | A random UUID the store mints: the handle a claim and its batch find the job by. Anything that names a job beyond its claim uses its incarnation, kind, and consumer. |
| `partition_uuid`, `consumer_name`, `incarnation_uuid`, `kind` | UUID, string, UUID, string | The partition, the consumer, and the change the job delivers. (`incarnation_uuid`, `kind`) references the change and cascades from it. (`incarnation_uuid`, `kind`, `consumer_name`) is unique, one job per change and consumer, and serves the cascade and the lookup of a tombstone's jobs. |
| `passes_completed` | integer | The passes done: an add's job has one, a deletion's two. A check keeps it at 0 for an add's job. |
| `claimable_at` | timestamp | When a claim may take the job. (`consumer_name`, `claimable_at`) serves the choice of a claim's partition, and (`consumer_name`, `partition_uuid`, `claimable_at`) the claim's jobs of that partition. |
| `attempts_without_progress` | integer | Claims since the job's last pass, the open one included. |
| `claim_generation` | integer | The generation of the claim that holds the job: advanced by each claim and by each end that keeps the job. |

### Locking

On PostgreSQL the store's locks follow two rules: every write to a partition
locks the partition's row first, and change rows are locked before job rows,
in number order.

- **Adds, deletions, and purge batches** lock the partition's row in the
  mode an update takes, so a partition's writes take turns; nothing else
  writes a partition's changes, so they need no order among the changes they
  touch. A deletion finds its ingots with one lookup per UUID, so the planner
  chooses its plan for one key at a time. The purge locks the row in the
  writers' mode, not exclusively, so a registration's foreign key checks on
  the partitions' rows, which take a shared key lock, never wait on it.
- **Backfill calls** lock one backfill row with `SKIP LOCKED`, then its
  partition's row in a shared mode, which the partition's writes wait for
  and which waits for them.
- **Registrations and unregistrations** lock the partitions' table in a mode
  that a row update conflicts with, and that conflicts with itself: they
  wait for the adds and deletions in flight, hold off new ones, and take
  turns with each other.
- **Claims** lock the oldest claimable job row and up to their limit less
  one of its partition's other claimable job rows, each with `SKIP LOCKED`,
  and read the jobs' ingots without locking them. Renewals and ends lock
  their batch's job rows alone.
- **A delete job's completion** locks its tombstones, in number order,
  before it deletes its jobs, as the purge deletes changes before their jobs
  cascade. Of two consumers completing a tombstone's last jobs at once, the
  later sees the earlier's deletion and deletes the tombstone. An
  unregistration locks the tombstones of the consumer's delete jobs the same
  way first, partition by partition.

On SQLite every write transaction takes the database's write lock at
`BEGIN`, so writers take turns.

### Interface boundaries

Each store is its own interface and may use its own backend and database.
The rule: **a boundary between two interfaces sits only where no transaction
and no single read must span them, and every operation that crosses one
follows a named protocol.**

| Crossing | Protocol |
|---|---|
| A consumer processing an ingot | Its claim on the ingot's add job, renewed before each write |
| A deletion reaching a consumer's stores | Its claim on the incarnation's delete job, in two passes |
| A read of a consumer | The incarnations of its hits, read from the store |
| A partition's lifecycle and every store | The partition registry's fencing and purge |

Data that must change in one transaction, or be read in one statement, sits
behind one interface: the changes, their jobs, and the registered consumers
are all the store's.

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
  it. Every feature that needs the order reads the same numbers: a
  backfill's end, an online move's catch-up of adds and deletions alike,
  cursors, and a consumer that needs acceptance order. Numbering adds alone
  would leave deletions with no record any of them could read.
- **A claim takes a partition's jobs of both kinds.** A claim that named a
  kind would add a condition whose statistics swing as deletions come and
  go: estimated against statistics that saw none of a kind, a claim's search
  collapses to one row, and the planner reads the consumer's whole backlog
  through whichever index is smallest. With the consumer, the partition, and
  the time alone, a claim plans as a job table of one kind does. A batch
  holds no add and deletion of one incarnation, so its jobs need no order
  among them, and every change still reaches every consumer at least once.
- **Changes have kinds; every job is one kind of row.** A job delivers a
  change to a consumer whatever the change's kind, so one table holds every
  job, with the passes a job has done in one column: an add's job has one
  pass, a deletion's two. The changes of both kinds share a table, so one
  primary key makes their numbers unique across kinds, and jobs have one
  foreign key to cascade from. A table per kind of change would leave the
  shared numbering undeclared, and give a job two foreign keys of which
  exactly one is set.
- **Live ingots in a table of their own.** A tombstone is a change with no
  ingot, as a Kafka tombstone is a record with no value, so the ingots sit
  beside the changes, keyed by their adds' numbers. Every column of both
  tables is required, and reads of ingots name no kind. Each add costs a
  second row, and the database does not require an add's ingot: the add writes
  both in one transaction.
- **A partition's writes take turns.** The counter's lock orders a
  partition's changes as they commit, so no number is passed by a later
  commit, and the changes need no lock order of their own. Concurrent adds
  to one partition run one at a time, which a partition's usual rate of
  writes leaves far from binding. A write that stalls holds up its
  partition's writes, not its reads or other partitions.
- **Job rows deliver the log.** A job row per change and consumer retries
  each change apart, never holds a partition's delivery behind a failing
  change, and shows what each consumer still owes. Cursors per partition and
  consumer would write fewer rows per change once batches grow, but they
  need job rows for the changes that fail anyway, deliver each partition to
  a consumer one batch at a time, and take most of the store's code to
  coordinate. The log's numbers admit them later over the same tables,
  without renumbering.
- **Jobs are durable one by one and claimed in batches of one partition.**
  Retries, attempts, and cancellation by a deletion stay per job, while a
  batch spreads the store's transactions and the consumer's calls over many
  jobs. A batch of one partition is checked for liveness once and written
  through one partition's handles.
- **A claim takes the partition of the oldest claimable job.** A bulk import
  arrives as many requests, each stamped when it was accepted, so other
  partitions' jobs interleave with it in the order they were accepted.
- **Statements find rows by keys an index leads.** The planner estimates a
  partition's rows from the average partition, while a bulk import's partition
  holds far more, and a prepared statement's generic plan cannot see which
  partition it serves. A job table drains between bursts: when its last
  ANALYZE or VACUUM saw only dead rows, the planner estimates every statement
  on it at one row, and may read it through any index holding a column the
  statement names, by a skip scan where the column is not the index's first,
  until autovacuum analyzes the table again. So a claim's update and its
  batch's renewals and ends find jobs by job UUID alone, and reads, deletions,
  cascades, and tombstone lookups find changes, ingots, and jobs by
  incarnation alone: each names the columns of one index and no other. Ingot
  UUIDs are the caller's, unique within a partition alone, so a lookup of them
  looks each key up within the partition by itself. A claim takes its
  partition's other jobs in no order, and a backfill reads a range of numbers
  with no order. Where a tombstone's jobs are looked for, two lookups by
  incarnation replace an anti-join, which a plan could run by reading an index
  once per tombstone. A claim still rests on the job table's statistics, until
  autovacuum analyzes the table again: every index holding the consumer can
  serve it, and one job per change and consumer needs one besides the claim's
  own. It may take its partition's other jobs through the index of the
  consumer's times, reading the consumer's due jobs when the partition has
  fewer than the claim's limit, and may choose its partition through another
  index and sort the consumer's jobs. A backfill's range of numbers and a
  lookup of ingot UUIDs share the segment store's exception for a partition
  the planner estimates at one row.
- **The caller's identifiers are scoped by their partition; the store's
  are not.** An ingot UUID is the caller's, unique only where the caller
  keeps it unique, so its key holds its partition. The store mints
  incarnations and job UUIDs at random, unique without their partition, so
  their keys hold them alone, and a lookup by one names it alone: where the
  caller supplies the incarnations, a read keeps the partition's rows of
  those it finds. A condition on the partition would let a plan read the
  partition, or a whole index that holds it, instead. A partition moved to
  another database keeps its incarnations, which consumers' data is keyed
  by, and the database refuses one that another partition there holds,
  which random UUIDs make vanishingly rare; job UUIDs, which nothing outside
  a claim names, can be minted anew.
- **Consumers are registered in the store.** Every process writes jobs for
  the same consumers, whatever its configuration. A registration holds off
  the partitions' writes while it records each partition's end for the
  backfill, so the end is sound while other processes serve. The pause lasts
  as long as the longest write in flight and the registration itself, which
  grows with the number of partitions. Recording each partition's end when
  its next write, or a walker, takes its turn would remove the pause, and
  change no table's columns.
- **The store schedules both passes of a deletion.** One delay covers every
  consumer, so no consumer keeps a schedule of its own.
- **The claim protocol lives in the runner.** Every consumer gets the same
  claim, renewal, completion, and failure handling, and implements only
  `add` and `delete`.
- **A claim generation fences a batch.** Each claim gives its jobs one
  generation, one more than the largest among them, so every claim advances
  every job it takes past every claim before it, as a Lamport clock advances;
  a failure and a first pass advance it again. Every renewal and end matches
  the batch's job UUIDs and its generation: one array and one value,
  whatever the batch's size. The partition registry's tombstone claims
  take one row each, so a generation on the row fences them; a batch matching
  each job's own generation would match a list of composite keys. A claim UUID
  would fence as well, unique only by chance. The cost is repeated processing
  when a batch outlasts its lease, which a lease longer than the processing
  keeps rare.
- **Job UUIDs are the claims' handles.** A job is found by a random UUID the
  store mints. An integer from a sequence would be local to its database. A
  UUID derived from the job's change and consumer would repeat their columns
  on the row, and enforce their uniqueness only for writers that derive it.
- **An end on jobs a batch no longer holds raises.** One error,
  `JobClaimStaleError`, names them, as the partition registry's tombstone
  claims raise one error, and the jobs the batch still holds are ended. The
  runner logs it: a deletion during a batch makes it routine for add jobs.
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
  that does not list a consumer writes it no job, and nothing finds the
  ingots it missed.
- **A backfill that writes every job at registration.** One transaction
  would hold a row for every live ingot.
- **A cache of recent deletions in each process**, instead of reading
  incarnations. A deletion would reach reads only after the cache's refresh.
- **Deleting from every memory system in the deletion's request.** A memory
  system whose delete fails would keep returning the input.
- **Numbers from one sequence for the whole store.** A sequence hands out
  numbers as rows are inserted, not as they commit, so a reader cannot pass a
  number without the store quiet, and its numbers are its database's own, so
  a moved partition would be renumbered.
- **Dropping the jobs' unique key** to keep the consumer out of every index
  but the claim's. One job per change and consumer belongs in the database.
- **A job table per consumer.** Registering a consumer would create tables.
- **Ready jobs in a table of their own.** Claims would read a table holding
  only the claimable jobs, at a second row per job and consumer.
- **A job table per kind.** Claims would name no kind, but add jobs and
  delete jobs are one concept, and the tables would duplicate every column
  but one.
- **Leading the jobs' unique key with the consumer**, to keep a claim's
  search from scanning an index that holds the consumer second. Measured,
  the planner then read the consumer's jobs through that key and sorted
  them once its estimate collapsed: at one row, where the consumer sits
  decides nothing.
- **Pinning the job table's statistics** (`SET STATISTICS 0` on the
  consumer and time columns), so a claim's estimate stays a fraction of the
  table's size. It would narrow the windows that remain, by tuning the
  planner through the schema, and would still leave a table analyzed while
  drained estimated at one row.
- **One table of changes holding the ingots.** Each add would be one row,
  and write less. A tombstone's ingot columns would be null, with a check
  tying them to the kind and a partial index for the live UUIDs, and every
  read of ingots would name the kind.
- **Keys of the store's UUIDs scoped by their partition**, so no two
  partitions could hold the same one in any database. Every lookup by one
  would name the partition as well, and with the job table analyzed while
  drained, a plan could read a whole index that ends with the partition
  through a skip scan, for renewals and a deletion's cascade alike.

## Consequences

- An ingot is readable from the store once its add commits, and reflected in
  a consumer once that consumer has processed it.
- A request fails only on what it carries: its size, its ingots' sizes and
  shapes, or a UUID already live.
- Each ingot costs an add and an ingot row, and one add job per consumer,
  stored and deleted again; each deletion costs a tombstone and one delete
  job per consumer, claimed twice.
- Writes to one partition take turns.
- Every read of a consumer includes one read of its hits' incarnations.
- Registering a consumer holds off the store's writes while it records each
  partition's end, and needs a backfill of the ingots accepted before it.
- A job past the maximum of attempts stays, unclaimed, until its change or
  its partition is deleted or an operator resets its attempts.
