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
*consumer*: a system that keeps data of its own for each ingot. An add
accepts or refuses its ingots in one transaction, on the ingots alone, and
writes one *add job* for each ingot and each consumer. A deletion deletes
its ingots in one transaction, so reads stop returning them when it commits,
and writes one *delete job* for each deleted ingot and each consumer. Each
consumer works through its own jobs in batches of one partition's jobs,
under leases, on any process.

### Roles

- **The store** (`IngotStore`, `common/ingot_store/`) holds each partition's
  ingots, its registered consumers, and their jobs, and hands out claims on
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


class AddJobBatch:  # partition_uuid, records, attempts by incarnation
    async def renew(self, *, lease_seconds: int) -> set[UUID]: ...
    async def complete(self, incarnation_uuids: Iterable[UUID]) -> None: ...
    async def fail(self, errors: Mapping[UUID, Exception]) -> None: ...


class DeleteJobBatch:  # partition_uuid, jobs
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
    async def run_add_jobs(self) -> bool: ...
    async def run_delete_jobs(self) -> bool: ...
```

`Ingot` holds `ingot_uuid`, `content_kind`, `content`, and `properties`.
`IngotRecord` is the store's record of an accepted ingot: the `ingot`, the
`incarnation_uuid` the store minted for it, and `added_at`. What the store
assigns belongs to the record, never to the ingot.

A `DeleteJob` holds a delete job's `ingot_uuid`, `incarnation_uuid`,
`second_pass`, and `attempt`. The batches follow the partition registry's
`TombstoneClaim`: `complete` ends jobs with the work done, `progress`
records a pass done with more to come, `fail` ends jobs with their errors,
and `renew` appears only where a claim fences writes. An end on jobs a batch
no longer holds raises one error, `JobClaimStaleError`, which names them;
the jobs it still holds are ended.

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

### Acceptance

An add is checked on its ingots alone, then accepted in one transaction:

1. The request holds at most the store's maximum of ingots, no two under one
   UUID, each with a valid content kind and properties of supported types.
   Each ingot is at most the store's maximum size, its content's bytes and
   its properties' encoded bytes, and the request at most the store's
   maximum of bytes.
2. Each ingot is stored with its partition, ingot UUID, incarnation, the time
   of acceptance, a sequence number, its content kind, content, and
   properties. A UUID a live ingot of the partition holds refuses the
   request whole.
3. One add job is stored for each ingot and each registered consumer.

The request is accepted when the transaction commits. A refused request
writes nothing, and its error says what to change: `RequestTooLargeError`
(split the request; it names the unit and the maximum), `IngotTooLargeError`
(names the ingots), or `IngotAlreadyExistsError` (names the UUIDs).

### Delivery

A consumer's add job is due once written. A claim takes up to its limit of a
consumer's claimable add jobs, all of one partition: the partition of the
claimable job that came due first. The claim takes that job and others of
the partition, in no order. Every job is stamped with the time its
add was accepted, so the partitions of concurrent requests interleave in
the order they were accepted. The runner hands the consumer the batch's
records and a renewal, then completes the jobs the consumer processed and
fails the others with the errors the consumer reported.

The consumer renews the batch right before each write to its own stores and
writes only for the incarnations the renewal returns. A batch holds a job
until it ends the job, until another claim takes the job after its lease and
the backoff, or until a deletion of the ingot deletes the job. So a deletion
either takes effect after a renewal that returned the ingot's incarnation,
or keeps the renewal from returning it. Every renewal and end matches the
claim UUID the claim wrote on its jobs: a batch that outlasted its lease and
was taken over changes nothing, its ends raise `JobClaimStaleError`, and the
claim that took over processes the records again.

A failed job backs off, doubling from a base up to a maximum. A job a batch
never ended keeps its attempt, and is claimable again once the lease and the
backoff have passed. A job that has had the store's maximum of attempts is
no longer claimed. The store reports the claim that takes jobs' last
attempt, so jobs whose claims are abandoned, by a process that stops, are
reported too, and it reports the failure of jobs at the maximum with their
errors. Jobs may run more than once, so a consumer processes an incarnation
idempotently.

An ingot is fully delivered to a consumer when its add job is gone.

### Deletion

A deletion is one transaction: it deletes the ingots' rows, which deletes
their add jobs by cascade, and stores one delete job for each deleted
incarnation and each registered consumer. Reads stop returning the ingots
when it commits; their content is gone from the store with them.

A delete job has two passes. A claim takes a batch of one partition's due
delete jobs, first and second passes alike, and the runner calls the
consumer's `delete` with them. It removes what the consumer keeps for each
incarnation. The batch's `progress` then makes each job of a first pass due
again once the store's second-pass delay has passed. The second pass calls
`delete` again and completes the job. A consumer's add claim renewed before the deletion
committed can still be writing after it, so the first pass can miss what
that write adds; the second pass removes it. One delay serves every
consumer: it must exceed, by a wide margin, the longest any consumer's write
can be in flight after the renewal before it.

A delete job's ends are fenced like a tombstone claim's: each matches the
claim UUID its claim wrote, and clears it or deletes the job, so it takes
effect once, and only under the claim that holds the job. An ingot's deletion is fully applied
to a consumer when its delete job is gone.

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

The registered consumers are the store's own durable state, written by
`register_consumer` and `unregister_consumer` while no other process uses
the store, as part of preparing it. Every add and deletion reads them in its
own transaction, so every process writes jobs for the same consumers.

A consumer registered after ingots were accepted gets jobs for them through
`backfill`. Registration records the highest sequence number accepted
before it. Since no add runs during the registration, every ingot with a
higher number got the consumer's add job from its own add, and every ingot
up to it needs one from the backfill. Each `backfill` call walks the next
ingots up to that number, in sequence order, from a cursor on the
consumer's row, writes an add job for each one still live, and advances the
cursor; calls for one consumer take turns on the row's lock. An ingot
deleted since the registration has no row and is passed over; its deletion
wrote the consumer a delete job, which finds nothing to remove. Called only
when the consumer has no add job due, `backfill` adds jobs only as the
consumer keeps up.

Unregistering a consumer deletes its jobs. What it keeps stays, since it
gets no delete job for it.

### Partitions

The store keeps every partition's ingots and jobs under the partition's
UUID, and is a `PartitionedStore`: its owner's partition manager creates,
purges, and drops its partitions with the owner's other stores. A purge walks
the partition's ingots, which deletes their add jobs by cascade, and then
its delete jobs, in bounded batches from cursors on the partition's row. A
deleted partition's jobs are claimed like any other until its purge deletes
them.

### Tables

`ingot_store_pt`, one row per created partition:

| Column | Type | Role |
|---|---|---|
| `partition_uuid` | UUID, primary key | The partition. Writers lock the row in a shared mode, the purge exclusively. |
| `ingots_purged_through`, `delete_jobs_purged_through` | UUID, nullable | How far the current purge walk got through each table. |

`ingot_store_cs`, the registered consumers:

| Column | Type | Role |
|---|---|---|
| `consumer_name` | string, primary key | The consumer. Its jobs reference it and cascade from it. |
| `backfill_through_seq` | integer, nullable | The highest sequence number accepted before the registration; null when there was none. |
| `backfilled_through_seq` | integer | How far the backfill walk got. |

`ingot_store_ig`, the live ingots:

| Column | Type | Role |
|---|---|---|
| `seq` | integer, primary key | The order of acceptance, assigned at insert and never reused. |
| `partition_uuid`, `ingot_uuid` | UUID, unique together | The caller's address. The unique key refuses a UUID a live ingot holds, and serves the purge. |
| `incarnation_uuid` | UUID, unique | The incarnation, which the store mints, so it is unique across the store. Serves reads by incarnation and the add jobs' foreign key. |
| `added_at` | timestamp | When the store accepted the ingot, on the database clock. |
| `content_kind`, `content`, `properties` | string, bytes, JSON | The ingot. |

`ingot_store_aj`, the add jobs, and `ingot_store_dj`, the delete jobs, are
keyed by `job_id`, an integer the database assigns, which claims, renewals, and
ends find a job by. Each holds its `partition_uuid`, `incarnation_uuid`,
`consumer_name`, `claimable_at`, an attempt count, and `claim_uuid`, the claim
that holds the job, null when none does. Index (`consumer_name`,
`claimable_at`) serves the choice of a claim's partition, and
(`consumer_name`, `partition_uuid`, `claimable_at`) the claim's jobs of that
partition. An add job's incarnation references its ingot and cascades from it,
and (`incarnation_uuid`, `consumer_name`) is unique. A delete job also holds
its `ingot_uuid` and `second_pass`, whether its first pass is done, and
(`partition_uuid`, `incarnation_uuid`, `consumer_name`) is unique, which serves
the purge.

### Locking

On PostgreSQL every writer that can meet another on the same rows takes its
locks in one order:

- **Adds** insert their ingots in UUID order, so two adds of overlapping
  UUIDs wait on each other's keys in one order.
- **Deletions** lock the partition's row in a shared mode, then lock their
  ingots' rows in UUID order, with one lookup per UUID in a single
  statement, so the planner chooses its plan for one key at a time. They
  then delete those rows in one statement, which waits on no other
  transaction.
- **The purge** locks the partition's row exclusively first. Deletions and
  backfills of the partition lock its ingots in an order the purge does not
  follow, so they take turns with it on that row.
- **Backfills** lock their consumer's row, then their batch's partition rows
  in the shared mode, in UUID order, then the batch's ingot rows in the order
  deletions lock them. A deletion running at once either deletes an ingot
  first, and the backfill passes over it, or waits for the backfill.
- **Claims** lock the oldest claimable job row and up to their limit less
  one of its partition's other claimable job rows, each with `SKIP LOCKED`,
  and read the jobs' ingots without locking them. Renewals and ends lock their batch's
  job rows alone.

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
behind one interface: the ingots, their jobs, and the registered consumers
are all the store's.

## Decisions

- **Acceptance decides on the ingots alone.** Derived data is written by
  consumers after acceptance, so no limit a consumer meets can refuse a
  request, and a request's transaction is bounded by its own size.
- **Per-consumer job rows, not a log.** A cursor over a shared log needs an
  order in which nothing commits behind a position already read. A sequence
  assigned at insert does not give that on PostgreSQL, where transactions
  commit out of sequence order; a watermark of committed transactions does,
  but one long transaction holds it back for every consumer. A job row per
  ingot and consumer needs no order, retries each ingot apart, and shows what
  each consumer still owes.
- **Jobs are durable one by one and claimed in batches of one partition.**
  Retries, attempts, and cancellation by a deletion stay per job, while a
  batch spreads the store's transactions and the consumer's calls over many
  jobs. A batch of one partition is checked for liveness once and written
  through one partition's handles.
- **A claim takes the partition of the oldest claimable job.** A bulk import
  arrives as many requests, each stamped when it was accepted, so other
  partitions' jobs interleave with it in the order they were accepted.
- **No claim or batch statement's cost rests on the planner's estimates.**
  The planner estimates a partition's rows from the average partition, while
  a bulk import's partition holds far more, and a prepared statement's
  generic plan cannot see which partition it serves. A job table, often
  empty when analyzed, can look empty while it holds a backlog. So a claim's
  update and its batch's renewals and ends find jobs by job ID, and reads
  find ingots by incarnation, which the store mints and so is unique across
  the store, with the partition checked on the rows returned: each a single
  column that one index serves and no other competes for. Ingot UUIDs are the
  caller's, unique within a partition alone, so a lookup of them looks each
  key up within the partition by itself. A claim takes its partition's other
  jobs in no order. A list of keys within a partition, an order, or a join on
  composite keys would let a plan read every row of the partition or of the
  table.
- **Consumers are registered in the store.** Every process writes jobs for
  the same consumers, whatever its configuration, and a registration is the
  boundary between the ingots a backfill covers and those whose adds wrote
  the job. The registration runs while no add runs, so a sequence number is
  a sound boundary there.
- **The store schedules both passes of a deletion.** One delay covers every
  consumer, so no consumer keeps a schedule of its own.
- **The claim protocol lives in the runner.** Every consumer gets the same
  claim, renewal, completion, and failure handling, and implements only
  `add` and `delete`.
- **A claim UUID fences a batch.** Every renewal and end matches the claim
  UUID its claim wrote on its jobs, one rule for both kinds of job. Its cost
  is repeated processing when a batch outlasts its lease, which a lease
  longer than the processing keeps rare.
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

## Consequences

- An ingot is readable from the store once its add commits, and reflected in
  a consumer once that consumer has processed it.
- A request fails only on what it carries: its size, its ingots' sizes and
  shapes, or a UUID already live.
- Each ingot costs one add job per consumer, stored and deleted again, and
  each deletion one delete job per consumer, claimed twice.
- Every read of a consumer includes one read of its hits' incarnations.
- Registering a consumer needs a backfill of the ingots accepted before it.
- A job past the maximum of attempts stays, unclaimed, until its ingot or
  its partition is deleted or an operator resets its attempts.
