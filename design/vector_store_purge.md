# Partition registry: tombstones and purge

Part of the [partition registry](partition_registry.md) design, for every
partitioned store.

## Problem

Deleting a partition of a Qdrant or Milvus store with one filter-delete,
issued when the partition is deleted, has three defects:

- A write in flight during the deletion, from a handle in another process,
  lands after it and outlives it.
- The time one filter-delete takes grows with the partition's size (measured
  in the [Qdrant](qdrant_vector_store.md#purge) document), so a request that
  deletes a large partition this way cannot promise to return in reasonable
  time.
- Nothing records the intent to delete, so a deletion that fails or stops
  part way leaves records that nothing deletes.

However it runs, the deletion of a large partition must not affect the
performance of the backend's other operations; each store's way of deleting is
chosen by that measure (see [Per-backend rounds](#per-backend-rounds)).

## Design

Deletion is logical and immediate; reclamation is physical, deferred, and
retried.

### Tombstones

`delete_partition` removes the partition's row and queues the partition's
*tombstone* in one transaction (see [partition
registry](partition_registry.md)). The partition is unreachable once the
transaction commits. Its records stay in the backend until purge rounds
reclaim them.

A tombstone becomes *due* once the partition namespace's
`tombstone_retention_seconds` has passed since the partition's deletion.

- **Why wait.** A write that passed its [liveness
  check](partition_registry.md#fencing) before the deletion committed can land
  after it, and the backend cannot refuse it. The longest time a write can be
  in flight after that check has three parts (see
  [fencing](partition_registry.md#fencing)), and one of them is the time the
  client allows the write: `request_timeout_seconds` (30 by default) for each
  of its requests on Milvus and on Qdrant over gRPC, and for each wait within
  a request on Qdrant over REST, the default. Every such write has landed once
  that longest time has passed since the deletion.
- **What a round sees.** A round lists the partition's records with the
  store's own reads, which may lag writes by a delay the store states (see
  [consistency](vector_store_consistency.md)): at most `common.gracefulTime`
  (5 s by default) on Milvus at Bounded. The retention has to exceed the two
  together: the longest time a write can be in flight, and then this delay. A
  round runs after the retention, so where the retention exceeds the two, a
  round that finds nothing proves the partition empty. Qdrant documents no
  limit on the delay for a replicated collection, so no retention is known to
  exceed it there: a round can find nothing on the replica it reads while
  another replica still holds records, which then stay in a deleted partition
  that no search reads. A round that lists records an earlier round deleted,
  before the deletion is reflected, deletes them again: a repeated round,
  never a wrong result.
- **The retention decides nothing about validity.** A stale write is
  reported by its owner's check after it; the retention only has to outlast the
  longest write in flight and then the read delay. A write that lands after its
  tombstone is gone stays in a deleted partition no search reads: leaked
  storage, never a wrong result.
- **The configuration enforces a floor of 10 × the vector store's
  `request_timeout_seconds` + 300 s** on event memory's retention when its
  vector store is Qdrant or Milvus. The request timeout is the only part of
  a write's time in flight the store knows. Neither Qdrant nor Milvus bounds
  how long a received write can wait before it is applied (their queues are
  bounded by count), both can apply a write after its client has given up,
  and Milvus's read delay (`common.gracefulTime`) is server configuration the
  store's client has no call to read. The delays seen in measurement were
  seconds to minutes; the default retention, a day, also covers a pause of
  hours between a process's liveness check and its write.
- **Only the database's clock is used.** The queue stores the deletion's time,
  `enqueued_at`, written by the database's `now()`. The retention is applied
  by the database's own arithmetic when a claim is decided (`now() - interval`
  on PostgreSQL; `datetime('now', '-N seconds')` on SQLite, which yields the
  same text form as `CURRENT_TIMESTAMP` so stamps and cutoff compare in time
  order). A changed retention therefore reaches every tombstone already
  queued, and no client clock enters a decision.
- A UUID is never minted again while its tombstone exists, so no new
  partition can adopt a deleted partition's records, and no purge can
  reclaim a new partition's records.

### The purge round

`purge_partition(partition_uuid)` and `drop_partition(partition_uuid)` are
part of every store's contract (`PartitionedStore`): a purge call deletes
some or all of a deleted partition's records from storage the partition
shares with other partitions, and returns False if it searched all of that
storage and found none, and True otherwise; a drop removes the storage the
partition keeps for itself.

`PartitionManager.run_purge_round()` returns whether it ran a round, `False`
once no due tombstone is claimable, so a caller drains the queue by calling
it until `False`. Each call runs one round, on the tombstone that came due
first, in three steps:

1. **Claim.** The registry's `claim_tombstone()` takes the oldest due
   tombstone that is neither backing off nor held by another claim, in one
   `UPDATE ... RETURNING` committed at once. The update counts
   an attempt without progress, sets the tombstone's `claimable_at` to when
   its lease and then the backoff will have passed, and increments its
   `claim_generation`. The tombstone is picked by one range on the
   `(partition_namespace, enqueued_at)` index, `LIMIT 1`. On PostgreSQL the
   pick is `FOR UPDATE SKIP LOCKED`, so a concurrent claim skips a row another
   claim is taking, and the *purgers* of every process, the tasks that call
   `run_purge_round`, split a backlog without coordinating. On SQLite, which
   has no row locks, SQLAlchemy omits the locking clause, and the claim's
   one-statement write serializes claims.
2. **Round.** With no transaction open, the manager runs every store's
   `purge_partition` on the tombstone's partition, and once the purge is
   finished in every store, every store's `drop_partition` (see [partition
   registry](partition_registry.md#deletion-and-purge)).
3. **Record.** In a short transaction, a round that finished the purge calls the
   claim's `complete`, which removes the tombstone and frees the UUID; a round
   that ends without error with the purge not yet finished in every store calls
   `progress`, which ends its claim, keeping the tombstone due, and resets its
   attempts without progress. A round that raised ends with the claim's `fail`;
   a canceled round, like one whose purger died, ends nothing.

### The lease

A claim holds its tombstone until its round ends the claim, or until
`purge_lease_seconds` (a registry parameter; 300, five minutes, by default) and
then the backoff for its attempt have passed on the database clock, whichever
comes first. No transaction is open while the round runs, so no lock is held
across its remote calls. On SQLite, whose write lock covers the whole database
file, every store sharing the database can write during a round. On PostgreSQL,
no session sits idle in a transaction, holding back vacuum or meeting
`idle_in_transaction_session_timeout`.

- **The lease spreads work; correctness does not rest on it.** A round is safe
  to repeat and to run on two purgers at once. The lease lets purgers split a
  backlog, each taking a different tombstone, where without it they would all
  take the oldest. A repeated round costs Qdrant one scroll and at most one
  filter-delete, which matches nothing; on Milvus it repeats a listing and at
  most one delete, of keys that another round deletes as well.
- **A round that is canceled, or whose purger died, keeps its attempt.**
  Neither writes anything after its claim, which already counted the
  attempt; its tombstone is claimed again once the lease, and then the
  backoff, have passed.
- **The lease should exceed a round.** A round calls its stores concurrently,
  and each store makes its remote calls one after another, each subject to its
  client's timeouts. A round that outlasts its lease and backoff may run
  beside a later round on the same tombstone, which is harmless but repeats
  work. When the earlier round ends, its end raises
  `TombstoneClaimStaleError`, which the partition manager logs as a warning
  naming the partition. The measured rounds take a median of about 100 to 200
  ms on Milvus, where a round deletes one batch, and, on Qdrant 1.19.1, where
  one filter-delete deletes the whole partition, 1.3 to 2.7 s per million
  points at 3 segments per shard (see the per-backend documents).
- **The generation fences the claim's own writes.** A round ends its claim
  with one write, which completes the purge, records progress, or records a
  failure. If the tombstone's `claim_generation` is still the claim's, the
  write takes effect and advances the generation or deletes the tombstone, so
  a claim ends once. Otherwise the write changes nothing and raises
  `TombstoneClaimStaleError`. A round that outlasted its lease therefore
  neither ends the claim taken after it, which would let a third purger in
  during that claim's round, nor records an outcome against it; when its purge
  was finished in every store, the current claim's round finds it finished too
  and completes it. The fence covers the registry's writes only, because the
  backend cannot condition a delete on a value held in the registry's
  database. A round that outlasted its lease therefore still sends its
  deletes, which reach only its own deleted partition.
- **The lease runs on the database's clock.** The registry takes every time
  it schedules or compares from the database's `now()`: a claim's
  `claimable_at` and retention cutoff, and a failure's backoff. The generation
  is assigned by the database too; a purger supplies neither a time nor an
  identity.

### Failed rounds: backoff

Each claim counts an attempt, `attempts_without_progress + 1`. A claim that
records progress resets the count to 0. So every round that raises, or whose
purger dies, uses an attempt. A round that raises ends its claim, while the
claim is the latest, and sets `claimable_at` to when the backoff will have
passed, on the database clock; its error carries a note naming the partition and
the attempt. A round that never ended writes nothing.

- **Backoff.** After its a-th attempt fails, a tombstone is claimed again once
  `min(base_purge_retry_backoff_seconds * 2^(a-1),
  max_purge_retry_backoff_seconds)` has passed since the failure: since the
  round raised, or, for a round that never ended, since its lease passed.
  That is 30 s, 60 s, 120 s, and so on, at most 24 h. The doubling stops once
  it reaches the longest backoff, so the backoff neither overflows nor wraps
  however many attempts a tombstone has had. The tombstones behind it
  are claimed meanwhile, so one failing tombstone does not hold the queue.
- **Retries are logged.** A claim of a second or later attempt logs a warning
  naming the partition and the attempt ("attempt 3"). Each log line
  is about the event at its time: nothing is logged later about an attempt
  that never ended.
- **No tombstone is given up on.** A tombstone whose rounds keep failing is
  retried without end, at the longest backoff once it is reached: one round a
  day by default, a load too small to matter. Once the failing store
  recovers, the tombstone's next rounds purge the partition, with no operator
  step. Each retry's warning and each failed round's error keep the tombstone
  visible.
- The lease and the backoff are stored as `claimable_at` by the claim or
  failure that starts them, so a change to either reaches the claims and
  failures after it. The retention is applied from `enqueued_at` instead,
  when a claim is decided, so a change to it reaches every queued tombstone,
  and no write to `claimable_at` can shorten it. Both backoff durations are
  registry parameters in seconds with those defaults, so they can become
  configuration without changing the schema.

### Per-backend rounds

Each store deletes in the way that measured best on its backend: the Qdrant
store with one filter-delete of the whole partition per round, and the Milvus
store in bounded batches listed by the partition's UUID. The measurements are
in the [Qdrant](qdrant_vector_store.md) and [Milvus](milvus_vector_store.md)
documents. A native collection that is gone holds nothing: the store's purge
finds nothing there.

### The sweeper

The store never schedules its own purge. The server's resource manager starts
one sweeper task for each partition namespace in a database, on the first call
of its `get_partition_registry` for that namespace. The sweeper runs a
partition manager over the stores passed to that call, and the resource
manager's `close()` cancels the sweepers. A sweeper calls `run_purge_round`
again after 1 s, whether it ran a round, found none due, or raised; a round
that raises is logged. A tombstone whose round failed backs off on its own,
so the sweeper's next call moves on to another. Sweepers on other processes
need no coordination: the claim arbitrates. An idle call, whose claim finds
nothing claimable, takes about a millisecond with few tombstones backing off,
and longer as their number grows (see [Measured cost of the
claim](#measured-cost-of-the-claim)). During a store outage, every round fails
and each sweeper keeps claiming due tombstones, a second after each round
ends, so every due tombstone backs off in turn; once the store recovers, each
tombstone resumes when its backoff passes.

### Measured cost of the claim

- **A call that claims nothing** reads each due tombstone that is backing off
  and none that is not yet due. On SQLite 3.50.4, it took 0.7-0.8 ms with none
  due, and 0.8-0.9 / 1.5-1.6 / 11-12 ms with 1k / 10k / 100k tombstones backing
  off (three runs, 2026-12-16). On PostgreSQL 18.6, capped at 2 CPUs, a claim
  that computes the backoff from a recorded `last_failed_at`, an alternative
  below, took 1.3 ms and 1.5 / 2.9 / 20 ms (one run, 2026-10-06).
- **Rounds beside requests:** 16 workers check handles' liveness beside two
  sweepers, with 20,000 live partitions and 20,000 due tombstones. On SQLite,
  where the sweepers write in the same process, rounds back to back (73-78 per
  second) lowered the workers' throughput by 8-9% and raised the p99 of a check
  from about 7 ms to 16-24 ms, and rounds of 20 ms (55 per second) lowered it
  by 3-7% and raised the p99 to 15 ms (three runs, 2026-12-16). On PostgreSQL
  16, capped at 2 CPUs, with a claim that computes its lease from a recorded
  `claimed_at`, as in the same alternative, rounds back to back (290-540 per
  second) and of 20 ms (about 70 per second) left throughput unchanged within
  run-to-run noise and raised the p99 by 0.3 to 2.8 ms (2026-10-06).

The resource manager's sweepers each run at most one round a second.

## Alternatives considered

- **Delete immediately, by filter.** Rejected for the
  three defects above.
- **Order the claim by failures first**, so that a failing tombstone is
  claimed after untried ones. Rejected: the backoff gives the tombstones
  behind it their turn without reordering the queue.
- **Compute the lease and the backoff when a claim is decided**, from a
  recorded `claimed_at` and `last_failed_at`, so a changed lease or backoff
  reaches claims already held and tombstones already failing. Rejected: the
  claim's condition then branches on whether a claim is open and on when the
  last round raised, while a stored `claimable_at` is one comparison. A change
  still reaches a tombstone within one lease and one backoff, which by default
  are five minutes and at most a day.
- **Count the backoff from when the tombstone came due**, which needs no column
  of its own. Measured: the backoff of a tombstone due for days has passed
  before the tombstone first fails, so it is claimed again at once, and after an
  outage it fails as fast as with no backoff.
- **Dead-letter a tombstone after a bound of attempts**, keeping it and
  skipping it in claims until an operator resets it. A bound of 10 attempts
  under a 1-hour cap is about 3 hours of failing rounds, so in a longer
  outage, every tombstone whose rounds had failed for 3 hours would stay
  unpurged until someone reset it by hand, while retrying costs one round
  per tombstone a day. A bound can be added if a need for one appears.
- **Count a round that never ended when a later claim finds its lease
  passed**, instead of counting every attempt in its claim. That claim would
  need the earlier claim's state and time after its own write replaced them,
  and `RETURNING` gives only new values on SQLite and on PostgreSQL before
  18: it takes a column kept for the purpose, a claim that writes each column
  one of two ways, and a second kind of claim result that runs no round. Its
  report would also describe, at the later claim's time, an attempt made
  minutes earlier. Counting in the claim needs none of that, and what it gives
  up is a log entry saying that a round never ended.
- **Batched deletes on Qdrant; one filter-delete on Milvus.** Measured worse;
  see the per-backend documents.
- **Listing Milvus keys by primary-key range.** Measured with no consistent
  difference in time, at more server CPU; see the
  [Milvus](milvus_vector_store.md#purge) document.
- **Hold the claim's transaction across the round**: a row lock on
  PostgreSQL, SQLite's write lock on SQLite. Rejected: SQLite's lock covers the
  whole database file, so every writer to the database would wait out the
  round's remote calls, each bounded by its client's timeouts, and fail past its
  busy timeout (5 s by default in Python's `sqlite3`) with a locked-database
  error. On PostgreSQL the session would sit idle in a transaction for the
  round, holding back vacuum.
- **Renew the lease while a round runs.** A round's requests are each subject
  to their clients' timeouts, and overlapping rounds are harmless, so renewal
  would add a task to every round and would save work only in a round that
  outlasts its lease.
- **A token the purger mints for each claim**, in place of the generation.
  Either fences the claim's writes; the generation needs nothing from the
  purger, since the database assigns it.
- **Remove the tombstone under any claim.** A partition found empty after
  the retention needs no more rounds, whoever found it, so a stale round's
  finding could end the purge and save the current claim's round. But that
  one write would escape the fence every other end follows, and the round it
  saves happens only after a lease was outlasted.
- **A progress cursor on the tombstone**, like the segment store's cursor in
  its partition's row. Qdrant's round deletes the whole partition at once
  and leaves nothing to resume. Milvus lists the partition's keys by the
  partition UUID field, and its rounds stayed flat to the end of a 1M purge,
  where the segment store's batches needed the cursor to avoid stepping over
  every row already purged; listing Milvus keys by primary-key range, which
  a cursor needs, measured with no consistent difference in time. A cursor
  would also make the round carry a backend-specific position.
- **A lock service keyed by name.** It locks a key the caller already knows,
  while the claim picks the oldest due tombstone no claim holds, in one
  statement. With the lease in another table, picking and locking become
  separate steps that race, and a round's writes could not check the fence in
  the tombstone's own row.
- **A stronger read level for the purge than for the store's other reads**
  (Strong on Milvus). Each round's listing would reflect the deletions of the
  round before it, sparing a repeated listing. The purge works at the store's
  own level, since on Milvus the retention exceeds the read delay, and a
  repeated listing is harmless; at Strong every round would also wait until
  the query node had applied every tenant's writes.

## Consequences

- Deleted records stay in the backend at least the retention: their purge
  starts a day after the partition's deletion by default.
- On replicated Qdrant, a purge can complete while a replica its last round did
  not read keeps records of the partition, and nothing reclaims them.
- An operator watches for repeated retry warnings and failed rounds' errors.
  A tombstone whose rounds keep failing keeps its records until the cause is
  fixed, and the next rounds after that purge them.
- The purge loads the backend in rounds from every process's sweeper, and
  the rounds of different tombstones proceed in parallel.
- A tombstone whose round died waits out the lease and the backoff, its
  attempt counted by its claim, so a tombstone whose rounds keep killing their
  purger is retried like one whose rounds keep raising, each retry logged by
  its claim.
