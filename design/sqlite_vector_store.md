# SQLite vector store

`SQLiteVectorStore` divides its records into partitions. It keeps each
partition in two places:

- **The records table**, a SQLite table with one row for each record: the
  record's UUID and its indexed properties.
- **The engine**, a vector search engine that holds the records' vectors in
  memory. It knows each vector only by an integer key.

The key joins the two. It is the record's `row_id`, the integer primary key of
the records table, so a key that the engine returns leads to a row.
[Vector index publication](vector_index_publication.md) describes how the
engine's vectors are saved.

An `upsert` or a `delete` commits its change to the records table, then
changes the engine. A `query` goes the other way: it searches the engine, then
reads the rows of the keys it got.

Each `upsert` and `delete` also writes its operations, an `upsert` with its
vector, to the **pending operations log**, a SQLite table, in the same
transaction. If the store keeps index files, it **saves** the engine to one
when the number of logged operations that are applied to the engine reaches
the **save threshold**. It then **trims** the log, which deletes the
operations that the file holds.

## Keys are never reused

A key belongs to one record. Once that record is deleted, no other record gets
the key.

### What a reused key would break

A record could be returned with another record's score. `query` holds no lock
between its search and its read of the rows, so a `delete` and an `upsert` can
run in between:

1. Record A has key 7. A `query` searches the engine, which scores A's vector
   1.0 and returns key 7.
2. A `delete` removes A. An `upsert` inserts record B, which gets key 7.
3. The `query` reads the row of key 7, finds B, and returns B with the score
   1.0.

B's vector was never compared with the query vector. Nothing in the result
shows that, because B exists and the score is in range.

### How reuse is prevented

SQLite reuses keys by default. An `INTEGER PRIMARY KEY` column, such as
`row_id`, is another name for the table's built-in `rowid`, and a new row gets
one more than the highest value in the table. If the row with the highest
value is deleted, the next row gets that value again.

The records table is therefore declared with `AUTOINCREMENT`, which makes
SQLite give each new row a higher value than any row of the table has ever
had. In the case above, the `query` finds no row for key 7 and leaves the
match out, so it can return fewer than `limit` matches.

The cost is one more write for an insert, because SQLite records the highest
value in its `sqlite_sequence` table. Dropping a partition's records table
removes that entry.

### Alternative: a lock

The wrong score could also be prevented by a lock that a `query` holds from
its search until it has read its rows, and that an `upsert` or a `delete`
holds while it commits. It was not chosen because an `upsert` or a `delete`
would wait while a `query` reads its rows, and a `query` would wait while an
`upsert` or a `delete` commits.

## A key names one version of a record

An `upsert` that replaces a record gives it a new key. It deletes the record's
row and inserts a new one in the same transaction, and never updates a row.
The new row gets a new key because the table is declared with `AUTOINCREMENT`,
as the section above describes. The engine then removes the old key and adds
the new one. If one `upsert` call has a record twice, only the last one is
stored.

### What a kept key would break

A `query` with a filter reads the engine and the records table at different
times. If the record kept its key, the `query` could combine two versions of
it:

1. Record A has key 7. Its vector is close to the query vector, but its
   properties do not pass the filter.
2. A `query` scores A's vector in the engine.
3. An `upsert` replaces A. The new properties pass the filter, but the new
   vector is far from the query vector.
4. The `query` reads the row of key 7 to check the filter, finds the new
   properties, and returns A with the score of the old vector.

Neither version of A should have been returned with that score. With a new key
for each version, key 7 has no row in step 4, and the `query` leaves the match
out.

The lock described in the section above would also prevent this. It was not
chosen, for the same reason.

### What it costs

- A `query` can leave out a record that an `upsert` is replacing, even if both
  versions match. This lasts from the `upsert`'s commit until it has changed
  the engine, because the engine still returns the old key, which has no row.
  A `query` that searched before the commit and reads the rows after it is
  affected in the same way.
- Replacing a record logs two operations, a `delete` of the old key and an
  `upsert` of the new one. The log has one row for each key, so it grows by
  two rows, or by one if the old key's `upsert` is still in the log. With a
  kept key it would grow by one or by none. Replacing records therefore starts
  a save more often.
- Replacing records lost 16 to 29 percent of its throughput, and lost more
  with saves than without. Inserting records lost 2 to 4 percent, except in
  one case where it gained. This was measured with 64-dimensional vectors, the
  USearch engine, and a file-backed store: 5,000 and 20,000 records in batches
  of 500, with a save threshold of 1,000 and with no saves, and 500 records
  one at a time with no saves (medians of three runs).

## The engine lock

A vector search engine can run several searches at the same time, but any
other call has to run alone. The store therefore calls it under a read-write
lock, with one lock for each partition:

- Searches take the read side, so they run together.
- `add`, `remove`, `load`, and `save` take the write side, so each of them
  runs alone.

Every handle on a partition, which is the object that `get_partition` returns,
uses the same lock. The lock is in memory, which is enough because only one
process at a time may use a partition.

### Why the store holds it

The lock could also be inside each engine. It is in the store because that
keeps every rule about which calls exclude each other in one file, instead of
in each engine. One lock there is enough, because only the store calls its
engines.

Compared with a lock inside each engine, throughput was between 3 percent
lower and 8 percent higher. This was measured on one partition of 20,000
64-dimensional records with a save every 2,000 operations, with four readers,
with two writers, and with both (medians of three 8-second runs, or of five
for the writers alone), without the write lock that the next section
describes.

### What a save holds it for

A save holds the lock while the engine writes the index file, so searches wait
for the file. The store then trims the pending operations log, which [vector
index publication](vector_index_publication.md) describes. It releases the
lock before the trim, so a search does not wait for the whole transaction. A
`query` can still wait for its commit, because it reads rows from the same
database.

## The write lock

An `upsert` or a `delete` has two steps: it commits to SQLite, then changes
the engine. A second lock, the write lock, makes the `upsert`s and `delete`s
of a partition run one at a time, so the engine gets their changes in the
order in which they committed.

### What would go wrong without it

The engine lock is not enough. An `upsert` or a `delete` takes it only after
its commit, so one that commits later can take it first.

**The engine could keep a vector that it should not have:**

1. An `upsert` of record A commits.
2. A `delete` of A commits, and removes A's key from the engine.
3. The `upsert` adds A's vector to the engine.

The engine now holds a vector under a key that has no row. The vector can take
one of the `limit` places in a search, and the `query` then leaves it out and
returns fewer matches. The next save writes it to the index file. Two
`upsert`s of one record can be swapped in the same way, with the same result.

**A save could lose a vector.** A save writes the index file, then trims the
pending operations log. The trim deletes every operation that is marked as
applied to the engine:

1. A save writes the index file.
2. An `upsert` adds a vector to the engine and marks its operation as applied.
3. The save trims the log, and deletes that operation.

The vector is then in neither the file nor the log, so it is lost when the
process ends, unless a later save writes it.

### What it covers

An `upsert` or a `delete` holds the write lock from before its transaction
until it has changed the engine, marked its operations as applied, and
finished any save that it started. `shutdown` holds it while it saves the
partition. A `query` never takes it, and neither does dropping a partition. An
`upsert` or a `delete` waits for the one before it, including any save that it
started.

The lock belongs to the store, and every handle on a partition uses the same
one. Each call of `get_partition` makes a new handle, so a lock that belonged
to a handle would not hold off the `upsert`s and `delete`s of another.

### Alternative: hold the engine lock for longer

An `upsert` or a `delete` could hold the write side of the engine lock from
before its transaction, instead of a second lock. It was not chosen because
searches would then wait for the whole transaction, and a `query` should not
have to wait for an `upsert` or a `delete` to finish its work in SQLite.

## Replay at startup

At startup, the store finds the partitions that have operations in the pending
operations log. For each one, it loads the saved index, if there is one,
applies the operations to it, and marks them as applied.

The saved index can already hold some of these operations. Applying them again
changes nothing, because the replay first removes every key that the
operations name, then adds the vectors of the `upsert`s.

### Operations that cannot be applied

`startup` refuses these operations:

- an `upsert` with no vector
- an `upsert` whose vector is not a whole number of 32-bit floats, or has the
  wrong number of dimensions
- an operation of an unknown type

The store never logs an operation that it would refuse with the same number of
dimensions. Either something else changed the database, or the store was
started with a different number of dimensions from the one that the log was
written with.

For any of these, `startup` raises `PendingOperationCorruptError`, which names
the store, the partition, the key, and the fault. It leaves the partition's
log as it is. The store does not start until someone corrects the number of
dimensions, repairs the row, or deletes the row and accepts the loss.

The error stops the whole store and not only the partition. It is not known
how the row came about, so the rest of the database cannot be trusted either.
This store is meant for a deployment with a single user, so no other user is
stopped by it.

Skipping the row would do harm that nothing would report. If it was an
`upsert`, its vector would be lost, because until a saved index holds the
vector, the log has the only durable copy. The record would stay in the
records table, but no search would find it. If it was a `delete`, the engine
would keep a vector whose key has no row, which can take a place in searches.
If the operation was already marked as applied, the next save would also
delete the row, which is the last sign of the fault. Deleting the whole log
would also get past the error, but it would lose every vector that is not in a
saved index.

### Indexes that cannot be loaded

If a saved index is missing or cannot be loaded, the store raises
`IndexLoadError`. `startup` raises it if the partition has operations in the
log, and otherwise `get_partition` does. The engines' libraries raise the same
type of error for a truncated file as for a file that the process may not
read, so the store does not say which it was. The error's cause has the
library's message, which someone has to read before choosing a remedy. An
index that cannot be read may be intact. If the index is truncated, its
records have to be upserted again, because the store has no other copy of the
vectors that were trimmed from the log.

## Cancellation

The thread-backed engines run each call in a worker thread. Cancelling a task
that awaits such a call raises in the task at once while the thread keeps
running. If the store released the engine lock then, another task could run
an engine call beside the orphaned thread, and a write cancelled after its
commit could leave the engine behind SQLite: a rewrite cancelled during its
remove would never run its add, and a write cancelled while it waited for the
engine lock would never reach the engine. The record would be in SQLite and
out of the index until startup replayed the log.

The store awaits engine work through a helper that runs the work in a task of
its own and waits for that task however many times the caller is cancelled.
Once the work ends, the cancellation propagates: the call raises
`CancelledError` and runs nothing after the work. Nothing uncancels the
caller, so a deadline still raises `TimeoutError` and a task group sees the
cancellation it asked for. A failure of the work after a cancellation is
logged, since the caller raises the cancellation instead.

What the helper covers depends on whether SQLite holds anything yet:

- A search, a save, a load, and the replay at startup have committed nothing.
  They take the engine lock outside the helper, so a cancellation while they
  wait for it aborts them. A cancellation after that holds the lock until the
  thread finishes.
- A write's SQL change has committed when its engine update starts, so the
  whole update runs through the helper: the wait for the engine lock, the
  engine calls, the update that marks the operations applied, and any save
  the threshold calls for. A cancelled write still brings the engine level
  with SQLite, and a rewrite's remove and add are never separated.

Replay stays harmless where the engine already holds what it replays, because
it removes every logged key before adding the upserts back.

The extra task costs one more trip through the event loop per engine call:
on a 2,000-record partition of 64-dimensional vectors, one record or query
per call, queries lost 6 to 8 percent of their throughput and single-record
rewrites 2 to 8 percent.

A cancellation that lands during the SQL commit itself can still commit while
the call raises, leaving the engine update unstarted until startup replays
it. Closing that would make a write that has begun its transaction run to
completion, so a cancelled write could no longer give up while it waits for
SQLite's write lock.
