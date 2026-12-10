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

A lock held from the search until the rows are read would also prevent the
wrong score. It was not chosen because an `upsert` or a `delete` would wait
while a `query` reads its rows, and a `query` would wait while an `upsert` or
a `delete` commits.

### Existing tables

MemMachine does not support migrating an existing schema, so the store changes
no records table that already exists. A table created without `AUTOINCREMENT`
still reuses its highest key, so the case above can happen in its partition.

## Engine concurrency

A search engine is not safe for concurrent use: its owner serializes the
calls. The store keeps one read-write lock per partition beside the
partition's engine. Searches take the read side, so they run together;
`add`, `remove`, `load`, and `save` take the write side and run alone. The
lock is shared by every handle on the partition and is dropped with the
engine when the partition is dropped.

The store holds the lock, rather than each engine holding its own, for two
reasons. The store is the engine's only caller and already knows which calls
exclude which, so every exclusion lives in the one place that reads the
engine. And the store can make one step of what an engine's lock could not:
a rewrite's `remove` and `add` run under one hold, so a search never sees a
record's old vector gone and its new one not yet added.

A save holds the write side for the file write only. The trim of the pending
operations log, which [vector index publication](vector_index_publication.md)
describes, runs after the lock is released, so searches wait for the file
write but never for SQL.

Moving the lock into the store moved throughput and latency by a few percent
in either direction, measured on one partition of 20,000 64-dimensional
records with four readers and two writers (medians of three 8-second runs).

## Write order

A write commits to SQLite and then applies to the engine. Without more, two
writes to one partition could reach the engine in the opposite order to the
one they committed in:

- An upsert that overtakes a delete of the same record re-adds a vector for a
  record that is gone. The vector wins result slots, resolves to no row, and
  is dropped from them, and the next save publishes it.
- Two upserts of one record that invert leave the engine serving the older
  vector.

Never reusing a key does not prevent either, because an upsert of an existing
record keeps its key. The engine lock does not either: a write takes it after
its commit, so a write that committed later can take it first.

A save in that window loses a write outright. A save writes the index and
then trims every applied operation from the log. A write that applied after
the file was written but before the trim is in neither the file nor the log.

The store keeps one write lock per partition, shared by every handle on the
partition. A write holds it from before its SQL transaction through its
engine apply, the update that marks its operations applied, and any save it
triggers; shutdown holds it for each partition's save. The engine therefore
sees a partition's writes in commit order, and no write applies between a
save's file write and its trim. Reads take no write lock.

A handle is built per `get_partition` call, so a lock held by a handle would
serialize nothing across handles; the store owns the lock for that reason.

## Replay

At startup the store loads each partition's saved index, replays every
operation still in the partition's pending log into it, and marks them
applied. A row replay cannot honor
is one the store never writes: an upsert with no vector, a vector that is not
a whole number of 32-bit floats or not the store's width, or an unknown
operation type. Another writer damaged the database.

Skipping such a row would lose its record from search for good. Until the
next save, the log holds the only copy of the vector. A skipped row reaches
neither the engine nor the update that marks it applied, so every restart
skips it again, and the record stays in the records table, absent from every
search, with nothing reporting it.

Replay raises `PendingOperationCorruptError` instead, naming the store, the
partition, the row, and the fault, and leaves the log as it is. Startup
replays every partition of the store, so the store does not start until the
row is repaired or its loss is accepted on purpose. Clearing the log to get
past the error would discard the only copy of every unsaved vector in it.

`IndexLoadError` asks for the opposite judgment. Its cause is whatever the
engine's backend raised, and backends report a truncated index and a denied
permission alike, so the cause decides between rebuilding the index and
fixing the disk.
