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

**A record could be returned with another record's score.** `query` holds no
lock between its search and its read of the rows, so a `delete` and an
`upsert` can run in between:

1. Record A has key 7. A `query` searches the engine, which scores A's vector
   1.0 and returns key 7.
2. A `delete` removes A. An `upsert` inserts record B, which gets key 7.
3. The `query` reads the row of key 7, finds B, and returns B with the score
   1.0.

B's vector was never compared with the query vector. Nothing in the result
shows that, because B exists and the score is in range.

**A record could lose its vector.** A `delete` holds no lock between its
commit and its change to the engine, so an `upsert` can run in between:

1. A `delete` of A commits. The engine still holds A's vector under key 7.
2. An `upsert` inserts B, which gets key 7, and replaces A's vector in the
   engine with B's.
3. The `delete` removes key 7 from the engine, and B's vector with it.

B is then in the records table, but no search finds it.

### How reuse is prevented

SQLite reuses keys by default. An `INTEGER PRIMARY KEY` column, such as
`row_id`, is another name for the table's built-in `rowid`, and a new row gets
one more than the highest value in the table. If the row with the highest
value is deleted, the next row gets that value again.

The records table is therefore declared with `AUTOINCREMENT`, which makes
SQLite give each new row a higher value than any row of the table has ever
had. In the first case above, the `query` finds no row for key 7 and leaves
the match out, so it can return fewer than `limit` matches. In the second, the
`delete` removes a key that only A has had.

The cost is one more write for an insert, because SQLite records the highest
value in its `sqlite_sequence` table. Dropping a partition's records table
removes that entry.

### Alternative: a lock

The wrong score could also be prevented by a lock that a `query` holds from
its search until it has read its rows, and that an `upsert` or a `delete`
holds while it commits. It was not chosen because an `upsert` or a `delete`
would wait while a `query` reads its rows, and a `query` would wait while an
`upsert` or a `delete` commits.

## The engine lock

A vector search engine can run several searches at the same time, but any
other call has to run alone. The store therefore calls it under a read-write
lock, with one lock for each partition:

- Searches take the read side, so they run together.
- `add`, `remove`, `load`, and `save` take the write side, so each of them
  runs alone.

Every handle on a partition uses the same lock.

### Why the store holds it

The lock could also be inside each engine. It is in the store because the
store can hold it across two calls. An `upsert` that replaces a record removes
the old vector and adds the new one under one hold, so no search runs between
the two calls. A lock inside the engine would be released there, and a search
could find neither vector.

It also keeps every rule about which calls exclude each other in one file,
instead of in each engine. One lock there is enough, because only the store
calls its engines.

Compared with a lock inside each engine, throughput was between 3 percent
lower and 8 percent higher. This was measured on one partition of 20,000
64-dimensional records with a save every 2,000 operations, with four readers,
with two writers, and with both (medians of three 8-second runs, or of five
for the writers alone).

### What a save holds it for

A save holds the lock while the engine writes the index file, so searches wait
for the file. The store then trims the pending operations log, which [vector
index publication](vector_index_publication.md) describes. It releases the
lock before the trim, so a search does not wait for the whole transaction. A
`query` can still wait for its commit, because it reads rows from the same
database.

## Write order

A write commits to SQLite and then applies to the engine. Without more, two
writes to one partition could reach the engine in the opposite order to the
one they committed in:

- An upsert that overtakes a delete of the same record re-adds a vector for a
  record that is gone. The vector wins result slots, resolves to no row, and
  is dropped from them, and the next save publishes it.
- Two upserts of one record that invert leave the engine serving the older
  vector.

Row ids do not prevent either, because an upsert of an existing record keeps
its row id. The engine lock does not either: a write takes it after its
commit, so a write that committed later can take it first.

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
