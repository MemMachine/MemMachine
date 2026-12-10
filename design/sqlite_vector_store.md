# SQLite vector store

The engine-backed SQLite vector store keeps each partition's records in a
records table of their own, and their vectors in a vector search engine that
keys each vector by its record's row id. A write commits to SQLite first and
then applies to the engine. A pending operations log carries the latest write
to each row id until a saved index holds it. This document records how the
store keeps what a reader sees of the engine and the records table consistent.

## Row ids

`query` scores keys in the engine, then resolves the scored keys to rows in a
separate read. Nothing is held between the two, so a write can commit and
reach the engine between them. A row id therefore has to name one record for
as long as a query can hold it.

SQLite's plain `INTEGER PRIMARY KEY` is the table's rowid, which SQLite assigns
as the largest rowid plus one. Deleting the highest row frees its id for the
next insert. A query that scored the deleted record would then resolve its key
to the new record and return it with the deleted record's score. Nothing in
that result looks wrong: the record exists and the score is in range.

Records tables are declared with `AUTOINCREMENT`, under which SQLite never
issues an id twice in one table. A key whose row is gone resolves to no row,
and the match is dropped. Dropping a partition's table also removes its row
from `sqlite_sequence`, where SQLite keeps the table's highest issued id.

Holding a lock from scoring through resolution would also close the gap, but
a query would then hold off writes while it reads its rows, and a write would
hold off queries while it commits.

### One key per version

A query reads a candidate's score from the engine, its properties for the
filter, and its UUID at separate instants, holding nothing between them. If a
rewrite kept the record's row id, one key would span every version of the
record, and a rewrite landing between those reads could pair one version's
score with another version's filter verdict. A record that fails the filter
at its first version and passes at its second could come back with the first
version's score.

Every write therefore takes a fresh row id. An upsert deletes the record's
row and inserts a new one in the same transaction, logs a delete for the old
key beside the upsert for the new one, and the engine removes the old key and
adds the new one under one hold. Rows are never updated, so a key names one
version, and the score, the filter verdict, and the UUID read under it belong
to that version. A key whose version has been rewritten resolves to no row and
is dropped. `AUTOINCREMENT` keeps a retired key from being issued again, and
the write lock keeps two rewrites of one record in order.

A batch that names a record twice keeps its last version. A rewrite adds two
log rows, so a workload of rewrites reaches the save threshold twice as
often. Inserts kept their throughput within run-to-run variation, and
rewrites lost 13 to 22 percent of theirs (64-dimensional vectors, a
file-backed store, batches of 500 and of 1, medians of three runs); the upper
end is where the doubled log rows doubled the saves.

### Tables created before

The store migrates no table: MemMachine does not support migrating an existing
schema. A records table created without `AUTOINCREMENT` keeps plain rowids: it
reuses its highest id after a deletion, and a rewrite of the record holding
its highest id takes the same id again, so there a key can name two versions.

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
log runs after the lock is released, so searches wait for the file write but
never for SQL.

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
- Two upserts of one record that invert leave the engine holding the retired
  version's key beside the current one. It wins result slots and resolves to
  no row.

The engine lock does not prevent either: a write takes it after its commit,
so a write that committed later can take it first.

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
