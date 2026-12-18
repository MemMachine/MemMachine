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

The store migrates no table: MemMachine does not support migrating an existing
schema. A records table created without `AUTOINCREMENT` keeps plain rowids and
still reuses its highest id after a deletion.
