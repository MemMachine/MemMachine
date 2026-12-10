# Vector index publication

A vector search engine holds its index in memory and persists it with
`save(path)`. The engine-backed SQLite vector store keeps each partition's
records in SQLite and their vectors in two places only: the engine's index
and a pending operations log, which holds every write the saved index may not
reflect. The store trims the log once a save returns. This document records
what a save promises, how the engines keep that promise, and what a crash
costs the store.

## Problem

An engine that writes its index straight to `path` leaves a truncated file if
the process dies partway through. Once a partition's index has been saved, the
store requires the file: a missing or unreadable index raises
`IndexLoadError` instead of rebuilding an empty index, because an empty
rebuild would drop every vector the log no longer holds without anyone
noticing. A torn save would therefore leave a partition that cannot be
opened.

The trim raises the stakes. The records table has no vector column, so once
the log is trimmed, the saved index is the only copy of the trimmed vectors.
The trim is safe only once that index is the one a later load reads.

## What a save promises

`VectorSearchEngine.save` publishes atomically: once it returns, a later
`load` of `path` reads the new index or the one it replaced, never a mixture
of the two. It does not publish durably: a power failure after it returns may
revert `path` to what it held before.

## How the engines publish

The hnswlib and USearch engines publish through one helper:

1. Open a temp file beside `path`, and hand it to the engine to write in place
   while the helper holds its descriptor open.
2. Flush the temp file through that descriptor.
3. Rename the temp file over `path`.

A failure at any step removes the temp file and leaves the previous index at
`path`. A load removes a temp file that a crash left behind, and the next save
replaces it.

The flush comes before the rename because otherwise the rename can reach the
disk before the data does, and a crash then shows the new name over a file
whose data never arrived. With the data flushed first, the new name never
appears over incomplete bytes.

The flush goes through a descriptor opened before the engine writes. Linux
reports a writeback error to every descriptor that was open when it was
recorded, and to a descriptor opened later only if no other descriptor has
reported it yet and the file stayed in memory in between. A flush through a
descriptor opened after the engine closed its own can therefore succeed over
bytes already known to be bad, the failure behind PostgreSQL's 2018 fsync
report. Holding the descriptor requires the engine to write the temp file in
place: an engine that built another file and renamed it over the temp file
would leave the descriptor on an orphaned file. The helper checks that the
descriptor and the temp path name the same file before it flushes, and fails
the save if they do not.

On macOS, `fsync` returns once the data reaches the drive, which may hold it
in a volatile cache and write the rename's metadata first. The helper asks
for `F_FULLFSYNC`, which empties that cache, and fails the save if the call
fails. SQLite falls back to `fsync` in the same situation. Publication does
not, because the fallback gives up the ordering of the data ahead of the
rename, which is what the flush is for. A filesystem that cannot provide that
ordering is not one to publish an index onto. Failing on every error also
avoids classifying errnos: an allowlist of errnos meaning "unsupported" was
incomplete when probed on macOS, where `/dev/null` refuses `F_FULLFSYNC` with
`ENODEV` and accepts `fsync`.

An engine whose library already publishes atomically delegates to it and does
not use the helper.

## The store's protocol

The store saves first. Then, in one transaction, it marks the partition's
index saved and deletes the applied operations from the log. Nothing is
trimmed unless the save returned. A save that a drop overtakes finds no
partition row and removes the file it published.

## What a crash costs

**A process crash costs nothing.** Every `upsert` and `delete` commits to
SQLite before it returns, startup replays the log, and the kernel writes back
a rename the process issued before it died. This holds for an exception, an
out-of-memory kill, and `SIGKILL` alike.

**A power failure can revert publications.** If the host loses power, or the
kernel panics, between a rename and its writeback, the rename rolls back
while the trims behind those publications stay committed in SQLite:

- A partition whose index reverts to an earlier one keeps all its records,
  but search cannot find the records whose operations the reverted
  publications trimmed until they are upserted again. The records table is
  the authority on what exists, and every match resolves through it, so the
  cost is recall: fewer results, never a wrong or stale one.
- A partition whose first publication reverts has no index file while it is
  marked saved, so opening it raises `IndexLoadError`. See the open question
  below.

Nothing detects either state for the caller. A deployment that needs every
record searchable after a power failure must be able to re-ingest. The
partition contract states that an `upsert` or `delete` is durable once it
returns; against a power failure, this store keeps less, and its module
documentation says so.

**A temp file left by a crash** is removed by the partition's next load or
save. A partition dropped before then leaves the temp file behind, as a crash
can leave a dropped partition's index file
([#1845](https://github.com/MemMachine/MemMachine/issues/1845)).

## Alternatives considered

### Durable publication

Making a rename durable takes an fsync of the parent directory. POSIX offers
one, though not every filesystem honors it. Windows offers no directory flush:
`os.fsync` calls `FlushFileBuffers` on a file, Python cannot open a directory
there, and the documented way to flush a volume's metadata is to flush the
whole volume, which requires administrative privileges. `MoveFileEx`'s
`MOVEFILE_WRITE_THROUGH` documents its guarantee only for a move performed as
a copy and delete, which a move within one volume is not. SQLite shows the
same split: its Unix VFS fsyncs the directory after deleting a file when asked
to, and its Windows VFS marks the same parameter `/* Not used on win32 */`.

### A commit point inside a file

SQLite never commits by renaming. It commits by truncating or zeroing its
rollback journal, or by appending checksummed frames to its write-ahead log,
and a file fsync reaches all of those on every platform. Each needs the writer
to own the file format. A search engine owns its format and exposes
`save(path)`, so above that call a rename is the only atomic step left.

For index files, the equivalent is two index slots plus a generation record
that is written into a file that already exists. A save writes the inactive
slot and flushes it, then writes the slot's generation and its bitwise
complement into the record and flushes that. A load takes the highest
generation whose complement matches. It works, and it was rejected:

- Every engine would have to implement and maintain the layout, and an engine
  that persists by writing one file, as both engines here do, could not be
  used as shipped.
- What it protects is bounded: recall for the records applied since the last
  publication that reached the disk, which re-ingesting restores.
- Fewer guarantees leave less to keep correct, as long as callers know what
  to expect.

### Detecting a lost publication

Comparing the index's size with the record count misses a reverted
publication. A record deleted and upserted again in the lost window gets a new
key, so the reverted index holds the old key and lacks the new one, and the
counts match. A check that works needs a digest of the key set that every
engine maintains, or a full reconciliation at startup, which costs most where
indexes are largest. Neither is worth its cost against a recall loss that
re-ingesting repairs.

### Publication in the store

The store could have wrapped each engine's `save` in the temp file and rename
itself. Engines differ in where they write and in how many files they write,
so each engine publishes its own index and shares the helper where it fits.

## Open question: a reverted first publication

The recall-only cost above assumes an earlier index to revert to. A
partition's first publication creates the name `path`, and a power failure
before the rename's writeback removes it again, after the store has marked
the index saved. The store cannot tell that state from an index file deleted
by hand, which it refuses to load on purpose, so the partition raises
`IndexLoadError` until an operator clears the saved mark (and re-ingests what
the trim removed) or drops the partition. The options:

- Accept it, and document the repair.
- Fsync the parent directory after a save that creates `path`, where the
  platform allows it. That closes the case on POSIX filesystems that honor a
  directory fsync. Windows keeps it.
