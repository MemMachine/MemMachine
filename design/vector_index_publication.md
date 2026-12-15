# Vector index publication

A vector search engine holds its index in memory and persists it with
`save(path)`. A save publishes the index: it makes the index the file at
`path`, which a later load reads. The engine-backed SQLite vector store keeps
each partition's records in SQLite and their vectors in two places only: the
engine's index and a pending operations log, which holds every write the
saved index may not reflect. The store trims the log once a save returns: it
deletes the operations that were applied to the engine's index. This document
records what a save promises, how the engines keep that promise, and what a
process crash or a power failure costs the store.

## Problem

An engine that writes its index straight to `path` leaves a truncated file if
the process dies partway through. Once a partition's index has been saved, the
store requires the file: a missing or unreadable index raises
`IndexLoadError` instead of rebuilding an empty index, because an empty
rebuild would drop every vector the log no longer holds without anyone
noticing. A torn save would therefore leave a partition that cannot be
opened.

The records table has no vector column, so once the log is trimmed, the
saved index is the only copy of the trimmed vectors. The trim is safe only
once a later load reads that index, after a power failure as well as after a
process crash.

## What a save promises

`VectorSearchEngine.save` publishes atomically and durably:

- **Atomically.** A save that raises, or that a process crash or a power
  failure interrupts, leaves `path` holding the new index or what it held
  before, never a mixture of the two.
- **Durably.** Once a save returns, a later `load` of `path` reads the new
  index, including after a power failure.

Both assume a storage device that completes the flushes it reports, and
atomicity also assumes a file system that renames atomically.
[What a crash costs](#what-a-crash-costs) covers a device that loses a
reported flush and a file system whose rename is not atomic.

## How the engines publish

The hnswlib and USearch engines publish through one helper:

1. Open a temp file beside `path`, and hand it to the engine to write in place
   while the helper holds its descriptor open.
2. Flush the temp file through that descriptor.
3. Rename the temp file over `path`.
4. Flush the rename.

If one of the first three steps fails, the helper removes the temp file and
the previous index stays at `path`. If the fourth fails, the new index stays
at `path` and the save fails, so the store trims nothing. The next load or
save removes a temp file that an interrupted save left behind.

The previous index stays at `path` until the rename, so a save needs free
space for a second copy of the index.

Neither library reports every failed write. hnswlib checks none of its
writes, and USearch checks each write but not the close that writes the bytes
still buffered, so on a full disk either can return after writing part of the
file. Each engine compares the temp file's size with the size its library
computes for the index, and fails the save when they differ.

### The flush before the rename

The flush comes before the rename because otherwise the rename can reach the
disk before the data does, and a power failure then leaves the new name over
a file whose data never arrived. With the data flushed first, the new name
appears only over complete bytes.

A simulated power loss on Windows, whose method is described under
[the flush after the rename](#the-flush-after-the-rename), shows the failure.
A temp file was renamed over an index without this flush, and another file on
the volume was then rewritten and flushed. On NTFS the index read back as a
file of the right length holding only zeros, in every trial. On exFAT and
FAT32, with the other file in the same directory, the index read back as
zeros or as other bytes in every trial but one, a FAT32 trial that held the
new index. With the temp file flushed before the rename, the same sequences
left the old index or the new one on NTFS and exFAT;
[What a crash costs](#what-a-crash-costs) covers FAT32.

The flush goes through a descriptor opened before the engine writes. Linux
reports a writeback error to every descriptor that was open when the error
was recorded, and to a descriptor opened later only if no other descriptor
has reported the error and the kernel still holds the file's state in memory.
A flush through a descriptor opened after the engine closed its own can
therefore report success although the kernel recorded a failed write of those
bytes. Holding the descriptor requires the engine to write the temp file in
place: an engine that built another file and renamed it over the temp file
would leave the descriptor on an orphaned file. The helper checks that the
descriptor and the temp path name the same file before it flushes, and fails
the save if they name different files.

On macOS, `fsync` returns once the data reaches the drive, which may hold it
in a volatile cache and write later data first. The helper calls `fcntl` with
`F_FULLFSYNC`, which asks the drive to empty that cache, and fails the save if
the call fails. SQLite falls back to `fsync` when `F_FULLFSYNC` fails. The
helper does not fall back, because `fsync` alone gives up the ordering of the
data ahead of the rename, which is what the flush is for. Failing on every
error also avoids deciding which error numbers mean "unsupported": on macOS,
`/dev/null` refuses `F_FULLFSYNC` with `ENODEV` and accepts `fsync`.

### The flush after the rename

A rename changes the directory that holds the name and nothing in the file.
Linux documents that syncing a file does not ensure its directory entry has
reached the disk, and that the directory must be synced for that. On Linux and
macOS the helper therefore flushes the parent directory, with the same call
and the same rule as for the temp file: any error fails the save. macOS
(Darwin 25.5) accepted `F_FULLFSYNC` on a directory on APFS, HFS+, exFAT, and
FAT. The directory flush on Linux and macOS follows the documented rule and
was not tested by simulated power loss.

Windows documents no call that makes a rename durable. Python's `os.open`
cannot open a directory there, and `MoveFileEx`'s `MOVEFILE_WRITE_THROUGH`
documents its guarantee only for a move performed as a copy and delete. On
Windows the helper flushes the renamed file. No
documentation promises that this writes the rename, so it was tested by
simulating power loss
([the script and its workflow](https://github.com/MemMachine/MemMachine/pull/1460#issuecomment-7717704726)):

- A file system was created on a virtual disk and a sequence of file
  operations ran on it. Every block of the disk was then copied through the
  raw disk device, which sits below the file system and its cache, so the
  copy held what a power failure at that instant would leave.
- Each copy was later attached as a disk of its own, which Windows mounted as
  it would after a power failure, and its files were compared with what the
  sequence wrote.
- Every sequence ran on NTFS, exFAT, and FAT32, on Windows Server 2022 (build
  20348) and Windows Server 2025 (build 26100), in eight trials per file
  system and Windows version, repeated in up to five runs.

Every trial of a sequence gave the same outcome on a given file system:

| Sequence before the copy | NTFS | exFAT | FAT32 |
|---|---|---|---|
| Rename, nothing after | old index | old index | old index |
| Rename, then flush the renamed file | new index | new index | new index |
| Rename, then flush the directory | new index | old index | old index |
| Rename with `MOVEFILE_WRITE_THROUGH` | new index | new index | new index |
| New file written, not flushed | missing | missing | missing |
| New file written through one descriptor, flushed through another | complete | complete | complete |

The control sequences, which end without a flush or a write-through, lost
their change in every trial, which shows that a copy captures an unflushed
change. The first two rows were also run with a rename to a name that did not
exist: with nothing after the rename the name was absent, and with the
renamed file flushed it held the new index.

The last row matters because the helper's descriptor on the temp file is not
the one the engine writes through.

The test flushed the directory through a handle opened with the Windows API.
That wrote the rename on NTFS only. On exFAT and FAT32 the call succeeded and
the rename was absent from the copy. For FAT32 that matches Microsoft's
published FAT driver, whose flush routine notes that flushing a directory
does nothing. `MOVEFILE_WRITE_THROUGH` wrote the rename on all three file
systems; the helper flushes the renamed file because that needs no call
beyond those it already makes.

A copy holds every write the file system issued before the copy finished, so
a write issued just after a sequence can make a copy look better than the
worst case; the controls bound that. A copy does not show that a physical
drive completes a flush, and the results apply to the two Windows builds
above.

## The store's protocol

The store saves first. Then, in one transaction, it marks the partition's
index saved and deletes the applied operations from the log. Nothing is
trimmed unless the save returned. If the partition was dropped while the save
ran, that transaction finds no row for the partition, and the store removes
the file the save published.

`prepare` creates the index directory. A directory's entry is held by its
parent, so on Linux and macOS `prepare` flushes each directory it creates and
the existing directory that holds the topmost of them. Without that, a power
failure before the file system writes the directories' creation could remove
them together with the indexes saved into them. On Windows `prepare` flushes
nothing, because flushing a file inside new directories also writes their
creation: in the simulated power loss above, a new file written and flushed
inside two newly created nested directories was complete in every trial on
all three file systems, and missing in every trial without the flush.

## What a crash costs

**A process crash costs nothing.** Every `upsert` and `delete` commits to
SQLite before it returns, startup replays the log, and the kernel writes back
a rename the process issued before it died. This holds for an exception, an
out-of-memory kill, and `SIGKILL` alike.

**A power failure costs nothing on a device that completes the flushes it
reports.** The index reaches the device before `save` returns, and the trim is
issued after that, so every operation SQLite holds is in the saved index or
in the log. After a power failure SQLite can roll back the transaction it
committed last, because in its default journal mode it commits by deleting
its rollback journal, and it flushes the directory after that deletion only
when `synchronous` is `EXTRA`. The store stays consistent with whatever
SQLite kept:

- If the rolled-back transaction is a save's, the partition's log still holds
  the operations the saved index holds, and replay applies them again with
  the same result. If the save was the partition's first, the partition is
  not marked saved, so it starts from an empty index and replays the log.
- If the rolled-back transaction is an `upsert` whose vector a save had
  already published, the index holds a key with no record. Every match
  resolves through the records table, so no query returns that key.

**A device that loses a flushed write while keeping a later one can revert a
publication after its trim.**

- A partition whose index reverts to an earlier one keeps all its records,
  but search cannot find the records whose operations the trim removed until
  they are upserted again. The records table is the authority on what
  exists, and every match resolves through it, so the cost is recall: fewer
  results, never a wrong or stale one.
- A partition whose first publication reverts has no index file while it is
  marked saved, so opening it raises `IndexLoadError`.

Nothing detects the first state, and the second is found only when the
partition is opened. SQLite has the same exposure: its documentation lists,
as a cause of database corruption, a drive that keeps content written after a
sync while losing content written before it.

**FAT32 on Windows does not rename atomically.** In the simulated power loss
above, a temp file was flushed and renamed over the index, a file in another
directory was then rewritten and flushed, and the disk was copied before any
flush of the renamed file. On FAT32 the index was unreadable in every trial.
After every sequence that flushed the temp file before the rename, NTFS and
exFAT held the old index or the new one. On FAT32, a power failure between a
save's rename and the flush that follows it can therefore leave a partition
that raises `IndexLoadError`.

**A temp file left by an interrupted save** is removed by the partition's
next load or save. A partition dropped before then leaves the temp file
behind, as a crash can leave a dropped partition's index file
([#1845](https://github.com/MemMachine/MemMachine/issues/1845)).

## Alternatives considered

### Atomic publication without the flush after the rename

Without the fourth step a save is still atomic, but a power failure before
the file system writes the rename reverts `path` after the trim has
committed, even on a device that completes its flushes. Records drop out of
search, and a partition whose first publication reverts cannot be opened. One
flush per save prevents both.

### Trimming one save behind

The store could keep the latest save's operations in the log until the next
save, so that replay recovers a reverted publication. The store cannot tell
which save a loaded index holds, so a second reverted publication after the
next save would still lose records without a sign. Telling the saves apart
would need numbered index files or a marker written into the index. With
publication durable, this would cover only a device that loses flushed
writes.

### Numbered index files recorded in SQLite

Each save would write a new numbered file directly, flush it, and record the
number in SQLite in the transaction that trims the log one save behind. The
previous file would stay until the next save. This would need no rename,
would recover a single lost or unreadable save from the previous file and the
log, and would raise an error on a further loss instead of losing records
without a sign.

Its costs would be a second index file per partition, and a whole-index write
on every save for an engine that saves incrementally into one file. Its
advantages over a flushed rename would appear on FAT32, where a rename is not
atomic, and on a device that loses a flushed write while keeping a later one,
where SQLite itself can be corrupted. The
records table is the authority on what exists, so protecting the index
against a failure that can corrupt the records table protects little.

### A commit point inside a file

SQLite never commits by renaming. In its default journal mode it commits by
deleting its rollback journal; in its other modes it truncates or zeroes the
journal, or appends frames to a write-ahead log. Each needs the writer to own
the file format. A search engine owns its format and exposes `save(path)`, so
the store cannot put a commit point inside an index file.

For index files, the equivalent would be two index slots plus a generation
record written into a file that already exists. A save would write the
inactive slot and flush it, then write the slot's generation and its bitwise
complement into the record and flush that. A load would take the highest
generation whose complement matches. This would need no rename after the
slots exist. It would cost twice the index on disk at all times, and a
whole-index write on every save for an engine that saves incrementally, and
creating the slot files is itself a directory change. On a file system that
renames atomically, the flushed rename gives the same guarantee, keeps a
second copy only while a save runs, and leaves an engine free to save in
place.

### Vectors in the records table

Keeping every vector in SQLite would make the index a cache that the store
rebuilds after an unclean shutdown, and the log would need no trimming. It
costs a second copy of every vector, at full precision, and a rebuild after
every crash, which is slow for a graph index.

### Detecting a lost publication

Comparing the index's size with the record count misses a reverted
publication. A record deleted and upserted again in the lost window gets a new
key, so the reverted index holds the old key and lacks the new one, and the
counts match. A check that works needs a digest of the key set that every
engine maintains, or a full reconciliation at startup, which costs most where
indexes are largest. Neither is worth its cost against a loss that needs a
device that loses flushed writes.

### Publication in the store

The store could have wrapped each engine's `save` in the temp file and the
rename. The contract leaves how an engine writes its index to the engine: one
that saves incrementally into its file cannot write a new file on every save.
So each engine publishes its own index, and the helper serves an engine that
writes a whole file.
