# Vector index publication

A vector search engine holds its index in memory and persists it with
`save(path)`. A save publishes the index: it makes the index the file at
`path`, which a later load reads.

The engine-backed SQLite vector store divides its records into partitions.
Each partition has an index of its own and a SQLite table for its records, the
records table, which has no vector column. The index holds each record's
vector under a key, the record's row id. The store also records each `upsert`
and `delete` in a pending operations log in the same SQLite database, an
`upsert` with its vector, and the operation stays there until a saved index
holds it. The store trims the log once a save returns: it deletes the
operations the saved index holds.

## Problem

An engine that writes its index straight to `path` leaves a truncated file if
the process dies partway through. Once a partition's index has been saved, the
store requires the file: loading a missing or unreadable index raises
`IndexLoadError`. Starting from an empty index instead would silently lose
every vector trimmed from the log. After that first save, an interrupted save
would therefore leave a partition whose index cannot be loaded.

Once the log is trimmed, the saved index is the only durable copy of the
trimmed vectors. The trim is safe if every later load is certain to read that
index, including after a process crash or a power failure.

## Save contract

`VectorSearchEngine.save` publishes atomically and durably:

- **Atomically.** A save that raises, or that a process crash or a power
  failure interrupts, leaves `path` holding the new index or what it held
  before, never a mixture of the two.
- **Durably.** Once a save returns, a later `load` of `path` reads the new
  index, including after a power failure.

Both assume a storage device that completes the flushes it reports, and
atomicity also assumes a file system that renames atomically. [Effects of
crashes and power failures](#effects-of-crashes-and-power-failures) covers a
device that loses a flushed write while keeping a later one, and a file system
whose rename is not atomic.

## Publication steps

The hnswlib and USearch engines publish through one helper:

1. Create a temp file beside `path` and hold a descriptor on it open. The
   engine writes the index into that file through a descriptor of its own.
2. Flush the temp file through the helper's descriptor.
3. Rename the temp file over `path`.
4. Flush the rename: the parent directory on Linux and macOS, the renamed file
   on Windows.

If one of the first three steps fails, the helper removes the temp file and
the previous index stays at `path`. If the fourth fails, the new index stays
at `path` and the save fails, so the store trims nothing. The next load or
save removes a temp file that an interrupted save left behind.

The previous index stays at `path` until the rename, so a save needs free
space for a second copy of the index.

Neither library reports every failed write. hnswlib checks none of its writes,
and USearch checks each write but not the close that writes the bytes still
buffered, so on a full disk either library can return without an error after
writing part of the file. Each engine compares the temp file's size with the
size its library computes for the index, and fails the save when they differ.

### The flush before the rename

The flush comes before the rename because otherwise the rename can reach the
disk before the data does, and a power failure then leaves `path` naming a
file whose data never arrived. With the data flushed first, an atomic rename
leaves `path` naming complete data.

A simulated power loss on Windows, whose method is described under [the flush
after the rename](#the-flush-after-the-rename), shows the failure. A temp file
was renamed over an index without this flush, and an unrelated file on the
volume was then rewritten and flushed. On NTFS the index read back as a file
of the right length holding only zeros, in every trial. On exFAT and FAT32,
with the unrelated file in the same directory, the index read back as zeros or
as other bytes in every trial but one, a FAT32 trial that held the new index.
With the unrelated file in another directory, exFAT held the old index and the
index on FAT32 was unreadable, in every trial.

With the temp file flushed before the rename, the same two sequences left the
new index on NTFS in every trial. exFAT held the new index with the unrelated
file in the same directory, and the old index with it in another directory.
[Effects of crashes and power
failures](#effects-of-crashes-and-power-failures) covers FAT32.

The flush goes through a descriptor opened before the engine writes. Linux
reports a writeback error to every descriptor that was open when the error was
recorded, and to a descriptor opened later if the error has not been reported
yet and the kernel still holds the file's state in memory. A flush through a
descriptor opened after the engine closed its own descriptor can therefore
report success although the kernel recorded a failed write of the index.
Holding the descriptor requires the engine to write the temp file in place: on
Linux and macOS, an engine that built another file and renamed it over the
temp file would leave the descriptor on an orphaned file. Before it flushes,
the helper fails the save if the descriptor and the temp path name different
files. Windows refuses that rename while the descriptor is open, which also
fails the save.

On macOS, `fsync` returns once the data reaches the drive, which may hold it
in a volatile cache and write later data first. The helper calls `fcntl` with
`F_FULLFSYNC`, which asks the drive to empty that cache, and fails the save if
the call fails. SQLite falls back to `fsync` when `F_FULLFSYNC` fails. The
helper does not fall back, because after `fsync` alone the drive can still
write the rename before the data, which the flush exists to prevent. Failing
on every error also avoids deciding which error numbers mean "unsupported".

### The flush after the rename

On Linux and macOS, a rename changes the directory that holds the name and
nothing in the file. Linux documents that flushing a file does not ensure its
directory entry has reached the disk, and that the directory must be flushed
for that. On Linux and macOS the helper therefore flushes the parent
directory, with `fsync` on Linux and `F_FULLFSYNC` on macOS, and with the same
rule as for the temp file: any error fails the save. macOS (Darwin 25.5)
accepted `F_FULLFSYNC` on a directory on APFS, HFS+, exFAT, FAT16, and FAT32.
The directory flush was not tested by simulated power loss on either system:
on Linux it follows the documented rule, and the helper makes the same flush
on macOS.

On Windows the helper flushes the renamed file. Python's `os.open` cannot open
a directory there, and Microsoft's documentation does not settle which call
makes a rename durable. `FlushFileBuffers` promises to write the buffered
information of a file, without saying whether that includes its name.
`MoveFileEx` says that with `MOVEFILE_WRITE_THROUGH` it does not return until
the file is moved on the disk, and it states a flush guarantee for a move
performed as a copy and delete, which is how it moves a file to another
volume. A save renames within one volume. The flush of the renamed file was
therefore tested by simulating power loss ([the script and its
workflow](https://github.com/MemMachine/MemMachine/pull/1460#issuecomment-7717704726)):

- A file system was created on a virtual disk and a sequence of file
  operations ran on it. Every block of the disk was then copied through the
  raw disk device, which sits below the file system and its cache, so the copy
  held what the file system had written to the disk, not what it still cached.
- Each copy was later attached as a disk of its own, which Windows mounted the
  same way it mounts a disk after a power failure, and its files were compared
  with what the sequence wrote.
- Every sequence ran on NTFS, exFAT, and FAT32, on Windows Server 2022 (build
  20348) and Windows Server 2025 (build 26100), in eight trials per file
  system and Windows version in each run. There were five runs. FAT32 was in
  the last four, and later runs added sequences.

The temp file was flushed before every rename in the table below. Every trial
of a sequence in the table gave the same outcome on a given file system:

| Sequence before the copy | NTFS | exFAT | FAT32 |
|---|---|---|---|
| Rename, nothing after | old index | old index | old index |
| Rename, then flush the renamed file | new index | new index | new index |
| Rename, then flush the directory | new index | old index | old index |
| Rename with `MOVEFILE_WRITE_THROUGH` | new index | new index | new index |
| New file written, not flushed | missing | missing | missing |
| New file written through one descriptor, flushed through another | complete | complete | complete |

The control sequences, which end without a flush or a write-through, lost
their change in every trial, which shows that a change still in the cache is
absent from a copy. The first two rows were also run with a rename to a name
that did not exist: with nothing after the rename the name was absent, and
with the renamed file flushed it held the new index.

The last row matters because the helper's descriptor on the temp file is not
the one the engine writes through.

The test flushed the directory through a handle opened with the Windows API.
That wrote the rename on NTFS only. On exFAT and FAT32 the call succeeded and
the rename was absent from the copy. For FAT32 that matches Microsoft's
published FAT driver, whose flush routine notes that flushing a directory
does nothing. `MOVEFILE_WRITE_THROUGH` wrote the rename on all three file
systems, as flushing the renamed file did. The helper flushes the renamed file
because that needs no call beyond those it already makes.

A write issued while a copy runs can be in the copy, so a copy can hold a
change that a power failure at the end of the sequence would lose. Every
control sequence's change was absent from every copy, so no such write carried
one. A copy does not show that a physical drive completes a flush, and the
results apply to the two Windows builds above.

## Save, trim, and directory creation

The store keeps one row per partition in a partitions table. The store saves
first. Then, in one transaction, it marks the partition's index saved in that
row and deletes from the log the operations the saved index holds. Dropping a
partition deletes its row. If the partition was dropped while the save ran,
the transaction finds no row for it, and the store removes the file the save
published.

`prepare`, the store's setup step, runs before a server starts and creates the
index directory. A directory's entry is held by its
parent, so on Linux and macOS `prepare` flushes each directory it creates and
the existing directory that holds the topmost of them. Without that, a power
failure before the file system writes the directories' creation could remove
them together with the indexes saved into them. On Windows `prepare` flushes
nothing, because flushing a file also wrote the new directories that hold it:
in the simulated power loss above, a new file written and flushed inside two
new nested directories was complete in every trial on NTFS, exFAT, and FAT32,
and the file was missing in every trial without the flush.

## Effects of crashes and power failures

**A process crash loses no `upsert` or `delete` that returned.** Each one
commits to SQLite before it returns. `startup`, which runs when a server
starts, replays the log: it applies the log's operations to the index. The
kernel writes back a rename the process issued before it died.

**A power failure loses no vector of a record SQLite kept, on a device that
completes the flushes it reports and a file system that renames atomically.**
The index is flushed before `save` returns, and the trim is issued after that,
so the vector of every record is in the saved index or in the log. After a
power failure SQLite can roll back the transaction it committed last. The
store uses SQLite's default journal mode, in which a commit deletes the
rollback journal, and SQLite flushes the directory after that deletion if
`synchronous` is `EXTRA`, which the store does not set. If the
rolled-back transaction is the one that trims the log, the log still holds the
operations the saved index holds, and replay applies them again with the same
result. If that save was the partition's first, the partition is not marked
saved, so it starts from an empty index and replays the log.

**A device that loses a flushed write while keeping a later one can revert a
publication after its trim.**

- A partition whose index reverts to an earlier one keeps all its records, but
  search cannot find the records whose operations the trim removed until they
  are upserted again. The records table is the authority on what exists, and
  every match resolves through it, so the cost is recall: fewer results, never
  a wrong or stale one.
- A partition whose first publication reverts has no index file while it is
  marked saved, so loading its index raises `IndexLoadError`. If the partition
  has pending operations, `startup` loads the index, and the error stops the
  whole store from starting. Otherwise, `get_partition` loads the index and
  raises the error.

Nothing detects an index that reverted to an earlier one. SQLite has the same
exposure: its documentation lists, as a cause of database corruption, a drive
that keeps content written after a sync while losing content written before
it.

**FAT32 on Windows does not rename atomically.** In the simulated power loss
above, a temp file was flushed and renamed over the index, a file in another
directory was then rewritten and flushed, and the disk was copied before any
flush of the renamed file. On FAT32 the index was unreadable in every trial. A
power failure between a save's rename and the flush that follows it can
therefore leave an unreadable index. If the partition was already marked
saved, loading that index raises `IndexLoadError`, in `startup` or in
`get_partition`.

**A temp file left by an interrupted save** stays on disk if the partition is
dropped before its next load or save.

## Alternatives considered

### Atomic publication without the flush after the rename

Without the flush after the rename a save is still atomic, but a power failure
after the trim commits can revert `path`, even on a device that completes the
flushes it reports. Records then drop out of search, and a partition whose
first publication reverts has an index that cannot be loaded. The flush after
the rename prevents both, for one more flush per save.

### Delayed trimming

The store could delete a save's operations from the log at the following save
instead, so that replay recovers a publication that reverted. The store cannot
tell which save wrote a loaded index. If two publications in a row reverted,
the index would be two saves old while the log covered one, and records would
still drop from search without a sign. Telling the saves apart would need
numbered index files or a marker written into the index. With publication
durable, this would cover only a device that loses a flushed write while
keeping a later one.

### Numbered index files recorded in SQLite

Each save would write a new numbered file directly, flush it, and record the
number in SQLite in the transaction that trims the log, one save late as under
delayed trimming. The
previous file would stay until the next save. This would need no rename, would
recover a single lost or unreadable save from the previous file and the log,
and would raise an error on a further loss instead of dropping records from
search without a sign.

Its costs would be a second index file per partition, and a whole-index write
on every save. hnswlib and USearch write the whole index on every save
already; an engine that saves incrementally into one file could no longer do
so. Its
advantages over a flushed rename would appear on FAT32, where a rename is not
atomic, and on a device that loses a flushed write while keeping a later one,
where SQLite itself can be corrupted. The records table is the authority on
what exists, so protecting the index against a failure that can corrupt the
records table protects little.

### A commit point inside a file

SQLite's commit point is a change to a journal or log file that it owns. In
its default journal mode it deletes its rollback journal; in `TRUNCATE` mode
it truncates the journal, in `PERSIST` mode it overwrites the journal's header
with zeros, and in `WAL` mode it appends frames to a write-ahead log. Each
needs the writer to own the file format. A search engine owns its format and
exposes `save(path)`, so the store cannot put a commit point inside an index
file.

For index files, the equivalent would be two index files, called slots here,
plus a generation record in a third file that already exists. A save would
write the inactive slot and flush it, then write the slot's generation and its
bitwise complement into the record and flush that. A load would take the
highest generation whose complement matches. This would need no rename after
the slots exist. It would cost twice the index on disk at all times and, like
numbered index files, a whole-index write on every save, and creating the slot
files is itself a directory change. On a file system that renames
atomically, the flushed rename gives the same guarantee and keeps a second
copy only while a save runs, and the contract still lets an engine save
incrementally into one file.

### Vectors in the records table

Keeping every vector in SQLite would make the index a cache that the store
rebuilds after an unclean shutdown, and the log would need no trimming. It
would cost a second copy of every vector, at full precision, and a rebuild
after every crash, which is slow for a graph index.

### Detecting a reverted publication

The index holds each vector under its record's key. Comparing the number of
keys in the index with the number of records can miss a reverted publication.
A record deleted and upserted again after the save that the index reverted to
gets a new key, so the reverted index holds the old key and lacks the new one,
and the counts match. A check that works needs a digest of the key set that
every engine maintains, or a full reconciliation at startup, which costs most
where indexes are largest. Neither is worth its cost against a loss that needs
a device that loses a flushed write while keeping a later one.

### Publication in the store

The store could wrap each engine's `save` in the temp file and the rename. An
engine that saves incrementally into its file would then have to write the
whole index on every save, so the contract lets each engine decide how it
writes its index. Each engine publishes its own index, and the helper serves
an engine that writes a whole file.
