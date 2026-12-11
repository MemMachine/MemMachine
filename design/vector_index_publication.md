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
The trim is safe only once that index is the one a later load reads, after a
power failure as well as after a crash.

## What a save promises

`VectorSearchEngine.save` publishes atomically and durably:

- **Atomically.** A save that raises, or that a crash interrupts, leaves
  `path` holding the new index or the one it replaced, never a mixture of the
  two.
- **Durably.** Once a save returns, a later `load` of `path` reads the new
  index, including after a power failure.

Both rest on the storage device completing the flushes it reports.
[What a crash costs](#what-a-crash-costs) covers a device that does not.

## How the engines publish

The hnswlib and USearch engines publish through one helper:

1. Open a temp file beside `path`, and hand it to the engine to write in place
   while the helper holds its descriptor open.
2. Flush the temp file through that descriptor.
3. Rename the temp file over `path`.
4. Flush the rename.

A failure in the first three steps removes the temp file and leaves the
previous index at `path`. A failure in the fourth leaves the new index at
`path` and fails the save, so the store trims nothing. A load removes a temp
file that a crash left behind, and the next save replaces it.

The previous index stays at `path` until the rename, so a save needs free
space for a second copy of the index.

Neither library reports every failed write. hnswlib checks none of its
writes, and USearch checks each write but not the close that writes the bytes
still buffered, so on a full disk either can return after writing part of the
file. Each engine compares the temp file's size with the size its library
computes for the index, and fails the save when they differ.

### The flush before the rename

The flush comes before the rename because otherwise the rename can reach the
disk before the data does, and a crash then shows the new name over a file
whose data never arrived. With the data flushed first, the new name never
appears over incomplete bytes.

The simulated power loss described under the flush after the rename shows the
failure. A temp file was renamed over an index without this flush, and
another file on the volume was then flushed. On NTFS the index read back as a
file of the right length holding only zeros, in every trial. On exFAT and
FAT32, with the other file in the same directory, it read back as zeros or as
other bytes in all but one trial. With the flush, the same sequences left the
old index or the new one on NTFS and exFAT.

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

### The flush after the rename

A rename changes the directory that holds the name and nothing in the file.
Linux documents that syncing a file does not ensure its directory entry has
reached the disk, and that the directory must be synced for that. On Linux and
macOS the helper therefore flushes the parent directory, with the same call
and the same rule as for the temp file: any error fails the save. macOS
(Darwin 25.5) accepted `F_FULLFSYNC` on a directory on APFS, HFS+, exFAT, and
FAT.

Windows documents no call that makes one rename durable. Python cannot open a
directory there, and `MoveFileEx`'s `MOVEFILE_WRITE_THROUGH` documents its
guarantee only for a move performed as a copy and delete, which a move within
one volume is not. On Windows the helper flushes the renamed file. No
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
  20348) and Windows Server 2025 (build 26100), eight times per run.

Every trial of a sequence gave the same outcome:

| Sequence before the copy | NTFS | exFAT | FAT32 |
|---|---|---|---|
| Rename, nothing after | old index | old index | old index |
| Rename, then flush the renamed file | new index | new index | new index |
| Rename, then flush the directory | new index | old index | old index |
| Rename with `MOVEFILE_WRITE_THROUGH` | new index | new index | new index |
| New file written, not flushed | missing | missing | missing |
| New file written through one descriptor, flushed through another | complete | complete | complete |

The sequences without a flush lost their change in every trial, which shows
that a copy can see a loss. A rename to a name that did not exist behaved like
a rename over an existing file.

The last row matters because the helper's descriptor on the temp file is not
the one the engine writes through.

Flushing the directory wrote the rename on NTFS only. On exFAT and FAT32 the
call succeeded and wrote nothing, which matches Microsoft's published FAT
driver, whose flush routine notes that flushing a directory does nothing.
`MOVEFILE_WRITE_THROUGH` wrote the rename on all three file systems; the
helper flushes the renamed file because that needs no call beyond those it
already makes.

A copy holds every write the file system issued before the flush returned. It
does not show that a physical drive completes a flush, and the results
describe the two Windows builds above.

### An engine whose library writes its own file

The turbovec engine saves through turbovec's `sync`, which keeps one index
file. `sync` writes the blocks that changed into the file in place and
commits them by writing a header inside the file, and it replaces the file
through a temp file and a rename when it rewrites the whole index. The helper
does not fit, because an in-place save has no temp file to rename.

After every `sync` the engine flushes the file at `path` and then its name,
with the calls the helper uses, so the durable half of the promise does not
depend on what turbovec flushes. turbovec 1.1.2 flushes the file after an
in-place save, and after a whole-index rewrite it flushes the directory on
Unix only. In the simulated power loss on Windows, an existing file rewritten
in place through one descriptor and flushed through another held the new
content in every trial on all three file systems, and held the old content
in every trial without the flush.

The atomic half comes from turbovec. An in-place save is committed inside
the file, in turbovec's format, so nothing above `sync` can make it atomic.
turbovec keeps two commit headers in the file and loads the newest one that
passes its checksum.

## The store's protocol

The store saves first. Then, in one transaction, it marks the partition's
index saved and deletes the applied operations from the log. Nothing is
trimmed unless the save returned. A save that a drop overtakes finds no
partition row and removes the file it published.

`prepare` creates the index directory. A directory's entry is held by its
parent, so on Linux and macOS `prepare` flushes each directory it creates and
the existing directory that holds the topmost of them. Without that, a power
failure soon after `prepare` could remove the directory together with the
indexes saved into it. Python cannot open a directory on Windows, and
`prepare` flushes nothing there, because a save's own flush writes the
creation of the directories: in the simulated power loss above, a new file
written and flushed inside two newly created nested directories was complete
in every trial on all three file systems, and missing in every trial without
the flush.

## What a crash costs

**A process crash costs nothing.** Every `upsert` and `delete` commits to
SQLite before it returns, startup replays the log, and the kernel writes back
a rename the process issued before it died. This holds for an exception, an
out-of-memory kill, and `SIGKILL` alike.

**A power failure costs nothing on a device that completes the flushes it
reports.** The index reaches the device before `save` returns, and the trim is
issued after that, so every operation SQLite holds is in the saved index or
in the log. SQLite can roll back the transaction it committed last, because
in its rollback-journal mode it does not flush the directory after deleting
the journal unless `synchronous` is `EXTRA`. The store stays consistent with
whatever SQLite kept:

- If the rolled-back transaction is a save's, the partition's log still holds
  the operations the saved index holds, and replay applies them again with
  the same result. If the save was the partition's first, the partition is
  not marked saved, so it starts from an empty index and replays the log.
- If it is an `upsert` whose vector a save had already published, the index
  holds a key with no record. Every match resolves through the records table,
  so no query returns that key.

**A device that loses a flushed write while keeping a later one can revert a
publication after its trim.**

- A partition whose index reverts to an earlier one keeps all its records,
  but search cannot find the records whose operations the trim removed until
  they are upserted again. The records table is the authority on what
  exists, and every match resolves through it, so the cost is recall: fewer
  results, never a wrong or stale one.
- A partition whose first publication reverts has no index file while it is
  marked saved, so opening it raises `IndexLoadError`.

Nothing detects either state. SQLite is exposed to the same devices: its
documentation names content written after a sync reaching the disk, while
content written before the sync does not, as a cause of database corruption.

**FAT32 does not rename atomically.** In the simulated power loss above, a
rename followed by a flush of a file in another directory, copied before the
renamed file was flushed, left the renamed file unreadable on FAT32 in every
trial. NTFS and exFAT held the old index or the new one after every sequence.
On FAT32, a power failure between a save's rename and the flush that follows
it can therefore leave a partition that raises `IndexLoadError`.

**A temp file left by a crash** is removed by the partition's next load or
save. A partition dropped before then leaves the temp file behind, as a crash
can leave a dropped partition's index file
([#1845](https://github.com/MemMachine/MemMachine/issues/1845)).

## Alternatives considered

### Atomic publication without the flush after the rename

Without the fourth step a save is atomic, and a power failure before the file
system writes the rename reverts `path` after the trim has committed, on a
device that completes its flushes. Records drop out of search, and a partition
whose first publication reverts cannot be opened. One flush per save prevents
both.

### Trimming one save behind

The store could keep the latest save's operations in the log until the next
save, so that replay recovers a reverted publication. The store cannot tell
which save a loaded index holds, so a reverted publication that is followed by
a second failure after the next save still loses records without a sign.
Telling the saves apart needs numbered index files or a marker written into
the index. With publication durable, the case this covers arises only on a
device that loses flushed writes.

### Numbered index files named by SQLite

Each save would write a new numbered file directly, flush it, and record the
number in SQLite in the transaction that trims the log one save behind. The
previous file would stay until the next save. This needs no rename, recovers
a single lost or unreadable save from the previous file and the log, and
raises an error on a further loss instead of losing records without a sign.

Its costs are a second index file per partition, and a whole-index write on
every save for an engine that saves incrementally into one file. Its
advantage over a flushed rename appears only on a device that loses a flushed
write while keeping a later one, where SQLite itself can be corrupted. The
records table is the authority on what exists, so protecting the index
against a failure that can corrupt the records table protects little.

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
generation whose complement matches. It needs no rename after the slots
exist. It costs twice the index on disk and a whole-index write on every save
for an engine that saves incrementally, and creating the slot files is itself
a directory change. The flushed rename gives the same guarantee without
those costs.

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

The store could have wrapped each engine's `save` in the temp file and rename
itself. Engines differ in where they write and in how many files they write,
so each engine publishes its own index and shares the helper where it fits.
