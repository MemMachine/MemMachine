# Vector index publication

A vector search engine holds its index in memory and persists it with
`save(path)`. A save publishes the index: it makes the index the file at
`path`, which a later load reads.

The engine-backed SQLite vector store divides its records into partitions.
Each partition has an index of its own and a SQLite table for its records, the
records table, which has no vector column. The index holds each record's
vector under a key, the record's row id. The store also records each `upsert`
and `delete` in a pending operations log in the same SQLite database, an
`upsert` with its vector. The log keeps the latest operation on each record
until a saved index holds it. The store trims the log once a save returns: it
deletes the operations the saved index holds.

## Problem

An engine that writes its index straight to `path` leaves a truncated file if
the process dies partway through. Once a partition's index has been saved, the
store requires the file: loading a missing or truncated index raises
`IndexLoadError`. If such a partition has operations in the log, `startup`
loads its index, raises the error, and the store does not start. Starting from
an empty index instead would silently lose every vector trimmed from the log.
After that first save, an interrupted save would therefore leave a partition
whose index cannot be loaded.

The trim is safe if every later load is certain to read the saved index,
including after a process crash or a power failure.

## Requirements

- **No vector is lost.** A saved index has to survive a process crash and a
  power failure. Otherwise a power failure could drop records from search
  without a sign or, right after a partition's first save, leave a partition
  that cannot be opened, which matters more. This is required on a storage
  device that completes the flushes it reports. On any other, SQLite can lose
  records too.
- **An engine can save incrementally.** With a whole index written on every
  save, the total written grows with the square of the index, and each save
  can be slow on media such as SD cards. The design does not force that on an
  engine whose library can update its file in place.

FAT32 and exFAT are not required. They are mainly the formats of removable
drives, where writing a whole index can be slow. With SQLite in `PERSIST`
mode, some ways to save lost nothing on them in the tests. One is [numbered
index files](#numbered-index-files-recorded-in-sqlite), which write the whole
index on every save, and incremental saves were worth more than these formats.
In a variant of it that keeps incremental saves, turbovec, a vector search
library that can update its index file in place, saves into spare room at the
end of its file, and only a full write gets a new number. It depends on
turbovec's internals and was not tested on Windows. A removable drive can be
formatted with a file system the contract covers.

## Save contract

`VectorSearchEngine.save` publishes atomically and durably:

- **Atomically.** A save that raises, or that a process crash or a power
  failure interrupts, leaves `path` holding the new index or what it held
  before, never a mixture of the two.
- **Durably.** Once a save returns, a later `load` of `path` reads the new
  index, including after a power failure.

Both assume a storage device that completes the flushes it reports, and a file
system that renames atomically and writes a rename when the rename is flushed.
NTFS, APFS, HFS+, ext4, XFS, and btrfs met both file system conditions in the
[simulated power loss](#simulated-power-loss). [FAT32 and
exFAT](#fat32-and-exfat) do not meet the condition on the file system.
[Effects of crashes and power
failures](#effects-of-crashes-and-power-failures) says what can be lost on
them, and on a device that loses a flushed write while keeping a later one.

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
at `path` and the save fails, so the store trims nothing.

A temp file that an interrupted save left behind is removed by the partition's
next save or by its drop. A save in progress writes its temp file at the same
path, so removing the file can make that save fail. A drop can remove it,
because the partition is dropped, so a failed save of it loses nothing. The
drop has to remove it, because the file can be as large as the index, it holds
vectors of a partition that was deleted, and no later partition uses the path.

The previous index stays at `path` until the rename, so a save needs free
space for a second copy of the index.

Neither library reports every failed write. hnswlib checks none of its writes,
and USearch checks each write but not the close that writes the bytes still
buffered, so on a full disk either library can return without an error after
writing part of the file. Each of the two engines compares the temp file's
size with the size its library computes for the index, and fails the save when
they differ.

### The flush before the rename

The flush comes before the rename because otherwise the rename can reach the
disk before the data, and a power failure then leaves `path` naming a file
whose data never arrived. With the data flushed first, an atomic rename
leaves `path` naming complete data.

A [simulated power loss](#simulated-power-loss) showed the failure. On
Windows, a temp file was renamed over an index without this flush, and an
unrelated file on the volume was then rewritten and flushed. On NTFS the index
read back as a file of the right length holding only zeros, in every trial. On
Linux, the same sequence left an empty index file on XFS, while ext4 held the
new index and btrfs the old one.

With the temp file flushed before the rename, the sequence left the new index
on NTFS in every trial.

The flush goes through a descriptor opened before the engine writes. Linux
reports a writeback error to every descriptor that was open when the error was
recorded, and to a descriptor opened later if the error has not been reported
yet and the kernel still holds the file's state in memory. A flush through a
descriptor opened after the engine closed its own descriptor can therefore
report success although the kernel recorded a failed write of the index.
Holding the descriptor requires the engine to write the temp file in place,
because on Linux and macOS, an engine that built another file and renamed it
over the temp file would leave the descriptor on an orphaned file. Before it
flushes, the helper fails the save if the descriptor and the temp path name
different files. Windows refuses that rename while the descriptor is open,
which also fails the save.

On macOS, `fsync` returns once the data reaches the storage device, which may
hold it in a volatile cache and write later data first. The helper calls
`fcntl` with `F_FULLFSYNC`, which asks the device to empty that cache, and
fails the save if the call fails. SQLite falls back to `fsync` when
`F_FULLFSYNC` fails. The helper does not fall back, because after `fsync`
alone the device can still write the rename before the data, which the flush
exists to prevent.

### The flush after the rename

On Linux and macOS, a rename changes the directory that holds the name. Linux
documents that flushing a file does not ensure its directory entry has reached
the disk, and that the directory must be flushed for that. On Linux and macOS
the helper therefore flushes the parent directory, with `fsync` on Linux and
`F_FULLFSYNC` on macOS, and with the same rule as for the temp file: any error
fails the save. In the simulated power loss, a rename with no flush after it
was lost every time on ext4, XFS, and btrfs on Linux, and on APFS and HFS+ on
macOS. With the flush, all five held the new index every time once the save
had returned.

On Windows the helper flushes the renamed file. Python's `os.open` cannot open
a directory there, and Microsoft's documentation does not settle which call
makes a rename durable. `FlushFileBuffers` promises to write the buffered
information of a file, without saying whether that includes its name.
`MoveFileEx` says that with `MOVEFILE_WRITE_THROUGH` it does not return until
the file is moved on the disk, and it states a flush guarantee for a move
performed as a copy and delete, which is how it moves a file to another
volume. A save renames within one volume. The flush of the renamed file was
therefore compared with the other calls in the simulated power loss. The temp
file was flushed before every rename in this table, and every trial of a
sequence in it gave the same outcome:

| Sequence before the power loss | NTFS |
|---|---|
| Rename, nothing after | old index |
| Rename, then flush the renamed file | new index |
| Rename, then flush the directory | new index |
| Rename with `MOVEFILE_WRITE_THROUGH` | new index |
| New file written, not flushed | missing |
| New file written through one descriptor, flushed through another | complete |

The first two rows were also run with a rename to a name that did not exist:
with nothing after the rename the name was absent, and with the renamed file
flushed it held the new index. The last row matters because the helper's
descriptor on the temp file is not the one the engine writes through.

The test flushed the directory, which was not the volume's root, through a
handle opened with the Windows API. The helper flushes the renamed file, as
PostgreSQL does on Windows. On FAT32 and exFAT on Windows, the flush of the
directory did not write the rename.

### An engine whose library writes its own file

The turbovec engine saves through turbovec's `sync`. Most saves write what
changed into the index file in place. The others write the whole index to a
temp file and rename it over `path`: the first save to a path, for example, or
one after more than 1,024 vectors in saved blocks changed. The helper does not
fit, because it would make every save write the whole index.

**Durability.** After every `sync` the engine flushes the file at `path` and,
on Linux and macOS, its directory. turbovec 1.1.2 does not make every rename
durable: on Windows it flushes nothing after the rename, and elsewhere it only
warns when the flush of the directory fails. On Windows, the flush of the
renamed file writes the rename, as it does for the helper. In the [simulated
power loss](#simulated-power-loss) on Windows, an existing file rewritten in
place through one descriptor and flushed through another held the new content
in every trial on NTFS, and held the old content in every trial without the
flush.

The engine relies on turbovec to report a failed write, because the engine's
own descriptor is opened after the write (see [The flush before the
rename](#the-flush-before-the-rename)). turbovec 1.1.2 flushes the file
through the descriptor it wrote with, before any rename, and raises if that
fails.

**Atomicity.** This comes from turbovec, because an in-place save is committed
inside the file, in turbovec's format. The file has two headers, and a save
overwrites the older one. A header holds a checksum of itself and one of the
blocks that its save wrote. A load takes the newest header for which both
match, so it ignores a save whose header reached the disk without its blocks.

## Simulated power loss

The tests ran sequences of file operations on a virtual disk and then looked
at what a power failure would have left on it ([the scripts and their
workflow](https://github.com/MemMachine/MemMachine/pull/1460#issuecomment-7717704726)).

- **Windows** Server 2022 (build 20348) and 2025 (build 26100), on NTFS. The
  sequences ran one after another on one file system. Each sequence stopped at
  its end or at a chosen step, and every block of the disk was then copied
  through the raw disk device, which sits below the file system and its cache,
  so the copy held what the file system had written to the disk, not what it
  still cached. Each copy was later attached as a disk of its own.
- **macOS** 26.5 and 26.7, on APFS and HFS+. The method was the same, with a
  clone of the disk image as the copy.
- **Linux** 6.12, on ext4, XFS, and btrfs. The virtual disk recorded every
  write and every flush. It was then rebuilt and mounted as a power failure
  could leave it: after each flush with the writes before it, after each write
  with every write so far, and at random points with the flushed writes and a
  random part of the later ones.

In the Windows runs behind the table under [The flush after the
rename](#the-flush-after-the-rename), the sequences that end without a flush
or a write-through lost their change in every trial. On macOS, a rename with
no flush after it was lost in every trial on APFS and HFS+. A write issued
while a copy runs can be in the copy, so a copy can hold a change that a power
failure at the end of the sequence would lose. On Windows and macOS no copy
was taken while a step ran, so the tests there saw fewer states of the disk
than on Linux. No test shows that a physical drive completes a flush.

The helper was also run between SQLite commits in the store's order: a commit,
the publication, and the commit that trims the log. A script stood in for the
store: its index was a file of fixed bytes, and a flag in its database stood
for the operation in the log. The table gives what each copy held, with
SQLite's default journal mode:

| File system | Index once the save returned | SQLite database |
|---|---|---|
| ext4, XFS, and btrfs on Linux | new index | opened at every point |
| NTFS on Windows | new index | opened in every trial |
| APFS and HFS+ on macOS | new index | did not open in any copy taken right after a commit |

Where the database did not open, the index was not examined. The sequence
ended with one more commit, so that the trim would reach the disk. Wherever
the database opened with the trim on the disk, the index was the new one. The
failures on APFS and HFS+ come from SQLite's defaults, a rollback journal and,
on macOS, a plain `fsync`. SQLite's `fullfsync` setting, which the store does
not turn on, makes it flush with `F_FULLFSYNC`, as the helper does. With it
on, the database opened in every trial, and every copy taken after the last
commit had the trim on the disk and held the new index
([#2066](https://github.com/MemMachine/MemMachine/issues/2066)).

### FAT32 and exFAT

These formats are [not required](#requirements), and the publication steps are
not safe on them. In the simulated power loss, neither format met both of the
file system conditions:

- **The rename is not atomic on Windows.** The temp file was flushed and
  renamed over the index, and another file was flushed before the flush of
  the renamed file. On FAT32 the index was then unreadable in every trial in
  which the database opened. On exFAT, with SQLite in `WAL` mode, the index
  held only zeros in more than half of the trials and was the old index in the
  others.
- **On FAT32 on Linux, the index was unreadable or empty after the flush of
  the directory.** The flush reported success. Repairing the file system left
  the index file empty.

The store's sequence, with SQLite's default journal mode, gave these results:

| File system | Index once the save returned | SQLite database |
|---|---|---|
| FAT32 on Linux | unreadable, also where the trim was on the disk | did not open at many points |
| FAT32 on Windows | unreadable, new index after the trim committed | did not open in many trials |
| exFAT on Linux | new index | had lost its tables at one point |
| exFAT on Windows | new index | did not open in a few trials |

## Save, trim, and directory creation

The store keeps one row per partition in a partitions table. The store saves
first, so that an operation leaves the log only once a durable index holds it.
Then, in one transaction, it marks the partition's index saved in that row and
deletes from the log the operations the saved index holds. The mark says that
the index file is required. Without it, a file lost after the trim would look
like one never written, and the partition would start empty without a sign.
Dropping a partition deletes its row. If that row is gone, the partition was
dropped before this transaction, and the store removes the file the save
published.

`prepare`, the store's setup step, runs before a server starts and creates the
index directory. A directory's entry is held by its parent, so on Linux and
macOS `prepare` flushes each directory it creates and the existing directory
that holds the topmost of them. Without that, a power failure before the file
system writes the directories' creation could remove them together with the
indexes saved into them. On Windows `prepare` flushes no directory, because
flushing a file also wrote the new directories that hold it: in the simulated
power loss above, a new file written and flushed inside two new nested
directories was complete in every trial, and the file was missing in every
trial without the flush.

## Effects of crashes and power failures

**A process crash loses no `upsert` or `delete` that returned.** Each one
commits to SQLite before it returns. `startup` replays the log: it applies the
log's operations to the index. The kernel writes back a rename the process
issued before it died.

**A power failure loses no vector of a record SQLite kept, on a device that
completes the flushes it reports and a file system that renames atomically and
writes a rename when the rename is flushed.** The index is flushed before
`save` returns, and the trim is issued after that, so the vector of every
record is in the saved index or in the log. After a power failure SQLite can
roll back the transaction it committed last. The store uses SQLite's default
journal mode, in which a commit deletes the rollback journal. On Linux and
macOS, SQLite flushes the directory after that deletion if `synchronous` is
`EXTRA`, which the store does not set. The rollback of a trim is harmless. If
the rolled-back transaction is the one that trims the
log, the log still holds the operations the saved index holds, and replay
applies them again with the same result. If that save was the partition's
first, the partition is not marked saved, so it starts from an empty index and
replays the log.

**A device that loses a flushed write while keeping a later one can revert a
publication after its trim, or publish an incomplete index.**

- A partition whose index reverts to an earlier one keeps all its records, but
  search cannot find the records whose operations the trim removed until they
  are upserted again. The records table is the authority on what exists, and
  every match resolves through it, so the cost is recall: fewer results, never
  a wrong or stale one.
- A partition whose first publication reverts has no index file while it is
  marked saved, so loading its index raises `IndexLoadError`.
- A publication whose rename the device kept, while it lost index data flushed
  before the rename, leaves an incomplete index at `path`. Loading it raises
  `IndexLoadError` if the file is empty, cut short, or all zeros; hnswlib,
  USearch, and turbovec can each load a file with zeros in the middle without
  an error. The vectors trimmed from the log are stored nowhere else.

Nothing detects an index that reverted to an earlier one. SQLite has the same
exposure: its documentation lists, as a cause of database corruption, a drive
that keeps content written after a sync while losing content written before
it.

**On FAT32 and exFAT, which the contract does not cover, a power failure can
lose a partition's whole index.** [FAT32 and exFAT](#fat32-and-exfat) gives
the test results. If the partition was already marked saved, loading an index
that is unreadable, empty, or all zeros raises `IndexLoadError`, so the
partition cannot be opened. On FAT32 on Linux, hnswlib and USearch each raised
an error for an unreadable index. The vectors trimmed from the log are stored
nowhere else.

## Alternatives considered

### Atomic publication without the flush after the rename

Without the flush after the rename a save is still atomic, but nothing
promises that the rename reaches the disk before the trim commits. In the
tests, the flush of another file after the rename wrote it on every file system
the contract covers. The flush after the rename makes it certain on those file
systems, for one more flush per save.

### Delayed trimming

The store could delete a save's operations from the log at the following save
instead, so that replay recovers a publication that reverted. That covers one
lost publication and no more, because if two in a row reverted, the index
would be two saves old while the log covered one, and search would omit
records without a sign. On a device that completes the flushes it reports and
a file system the contract covers, a flush after the rename loses none, for
one flush per save, and without a second save's operations in the log.

### Numbered index files recorded in SQLite

Each save would write a new numbered file directly, flush it, and record the
number in SQLite in the transaction that trims the log, one save late as under
delayed trimming. The previous file would stay until the next save. This would
need no rename, would recover a single lost or unreadable save from the
previous file and the log, and would raise an error on a further loss instead
of letting search omit records without a sign.

Its costs would be a second index file per partition, a schema change, and a
whole-index write on every save. hnswlib and USearch write the whole index on
every save already; an engine that saves incrementally into one file could no
longer do so.

On a device that completes its flushes and a file system the contract covers,
this and the flushed rename both lose nothing. Numbered files would then help
only on a device that loses a flushed write while keeping a later one, and
SQLite itself can be corrupted there.
Protecting the index against a failure that can corrupt the records table
protects little.

Numbered files would also cover FAT32 and exFAT, which are [not
required](#requirements): with SQLite in `PERSIST` mode, the simulated power
loss on Linux and Windows lost nothing on either.

### A commit point inside a file

SQLite's commit point is a change to a journal or log file that it owns. In
its default journal mode it deletes its rollback journal; in `TRUNCATE` mode
it truncates the journal, in `PERSIST` mode it overwrites the journal's header
with zeros, and in `WAL` mode it appends frames to a write-ahead log. Each
is a change to a file whose format the writer owns. An index file's format
belongs to the engine's library, so only the library can make a commit point
part of that format.

The store could have a commit point of its own with two index files, called
slots here, plus a generation record in a third file created in advance. A
save would write the inactive slot and flush it, then write the slot's
generation and its bitwise complement into the record and flush that. A load
would take the highest generation whose complement matches. This would need no
rename after the slots exist. But turbovec can save incrementally only into
the file it last saved or loaded, so every save would write a whole index.

### Vectors in the records table

Keeping every vector in SQLite would make the index a cache that the store
rebuilds after an unclean shutdown, and the log would need no trimming. It
would cost a second copy of every vector, at full precision, and a rebuild
after every unclean shutdown, which is slow for a graph index.
