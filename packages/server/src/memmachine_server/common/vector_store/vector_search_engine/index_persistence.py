"""
Atomic, durable publication of an index file, shared by vector search engines.

An index is written to a sibling temp file, flushed, and renamed over its
path, and the rename is then flushed. The first flush completes before the
rename is issued, so a crash leaves the previous index or the new one at the
path, never the new name over incomplete bytes. The second flush completes
before the save returns, so the new index stays at the path through a power
failure.
"""

import contextlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path

# Deterministic suffix so a crash leaves at most one stale temp per index file.
# The next save overwrites it and load clears it, rather than accumulating
# uniquely named leftovers.
_TEMP_SUFFIX = ".tmp"


def _temp_path(path: str) -> str:
    """Return the sibling temp path used while writing the index at `path`."""
    return f"{path}{_TEMP_SUFFIX}"


def clear_stale_index_temp(path: str) -> None:
    """
    Remove a temp file left behind by a previously interrupted save.

    Call this on load/startup so a save that crashed before the atomic swap
    does not leak a temp file across restarts. A missing temp file is a no-op.

    Args:
        path (str):
            The index file path whose sibling temp file should be cleared.
    """
    Path(_temp_path(path)).unlink(missing_ok=True)


@contextlib.contextmanager
def atomic_index_write(path: str) -> Iterator[str]:
    """
    Write an index to a temp file, then atomically and durably swap it into `path`.

    Yields a sibling temp path for the caller to write the index to. On normal
    exit the temp file is flushed, atomically renamed onto `path`, and the
    rename is flushed. A reader sees either the old index or the new one,
    never a partial write, and after the exit the new index stays at `path`
    through a power failure. If the body raises, the temp file is removed and
    the exception propagates, leaving any existing index at `path` intact.

    The body must write the yielded path **in place** -- opening it, or
    truncating and rewriting it, is fine; replacing it is not. A descriptor on
    the temp file is held open across the body so that the flush reports errors
    from the body's own write, and a body that builds a different file and
    renames it over the yielded path leaves that descriptor on an orphaned
    inode. That is checked rather than trusted: it raises
    `OSError` and publishes nothing, so a caller that breaks the rule finds out
    at its first save rather than at a power cut.

    Args:
        path (str):
            The final index file path to swap the written index into.

    Yields:
        str:
            The temp path to write the index to, in place.

    Raises:
        OSError:
            If the yielded path was replaced rather than written in place, or
            if the index bytes could not be flushed to disk. In both cases any
            existing index at `path` is left as it was. Also if the rename
            could not be flushed, in which case `path` holds the new index and
            a power failure may revert it.
    """
    temp = _temp_path(path)
    # Clear any temp left by a previously interrupted save before reusing it.
    Path(temp).unlink(missing_ok=True)
    # Opened before the caller writes and held across that write. Linux reports
    # a writeback error to every descriptor that was open when it was recorded,
    # and to one opened later only if no other descriptor has reported it and
    # the file stayed in memory in between. A flush through this descriptor
    # therefore reports every error of the caller's write.
    fd = os.open(temp, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            yield temp
            if not os.path.samestat(os.fstat(fd), Path(temp).stat()):
                raise OSError(
                    f"{temp} was replaced while it was being written, so the "
                    f"descriptor held across the write no longer refers to it"
                )
            # Flushed before the rename, so the new name never appears over
            # incomplete bytes.
            _fsync(fd)
        finally:
            os.close(fd)
        Path(temp).replace(path)
        # A rename changes the directory that holds the name. Windows cannot
        # open a directory through `os.open`, and flushing the renamed file
        # writes the rename there.
        _flush_path(path if sys.platform == "win32" else Path(path).parent)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def create_index_directory(directory: Path) -> None:
    """
    Create `directory` and its missing parents, and flush their creation.

    An index published into a directory survives a power failure only if the
    directory does. A directory's entry is held by its parent, so each
    directory this creates is flushed along with the existing directory that
    holds the topmost of them. A directory that already exists is left as it
    is.

    Args:
        directory (Path):
            The directory that index files are published into.
    """
    created: list[Path] = []
    holder = directory
    while not holder.exists():
        created.append(holder)
        holder = holder.parent
    directory.mkdir(parents=True, exist_ok=True)
    # Windows cannot open a directory through `os.open`. The flush of a file
    # published into a directory writes the directory's creation there.
    if sys.platform == "win32" or not created:
        return
    for path in (holder, *reversed(created)):
        _flush_path(path)


def _flush_path(path: str | Path) -> None:
    """Flush the file or directory at `path` to the storage device."""
    # A flush on Windows needs a descriptor with write access.
    fd = os.open(path, os.O_RDWR if sys.platform == "win32" else os.O_RDONLY)
    try:
        _fsync(fd)
    finally:
        os.close(fd)


def _fsync(fd: int) -> None:
    """
    Flush `fd` to the storage device.

    Darwin's `fsync` returns once the data reaches the drive, whose volatile
    cache can lose it to a power failure and can write a later rename before
    it, so this asks for `F_FULLFSYNC`, which empties the cache. Its failure
    fails the save, with no fallback to `fsync`: a filesystem that cannot
    flush to the device is not one to publish an index onto. Elsewhere
    `os.fsync` reaches the device.
    """
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        return

    os.fsync(fd)
