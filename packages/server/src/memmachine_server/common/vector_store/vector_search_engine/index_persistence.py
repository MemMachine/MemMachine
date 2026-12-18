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


@contextlib.contextmanager
def index_file_replacement(index_file_path: Path) -> Iterator[Path]:
    """
    A temp file that replaces the index file at `index_file_path` when the block exits.

    Yields the path of a sibling temp file for the caller to write the index
    to. On normal exit the temp file is flushed, atomically renamed onto
    `index_file_path`, and the rename is flushed. A reader sees either the old
    index or the new one, never a partial write, and after the exit the new
    index stays at `index_file_path` through a power failure. If the body raises,
    the temp file is removed and the exception propagates, leaving any
    existing index at `index_file_path` intact.

    The body must write the yielded path **in place** -- opening it, or
    truncating and rewriting it, is fine; replacing it is not. A descriptor on
    the temp file is held open across the body so that the flush reports errors
    from the body's own write, and a body that builds a different file and
    renames it over the yielded path leaves that descriptor on an orphaned
    inode. That is checked rather than trusted: it raises
    `RuntimeError` and publishes nothing, so a caller that breaks the rule
    finds out at its first save rather than at a power cut.

    Args:
        index_file_path (Path):
            The final index file path to swap the written index into.

    Yields:
        Path:
            The path of the temp file to write the index to, in place.

    Raises:
        RuntimeError:
            If the yielded path was replaced rather than written in place. Any
            existing index at `index_file_path` is left as it was.
        OSError:
            If the index bytes could not be flushed to disk, in which case any
            existing index at `index_file_path` is left as it was. Also if the
            rename could not be flushed, in which case `index_file_path` holds the
            new index and a power failure may revert it.
    """
    index_temp_file_path = _index_temp_file_path(index_file_path)
    # Clear any temp file left by a previously interrupted save before reusing
    # its path.
    index_temp_file_path.unlink(missing_ok=True)
    # Opened before the caller writes and held across that write. Linux reports
    # a writeback error to every descriptor that was open when it was recorded,
    # and to one opened later only if no other descriptor has reported it and
    # the file stayed in memory in between. A flush through this descriptor
    # therefore reports every error of the caller's write.
    temp_fd = os.open(index_temp_file_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            yield index_temp_file_path
            if not os.path.samestat(os.fstat(temp_fd), index_temp_file_path.stat()):
                raise RuntimeError(
                    f"{index_temp_file_path} was replaced while it was being written, "
                    f"so the descriptor held across the write no longer refers "
                    f"to it"
                )
            # Flushed before the rename, so the new name never appears over
            # incomplete bytes.
            _fsync(temp_fd)
        finally:
            os.close(temp_fd)
        index_temp_file_path.replace(index_file_path)
        # A rename changes the directory that holds the name. Windows cannot
        # open a directory through `os.open`, and flushing the renamed file
        # writes the rename there.
        _flush_path(
            index_file_path if sys.platform == "win32" else index_file_path.parent
        )
    except BaseException:
        index_temp_file_path.unlink(missing_ok=True)
        raise


def remove_stale_index_temp_file(index_file_path: Path) -> None:
    """
    Remove a temp file left behind by a previously interrupted save.

    Call this on load/startup so a save that crashed before the atomic swap
    does not leak a temp file across restarts. A missing temp file is a no-op.

    Args:
        index_file_path (Path):
            The index file path whose sibling temp file should be cleared.
    """
    _index_temp_file_path(index_file_path).unlink(missing_ok=True)


# Deterministic suffix so a crash leaves at most one stale temp file per index
# file. The next save overwrites it and load clears it, rather than
# accumulating uniquely named leftovers.
_INDEX_TEMP_FILE_NAME_SUFFIX = ".tmp"


def _index_temp_file_path(index_file_path: Path) -> Path:
    """Return the path of the temp file for an index published at `index_file_path`."""
    return index_file_path.with_name(
        f"{index_file_path.name}{_INDEX_TEMP_FILE_NAME_SUFFIX}"
    )


def create_index_directory(path: Path) -> None:
    """
    Create the directory at `path` and its missing parents, and flush their creation.

    An index published into a directory survives a power failure only if the
    directory does. A directory's entry is held by its parent, so each
    directory this creates is flushed along with the existing directory that
    the topmost of them is created in. A directory that already exists is
    left as it is.

    Args:
        path (Path):
            The path of the directory that index files are published into.
    """
    nearest_existing_directory_path = next(
        directory_path
        for directory_path in (path, *path.parents)
        if directory_path.exists()
    )
    path.mkdir(parents=True, exist_ok=True)
    created_directory_paths = [
        directory_path
        for directory_path in (path, *path.parents)
        if directory_path != nearest_existing_directory_path
        and directory_path.is_relative_to(nearest_existing_directory_path)
    ]
    # Windows cannot open a directory through `os.open`. The flush of a file
    # published into a directory writes the directory's creation there.
    if sys.platform == "win32" or not created_directory_paths:
        return
    for directory_path in (*created_directory_paths, nearest_existing_directory_path):
        _flush_path(directory_path)


def flush_index_file(path: Path) -> None:
    """
    Flush the index file at `path` and the name it holds.

    For an engine whose library writes or renames the file at `path` itself.
    Once this returns, the index at `path` stays there through a power
    failure. That comes from this call, so it holds for a library that
    flushes nothing itself.

    Args:
        path (Path):
            The index file path the library wrote the index to.

    Raises:
        OSError:
            If the file or its name could not be flushed.
    """
    _flush_path(path)
    # A directory holds the file's name, except on Windows, where the flush
    # above writes the name as well.
    if sys.platform != "win32":
        _flush_path(path.parent)


def _flush_path(path: Path) -> None:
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
