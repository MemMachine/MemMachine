"""Atomic, durable publication of an index file."""

import contextlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path


@contextlib.contextmanager
def index_file_replacement(index_file_path: Path) -> Iterator[Path]:
    """
    A temp file that replaces the index file at `index_file_path` when the block exits.

    On normal exit the temp file is flushed, atomically renamed onto
    `index_file_path`, and the rename is flushed. A reader sees either the old
    index or the whole new one, and after the exit the new index stays at
    `index_file_path` through a power failure. If the body raises, the temp
    file is removed and the exception propagates, leaving any existing index
    at `index_file_path` intact.

    The body must write the yielded path in place, by opening it or by
    truncating and rewriting it. A descriptor on the temp file is held open
    across the body so that the flush reports writeback errors from the body's
    own write. A body that renames another file over the yielded path leaves
    that descriptor on an orphaned file, so the block raises `RuntimeError`
    and publishes nothing. On Windows that rename is refused while the
    descriptor is open, so it raises `PermissionError` in the body.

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
    # Clear any temp file an interrupted publication left, before reusing its
    # path.
    index_temp_file_path.unlink(missing_ok=True)
    # Opened before the caller writes and held across that write. Linux reports
    # a writeback error to every descriptor that was open when the error was
    # recorded, and to one opened later only if no other descriptor has
    # reported the error and the kernel still holds the file's state in
    # memory. A flush through this descriptor therefore reports every writeback
    # error of the caller's write.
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
            # Flushed before the rename, so the new name appears only over
            # complete bytes.
            _fsync(temp_fd)
        finally:
            os.close(temp_fd)
        index_temp_file_path.replace(index_file_path)
        # A rename changes the directory that holds the name, so that
        # directory is flushed. On Windows, where `os.open` refuses a
        # directory, flushing the renamed file writes the rename.
        _flush_path(
            index_file_path if sys.platform == "win32" else index_file_path.parent
        )
    except BaseException:
        index_temp_file_path.unlink(missing_ok=True)
        raise


def remove_stale_index_temp_file(index_file_path: Path) -> None:
    """
    Remove the temp file an interrupted publication left beside `index_file_path`, if any.

    Args:
        index_file_path (Path):
            The index file path whose sibling temp file should be cleared.
    """
    _index_temp_file_path(index_file_path).unlink(missing_ok=True)


# A fixed suffix, so a crash leaves at most one stale temp file per index
# file, which the next publication or `remove_stale_index_temp_file` removes.
_INDEX_TEMP_FILE_NAME_SUFFIX = ".tmp"


def _index_temp_file_path(index_file_path: Path) -> Path:
    """Return the path of the temp file for an index published at `index_file_path`."""
    return index_file_path.with_name(
        f"{index_file_path.name}{_INDEX_TEMP_FILE_NAME_SUFFIX}"
    )


def create_index_directory(path: Path) -> None:
    """
    Create the directory at `path` and its missing parents, flushing their creation on Linux and macOS.

    An index published into a directory survives a power failure only if the
    directory's creation does. A directory's entry is held by its parent, so
    each directory this creates is flushed along with the existing directory
    that the topmost of them is created in. On Windows nothing is flushed,
    because flushing a file inside new directories writes their creation. A
    directory that already exists is left as it is.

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
    # On Windows, `os.open` refuses a directory, and flushing a file published
    # into a directory writes the directory's creation.
    if sys.platform == "win32" or not created_directory_paths:
        return
    for directory_path in (*created_directory_paths, nearest_existing_directory_path):
        _flush_path(directory_path)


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
    cache can lose it to a power failure and can write later data before it,
    so on Darwin this calls `fcntl` with `F_FULLFSYNC`, which asks the drive
    to empty that cache. Elsewhere it calls `os.fsync`.

    Raises:
        OSError:
            If the flush fails.
    """
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        return

    os.fsync(fd)
