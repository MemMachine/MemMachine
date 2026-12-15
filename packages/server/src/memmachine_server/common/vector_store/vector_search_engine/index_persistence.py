"""Atomic, durable publication of an index file."""

import contextlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path


@contextlib.contextmanager
def index_file_replacement(index_file_path: Path) -> Iterator[Path]:
    """
    Yield a temp file path, and publish that file at `index_file_path`.

    The body must write the index into the yielded file in place. If the body
    finishes without raising, the file is flushed and renamed onto
    `index_file_path`, and the rename is flushed, so the new index stays there
    through a power failure. If the body raises, the temp file is removed and
    the exception propagates. A reader of `index_file_path` finds its previous
    content or the whole new index. One block at a time may be open per index
    file.

    Args:
        index_file_path (Path):
            The path of the index file.

    Yields:
        Path:
            The path of the temp file to write the index to.

    Raises:
        RuntimeError:
            If the body replaced the yielded file instead of writing it in
            place. `index_file_path` holds its previous content.
        OSError:
            If a file operation or a flush fails. If it failed after the
            rename, `index_file_path` holds the new index, and a power failure
            can restore its previous content. If it failed before or during
            the rename, `index_file_path` holds its previous content.
    """
    index_temp_file_path = _index_temp_file_path(index_file_path)
    # `os.open` below keeps an existing file's bytes, so a stale temp file is
    # removed first.
    index_temp_file_path.unlink(missing_ok=True)
    # Opened before the body writes: on Linux, a flush through a descriptor
    # opened after a writeback error was recorded can succeed without reporting
    # the error.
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
            # Flushed before the rename, so that an atomic rename leaves
            # `index_file_path` naming complete data.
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

    No `index_file_replacement` block may be open for `index_file_path`.

    Args:
        index_file_path (Path):
            The path of the index file.
    """
    _index_temp_file_path(index_file_path).unlink(missing_ok=True)


# A fixed suffix gives each index file one temp file path, so that
# `index_file_replacement` and `remove_stale_index_temp_file` find the temp file
# a crash left.
_INDEX_TEMP_FILE_NAME_SUFFIX = ".tmp"


def _index_temp_file_path(index_file_path: Path) -> Path:
    """Return the path of the temp file for an index published at `index_file_path`."""
    return index_file_path.with_name(
        f"{index_file_path.name}{_INDEX_TEMP_FILE_NAME_SUFFIX}"
    )


def create_index_directory(path: Path) -> None:
    """
    Create the directory at `path` and its missing parents, so that they survive a power failure.

    On Linux and macOS the creation is flushed before this returns. On Windows
    it is written when a file in the directory is flushed. If `path` exists,
    this returns without flushing.

    Args:
        path (Path):
            The path of the directory.

    Raises:
        OSError:
            If a directory cannot be created or flushed.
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
    # A directory's entry is held by its parent, so the existing directory that
    # holds the topmost new one is flushed too.
    for directory_path in (*created_directory_paths, nearest_existing_directory_path):
        _flush_path(directory_path)


def _flush_path(path: Path) -> None:
    """
    Flush the file at `path` to the storage device.

    On Linux and macOS, `path` may be a directory.
    """
    # A flush on Windows needs a descriptor with write access.
    fd = os.open(path, os.O_RDWR if sys.platform == "win32" else os.O_RDONLY)
    try:
        _fsync(fd)
    finally:
        os.close(fd)


def _fsync(fd: int) -> None:
    """
    Flush `fd` to the storage device.

    Raises:
        OSError:
            If the flush fails.
    """
    if sys.platform == "darwin":
        import fcntl

        # `fsync` on macOS can leave the data in the device's volatile cache,
        # which a power failure can lose or write out of order. `F_FULLFSYNC`
        # asks the device to empty that cache.
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        return

    os.fsync(fd)
