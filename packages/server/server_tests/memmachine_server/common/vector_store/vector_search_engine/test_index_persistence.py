"""Tests for atomic, durable index file publication."""

import os
import sys
from pathlib import Path

import pytest

from memmachine_server.common.vector_store.vector_search_engine import (
    index_persistence,
)
from memmachine_server.common.vector_store.vector_search_engine.index_persistence import (
    create_index_directory,
    flush_index_file,
    index_file_replacement,
    remove_stale_index_temp_file,
)


class TestIndexFileReplacement:
    def test_swaps_temp_into_place_on_success(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_text("OLD")

        with index_file_replacement(index_file_path) as index_temp_file_path:
            index_temp_file_path.write_text("NEW")
            assert index_file_path.read_text() == "OLD"

        assert index_file_path.read_text() == "NEW"
        assert not (tmp_path / "index.idx.tmp").exists()

    def test_creates_target_when_missing(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"

        with index_file_replacement(index_file_path) as index_temp_file_path:
            index_temp_file_path.write_text("NEW")

        assert index_file_path.read_text() == "NEW"

    def test_preserves_existing_index_on_failure(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_text("GOOD")

        def write_then_fail() -> None:
            with index_file_replacement(index_file_path) as index_temp_file_path:
                index_temp_file_path.write_text("PARTIAL")
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            write_then_fail()

        assert index_file_path.read_text() == "GOOD"
        assert not (tmp_path / "index.idx.tmp").exists()

    def test_does_not_create_target_on_failure(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"

        def write_then_fail() -> None:
            with index_file_replacement(index_file_path) as index_temp_file_path:
                index_temp_file_path.write_text("PARTIAL")
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            write_then_fail()

        assert not index_file_path.exists()
        assert not (tmp_path / "index.idx.tmp").exists()

    def test_clears_stale_temp_before_writing(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"
        # A temp file left by an interrupted publication.
        (tmp_path / "index.idx.tmp").write_text("STALE")

        with index_file_replacement(index_file_path) as index_temp_file_path:
            assert index_temp_file_path.read_text() == ""
            index_temp_file_path.write_text("NEW")

        assert index_file_path.read_text() == "NEW"


class TestRemoveStaleIndexTempFile:
    def test_removes_leftover_temp(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"
        stale_index_temp_file_path = tmp_path / "index.idx.tmp"
        stale_index_temp_file_path.write_text("STALE")

        remove_stale_index_temp_file(index_file_path)

        assert not stale_index_temp_file_path.exists()

    def test_no_temp_is_noop(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"
        # Returns without raising when no temp file exists.
        remove_stale_index_temp_file(index_file_path)

    def test_leaves_index_file_untouched(self, tmp_path: Path):
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_text("GOOD")

        remove_stale_index_temp_file(index_file_path)

        assert index_file_path.read_text() == "GOOD"


class TestFlushFailsTheSave:
    def test_failed_fsync_leaves_the_previous_index(self, tmp_path: Path, monkeypatch):
        """A failed flush of the temp file raises and leaves the previous index."""
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_bytes(b"old")

        def failing_fsync(fd: int) -> None:
            raise OSError(5, "Input/output error")

        # Every flush in the module, on every platform, calls `_fsync`.
        monkeypatch.setattr(index_persistence, "_fsync", failing_fsync)

        with (
            pytest.raises(OSError, match="Input/output error"),
            index_file_replacement(index_file_path) as index_temp_file_path,
        ):
            index_temp_file_path.write_bytes(b"new")

        assert index_file_path.read_bytes() == b"old"
        assert not Path(f"{index_file_path}.tmp").exists()


class TestRenameIsFlushed:
    def test_the_rename_is_flushed_after_it_is_issued(
        self, tmp_path: Path, monkeypatch
    ):
        """One flush runs before the rename and one after it.

        The flush after the rename is of the renamed file on Windows and of its
        directory on other platforms.
        """
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_bytes(b"old")
        flushed: list[tuple[tuple[int, int], bytes]] = []
        real_fsync = index_persistence._fsync

        def recording_fsync(fd: int) -> None:
            flushed_status = os.fstat(fd)
            flushed.append(
                (
                    (flushed_status.st_dev, flushed_status.st_ino),
                    index_file_path.read_bytes(),
                )
            )
            real_fsync(fd)

        monkeypatch.setattr(index_persistence, "_fsync", recording_fsync)

        with index_file_replacement(index_file_path) as index_temp_file_path:
            index_temp_file_path.write_bytes(b"new")

        flushed_after_rename = index_file_path if sys.platform == "win32" else tmp_path
        assert [content for _, content in flushed] == [b"old", b"new"]
        assert flushed[-1][0] == (
            flushed_after_rename.stat().st_dev,
            flushed_after_rename.stat().st_ino,
        )

    def test_a_failed_flush_of_the_rename_fails_the_save(
        self, tmp_path: Path, monkeypatch
    ):
        """A failed flush of the rename raises, with the new index in place."""
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_bytes(b"old")
        real_fsync = index_persistence._fsync

        def fsync_failing_once_renamed(fd: int) -> None:
            if index_file_path.read_bytes() == b"new":
                raise OSError(5, "Input/output error")
            real_fsync(fd)

        monkeypatch.setattr(index_persistence, "_fsync", fsync_failing_once_renamed)

        with (
            pytest.raises(OSError, match="Input/output error"),
            index_file_replacement(index_file_path) as index_temp_file_path,
        ):
            index_temp_file_path.write_bytes(b"new")

        assert index_file_path.read_bytes() == b"new"
        assert not Path(f"{index_file_path}.tmp").exists()


class TestCreateIndexDirectory:
    def test_creates_the_directory_and_its_missing_parents(self, tmp_path: Path):
        index_directory = tmp_path / "outer" / "inner"

        create_index_directory(index_directory)
        # A second call on the existing directory returns.
        create_index_directory(index_directory)

        assert index_directory.is_dir()

    @pytest.mark.skipif(
        sys.platform == "win32", reason="`os.open` cannot open a directory on Windows"
    )
    def test_flushes_each_new_directory_and_the_one_that_holds_them(
        self, tmp_path: Path, monkeypatch
    ):
        """The existing directory that holds the topmost new one is flushed too, since it holds that directory's entry."""
        flushed: list[tuple[int, int]] = []
        real_fsync = index_persistence._fsync

        def recording_fsync(fd: int) -> None:
            flushed_status = os.fstat(fd)
            flushed.append((flushed_status.st_dev, flushed_status.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(index_persistence, "_fsync", recording_fsync)

        create_index_directory(tmp_path / "outer" / "inner")

        assert flushed == [
            (directory_path.stat().st_dev, directory_path.stat().st_ino)
            for directory_path in (
                tmp_path / "outer" / "inner",
                tmp_path / "outer",
                tmp_path,
            )
        ]

    def test_raises_the_error_of_mkdir_when_no_parent_exists(
        self, tmp_path: Path, monkeypatch
    ):
        """A path on a Windows drive that does not exist has no existing parent."""

        def failing_mkdir(self: Path, **_options: bool) -> None:
            raise FileNotFoundError(2, "No such file or directory", str(self))

        monkeypatch.setattr(Path, "exists", lambda self: False)
        monkeypatch.setattr(Path, "mkdir", failing_mkdir)

        with pytest.raises(FileNotFoundError):
            create_index_directory(tmp_path / "indexes")


class TestFlushIndexFile:
    def test_flushes_the_file_and_then_its_name(self, tmp_path: Path, monkeypatch):
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_bytes(b"index")
        flushed: list[tuple[int, int]] = []
        real_fsync = index_persistence._fsync

        def recording_fsync(fd: int) -> None:
            flushed_status = os.fstat(fd)
            flushed.append((flushed_status.st_dev, flushed_status.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(index_persistence, "_fsync", recording_fsync)

        flush_index_file(index_file_path)

        # The name is written by a flush of the directory, or on Windows by
        # the flush of the file.
        flushed_paths = (
            [index_file_path]
            if sys.platform == "win32"
            else [index_file_path, tmp_path]
        )
        assert flushed == [
            (flushed_path.stat().st_dev, flushed_path.stat().st_ino)
            for flushed_path in flushed_paths
        ]


class TestFlushGuards:
    def test_a_writer_that_replaces_the_file_fails_the_save(self, tmp_path: Path):
        """If the body renames another file over the temp file, the index file keeps its previous content.

        `index_file_replacement` holds a descriptor on the temp file while the
        body runs. After the body's rename, that descriptor refers to the
        replaced file, which has no name, so the block raises `RuntimeError`.
        On Windows that descriptor makes the body's rename raise
        `PermissionError`.
        """
        index_file_path = tmp_path / "index.idx"
        index_file_path.write_bytes(b"old")

        def replace_the_temp_file_instead_of_writing_it(
            index_temp_file_path: Path,
        ) -> None:
            file_built_elsewhere = tmp_path / "elsewhere"
            file_built_elsewhere.write_bytes(b"new")
            file_built_elsewhere.replace(index_temp_file_path)

        with (
            pytest.raises(
                (RuntimeError, PermissionError),
                match=r"replaced while it was being written|\[WinError 5\]",
            ),
            index_file_replacement(index_file_path) as index_temp_file_path,
        ):
            replace_the_temp_file_instead_of_writing_it(index_temp_file_path)

        assert index_file_path.read_bytes() == b"old"
        assert not Path(f"{index_file_path}.tmp").exists()
