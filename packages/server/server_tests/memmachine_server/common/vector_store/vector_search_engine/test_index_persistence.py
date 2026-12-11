"""Tests for the shared atomic index persistence helpers."""

import os
import sys
from pathlib import Path

import pytest

from memmachine_server.common.vector_store.vector_search_engine import (
    index_persistence,
)
from memmachine_server.common.vector_store.vector_search_engine.index_persistence import (
    atomic_index_write,
    clear_stale_index_temp,
    create_index_directory,
)


class TestAtomicIndexWrite:
    def test_swaps_temp_into_place_on_success(self, tmp_path: Path):
        path = tmp_path / "index.idx"
        path.write_text("OLD")

        with atomic_index_write(str(path)) as temp_file_path:
            Path(temp_file_path).write_text("NEW")
            # Until the context exits, the target still holds the old contents.
            assert path.read_text() == "OLD"

        assert path.read_text() == "NEW"
        assert not (tmp_path / "index.idx.tmp").exists()

    def test_creates_target_when_missing(self, tmp_path: Path):
        path = tmp_path / "index.idx"

        with atomic_index_write(str(path)) as temp_file_path:
            Path(temp_file_path).write_text("NEW")

        assert path.read_text() == "NEW"

    def test_preserves_existing_index_on_failure(self, tmp_path: Path):
        path = tmp_path / "index.idx"
        path.write_text("GOOD")

        def write_then_fail() -> None:
            with atomic_index_write(str(path)) as temp_file_path:
                Path(temp_file_path).write_text("PARTIAL")
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            write_then_fail()

        # The existing index is untouched and the temp file is cleaned up.
        assert path.read_text() == "GOOD"
        assert not (tmp_path / "index.idx.tmp").exists()

    def test_does_not_create_target_on_failure(self, tmp_path: Path):
        path = tmp_path / "index.idx"

        def write_then_fail() -> None:
            with atomic_index_write(str(path)) as temp_file_path:
                Path(temp_file_path).write_text("PARTIAL")
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            write_then_fail()

        assert not path.exists()
        assert not (tmp_path / "index.idx.tmp").exists()

    def test_clears_stale_temp_before_writing(self, tmp_path: Path):
        path = tmp_path / "index.idx"
        # A temp file left by a previously interrupted save.
        (tmp_path / "index.idx.tmp").write_text("STALE")

        with atomic_index_write(str(path)) as temp_file_path:
            # The temp file is opened for the caller to write into, so what matters
            # is that none of the stale content survived into it.
            assert Path(temp_file_path).read_text() == ""
            Path(temp_file_path).write_text("NEW")

        assert path.read_text() == "NEW"


class TestClearStaleIndexTemp:
    def test_removes_leftover_temp(self, tmp_path: Path):
        path = tmp_path / "index.idx"
        stale_temp_file = tmp_path / "index.idx.tmp"
        stale_temp_file.write_text("STALE")

        clear_stale_index_temp(str(path))

        assert not stale_temp_file.exists()

    def test_no_temp_is_noop(self, tmp_path: Path):
        path = tmp_path / "index.idx"
        # Must not raise when there is nothing to clear.
        clear_stale_index_temp(str(path))

    def test_leaves_index_file_untouched(self, tmp_path: Path):
        path = tmp_path / "index.idx"
        path.write_text("GOOD")

        clear_stale_index_temp(str(path))

        assert path.read_text() == "GOOD"


class TestFlushFailsTheSave:
    def test_failed_fsync_leaves_the_previous_index(self, tmp_path: Path, monkeypatch):
        """An fsync that fails must not publish; it is evidence the bytes are bad."""
        target = tmp_path / "index.idx"
        target.write_bytes(b"old")

        def failing_fsync(fd: int) -> None:
            raise OSError(5, "Input/output error")

        # Patched at the module's own flush, which is what every platform
        # reaches; `os.fsync` is not it on Darwin.
        monkeypatch.setattr(index_persistence, "_fsync", failing_fsync)

        with (
            pytest.raises(OSError, match="Input/output error"),
            atomic_index_write(str(target)) as temp_file_path,
        ):
            Path(temp_file_path).write_bytes(b"new")

        assert target.read_bytes() == b"old"
        assert not Path(f"{target}.tmp").exists()


class TestRenameIsFlushed:
    def test_the_rename_is_flushed_after_it_is_issued(
        self, tmp_path: Path, monkeypatch
    ):
        """The save flushes what holds the new name, once `path` has it."""
        target = tmp_path / "index.idx"
        target.write_bytes(b"old")
        flushed: list[tuple[tuple[int, int], bytes]] = []
        real_fsync = index_persistence._fsync

        def recording_fsync(fd: int) -> None:
            flushed_status = os.fstat(fd)
            flushed.append(
                (
                    (flushed_status.st_dev, flushed_status.st_ino),
                    target.read_bytes(),
                )
            )
            real_fsync(fd)

        monkeypatch.setattr(index_persistence, "_fsync", recording_fsync)

        with atomic_index_write(str(target)) as temp_file_path:
            Path(temp_file_path).write_bytes(b"new")

        # A directory holds the name, and is what gets flushed, except on
        # Windows, where flushing the renamed file writes the rename.
        flushed_after_rename = target if sys.platform == "win32" else tmp_path
        assert [content for _, content in flushed] == [b"old", b"new"]
        assert flushed[-1][0] == (
            flushed_after_rename.stat().st_dev,
            flushed_after_rename.stat().st_ino,
        )

    def test_a_failed_flush_of_the_rename_fails_the_save(
        self, tmp_path: Path, monkeypatch
    ):
        """A save whose rename was not flushed raises, with the new index in place."""
        target = tmp_path / "index.idx"
        target.write_bytes(b"old")
        real_fsync = index_persistence._fsync

        def fsync_failing_once_renamed(fd: int) -> None:
            if target.read_bytes() == b"new":
                raise OSError(5, "Input/output error")
            real_fsync(fd)

        monkeypatch.setattr(index_persistence, "_fsync", fsync_failing_once_renamed)

        with (
            pytest.raises(OSError, match="Input/output error"),
            atomic_index_write(str(target)) as temp_file_path,
        ):
            Path(temp_file_path).write_bytes(b"new")

        assert target.read_bytes() == b"new"
        assert not Path(f"{target}.tmp").exists()


class TestCreateIndexDirectory:
    def test_creates_the_directory_and_its_missing_parents(self, tmp_path: Path):
        directory = tmp_path / "outer" / "inner"

        create_index_directory(directory)
        # A second call finds the directory there.
        create_index_directory(directory)

        assert directory.is_dir()

    @pytest.mark.skipif(
        sys.platform == "win32", reason="Windows cannot open a directory to flush it"
    )
    def test_flushes_each_new_directory_and_the_one_that_holds_them(
        self, tmp_path: Path, monkeypatch
    ):
        """A directory's entry is in its parent, so the existing parent is flushed too."""
        flushed: list[tuple[int, int]] = []
        real_fsync = index_persistence._fsync

        def recording_fsync(fd: int) -> None:
            flushed_status = os.fstat(fd)
            flushed.append((flushed_status.st_dev, flushed_status.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(index_persistence, "_fsync", recording_fsync)

        create_index_directory(tmp_path / "outer" / "inner")

        assert flushed == [
            (path.stat().st_dev, path.stat().st_ino)
            for path in (tmp_path, tmp_path / "outer", tmp_path / "outer" / "inner")
        ]


class TestFlushGuards:
    def test_a_writer_that_replaces_the_file_fails_the_save(self, tmp_path: Path):
        """Holding a descriptor across the write assumes the write is in place.

        A caller that builds its own file and renames it over the temp file leaves
        the held descriptor on an orphaned inode, so the fsync would report on
        a file nobody is about to publish. That must fail the save, not pass it.
        """
        target = tmp_path / "index.idx"
        target.write_bytes(b"old")

        def replace_the_temp_file_instead_of_writing_it(temp_file_path: str) -> None:
            file_built_elsewhere = tmp_path / "elsewhere"
            file_built_elsewhere.write_bytes(b"new")
            file_built_elsewhere.replace(temp_file_path)

        with (
            pytest.raises(OSError, match="replaced while it was being written"),
            atomic_index_write(str(target)) as temp_file_path,
        ):
            replace_the_temp_file_instead_of_writing_it(temp_file_path)

        assert target.read_bytes() == b"old"
        assert not Path(f"{target}.tmp").exists()
