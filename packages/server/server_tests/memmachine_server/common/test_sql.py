"""Tests for the shared SQL engine setup, transactions, and table validation."""

import contextlib
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import (
    CheckConstraint,
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    event,
    text,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool, StaticPool

from memmachine_server.common.errors import NotPreparedError
from memmachine_server.common.sql import (
    enable_sqlite_explicit_begin,
    validate_engine_connections,
    validate_tables,
    write_connection,
    write_session,
)


@pytest_asyncio.fixture
async def database(tmp_path):
    """A database file with one table, and an engine set up for explicit BEGIN."""
    path = tmp_path / "test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    enable_sqlite_explicit_begin(engine)
    async with engine.begin() as connection:
        await connection.execute(text("CREATE TABLE t (k INTEGER PRIMARY KEY)"))
    yield path, engine
    await engine.dispose()


@pytest_asyncio.fixture
async def other_writer(database):
    """Another connection's engine, whose blocked writes give up after 0.2 s instead of the default 5 s."""
    path, _ = database
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{path}", connect_args={"timeout": 0.2}
    )
    yield engine
    await engine.dispose()


async def _keys(engine) -> list[int]:
    async with engine.connect() as connection:
        return list(
            (await connection.execute(text("SELECT k FROM t ORDER BY k"))).scalars()
        )


@pytest.mark.asyncio
async def test_a_write_session_can_still_write_after_it_has_read(
    database, other_writer
):
    """
    A write transaction's reads and writes are one atomic unit.

    Under a deferred BEGIN, a transaction that reads first leaves a gap in
    which another writer can take the lock, and the reader then loses: its
    write cannot upgrade, and SQLite reports that at once rather than waiting
    out the busy timeout, since waiting could only deadlock.
    """
    _, engine = database
    async with write_session(async_sessionmaker(engine)) as session:
        await session.execute(text("SELECT count(*) FROM t"))

        # Another writer takes what it can in the gap and holds it across the
        # write below.
        async with other_writer.connect() as blocked:
            with contextlib.suppress(OperationalError):
                await blocked.execute(text("INSERT INTO t VALUES (1)"))
            await session.execute(text("INSERT INTO t VALUES (2)"))
            await blocked.rollback()

    assert await _keys(engine) == [2]


@pytest.mark.asyncio
async def test_a_read_transaction_leaves_the_write_lock_free(database, other_writer):
    _, engine = database
    async with async_sessionmaker(engine)() as session:
        await session.execute(text("SELECT count(*) FROM t"))

        async with other_writer.connect() as writer:
            await writer.execute(text("INSERT INTO t VALUES (1)"))
            await writer.rollback()


@pytest.mark.asyncio
async def test_a_write_session_commits_when_its_block_exits(database):
    _, engine = database
    async with write_session(async_sessionmaker(engine)) as session:
        await session.execute(text("INSERT INTO t VALUES (1)"))

    assert await _keys(engine) == [1]


@pytest.mark.asyncio
async def test_a_write_session_whose_commit_fails_leaves_nothing_open(
    database, other_writer
):
    """
    A write transaction whose commit fails is rolled back, and its connection is reusable.

    SQLite keeps a transaction whose COMMIT failed open, holding the write
    lock, until it is rolled back.
    """
    _, engine = database

    def fail(_connection) -> None:
        raise RuntimeError("injected commit failure")

    event.listen(engine.sync_engine, "commit", fail)
    try:
        with pytest.raises(RuntimeError, match="injected commit failure"):
            async with write_session(async_sessionmaker(engine)) as session:
                await session.execute(text("INSERT INTO t VALUES (1)"))
    finally:
        event.remove(engine.sync_engine, "commit", fail)

    async with other_writer.connect() as connection:
        await connection.execute(text("INSERT INTO t VALUES (2)"))
        await connection.commit()
    async with write_session(async_sessionmaker(engine)) as session:
        await session.execute(text("INSERT INTO t VALUES (3)"))

    assert await _keys(engine) == [2, 3]


@pytest.mark.asyncio
async def test_a_write_session_that_raises_rolls_back_its_ddl_too(database):
    _, engine = database

    async def write_then_fail() -> None:
        async with write_session(async_sessionmaker(engine)) as session:
            await session.execute(text("CREATE TABLE u (k INTEGER)"))
            await session.execute(text("INSERT INTO t VALUES (1)"))
            raise RuntimeError

    with pytest.raises(RuntimeError):
        await write_then_fail()

    async with engine.connect() as connection:
        tables = (
            await connection.execute(
                text("SELECT name FROM sqlite_master WHERE type = 'table'")
            )
        ).scalars()
        assert list(tables) == ["t"]
    assert await _keys(engine) == []


@pytest.mark.asyncio
async def test_a_write_connection_can_still_write_after_it_has_read(
    database, other_writer
):
    """A write connection's reads and writes are one atomic unit, as a write transaction's are."""
    _, engine = database
    async with write_connection(engine) as connection:
        await connection.execute(text("SELECT count(*) FROM t"))

        # Another writer takes what it can in the gap and holds it across the
        # write below.
        async with other_writer.connect() as blocked:
            with contextlib.suppress(OperationalError):
                await blocked.execute(text("INSERT INTO t VALUES (1)"))
            await connection.execute(text("INSERT INTO t VALUES (2)"))
            await blocked.rollback()

    assert await _keys(engine) == [2]


@pytest.mark.asyncio
async def test_a_write_connection_commits_when_its_block_exits(database):
    _, engine = database
    async with write_connection(engine) as connection:
        await connection.execute(text("INSERT INTO t VALUES (1)"))

    assert await _keys(engine) == [1]


@pytest.mark.asyncio
async def test_a_write_connection_whose_commit_fails_leaves_nothing_open(
    database, other_writer
):
    _, engine = database

    def fail(_connection) -> None:
        raise RuntimeError("injected commit failure")

    event.listen(engine.sync_engine, "commit", fail)
    try:
        with pytest.raises(RuntimeError, match="injected commit failure"):
            async with write_connection(engine) as connection:
                await connection.execute(text("INSERT INTO t VALUES (1)"))
    finally:
        event.remove(engine.sync_engine, "commit", fail)

    async with other_writer.connect() as connection:
        await connection.execute(text("INSERT INTO t VALUES (2)"))
        await connection.commit()
    async with write_connection(engine) as connection:
        await connection.execute(text("INSERT INTO t VALUES (3)"))

    assert await _keys(engine) == [2, 3]


@pytest.mark.asyncio
async def test_a_write_connection_that_raises_rolls_back_its_ddl_too(database):
    _, engine = database

    async def write_then_fail() -> None:
        async with write_connection(engine) as connection:
            await connection.execute(text("CREATE TABLE u (k INTEGER)"))
            await connection.execute(text("INSERT INTO t VALUES (1)"))
            raise RuntimeError

    with pytest.raises(RuntimeError):
        await write_then_fail()

    async with engine.connect() as connection:
        tables = (
            await connection.execute(
                text("SELECT name FROM sqlite_master WHERE type = 'table'")
            )
        ).scalars()
        assert list(tables) == ["t"]
    assert await _keys(engine) == []


@pytest.mark.asyncio
async def test_an_engine_on_a_database_file_is_accepted(database):
    _, engine = database
    validate_engine_connections(engine)


@pytest.mark.asyncio
async def test_an_engine_sharing_one_connection_is_refused(tmp_path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'test.db'}", poolclass=StaticPool
    )
    try:
        with pytest.raises(ValueError, match="StaticPool"):
            validate_engine_connections(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["sqlite+aiosqlite://", "sqlite+aiosqlite:///:memory:"])
async def test_an_engine_on_in_memory_sqlite_is_refused(url):
    # A queue pool, so the shared-connection check doesn't refuse it first.
    engine = create_async_engine(url, poolclass=AsyncAdaptedQueuePool)
    try:
        with pytest.raises(ValueError, match="in-memory SQLite"):
            validate_engine_connections(engine)
    finally:
        await engine.dispose()


def _metadata(**columns_by_table: tuple[Any, ...]) -> MetaData:
    """Tables of an integer primary key `id` and the given columns, as names of nullable integer columns or as schema items."""
    metadata = MetaData()
    for table_name, items in columns_by_table.items():
        Table(
            table_name,
            metadata,
            Column("id", Integer, primary_key=True),
            *(
                Column(item, Integer) if isinstance(item, str) else item
                for item in items
            ),
        )
    return metadata


async def _create(engine, metadata: MetaData) -> None:
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)


@pytest.mark.asyncio
async def test_validate_tables_accepts_tables_it_does_not_declare(sqlalchemy_engine):
    await _create(sqlalchemy_engine, _metadata(ct_a=("x",), ct_b=("w",)))

    await validate_tables(sqlalchemy_engine, _metadata(ct_a=("x",)))


@pytest.mark.asyncio
async def test_validate_tables_names_every_missing_table(sqlalchemy_engine):
    await _create(sqlalchemy_engine, _metadata(ct_a=("x",)))

    with pytest.raises(
        NotPreparedError, match=r"missing the tables ct_b, ct_c\. Run `memmachine"
    ):
        await validate_tables(
            sqlalchemy_engine, _metadata(ct_a=("x",), ct_b=("x",), ct_c=("x",))
        )


@pytest.mark.asyncio
async def test_validate_tables_names_every_missing_column(sqlalchemy_engine):
    await _create(sqlalchemy_engine, _metadata(ct_a=("x",), ct_b=("z",)))

    with pytest.raises(
        NotPreparedError,
        match=r"column ct_a\.y is missing; column ct_b\.w is missing",
    ):
        await validate_tables(
            sqlalchemy_engine, _metadata(ct_a=("x", "y"), ct_b=("w", "z"))
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("created", "declared", "difference"),
    [
        pytest.param(
            _metadata(ct_a=("x",)),
            _metadata(ct_a=(Column("x", String(20)),)),
            r"column ct_a\.x is INTEGER, not VARCHAR\(20\)",
            id="type",
        ),
        pytest.param(
            _metadata(ct_a=(Column("x", Integer, nullable=False, server_default="0"),)),
            _metadata(ct_a=("x",)),
            r"column ct_a\.x refuses NULL, which this version may write",
            id="not-null",
        ),
        pytest.param(
            _metadata(ct_a=("x",)),
            _metadata(ct_a=(Column("x", Integer, nullable=False),)),
            r"column ct_a\.x accepts NULL, which this version refuses",
            id="nullable",
        ),
        pytest.param(
            _metadata(ct_a=("x",)),
            _metadata(ct_a=(Column("x", Integer, server_default="0"),)),
            r"column ct_a\.x has no default",
            id="default",
        ),
        pytest.param(
            _metadata(ct_a=("x",)),
            _metadata(ct_a=("x", Index("ix_ct_a_x", "x"))),
            r"index ix_ct_a_x on ct_a is missing",
            id="index",
        ),
        pytest.param(
            _metadata(ct_a=("x",)),
            _metadata(ct_a=("x", UniqueConstraint("x", name="uq_ct_a_x"))),
            r"unique constraint on ct_a \(x\) is missing",
            id="unique-constraint",
        ),
        pytest.param(
            _metadata(ct_a=(), ct_b=("a_id",)),
            _metadata(ct_a=(), ct_b=(Column("a_id", Integer, ForeignKey("ct_a.id")),)),
            r"foreign key on ct_b \(a_id\) to ct_a is missing",
            id="foreign-key",
        ),
        pytest.param(
            _metadata(ct_a=("x",)),
            _metadata(ct_a=(Column("x", Integer, primary_key=True),)),
            r"the primary key of ct_a is not \(id, x\)",
            id="primary-key",
        ),
        pytest.param(
            _metadata(ct_a=("x",)),
            _metadata(ct_a=("x", CheckConstraint("x > 0", name="ck_ct_a_x"))),
            r"check constraint ck_ct_a_x on ct_a is missing",
            id="check-constraint",
        ),
        pytest.param(
            _metadata(ct_a=("x", "y")),
            _metadata(ct_a=("x",)),
            r"column ct_a\.y is not declared",
            id="undeclared-column",
        ),
        pytest.param(
            _metadata(ct_a=(Column("x", Integer, server_default="0"),)),
            _metadata(ct_a=("x",)),
            r"column ct_a\.x has a default, which this version does not declare",
            id="undeclared-default",
        ),
        pytest.param(
            _metadata(ct_a=("x", Index("ix_ct_a_x", "x"))),
            _metadata(ct_a=("x",)),
            r"index ix_ct_a_x on ct_a is not declared",
            id="undeclared-index",
        ),
        pytest.param(
            _metadata(ct_a=("x", UniqueConstraint("x", name="uq_ct_a_x"))),
            _metadata(ct_a=("x",)),
            r"unique constraint on ct_a \(x\) is not declared",
            id="undeclared-unique-constraint",
        ),
        pytest.param(
            _metadata(ct_a=(), ct_b=(Column("a_id", Integer, ForeignKey("ct_a.id")),)),
            _metadata(ct_a=(), ct_b=("a_id",)),
            r"foreign key on ct_b \(a_id\) to ct_a is not declared",
            id="undeclared-foreign-key",
        ),
        pytest.param(
            _metadata(ct_a=("x", CheckConstraint("x > 0", name="ck_ct_a_x"))),
            _metadata(ct_a=("x",)),
            r"check constraint ck_ct_a_x on ct_a is not declared",
            id="undeclared-check-constraint",
        ),
    ],
)
async def test_validate_tables_refuses_a_table_that_differs(
    sqlalchemy_engine, created, declared, difference
):
    await _create(sqlalchemy_engine, created)

    with pytest.raises(NotPreparedError, match=difference):
        await validate_tables(sqlalchemy_engine, declared)


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize(
    ("created", "declared", "difference"),
    [
        pytest.param(None, "C", "has the collation default, not C", id="missing"),
        pytest.param("C", None, "has the collation C, not default", id="undeclared"),
    ],
)
async def test_validate_tables_refuses_another_collation(
    sqlalchemy_pg_engine, created, declared, difference
):
    await _create(
        sqlalchemy_pg_engine,
        _metadata(ct_a=(Column("x", String(20, collation=created)),)),
    )

    with pytest.raises(NotPreparedError, match=rf"column ct_a\.x {difference}"):
        await validate_tables(
            sqlalchemy_pg_engine,
            _metadata(ct_a=(Column("x", String(20, collation=declared)),)),
        )
