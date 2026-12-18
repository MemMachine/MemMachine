"""SQL engine setup, write transactions, and table validation."""

import contextlib
from collections.abc import AsyncGenerator
from typing import Any

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import (
    CheckConstraint,
    ForeignKeyConstraint,
    Index,
    MetaData,
    Table,
    UniqueConstraint,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Connection, Dialect
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.exc import CompileError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)
from sqlalchemy.pool import ConnectionPoolEntry, StaticPool
from sqlalchemy.types import TypeEngine

from memmachine_server.common.errors import NotPreparedError

_BEGIN_IMMEDIATE_OPTION = "memmachine_sqlite_begin_immediate"
"""Execution option asking the begin hook for `BEGIN IMMEDIATE`."""


def enable_sqlite_foreign_keys(engine: AsyncEngine) -> None:
    """Enforce foreign keys on every connection of a SQLite engine.

    SQLite defaults foreign_keys to OFF, per connection. Registering the
    pragma at engine creation, before any connection is pooled, is the
    only placement that covers every connection: a listener added later
    misses already-pooled connections, and mutating a live pool's
    listeners races its event dispatch. No-op for other dialects.
    """
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(
        dbapi_connection: DBAPIConnection,
        _connection_record: ConnectionPoolEntry,
    ) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def enable_sqlite_explicit_begin(engine: AsyncEngine) -> None:
    """
    Begin every transaction of a SQLite engine explicitly, with `BEGIN IMMEDIATE` for a write transaction.

    The driver emits no `BEGIN` before a SELECT and a deferred one before
    the first data-modifying statement, so a transaction's earlier reads
    and DDL run outside it. A transaction `write_session` or
    `write_connection` opens begins with `BEGIN IMMEDIATE`, which takes the
    write lock; any other begins with a deferred `BEGIN`, so reads never take
    the write lock.

    Registered at engine creation, before any connection is pooled: a
    listener added later misses the connections already pooled. Every
    user of the engine then opens its write transactions with
    `write_session` or `write_connection`. No-op for other dialects.
    """
    if engine.dialect.name != "sqlite":
        return
    event.listen(engine.sync_engine, "connect", _disable_implicit_begin)
    event.listen(engine.sync_engine, "begin", _begin)


def validate_engine_connections(engine: AsyncEngine) -> None:
    """
    Raise ValueError unless every session of the engine gets its own connection to one database.

    A pool that hands every session one connection (`StaticPool`) cannot
    keep their transactions apart, and separate connections to in-memory
    SQLite each open their own empty database.
    """
    shares_one_connection = isinstance(engine.pool, StaticPool)
    if shares_one_connection:
        raise ValueError(
            "Engine uses StaticPool, which shares one connection across "
            "sessions. Use a multi-connection pool instead."
        )
    database = engine.url.database
    if engine.dialect.name == "sqlite" and database in (None, "", ":memory:"):
        raise ValueError(
            "Engine uses in-memory SQLite, where each connection gets a "
            "separate database. Use a file path instead."
        )


@contextlib.asynccontextmanager
async def write_session(
    create_session: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[AsyncSession, None]:
    """
    A session whose transaction holds SQLite's write lock from `BEGIN`, committed when the block exits.

    A deferred `BEGIN` takes the lock at the first write, so another writer
    can commit between an earlier read and that write; taking it at `BEGIN`
    makes read-then-write atomic. A block that raises, or a commit that
    fails, rolls the transaction back. Requires an engine set up by
    `enable_sqlite_explicit_begin`. On other dialects, an ordinary
    transaction.
    """
    # The transaction's context also rolls back a commit that fails: SQLite
    # keeps such a transaction open, and closing the session alone would
    # return its connection to the pool with the transaction still open.
    async with create_session() as session, session.begin():
        # Set before the transaction begins, where the begin hook reads it.
        await session.connection(execution_options={_BEGIN_IMMEDIATE_OPTION: True})
        yield session


@contextlib.asynccontextmanager
async def write_connection(
    engine: AsyncEngine,
) -> AsyncGenerator[AsyncConnection, None]:
    """
    A connection whose transaction holds SQLite's write lock from `BEGIN`, committed when the block exits.

    The counterpart of `write_session` for work on a connection: a block
    that raises, or a commit that fails, rolls the transaction back.
    Requires an engine set up by `enable_sqlite_explicit_begin`. On other
    dialects, an ordinary transaction.
    """
    async with engine.connect() as connection:
        # Set before the transaction begins, where the begin hook reads it.
        await connection.execution_options(**{_BEGIN_IMMEDIATE_OPTION: True})
        async with connection.begin():
            yield connection


async def validate_tables(engine: AsyncEngine, metadata: MetaData) -> None:
    """
    Validate that the engine's database holds the metadata's tables exactly as the metadata declares them.

    Each declared table must exist with exactly the declared columns, each
    of the declared type, nullability, and collation, and with a default
    exactly where one is declared; an autoincrementing column's own
    default counts as none. Each table must have exactly the declared
    primary key, foreign keys, unique constraints, check constraints, and
    indexes. Tables the metadata does not declare are not compared.

    Raises:
        NotPreparedError:
            If a table is missing, or a table differs as above.
    """
    async with engine.connect() as connection:
        missing_tables, differences = await connection.run_sync(
            _table_differences, metadata
        )

    if missing_tables:
        raise NotPreparedError(
            f"The database {engine.url.database!r} is missing the tables "
            f"{', '.join(missing_tables)}. Run `memmachine-server prepare`."
        )
    if differences:
        raise NotPreparedError(
            f"The tables in the database {engine.url.database!r} differ from what "
            f"this version of MemMachine needs: {'; '.join(differences)}. If "
            "`memmachine-server prepare` does not correct them, start from a new "
            "database."
        )


def _table_differences(
    connection: Connection, metadata: MetaData
) -> tuple[list[str], list[str]]:
    """The metadata's tables that are missing, and how the others differ from their declarations, as `validate_tables` compares them."""
    table_names = list(metadata.tables)
    inspector = inspect(connection)
    columns = {
        table_name: {column["name"]: column for column in table_columns}
        for (_schema, table_name), table_columns in inspector.get_multi_columns(
            filter_names=table_names
        ).items()
    }
    missing_tables = sorted(set(table_names) - set(columns))
    if missing_tables:
        return missing_tables, []

    differences: list[str] = []
    primary_keys = {
        table_name: constraint["constrained_columns"]
        for (_schema, table_name), constraint in inspector.get_multi_pk_constraint(
            filter_names=table_names
        ).items()
    }
    check_constraints = {
        table_name: [constraint["name"] for constraint in constraints]
        for (
            _schema,
            table_name,
        ), constraints in inspector.get_multi_check_constraints(
            filter_names=table_names
        ).items()
    }
    for table_name, table in metadata.tables.items():
        differences.extend(
            _declaration_differences(
                table,
                columns[table_name],
                primary_keys.get(table_name, []),
                check_constraints.get(table_name, []),
            )
        )
    differences.extend(_collation_differences(connection, metadata))

    # Alembic compares types, nullability, indexes, unique constraints, and
    # foreign keys. Its other findings are what the checks above report.
    context = MigrationContext.configure(
        connection,
        opts={
            "compare_type": True,
            "include_name": lambda name, type_, _parent_names: (
                type_ != "table" or name in metadata.tables
            ),
        },
    )
    for diff in compare_metadata(context, metadata):
        for change in diff if isinstance(diff, list) else [diff]:
            difference = _alembic_difference(change, connection.dialect)
            if difference is not None:
                differences.append(difference)
    return [], differences


def _declaration_differences(
    table: Table,
    found_columns: dict[str, Any],
    found_primary_key: list[str],
    found_checks: list[str | None],
) -> list[str]:
    """How one table's columns, defaults, primary key, and check constraints differ from the table's declaration."""
    differences: list[str] = []
    for column in table.columns:
        found = found_columns.get(column.name)
        if found is None:
            differences.append(f"column {table.name}.{column.name} is missing")
            continue
        has_default = found["default"] is not None and not found.get("autoincrement")
        if column.server_default is not None and not has_default:
            differences.append(f"column {table.name}.{column.name} has no default")
        elif column.server_default is None and has_default:
            differences.append(
                f"column {table.name}.{column.name} has a default, which this "
                "version does not declare"
            )
    differences.extend(
        f"column {table.name}.{name} is not declared"
        for name in found_columns
        if name not in table.columns
    )
    declared_primary_key = [column.name for column in table.primary_key.columns]
    if found_primary_key != declared_primary_key:
        differences.append(
            f"the primary key of {table.name} is not "
            f"({', '.join(declared_primary_key)})"
        )
    declared_checks = {
        constraint.name
        for constraint in table.constraints
        if isinstance(constraint, CheckConstraint)
    }
    differences.extend(
        f"check constraint {name} on {table.name} is missing"
        for name in sorted(declared_checks - set(found_checks), key=str)
    )
    differences.extend(
        f"check constraint {name} on {table.name} is not declared"
        for name in found_checks
        if name not in declared_checks
    )
    return differences


def _alembic_difference(change: tuple[Any, ...], dialect: Dialect) -> str | None:
    """One difference Alembic's comparison found, unless `validate_tables` reports it otherwise."""
    match change:
        case ("add_index", Index() as index):
            return f"index {index.name} on {index.table} is missing"
        case ("remove_index", Index() as index):
            return f"index {index.name} on {index.table} is not declared"
        case (
            "add_constraint" | "remove_constraint" as op,
            UniqueConstraint() as unique,
        ):
            return (
                f"unique constraint on {unique.table} "
                f"({', '.join(column.name for column in unique.columns)}) is "
                f"{'missing' if op == 'add_constraint' else 'not declared'}"
            )
        case ("add_fk" | "remove_fk" as op, ForeignKeyConstraint() as foreign_key):
            return (
                f"foreign key on {foreign_key.table} "
                f"({', '.join(foreign_key.column_keys)}) to "
                f"{foreign_key.elements[0].target_fullname.split('.')[0]} is "
                f"{'missing' if op == 'add_fk' else 'not declared'}"
            )
        case ("modify_type", _schema, table_name, column_name, _, found, declared):
            return (
                f"column {table_name}.{column_name} is "
                f"{_type_name(found, dialect)}, not {_type_name(declared, dialect)}"
            )
        case ("modify_nullable", _schema, table_name, column_name, _, found, _):
            return (
                f"column {table_name}.{column_name} "
                f"{'accepts' if found else 'refuses'} NULL, which this version "
                f"{'refuses' if found else 'may write'}"
            )
        case _:
            return None


def _collation_differences(connection: Connection, metadata: MetaData) -> list[str]:
    """The columns whose collation in a PostgreSQL database is not the one the metadata declares, the database's default where it declares none."""
    if connection.dialect.name != "postgresql":
        return []
    found = {
        (table_name, column_name): collation
        for table_name, column_name, collation in connection.execute(
            text(
                "SELECT c.relname, a.attname, l.collname FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "LEFT JOIN pg_collation l ON l.oid = a.attcollation "
                "WHERE c.relnamespace = current_schema()::regnamespace "
                "AND c.relname = ANY(:table_names) "
                "AND a.attnum > 0 AND NOT a.attisdropped"
            ),
            {"table_names": list(metadata.tables)},
        )
    }
    differences = []
    for table_name, table in metadata.tables.items():
        for column in table.columns:
            declared = getattr(
                column.type.dialect_impl(connection.dialect), "collation", None
            )
            collation = found.get((table_name, column.name))
            if collation == "default":
                collation = None
            if (table_name, column.name) in found and collation != declared:
                differences.append(
                    f"column {table_name}.{column.name} has the collation "
                    f"{collation or 'default'}, not {declared or 'default'}"
                )
    return differences


def _type_name(type_: TypeEngine[Any], dialect: Dialect) -> str:
    """A column type as the dialect writes it."""
    try:
        return type_.compile(dialect=dialect)
    except CompileError:
        return repr(type_)


def _disable_implicit_begin(
    dbapi_connection: DBAPIConnection, _record: ConnectionPoolEntry
) -> None:
    # In autocommit, the driver emits no BEGIN of its own, so the begin hook
    # chooses the mode, per transaction.
    dbapi_connection.isolation_level = None


def _begin(connection: Connection) -> None:
    if connection.get_execution_options().get(_BEGIN_IMMEDIATE_OPTION):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    else:
        connection.exec_driver_sql("BEGIN")
