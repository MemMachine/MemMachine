"""`memmachine-server prepare`: the setup step that creates every configured store's durable resources, and its `--check`."""

import asyncio
import contextlib
import re
import shutil
import sqlite3
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import URL, Engine, event
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from memmachine_server.common.configuration.log_conf import LogConf
from memmachine_server.common.episode_store.episode_sqlalchemy_store import (
    SqlAlchemyEpisodeStore,
)
from memmachine_server.common.errors import ConfigurationError, NotPreparedError
from memmachine_server.common.partition_registry import PartitionPendingError
from memmachine_server.common.resource_manager.resource_manager import (
    ResourceManagerImpl,
)
from memmachine_server.common.resource_manager.semantic_manager import (
    SemanticResourceManager,
)
from memmachine_server.common.vector_store.sqlite_vector_store import (
    SQLiteVectorStore,
)
from memmachine_server.episodic_memory.event_memory.segment_store.sqlalchemy_segment_store import (
    SQLAlchemySegmentStore,
)
from memmachine_server.server import app
from memmachine_server.server.api_v2.mcp import load_configuration

_CONFIGURATION = """
logging:
  level: info
  path: {directory}/memmachine.log
episode_store:
  database: local_sql
episodic_memory:
  long_term_memory:
    backend: event
    embedder: openai_embedder
    vector_store: local_vectors
    segment_store: local_sql
    partition_registry: local_sql
session_manager:
  database: session_sql
semantic_memory:
  llm_model: openai_model
  embedding_model: openai_embedder
  storage_backend: vector_store
  feature_store: local_sql
  vector_collection: local_vectors
  vector_dimensions: 1536
  config_database: local_sql
prompt:
  default_project_categories:
  - profile_prompt
resources:
  databases:
    local_sql:
      provider: sqlite
      config:
        path: {directory}/memmachine.db
    session_sql:
      provider: sqlite
      config:
        path: {directory}/sessions.db
    local_vectors:
      provider: sqlite_vector_store
      config:
        path: {directory}/vectors.db
  embedders:
    openai_embedder:
      provider: openai
      config:
        model: text-embedding-3-small
        api_key: not-used
        dimensions: 1536
  language_models:
    openai_model:
      provider: openai-responses
      config:
        model: gpt-4o-mini
        api_key: not-used
"""


@pytest.fixture
def configuration_path(tmp_path, monkeypatch) -> Path:
    """A configuration of SQLite stores only."""
    path = tmp_path / "cfg.yml"
    path.write_text(_CONFIGURATION.format(directory=tmp_path))
    monkeypatch.setenv("MEMORY_CONFIG", str(path))
    # Loading a configuration applies its logging to the whole process.
    monkeypatch.setattr(LogConf, "apply", lambda _self: None)
    return path


def _tables(path: Path) -> set[str]:
    with sqlite3.connect(path) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {name for (name,) in rows}


def test_prepare_command_creates_every_selectable_store(
    configuration_path, monkeypatch
):
    monkeypatch.setattr(sys, "argv", ["memmachine-server", "prepare"])
    # The entry point loads the developer's .env into the process environment,
    # where it would stay for every later test.
    monkeypatch.setattr(app, "load_dotenv", lambda *_args, **_kwargs: None)

    app.main()

    directory = configuration_path.parent
    assert {"sessions", "lease_lock", "partition_registry_pt"} <= _tables(
        directory / "sessions.db"
    )
    relational = _tables(directory / "memmachine.db")
    assert {
        "episodestore",
        "segment_store_sg",
        "partition_registry_pt",
        "vector_semantic_feature",
        "semantic_config_category",
    } <= relational
    vectors = _tables(directory / "vectors.db")
    assert {"vector_store_sqlite_pt", "vector_store_sqlite_pd_op"} <= vectors


@pytest.mark.asyncio
async def test_a_rerun_changes_nothing(configuration_path):
    await app.prepare()
    before = _tables(configuration_path.parent / "memmachine.db")

    await app.prepare()

    assert _tables(configuration_path.parent / "memmachine.db") == before


@pytest.mark.asyncio
async def test_stores_start_on_what_prepare_created_without_ddl(configuration_path):
    await app.prepare()
    statements: list[str] = []

    def record(_connection, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        resource_manager = ResourceManagerImpl(load_configuration())
        try:
            await resource_manager.get_session_data_manager()
            await resource_manager.get_sql_lock_service()
            await resource_manager.get_episode_storage()
            await resource_manager.get_segment_store("local_sql")
            semantic_manager = await resource_manager.get_semantic_manager()
            await semantic_manager.get_semantic_storage()
            await semantic_manager.get_semantic_config_storage()
        finally:
            await resource_manager.close()
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert statements
    assert [
        statement
        for statement in statements
        if re.match(r"\s*(CREATE|ALTER|DROP)\b", statement, re.IGNORECASE)
    ] == []


@pytest.mark.asyncio
async def test_stores_refuse_to_start_before_prepare(configuration_path):
    resource_manager = ResourceManagerImpl(load_configuration())
    try:
        starts = [
            resource_manager.get_session_data_manager,
            resource_manager.get_sql_lock_service,
            resource_manager.get_episode_storage,
            lambda: resource_manager.get_segment_store("local_sql"),
        ]
        for start in starts:
            with pytest.raises(NotPreparedError, match="memmachine-server prepare"):
                await start()
    finally:
        await resource_manager.close()


# `memmachine-server prepare --check`

_DATABASE_FILES = ("sessions.db", "memmachine.db", "vectors.db")

# Parts of _CONFIGURATION a test removes or replaces.
_EVENT_MEMORY = """episodic_memory:
  long_term_memory:
    backend: event
    embedder: openai_embedder
    vector_store: local_vectors
    segment_store: local_sql
    partition_registry: local_sql
"""
# Episodic memory with no long-term memory section, so no event memory.
_NO_EVENT_MEMORY = "episodic_memory: {}\n"
_VECTOR_STORE_SEMANTIC_STORAGE = """  storage_backend: vector_store
  feature_store: local_sql
  vector_collection: local_vectors
  vector_dimensions: 1536
"""


def _edit_configuration(path: Path, old: str, new: str) -> None:
    configuration = path.read_text()
    assert old in configuration
    path.write_text(configuration.replace(old, new, 1))


# A SQLite vector store's tables of one partition. design/storage_preparation.md
# classes them as created on the request path, and nothing can check one
# without starting the store, so the check does not look for them.
_PER_PARTITION_TABLE = re.compile(r"vector_store_sqlite_[0-9a-f]{32}_")

# What the check reports on a fresh install of the all-SQLite configuration:
# one line per store, led by the store. Semantic memory's partition is not
# among them: its registry is not prepared, so the lookup is skipped.
_EVERY_STORE = (
    "Session data manager",
    "SQL lease lock",
    "Episode store",
    "Event memory's segment store on 'local_sql'",
    "Event memory's vector store on 'local_vectors'",
    "Event memory's partition registry on 'local_sql'",
    "Semantic memory's vector store on 'local_vectors'",
    "Semantic memory's partition registry on 'local_sql'",
    "Semantic memory's storage on 'local_sql'",
    "Semantic memory's config store on 'local_sql'",
    "MemMachine's partition registry on 'session_sql'",
)


def _run(monkeypatch, *arguments: str) -> int:
    """Run the entry point with the arguments, returning its exit code."""
    monkeypatch.setattr(sys, "argv", ["memmachine-server", *arguments])
    # The entry point loads the developer's .env into the process environment,
    # where it would stay for every later test.
    monkeypatch.setattr(app, "load_dotenv", lambda *_args, **_kwargs: None)
    try:
        app.main()
    except SystemExit as exit_:
        code = exit_.code
    else:
        return 0
    assert isinstance(code, int)
    return code


def _check(monkeypatch) -> int:
    return _run(monkeypatch, "prepare", "--check")


def _stores_reported(output: str) -> list[str]:
    return [line.split(": ", 1)[0] for line in output.splitlines() if line]


def test_check_before_prepare_reports_every_store(
    configuration_path, monkeypatch, capsys
):
    assert _check(monkeypatch) == 3

    output = capsys.readouterr().out
    assert sorted(_stores_reported(output)) == sorted(_EVERY_STORE)
    assert "memmachine-server prepare" in output


def test_check_after_prepare_passes(configuration_path, monkeypatch, capsys):
    assert _run(monkeypatch, "prepare") == 0
    capsys.readouterr()

    assert _check(monkeypatch) == 0
    assert capsys.readouterr().out == "Every configured store is prepared.\n"


def _snapshot(directory: Path) -> Path:
    snapshot = directory / "snapshot"
    snapshot.mkdir()
    for name in _DATABASE_FILES:
        shutil.copyfile(directory / name, snapshot / name)
    return snapshot


def _restore(directory: Path, snapshot: Path) -> None:
    for name in _DATABASE_FILES:
        shutil.copyfile(snapshot / name, directory / name)


def _execute(path: Path, statement: str) -> int:
    """Execute a statement on a SQLite database, returning the rows it changed."""
    with contextlib.closing(sqlite3.connect(path)) as connection:
        changed = connection.execute(statement).rowcount
        connection.commit()
    return changed


def test_check_fails_for_each_table_prepare_created(configuration_path, monkeypatch):
    directory = configuration_path.parent
    assert _run(monkeypatch, "prepare") == 0
    snapshot = _snapshot(directory)
    tables = [
        (name, table)
        for name in _DATABASE_FILES
        for table in sorted(_tables(directory / name))
        if not table.startswith("sqlite_") and not _PER_PARTITION_TABLE.match(table)
    ]
    # Not vacuous: the stores' own tables are among them.
    assert {
        ("sessions.db", "sessions"),
        ("sessions.db", "lease_lock_counter"),
        ("sessions.db", "partition_registry_pt"),
        ("memmachine.db", "episodestore"),
        ("memmachine.db", "vector_semantic_feature"),
        ("memmachine.db", "semantic_config_category"),
        ("vectors.db", "vector_store_sqlite_st"),
        ("vectors.db", "vector_store_sqlite_dp"),
    } <= set(tables)

    passed = []
    for name, table in tables:
        _restore(directory, snapshot)
        _execute(directory / name, f'DROP TABLE "{table}"')
        if _check(monkeypatch) != 3:
            passed.append((name, table))

    assert passed == []


@pytest.mark.parametrize(
    ("database", "statement"),
    [
        pytest.param(
            "sessions.db", "DELETE FROM lease_lock_counter", id="lease-lock-counter"
        ),
        pytest.param(
            "memmachine.db",
            "DELETE FROM partition_registry_pt"
            " WHERE partition_namespace = 'semantic_memory'",
            id="semantic-memory-partition",
        ),
        pytest.param(
            "vectors.db",
            "DELETE FROM vector_store_sqlite_st WHERE vector_store_name = 'event_memory'",
            id="event-memory-vector-store-schema",
        ),
        pytest.param(
            "vectors.db",
            "DELETE FROM vector_store_sqlite_st"
            " WHERE vector_store_name = 'semantic_memory'",
            id="semantic-memory-vector-store-schema",
        ),
        pytest.param(
            "vectors.db",
            "DELETE FROM vector_store_sqlite_dp WHERE vector_store_name = 'event_memory'",
            id="event-memory-vector-store-properties",
        ),
    ],
)
def test_check_fails_for_each_row_validation_requires(
    configuration_path, monkeypatch, database, statement
):
    assert _run(monkeypatch, "prepare") == 0
    assert _execute(configuration_path.parent / database, statement) > 0

    assert _check(monkeypatch) == 3


# A store's class, and what tells two instances of it apart.
_StoreIdentity = tuple[str, tuple[str, ...]]


def _store_identity(frame: FrameType) -> _StoreIdentity | None:
    """
    A store whose method the frame runs: its class, and what tells two instances apart.

    That is the databases of the engines it holds (or, for a class method, is
    given), its partition namespace, and its vector store name.
    """
    arguments = frame.f_locals
    owner = arguments.get("self", arguments.get("cls"))
    if owner is None:
        return None
    if isinstance(owner, type):
        cls, values = owner, dict(arguments)
    else:
        cls, values = type(owner), vars(owner)
    details = {
        f"database={value.url.database}"
        for value in values.values()
        if isinstance(value, (AsyncEngine, Engine))
    }
    for attribute in ("_partition_namespace", "_vector_store_name"):
        if isinstance(values.get(attribute), str):
            details.add(f"{attribute}={values[attribute]}")
    return cls.__qualname__, tuple(sorted(details))


@contextlib.contextmanager
def _record_calls(
    keep: Callable[[str], bool],
) -> Iterator[list[tuple[str, _StoreIdentity | None]]]:
    """
    Record each call of a function of the server's package whose name `keep` accepts.

    A profile hook sees every call, so a store is recorded whatever path
    reaches it, including one this test does not know about.
    """
    calls: list[tuple[str, _StoreIdentity | None]] = []
    package = str(Path(app.__file__).parents[1])

    def profile(frame: FrameType, event_name: str, _arg: Any) -> None:
        code = frame.f_code
        if (
            event_name == "call"
            and keep(code.co_name)
            and code.co_filename.startswith(package)
        ):
            calls.append((code.co_name, _store_identity(frame)))

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


# They have `prepare` to run every store's, and are not stores.
_ORCHESTRATORS = {
    ResourceManagerImpl.__qualname__,
    SemanticResourceManager.__qualname__,
}


@pytest.mark.parametrize("event_memory", [True, False], ids=["event", "no_event"])
def test_check_validates_exactly_the_stores_prepare_prepares(
    configuration_path, monkeypatch, event_memory
):
    # Tables alone cannot show this: stores share them. Event memory's and
    # semantic memory's registries share one table, and their vector stores
    # one catalog, so a check that forgot one would still fail on a dropped
    # table through the other.
    if not event_memory:
        _edit_configuration(configuration_path, _EVENT_MEMORY, _NO_EVENT_MEMORY)
    with _record_calls(lambda name: name == "prepare") as prepare_calls:
        assert _run(monkeypatch, "prepare") == 0
    with _record_calls(lambda name: name.startswith("validate_prepared")) as checked:
        assert _check(monkeypatch) == 0

    prepared = {
        identity
        for _name, identity in prepare_calls
        if identity is not None and identity[0] not in _ORCHESTRATORS
    }
    validated = {identity for _name, identity in checked if identity is not None}
    assert prepared
    assert validated == prepared


@contextlib.contextmanager
def _record_statements() -> Iterator[list[str]]:
    """Record every statement a SQLAlchemy engine sends to a database."""
    statements: list[str] = []

    def record(_connection, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(Engine, "before_cursor_execute", record)


def _writes(statements: list[str]) -> list[str]:
    return [
        statement
        for statement in statements
        if re.match(
            r"\s*(CREATE|ALTER|DROP|INSERT|UPDATE|DELETE)\b", statement, re.IGNORECASE
        )
    ]


def _files(directory: Path) -> dict[str, bytes]:
    """Every file under a directory, by its path relative to the directory, with its bytes."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_check_changes_nothing_on_prepared_stores(configuration_path, monkeypatch):
    assert _run(monkeypatch, "prepare") == 0
    directory = configuration_path.parent
    before = _files(directory)

    with _record_statements() as statements:
        assert _check(monkeypatch) == 0

    assert statements
    assert _writes(statements) == []
    # The statements a listener sees are not everything that can write (a
    # writing PRAGMA, REPLACE, a file or a directory); the files are.
    assert _files(directory) == before


def test_check_on_a_fresh_install_creates_only_empty_database_files(
    configuration_path, monkeypatch
):
    directory = configuration_path.parent
    # `prepare` creates a SQLite vector store's index directory.
    _edit_configuration(
        configuration_path,
        f"        path: {directory}/vectors.db\n",
        f"        path: {directory}/vectors.db\n"
        f"        index_directory: {directory}/indexes\n",
    )
    assert [path.name for path in directory.iterdir()] == ["cfg.yml"]

    with _record_statements() as statements:
        assert _check(monkeypatch) == 3

    assert _writes(statements) == []
    # design/storage_preparation.md: opening a SQLite database that is missing
    # creates its file, and the check creates nothing else.
    assert {
        path.relative_to(directory).as_posix(): path.stat().st_size
        for path in directory.rglob("*")
        if path.name != "cfg.yml"
    } == {"sessions.db": 0, "memmachine.db": 0, "vectors.db": 0}


# Starting a store, or getting one through a resource manager's `get_*`, which
# starts it; and running purge rounds, which write.
_STARTS = {
    "startup",
    "_run_purge_rounds_forever",
    "run_purge_round",
    "get_partition_registry",
    "get_vector_store",
    "get_episode_storage",
    "get_semantic_manager",
    "get_segment_store",
    "get_session_data_manager",
    "get_sql_lock_service",
}


@pytest.mark.parametrize("prepared", [False, True], ids=["fresh", "prepared"])
def test_check_starts_no_store_and_no_purge(configuration_path, monkeypatch, prepared):
    if prepared:
        assert _run(monkeypatch, "prepare") == 0

    with _record_calls(lambda name: name in _STARTS) as calls:
        _check(monkeypatch)

    assert calls == []


@pytest.mark.parametrize(
    ("down_store", "next_store"),
    [
        pytest.param(SqlAlchemyEpisodeStore, SQLAlchemySegmentStore, id="episode"),
        # Event memory's stores are checked after a lookup that answers a
        # deployment with no event memory by `ConfigurationError`, the error
        # a database that is down raises; it must not be taken for that.
        pytest.param(SQLAlchemySegmentStore, SQLiteVectorStore, id="event-memory"),
    ],
)
def test_an_error_other_than_not_prepared_ends_the_check(
    configuration_path, monkeypatch, capsys, down_store, next_store
):
    async def down(_self) -> None:
        raise ConfigurationError("down")

    next_store_checks: list[object] = []

    async def record(self) -> None:
        next_store_checks.append(self)

    # The stores before it are not prepared on a fresh install, and the store
    # after it would be checked if the run went on.
    monkeypatch.setattr(down_store, "validate_prepared", down)
    monkeypatch.setattr(next_store, "validate_prepared", record)

    with pytest.raises(ConfigurationError, match="down"):
        _check(monkeypatch)

    assert next_store_checks == []
    assert capsys.readouterr().out == ""


def test_check_of_a_deployment_without_event_memory(
    configuration_path, monkeypatch, capsys
):
    _edit_configuration(configuration_path, _EVENT_MEMORY, _NO_EVENT_MEMORY)

    assert _check(monkeypatch) == 3
    reported = _stores_reported(capsys.readouterr().out)
    assert reported == [
        store for store in _EVERY_STORE if not store.startswith("Event memory's")
    ]

    assert _run(monkeypatch, "prepare") == 0
    assert _check(monkeypatch) == 0


@pytest.mark.parametrize("backend", ["auto", "pgvector", "neo4j"])
def test_check_validates_the_semantic_storage_of_every_other_backend(
    configuration_path, monkeypatch, capsys, backend
):
    # These backends need PostgreSQL or Neo4j, so the storage the manager
    # builds is replaced by one whose tables exist once `prepare` ran.
    _edit_configuration(
        configuration_path,
        _VECTOR_STORE_SEMANTIC_STORAGE,
        f"  storage_backend: {backend}\n  database: local_sql\n",
    )
    tables = {"exist": False}

    class Storage:
        async def prepare(self) -> None:
            tables["exist"] = True

        async def validate_prepared(self) -> None:
            if not tables["exist"]:
                raise NotPreparedError("The semantic tables are missing.")

    async def construct(_self) -> Storage:
        return Storage()

    monkeypatch.setattr(
        SemanticResourceManager, "_construct_semantic_storage", construct
    )
    assert _run(monkeypatch, "prepare") == 0
    capsys.readouterr()
    assert _check(monkeypatch) == 0
    capsys.readouterr()

    # Every other store prepared, the semantic storage's tables missing.
    tables["exist"] = False
    assert _check(monkeypatch) == 3

    assert capsys.readouterr().out == (
        "Semantic memory's storage on 'local_sql': The semantic tables are missing.\n"
    )


def test_a_pending_semantic_memory_partition_ends_the_check(
    configuration_path, monkeypatch, capsys
):
    # A `prepare` in progress, or one stopped between reserving the partition
    # and confirming it. `prepare` gives up on a pending partition as well, so
    # the check answers neither "prepared" nor "run `prepare`".
    assert _run(monkeypatch, "prepare") == 0
    assert (
        _execute(
            configuration_path.parent / "memmachine.db",
            "UPDATE partition_registry_pt SET live = 0"
            " WHERE partition_namespace = 'semantic_memory'",
        )
        == 1
    )
    capsys.readouterr()

    with pytest.raises(PartitionPendingError):
        _check(monkeypatch)

    assert capsys.readouterr().out == ""


_NEBULA_GRAPH = """
    graph:
      provider: nebula_graph
      config:
        hosts:
        - 127.0.0.1:1
"""


def test_a_nebula_graph_store_makes_the_check_fail(
    configuration_path, monkeypatch, capsys
):
    assert _run(monkeypatch, "prepare") == 0
    # Added after `prepare`, which would connect to it; the check does not,
    # so no NebulaGraph server answers at that address.
    configuration = configuration_path.read_text()
    configuration_path.write_text(
        configuration.replace("  databases:\n", "  databases:" + _NEBULA_GRAPH, 1)
    )
    capsys.readouterr()

    assert _check(monkeypatch) == 3

    assert _stores_reported(capsys.readouterr().out) == [
        "NebulaGraph graph store 'graph'"
    ]


def test_check_leaves_the_metrics_directory(configuration_path, monkeypatch, tmp_path):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    stale = metrics / "counter_123.db"
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(metrics))

    stale.write_bytes(b"a live server's")
    _check(monkeypatch)
    assert stale.exists()

    for arguments in (["prepare"], ["--version"]):
        stale.write_bytes(b"a previous run's")
        _run(monkeypatch, *arguments)
        assert not stale.exists(), arguments


_POSTGRES_AND_QDRANT = """
logging:
  level: info
  path: {directory}/memmachine.log
episode_store:
  database: postgres_sql
episodic_memory:
  long_term_memory:
    backend: event
    embedder: openai_embedder
    vector_store: qdrant_vectors
    segment_store: postgres_sql
    partition_registry: postgres_sql
session_manager:
  database: postgres_sql
semantic_memory:
  llm_model: openai_model
  embedding_model: openai_embedder
{semantic_storage}  config_database: postgres_sql
prompt:
  default_project_categories:
  - profile_prompt
resources:
  databases:
    postgres_sql:
      provider: postgres
      config:
        host: {pg_host}
        port: {pg_port}
        user: {pg_user}
        password: {pg_password}
        db_name: {pg_database}
    qdrant_vectors:
      provider: qdrant
      config:
        host: {qdrant_host}
        port: {qdrant_port}
        grpc_port: {qdrant_grpc_port}
        prefer_grpc: false
        https: false
  embedders:
    openai_embedder:
      provider: openai
      config:
        model: text-embedding-3-small
        api_key: not-used
        dimensions: 1536
  language_models:
    openai_model:
      provider: openai-responses
      config:
        model: gpt-4o-mini
        api_key: not-used
"""


# Each semantic memory backend these containers can serve, with a table its
# storage needs.
_POSTGRES_SEMANTIC_STORAGE = {
    "vector_store": (
        (
            "  storage_backend: vector_store\n"
            "  feature_store: postgres_sql\n"
            "  vector_collection: qdrant_vectors\n"
            "  vector_dimensions: 1536\n"
        ),
        "vector_semantic_feature",
    ),
    "pgvector": (
        "  storage_backend: pgvector\n  database: postgres_sql\n",
        "feature",
    ),
}


@pytest.mark.integration
@pytest.mark.parametrize("backend", sorted(_POSTGRES_SEMANTIC_STORAGE))
def test_check_on_postgres_and_qdrant(
    pg_container, qdrant_container, tmp_path, monkeypatch, backend
):
    pytest.importorskip("qdrant_client", reason="needs the qdrant extra")
    semantic_storage, semantic_table = _POSTGRES_SEMANTIC_STORAGE[backend]
    qdrant = qdrant_container.get_client()
    # The Qdrant container is shared by the test session, and the stores'
    # collection names are fixed: they are deleted here for a fresh install,
    # and left prepared at the end.
    collections = ("event_memory", "semantic_memory")
    for collection in collections:
        if qdrant.collection_exists(collection):
            qdrant.delete_collection(collection)
    # A database of the test's own.
    database = f"memmachine_test_{uuid4().hex}"
    with contextlib.closing(_Postgres(pg_container)) as admin:
        admin.execute(f'CREATE DATABASE "{database}"')
    path = tmp_path / "cfg.yml"
    path.write_text(
        _POSTGRES_AND_QDRANT.format(
            directory=tmp_path,
            semantic_storage=semantic_storage,
            pg_host=pg_container.get_container_host_ip(),
            pg_port=pg_container.get_exposed_port(5432),
            pg_user=pg_container.username,
            pg_password=pg_container.password,
            pg_database=database,
            qdrant_host=qdrant_container.get_container_host_ip(),
            qdrant_port=qdrant_container.exposed_rest_port,
            qdrant_grpc_port=qdrant_container.exposed_grpc_port,
        )
    )
    monkeypatch.setenv("MEMORY_CONFIG", str(path))
    monkeypatch.setattr(LogConf, "apply", lambda _self: None)
    try:
        assert _check(monkeypatch) == 3
        # The check created nothing.
        assert [c for c in collections if qdrant.collection_exists(c)] == []
        with contextlib.closing(_Postgres(pg_container, database)) as connection:
            assert (
                connection.fetch(
                    "SELECT table_name FROM information_schema.tables"
                    " WHERE table_schema = 'public'"
                )
                == []
            )

        assert _run(monkeypatch, "prepare") == 0
        assert _check(monkeypatch) == 0

        for table in ("episodestore", semantic_table):
            with contextlib.closing(_Postgres(pg_container, database)) as connection:
                connection.execute(f'DROP TABLE "{table}" CASCADE')
            assert _check(monkeypatch) == 3, table
            assert _run(monkeypatch, "prepare") == 0
            assert _check(monkeypatch) == 0

        qdrant.delete_collection("event_memory")
        assert _check(monkeypatch) == 3
    finally:
        try:
            _run(monkeypatch, "prepare")
        finally:
            qdrant.close()
            with contextlib.closing(_Postgres(pg_container)) as admin:
                admin.execute(f'DROP DATABASE "{database}" WITH (FORCE)')


class _Postgres:
    """Autocommit statements on the container's PostgreSQL from a synchronous test, on an event loop of its own."""

    def __init__(self, pg_container, database: str | None = None) -> None:
        self._loop = asyncio.new_event_loop()
        self._engine = create_async_engine(
            URL.create(
                "postgresql+asyncpg",
                username=pg_container.username,
                password=pg_container.password,
                host=pg_container.get_container_host_ip(),
                port=int(pg_container.get_exposed_port(5432)),
                database=database or pg_container.dbname,
            ),
            isolation_level="AUTOCOMMIT",
        )

    def execute(self, statement: str) -> None:
        async def execute() -> None:
            async with self._engine.connect() as connection:
                await connection.exec_driver_sql(statement)

        self._loop.run_until_complete(execute())

    def fetch(self, statement: str) -> list[tuple[Any, ...]]:
        async def fetch() -> list[tuple[Any, ...]]:
            async with self._engine.connect() as connection:
                result = await connection.exec_driver_sql(statement)
                return [tuple(row) for row in result]

        return self._loop.run_until_complete(fetch())

    def close(self) -> None:
        self._loop.run_until_complete(self._engine.dispose())
        self._loop.close()
