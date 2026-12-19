"""`memmachine-server prepare --check` against PostgreSQL and Qdrant."""

import asyncio
import contextlib
import sys
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import create_async_engine

from memmachine_server.common.configuration.log_conf import LogConf
from memmachine_server.server import app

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
# storage needs and whether `prepare` creates that table again once it is
# dropped. The pgvector backend's tables come from Alembic migrations, which
# have nothing to apply to a database already at their head. The vector store
# backend's table is one no foreign key refers to: dropping a referenced table
# with CASCADE also drops the key on the table referring to it, which
# `prepare` does not add back to a table that exists.
_POSTGRES_SEMANTIC_STORAGE = {
    "vector_store": (
        (
            "  storage_backend: vector_store\n"
            "  feature_store: postgres_sql\n"
            "  vector_collection: qdrant_vectors\n"
            "  vector_dimensions: 1536\n"
        ),
        "vector_semantic_citations",
        True,
    ),
    "pgvector": (
        "  storage_backend: pgvector\n  database: postgres_sql\n",
        "feature",
        False,
    ),
}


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


@pytest.mark.integration
@pytest.mark.parametrize("backend", sorted(_POSTGRES_SEMANTIC_STORAGE))
def test_check_on_postgres_and_qdrant(
    pg_container, qdrant_container, tmp_path, monkeypatch, backend
):
    pytest.importorskip("qdrant_client", reason="needs the qdrant extra")
    semantic_storage, semantic_table, recreated = _POSTGRES_SEMANTIC_STORAGE[backend]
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

        with contextlib.closing(_Postgres(pg_container, database)) as connection:
            connection.execute('DROP TABLE "episodestore" CASCADE')
        assert _check(monkeypatch) == 3
        assert _run(monkeypatch, "prepare") == 0
        assert _check(monkeypatch) == 0

        qdrant.delete_collection("event_memory")
        assert _check(monkeypatch) == 3
        assert _run(monkeypatch, "prepare") == 0
        assert _check(monkeypatch) == 0

        with contextlib.closing(_Postgres(pg_container, database)) as connection:
            connection.execute(f'DROP TABLE "{semantic_table}" CASCADE')
        assert _check(monkeypatch) == 3
        assert _run(monkeypatch, "prepare") == 0
        assert _check(monkeypatch) == (0 if recreated else 3)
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
