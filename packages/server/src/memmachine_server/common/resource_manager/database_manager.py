"""Manage database engines for SQL, Neo4j, NebulaGraph, and VectorStore backends."""

import asyncio
import logging
import time
from asyncio import Lock
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Self, override

from neo4j import AsyncDriver, AsyncGraphDatabase
from sqlalchemy import event, text
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import (
    AsyncAdaptedQueuePool,
    ConnectionPoolEntry,
    PoolProxiedConnection,
)

from memmachine_server.common.configuration.database_conf import (
    DatabasesConf,
    MilvusConf,
    Neo4jConf,
    QdrantConf,
    SqlAlchemyConf,
    SQLiteVectorStoreConf,
    SQLiteVectorStoreEngine,
    SQLiteVecVectorStoreConf,
)
from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.errors import (
    MilvusConfigurationError,
    Neo4JConfigurationError,
    QdrantConfigurationError,
    SQLConfigurationError,
    VectorStoreConfigurationError,
)
from memmachine_server.common.metrics_factory import MetricsFactory
from memmachine_server.common.optional_dependencies import requires_extra
from memmachine_server.common.sql import (
    enable_sqlite_explicit_begin,
    enable_sqlite_foreign_keys,
)
from memmachine_server.common.vector_graph_store import VectorGraphStore
from memmachine_server.common.vector_graph_store.neo4j_vector_graph_store import (
    Neo4jVectorGraphStore,
    Neo4jVectorGraphStoreParams,
)
from memmachine_server.common.vector_store import VectorStore, VectorStoreSchema
from memmachine_server.common.vector_store.vector_search_engine import (
    VectorSearchEngine,
)

# TYPE_CHECKING is True only when type checkers (mypy, pyright) run, False at runtime.
# This allows type hints without requiring nebulagraph_python or qdrant_client to be
# installed unless those backends are actually used. Imports happen at use sites.
if TYPE_CHECKING:
    from nebulagraph_python.client import NebulaAsyncClient
    from pymilvus import AsyncMilvusClient
    from qdrant_client import AsyncQdrantClient

logger = logging.getLogger(__name__)


def _report_sql_pool_metrics(
    engine: AsyncEngine, *, pool_name: str, metrics_factory: MetricsFactory
) -> None:
    """Report an engine pool's checked-out connections and checkout wait time."""
    pool = engine.pool
    assert isinstance(pool, _TimedCheckoutQueuePool)

    wait_time = metrics_factory.get_histogram(
        "db_client_connection_wait_time_seconds",
        "Time taken to get a connection from the pool",
        label_names=("pool_name",),
    )
    wait_time_labels = {"pool_name": pool_name}
    pool.wait_time_observer = lambda seconds: wait_time.observe(
        seconds, labels=wait_time_labels
    )

    connection_count = metrics_factory.get_gauge(
        "db_client_connection_count",
        "Number of connections in the given state",
        label_names=("pool_name", "state"),
        additive=True,
    )
    used_labels = {"pool_name": pool_name, "state": "used"}
    connection_count.set(0, labels=used_labels)

    @event.listens_for(engine.sync_engine, "checkout")
    def _report_checkout(
        _dbapi_connection: DBAPIConnection,
        _connection_record: ConnectionPoolEntry,
        _connection_proxy: PoolProxiedConnection,
    ) -> None:
        connection_count.set(pool.checkedout(), labels=used_labels)

    @event.listens_for(engine.sync_engine, "checkin")
    def _report_checkin(
        _dbapi_connection: DBAPIConnection | None,
        _connection_record: ConnectionPoolEntry,
    ) -> None:
        # The pool takes the connection back after this event, so it still
        # counts the connection here.
        connection_count.set(pool.checkedout() - 1, labels=used_labels)


def _sql_engine_kwargs(conf: SqlAlchemyConf) -> dict[str, Any]:
    """Build create_async_engine keywords, omitting anything left unset."""
    kwargs: dict[str, Any] = {"echo": False, "future": True}
    for attr in (
        "pool_size",
        "max_overflow",
        "pool_timeout",
        "pool_recycle",
        "pool_pre_ping",
    ):
        value = getattr(conf, attr)
        if value is not None:
            kwargs[attr] = value

    # Gate on the driver, not the dialect: these reach asyncpg.connect() and
    # mean nothing to aiosqlite or aiomysql.
    if conf.driver == "asyncpg":
        connect_args: dict[str, float] = {}
        if conf.command_timeout is not None:
            connect_args["command_timeout"] = conf.command_timeout
        if conf.connect_timeout is not None:
            # asyncpg names the connect deadline `timeout`, and has no
            # `connect_timeout` parameter, so this key cannot be qualified
            # further - it is their spelling, not ours.
            connect_args["timeout"] = conf.connect_timeout
        if connect_args:
            kwargs["connect_args"] = connect_args

    kwargs["poolclass"] = _TimedCheckoutQueuePool
    return kwargs


def _terminate_timed_out_asyncpg_connection(
    _connection: DBAPIConnection,
    entry: ConnectionPoolEntry,
    error: BaseException | None,
) -> None:
    # asyncpg 0.31 waits for a cancellation reply before applying close's timeout.
    # The pool has already discarded this connection, so skip the graceful close.
    if isinstance(error, TimeoutError) and entry.driver_connection is not None:
        entry.driver_connection.terminate()


class _TimedCheckoutQueuePool(AsyncAdaptedQueuePool):
    """Asyncio queue pool that reports how long each checkout takes."""

    # SQLAlchemy names a pool's logger after its class; keep the name and the
    # logging configuration of the pool this one extends.
    _sqla_logger_namespace = "sqlalchemy.pool.impl.AsyncAdaptedQueuePool"

    # Set once the engine has built the pool. A pool that recreate() builds
    # starts without one.
    wait_time_observer: Callable[[float], None] | None = None

    @override
    def connect(self) -> PoolProxiedConnection:
        start = time.perf_counter()
        try:
            return super().connect()
        finally:
            # A checkout that times out has waited longest, so failures count.
            if self.wait_time_observer is not None:
                self.wait_time_observer(time.perf_counter() - start)


class DatabaseManager:
    """Create and manage database backends with lazy initialization."""

    def __init__(self, conf: DatabasesConf) -> None:
        """Initialize with database configuration."""
        self.conf = conf
        self.graph_stores: dict[str, VectorGraphStore] = {}
        # One store per (vector store id, vector store name).
        self.vector_stores: dict[tuple[str, str], VectorStore] = {}
        self.sql_engines: dict[str, AsyncEngine] = {}
        self.neo4j_drivers: dict[str, AsyncDriver] = {}
        # String annotation "NebulaAsyncClient" (forward reference) because the type
        # is only imported under TYPE_CHECKING and doesn't exist at runtime.
        # Type checkers see it, but runtime treats it as a string literal.
        self.nebula_clients: dict[str, NebulaAsyncClient] = {}
        self.qdrant_clients: dict[str, AsyncQdrantClient] = {}
        self.milvus_clients: dict[str, AsyncMilvusClient] = {}
        # SQLAlchemy engines that back SQLite-based vector stores. Tracked
        # separately from `sql_engines` (which holds user-facing relational
        # databases) so vector store internals don't collide with caller names.
        self.vector_store_sql_engines: dict[str, AsyncEngine] = {}

        self._lock = Lock()
        self._neo4j_locks: dict[str, Lock] = {}
        self._sql_locks: dict[str, Lock] = {}
        self._nebula_locks: dict[str, Lock] = {}
        self._qdrant_locks: dict[str, Lock] = {}
        self._milvus_locks: dict[str, Lock] = {}
        self._vector_store_locks: dict[tuple[str, str], Lock] = {}

    async def build_all(self, validate: bool = False) -> Self:
        """
        Eagerly initialize the graph, relational, Qdrant, and Milvus clients.

        Vector stores are built on first use, by `get_vector_store`.
        """
        neo4j_tasks = [
            self.async_get_neo4j_driver(name, validate=validate)
            for name in self.conf.neo4j_confs
        ]
        relation_db_tasks = [
            self.async_get_sql_engine(name, validate=validate)
            for name in self.conf.relational_db_confs
        ]
        nebula_tasks = [
            self.async_get_nebula_client(name, validate=validate)
            for name in self.conf.nebula_graph_confs
        ]
        qdrant_tasks = [
            self.async_get_qdrant_client(name, validate=validate)
            for name in self.conf.qdrant_confs
        ]
        milvus_tasks = [
            self.async_get_milvus_client(name, validate=validate)
            for name in self.conf.milvus_confs
        ]
        # Lazy build will occur in get_* calls, but build_all can trigger them.
        tasks = (
            neo4j_tasks + relation_db_tasks + nebula_tasks + qdrant_tasks + milvus_tasks
        )
        await asyncio.gather(*tasks)

        if validate:
            await asyncio.gather(
                self._validate_neo4j_drivers(),
                self._validate_sql_engines(),
                self._validate_nebula_clients(),
                self._validate_qdrant_clients(),
                self._validate_milvus_clients(),
            )

        return self

    async def close(self) -> None:
        """Close all database connections."""
        async with self._lock:
            tasks = []
            for name, driver in self.neo4j_drivers.items():
                tasks.append(self._close_async_driver(name, driver))
            for name, engine in self.sql_engines.items():
                tasks.append(self._close_async_engine(name, engine))
            for name, engine in self.vector_store_sql_engines.items():
                tasks.append(self._close_async_engine(name, engine))
            for name, client in self.nebula_clients.items():
                tasks.append(self._close_nebula_client(name, client))
            for name, client in self.qdrant_clients.items():
                tasks.append(self._close_qdrant_client(name, client))
            for name, client in self.milvus_clients.items():
                tasks.append(self._close_milvus_client(name, client))
            for (
                vector_store_id,
                vector_store_name,
            ), vector_store in self.vector_stores.items():
                tasks.append(
                    self._shutdown_vector_store(
                        f"{vector_store_id}/{vector_store_name}", vector_store
                    )
                )
            await asyncio.gather(*tasks)
            self.graph_stores.clear()
            self.vector_stores.clear()
            self.neo4j_drivers.clear()
            self.sql_engines.clear()
            self.vector_store_sql_engines.clear()
            self.nebula_clients.clear()
            self.qdrant_clients.clear()
            self.milvus_clients.clear()
            self._neo4j_locks.clear()
            self._sql_locks.clear()
            self._nebula_locks.clear()
            self._qdrant_locks.clear()
            self._milvus_locks.clear()
            self._vector_store_locks.clear()

    @staticmethod
    async def _close_async_driver(name: str, driver: AsyncDriver) -> None:
        try:
            await driver.close()
        except Exception as ex:
            logger.warning("Error closing Neo4j driver '%s': %s", name, ex)

    @staticmethod
    async def _close_async_engine(name: str, engine: AsyncEngine) -> None:
        try:
            await engine.dispose()
        except Exception as ex:
            logger.warning("Error disposing SQL engine '%s': %s", name, ex)

    # --- Neo4j ---

    async def _build_neo4j(self) -> None:
        """
        Eagerly build all Neo4j drivers and graph stores.

        This simply calls the lazy initializer for each configured Neo4j instance.
        """
        tasks = [self.async_get_neo4j_driver(name) for name in self.conf.neo4j_confs]
        if tasks:
            await asyncio.gather(*tasks)

    @staticmethod
    def _build_neo4j_driver_kwargs(conf: Neo4jConf) -> dict[str, Any]:
        """Build keyword arguments for AsyncGraphDatabase.driver from config."""
        kwargs: dict[str, Any] = {
            "uri": conf.get_uri(),
            "auth": (conf.user, conf.password.get_secret_value()),
        }
        optional_fields = (
            "max_connection_pool_size",
            "connection_acquisition_timeout",
            "max_connection_lifetime",
            "liveness_check_timeout",
        )
        for field in optional_fields:
            value = getattr(conf, field)
            if value is not None:
                kwargs[field] = value
        return kwargs

    async def async_get_neo4j_driver(
        self, name: str, validate: bool = False
    ) -> AsyncDriver:
        """Return a Neo4j driver, creating it if necessary (lazy)."""
        if name not in self._neo4j_locks:
            async with self._lock:
                self._neo4j_locks.setdefault(name, Lock())

        async with self._neo4j_locks[name]:
            if name in self.neo4j_drivers:
                return self.neo4j_drivers[name]

            conf = self.conf.neo4j_confs.get(name)
            if not conf:
                raise ValueError(f"Neo4j config '{name}' not found.")

            driver = AsyncGraphDatabase.driver(**self._build_neo4j_driver_kwargs(conf))
            if validate:
                await self.validate_neo4j_driver(name, driver)
            self.neo4j_drivers[name] = driver
            params_kwargs: dict[str, Any] = {
                "driver": driver,
                "force_exact_similarity_search": conf.force_exact_similarity_search,
                "range_index_hierarchies": [["uid"], ["timestamp", "uid"]],
                # Without this the store's OperationTracker receives no factory and
                # every one of its timed operations is silently a no-op, which is
                # why no database latency was observable.
                "metrics_factory": conf.get_metrics_factory(),
            }
            if conf.range_index_creation_threshold is not None:
                params_kwargs["range_index_creation_threshold"] = (
                    conf.range_index_creation_threshold
                )
            if conf.vector_index_creation_threshold is not None:
                params_kwargs["vector_index_creation_threshold"] = (
                    conf.vector_index_creation_threshold
                )

            params = Neo4jVectorGraphStoreParams(**params_kwargs)
            self.graph_stores[name] = Neo4jVectorGraphStore(params)
            return driver

    def get_neo4j_driver(self, name: str) -> AsyncDriver:
        """Sync wrapper to get Neo4j driver lazily."""
        return asyncio.run(self.async_get_neo4j_driver(name, validate=True))

    async def get_vector_graph_store(self, name: str) -> VectorGraphStore:
        """Return a vector graph store, auto-detecting Neo4j or NebulaGraph backend."""
        # Check if it's a Neo4j configuration
        if name in self.conf.neo4j_confs:
            await self.async_get_neo4j_driver(name, validate=True)
            return self.graph_stores[name]

        # Check if it's a NebulaGraph configuration
        if name in self.conf.nebula_graph_confs:
            await self.async_get_nebula_client(name, validate=True)
            return self.graph_stores[name]

        # Not found in either
        raise ValueError(
            f"VectorGraphStore '{name}' not found in neo4j_confs or nebula_graph_confs"
        )

    async def prepare_graph_stores(self) -> None:
        """Prepare every configured graph store."""
        # A Neo4j graph store creates its indexes as its labels grow, so only
        # NebulaGraph stores have anything to create ahead of use.
        for name in self.conf.nebula_graph_confs:
            graph_store = await self.get_vector_graph_store(name)
            await graph_store.prepare()

    @staticmethod
    async def ping_neo4j_driver(driver: AsyncDriver) -> None:
        """
        Ask a Neo4j instance to answer `RETURN 1`, leaving the driver open.

        An error the driver raises when the instance does not answer
        propagates.

        Raises:
            ValueError:
                If the instance answers anything but 1.
        """
        async with driver.session() as session:
            result = await session.run("RETURN 1 AS ok")
            record = await result.single()
        if not record or record["ok"] != 1:
            raise ValueError(f"RETURN 1 answered {record!r}")

    @staticmethod
    async def validate_neo4j_driver(name: str, driver: AsyncDriver) -> None:
        """Validate connectivity to a Neo4j instance."""
        try:
            logger.info("Validating Neo4j driver '%s'", name)
            await DatabaseManager.ping_neo4j_driver(driver)
            logger.info("Neo4j driver '%s' validated successfully", name)
        except Exception as e:
            await driver.close()
            raise Neo4JConfigurationError(
                f"Neo4j config '{name}' failed verification: {e}",
            ) from e

    async def _validate_neo4j_drivers(self) -> None:
        """Validate connectivity to each Neo4j instance."""
        for name, driver in self.neo4j_drivers.items():
            await self.validate_neo4j_driver(name, driver)

    # --- SQL ---

    async def _build_sql_engines(self) -> None:
        """
        Eagerly build all SQL engines.

        This simply calls the lazy initializer for each configured relational DB.
        """
        tasks = [
            self.async_get_sql_engine(name) for name in self.conf.relational_db_confs
        ]
        if tasks:
            await asyncio.gather(*tasks)

    async def async_get_sql_engine(
        self, name: str, validate: bool = False
    ) -> AsyncEngine:
        """Return a SQL engine, creating it if necessary (lazy)."""
        if name not in self._sql_locks:
            async with self._lock:
                self._sql_locks.setdefault(name, Lock())

        async with self._sql_locks[name]:
            if name in self.sql_engines:
                return self.sql_engines[name]

            conf = self.conf.relational_db_confs.get(name)
            if not conf:
                raise ValueError(f"SQL config '{name}' not found.")

            # Only asyncpg comes from the postgres extra; any other driver
            # missing is reported as it is.
            with (
                requires_extra("postgres", f"SQL database '{name}'")
                if conf.driver == "asyncpg"
                else nullcontext()
            ):
                engine = create_async_engine(conf.uri, **_sql_engine_kwargs(conf))
            if conf.driver == "asyncpg":
                event.listen(
                    engine.sync_engine,
                    "invalidate",
                    _terminate_timed_out_asyncpg_connection,
                )
            enable_sqlite_foreign_keys(engine)
            enable_sqlite_explicit_begin(engine)
            _report_sql_pool_metrics(
                engine, pool_name=name, metrics_factory=conf.get_metrics_factory()
            )
            if validate:
                try:
                    await self.validate_sql_engine(name, engine)
                except Exception:
                    # The engine is not stored, so nothing else would dispose
                    # of it.
                    await engine.dispose()
                    raise
            self.sql_engines[name] = engine
            return engine

    def get_sql_engine(self, name: str) -> AsyncEngine:
        """Sync wrapper to get SQL engine lazily."""
        return asyncio.run(self.async_get_sql_engine(name, validate=True))

    @staticmethod
    async def ping_sql_engine(engine: AsyncEngine) -> None:
        """
        Ask a SQL database to answer `SELECT 1`, leaving the engine open.

        An error the driver raises when the database does not answer
        propagates.

        Raises:
            ValueError:
                If the database answers anything but 1.
        """
        async with engine.connect() as conn:
            result = await conn.execute(text("SELECT 1;"))
            row = result.fetchone()
        if not row or row[0] != 1:
            raise ValueError(f"SELECT 1 answered {row!r}")

    @staticmethod
    async def validate_sql_engine(name: str, engine: AsyncEngine) -> None:
        """Validate connectivity for a single SQL engine."""
        try:
            logger.info("Validating SQL engine '%s'", name)
            await DatabaseManager.ping_sql_engine(engine)
            logger.info("SQL engine '%s' validated successfully", name)
        except Exception as e:
            raise SQLConfigurationError(
                f"SQL config '{name}' failed verification: {e}",
            ) from e

    async def _validate_sql_engines(self) -> None:
        """Validate connectivity for each SQL engine."""
        for name, engine in self.sql_engines.items():
            await self.validate_sql_engine(name, engine)

    # --- NebulaGraph ---

    @staticmethod
    async def _close_nebula_client(name: str, client: "NebulaAsyncClient") -> None:
        try:
            await client.close()
        except Exception as ex:
            logger.warning("Error closing NebulaGraph client '%s': %s", name, ex)

    async def async_get_nebula_client(
        self, name: str, validate: bool = False
    ) -> "NebulaAsyncClient":
        """Return a NebulaGraph async client, creating it if necessary (lazy)."""
        if name not in self._nebula_locks:
            async with self._lock:
                self._nebula_locks.setdefault(name, Lock())

        async with self._nebula_locks[name]:
            if name in self.nebula_clients:
                return self.nebula_clients[name]

            conf = self.conf.nebula_graph_confs.get(name)
            if not conf:
                raise ValueError(f"NebulaGraph config '{name}' not found.")

            # Import at use site (not at module level) to make nebulagraph_python
            # an optional dependency - only required if NebulaGraph is actually used.
            # This avoids ImportError for users who only use Neo4j/PostgreSQL.
            with requires_extra("nebula", f"NebulaGraph database '{name}'"):
                from nebulagraph_python.client import (
                    NebulaAsyncClient,
                    SessionConfig,
                    SessionPoolConfig,
                )

            # Create session config
            session_config = SessionConfig(
                schema=conf.schema_name,
                graph=conf.graph_name,
            )

            # Create session pool config
            session_pool_config = SessionPoolConfig(
                size=conf.session_pool_size,
                wait_timeout=conf.session_pool_wait_timeout
                if conf.session_pool_wait_timeout > 0
                else None,
            )

            # Connect to NebulaGraph
            client = await NebulaAsyncClient.connect(
                hosts=conf.get_hosts(),
                username=conf.username,
                password=conf.password.get_secret_value(),
                session_config=session_config,
                session_pool_config=session_pool_config,
            )

            if validate:
                await self.validate_nebula_client(name, client)

            self.nebula_clients[name] = client

            # Create and store VectorGraphStore
            # Import here to avoid circular dependency
            with requires_extra("nebula", f"NebulaGraph database '{name}'"):
                from memmachine_server.common.vector_graph_store.nebula_graph_vector_graph_store import (
                    NebulaGraphVectorGraphStore,
                    NebulaGraphVectorGraphStoreParams,
                )

            params_kwargs: dict[str, Any] = {
                "client": client,
                "schema_name": conf.schema_name,
                "graph_type_name": conf.graph_type_name,
                "graph_name": conf.graph_name,
                "force_exact_similarity_search": conf.force_exact_similarity_search,
                "ann_index_type": conf.ann_index_type,
                "ivf_nlist": conf.ivf_nlist,
                "ivf_nprobe": conf.ivf_nprobe,
                "hnsw_max_degree": conf.hnsw_max_degree,
                "hnsw_ef_construction": conf.hnsw_ef_construction,
                "hnsw_ef_search": conf.hnsw_ef_search,
            }
            if conf.range_index_creation_threshold is not None:
                params_kwargs["range_index_creation_threshold"] = (
                    conf.range_index_creation_threshold
                )
            if conf.vector_index_creation_threshold is not None:
                params_kwargs["vector_index_creation_threshold"] = (
                    conf.vector_index_creation_threshold
                )

            params = NebulaGraphVectorGraphStoreParams(**params_kwargs)
            self.graph_stores[name] = NebulaGraphVectorGraphStore(params)

            return client

    @staticmethod
    async def ping_nebula_client(client: "NebulaAsyncClient") -> None:
        """
        Ask a NebulaGraph instance to answer `RETURN 1`, leaving the client open.

        An error the client raises when the instance does not answer
        propagates.

        Raises:
            ValueError:
                If the instance answers anything but 1.
        """
        result = await client.execute("RETURN 1 AS ok")

        # Extract first row using iteration (consistent with vector_graph_store usage)
        rows = list(result)
        if not rows:
            raise ValueError("Query returned no results")

        ok = rows[0]["ok"]
        # Normalize wrapped values: some versions return ValueWrapper, others return primitives
        ok_value = ok.cast_primitive() if hasattr(ok, "cast_primitive") else ok
        if ok_value != 1:
            raise ValueError(f"RETURN 1 answered {ok_value!r}")

    @staticmethod
    async def validate_nebula_client(name: str, client: "NebulaAsyncClient") -> None:
        """Validate connectivity to a NebulaGraph instance."""
        try:
            logger.info("Validating NebulaGraph client '%s'", name)
            await DatabaseManager.ping_nebula_client(client)
        except Exception as e:
            await client.close()
            raise ValueError(
                f"NebulaGraph config '{name}' failed verification: {e}",
            ) from e
        logger.info("NebulaGraph client '%s' validated successfully", name)

    async def _validate_nebula_clients(self) -> None:
        """Validate connectivity to each NebulaGraph instance."""
        for name, client in self.nebula_clients.items():
            await self.validate_nebula_client(name, client)

    # --- Qdrant ---

    @staticmethod
    async def _close_qdrant_client(name: str, client: "AsyncQdrantClient") -> None:
        try:
            await client.close()
        except Exception as ex:
            logger.warning("Error closing Qdrant client '%s': %s", name, ex)

    async def async_get_qdrant_client(
        self, name: str, validate: bool = False
    ) -> "AsyncQdrantClient":
        """Return a Qdrant async client, creating it if necessary (lazy)."""
        if name not in self._qdrant_locks:
            async with self._lock:
                self._qdrant_locks.setdefault(name, Lock())

        async with self._qdrant_locks[name]:
            if name in self.qdrant_clients:
                return self.qdrant_clients[name]

            conf = self.conf.qdrant_confs.get(name)
            if not conf:
                raise ValueError(f"Qdrant config '{name}' not found.")

            # Import at use site (not at module level) to make qdrant-client
            # an optional dependency — only required if Qdrant is actually used.
            with requires_extra("qdrant", f"Qdrant database '{name}'"):
                import httpx
                from qdrant_client import AsyncQdrantClient

            client_kwargs: dict[str, Any] = {
                "host": conf.host,
                "port": conf.port,
                "grpc_port": conf.grpc_port,
                "prefer_grpc": conf.prefer_grpc,
                "https": conf.https,
                "timeout": conf.request_timeout_seconds,
            }
            if conf.host not in ("localhost", "127.0.0.1"):
                # Qdrant closes idle keep-alive connections about 4.5-5 s
                # after a response by default (its 5 s timer starts from a
                # clock it refreshes every 0.5 s), while httpx keeps them for
                # 5 s, so a pooled connection can already be dead when reused
                # (httpx.ReadError -> HTTP 500). Expire pooled connections
                # earlier, keeping qdrant-client's default pool caps (a bare
                # Limits(keepalive_expiry=...) would make them unlimited) or
                # applying pool_size directly since qdrant-client rejects
                # limits and pool_size together. qdrant-client already
                # disables keep-alive for localhost.
                max_connections = conf.pool_size if conf.pool_size is not None else 100
                max_keepalive = conf.pool_size if conf.pool_size is not None else 20
                client_kwargs["limits"] = httpx.Limits(
                    max_connections=max_connections,
                    max_keepalive_connections=max_keepalive,
                    keepalive_expiry=4.0,
                )
            elif conf.pool_size is not None:
                client_kwargs["pool_size"] = conf.pool_size
            if conf.api_key.get_secret_value():
                client_kwargs["api_key"] = conf.api_key.get_secret_value()

            client = AsyncQdrantClient(**client_kwargs)

            if validate:
                await self.validate_qdrant_client(name, client)

            self.qdrant_clients[name] = client
            return client

    async def _build_qdrant_store(
        self,
        vector_store_id: str,
        conf: QdrantConf,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        client = await self.async_get_qdrant_client(vector_store_id, validate=True)

        with requires_extra("qdrant", f"Qdrant vector store '{vector_store_id}'"):
            from memmachine_server.common.vector_store.qdrant_vector_store import (
                QdrantVectorStore,
                QdrantVectorStoreParams,
            )

        return QdrantVectorStore(
            QdrantVectorStoreParams(
                client=client,
                vector_store_name=vector_store_name,
                store_schema=store_schema,
                metrics_factory=conf.get_metrics_factory(),
            )
        )

    @staticmethod
    async def ping_qdrant_client(client: "AsyncQdrantClient") -> None:
        """
        Ask a Qdrant instance to list its collections, leaving the client open.

        An error the client raises when the instance does not answer
        propagates.
        """
        await client.get_collections()

    @staticmethod
    async def validate_qdrant_client(name: str, client: "AsyncQdrantClient") -> None:
        """Validate connectivity to a Qdrant instance."""
        try:
            logger.info("Validating Qdrant client '%s'", name)
            await DatabaseManager.ping_qdrant_client(client)
            logger.info("Qdrant client '%s' validated successfully", name)
        except Exception as e:
            await client.close()
            raise QdrantConfigurationError(
                f"Qdrant config '{name}' failed verification: {e}",
            ) from e

    async def _validate_qdrant_clients(self) -> None:
        """Validate connectivity to each Qdrant instance."""
        for name, client in self.qdrant_clients.items():
            await self.validate_qdrant_client(name, client)

    # --- Milvus ---

    @staticmethod
    async def _close_milvus_client(name: str, client: "AsyncMilvusClient") -> None:
        try:
            await client.close()
        except Exception as ex:
            logger.warning("Error closing Milvus client '%s': %s", name, ex)

    async def async_get_milvus_client(
        self, name: str, validate: bool = False
    ) -> "AsyncMilvusClient":
        """Return a Milvus client, creating it if necessary (lazy)."""
        if name not in self._milvus_locks:
            async with self._lock:
                self._milvus_locks.setdefault(name, Lock())

        async with self._milvus_locks[name]:
            if name in self.milvus_clients:
                return self.milvus_clients[name]

            conf = self.conf.milvus_confs.get(name)
            if not conf:
                raise ValueError(f"Milvus config '{name}' not found.")

            with requires_extra("milvus", f"Milvus database '{name}'"):
                from pymilvus import AsyncMilvusClient

            # The constructor's timeout bounds connecting and reconnecting;
            # the store passes the same bound to every request it makes.
            client_kwargs: dict[str, Any] = {
                "uri": conf.uri,
                "timeout": conf.request_timeout_seconds,
            }
            token = conf.token.get_secret_value()
            if token:
                client_kwargs["token"] = token
            if conf.db_name:
                client_kwargs["db_name"] = conf.db_name

            client = AsyncMilvusClient(**client_kwargs)

            if validate:
                await self.validate_milvus_client(
                    name,
                    client,
                    request_timeout_seconds=conf.request_timeout_seconds,
                )

            self.milvus_clients[name] = client
            return client

    async def _build_milvus_store(
        self,
        vector_store_id: str,
        conf: MilvusConf,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        client = await self.async_get_milvus_client(vector_store_id, validate=True)

        with requires_extra("milvus", f"Milvus vector store '{vector_store_id}'"):
            from memmachine_server.common.vector_store.milvus_vector_store import (
                MilvusVectorStore,
                MilvusVectorStoreParams,
            )

        return MilvusVectorStore(
            MilvusVectorStoreParams(
                client=client,
                vector_store_name=vector_store_name,
                store_schema=store_schema,
                request_timeout_seconds=conf.request_timeout_seconds,
                max_varchar_length=conf.max_varchar_length,
                purge_batch_size=conf.purge_batch_size,
                metrics_factory=conf.get_metrics_factory(),
            )
        )

    @staticmethod
    async def ping_milvus_client(
        client: "AsyncMilvusClient", *, timeout_seconds: float
    ) -> None:
        """
        Ask a Milvus instance to list its collections, leaving the client open.

        An error the client raises when the instance does not answer within
        `timeout_seconds` propagates.
        """
        await client.list_collections(timeout=timeout_seconds)

    @staticmethod
    async def validate_milvus_client(
        name: str, client: "AsyncMilvusClient", *, request_timeout_seconds: int
    ) -> None:
        """Validate connectivity to a Milvus instance, within the request timeout."""
        try:
            logger.info("Validating Milvus client '%s'", name)
            await DatabaseManager.ping_milvus_client(
                client, timeout_seconds=request_timeout_seconds
            )
            logger.info("Milvus client '%s' validated successfully", name)
        except Exception as e:
            await client.close()
            raise MilvusConfigurationError(
                f"Milvus config '{name}' failed verification: {e}",
            ) from e

    async def _validate_milvus_clients(self) -> None:
        """Validate connectivity to each Milvus instance."""
        for name, client in self.milvus_clients.items():
            await self.validate_milvus_client(
                name,
                client,
                request_timeout_seconds=self.conf.milvus_confs[
                    name
                ].request_timeout_seconds,
            )

    # --- SQLite-backed VectorStores ---

    @staticmethod
    async def _shutdown_vector_store(name: str, vector_store: VectorStore) -> None:
        try:
            await vector_store.shutdown()
        except Exception as ex:
            logger.warning("Error shutting down VectorStore '%s': %s", name, ex)

    @staticmethod
    def _make_sqlite_search_engine_factory(
        conf: SQLiteVectorStoreConf,
    ) -> Callable[[int, SimilarityMetric], VectorSearchEngine]:
        """Build a (ndim, metric) -> VectorSearchEngine factory from config.

        Imports are deferred so the engine packages remain optional unless
        their backend is actually used.
        """
        match conf.vector_search_engine:
            case SQLiteVectorStoreEngine.USEARCH:
                from memmachine_server.common.vector_store.vector_search_engine.usearch_engine import (
                    USearchVectorSearchEngine,
                )

                def usearch_factory(
                    num_dimensions: int, similarity_metric: SimilarityMetric
                ) -> VectorSearchEngine:
                    return USearchVectorSearchEngine(
                        num_dimensions=num_dimensions,
                        similarity_metric=similarity_metric,
                    )

                return usearch_factory
            case SQLiteVectorStoreEngine.HNSWLIB:
                with requires_extra("hnswlib", "the hnswlib vector search engine"):
                    from memmachine_server.common.vector_store.vector_search_engine.hnswlib_engine import (
                        HnswlibVectorSearchEngine,
                    )

                def hnswlib_factory(
                    num_dimensions: int, similarity_metric: SimilarityMetric
                ) -> VectorSearchEngine:
                    return HnswlibVectorSearchEngine(
                        num_dimensions=num_dimensions,
                        similarity_metric=similarity_metric,
                    )

                return hnswlib_factory

    async def _build_sqlite_vector_store(
        self,
        vector_store_id: str,
        conf: SQLiteVectorStoreConf,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        from memmachine_server.common.vector_store.sqlite_vector_store import (
            SQLiteVectorStore,
            SQLiteVectorStoreParams,
        )

        return SQLiteVectorStore(
            SQLiteVectorStoreParams(
                sqlalchemy_engine=self._vector_store_sql_engine(vector_store_id, conf),
                vector_store_name=vector_store_name,
                store_schema=store_schema,
                vector_search_engine_factory=self._make_sqlite_search_engine_factory(
                    conf
                ),
                index_directory=conf.index_directory,
                save_threshold=conf.save_threshold,
            )
        )

    async def _build_sqlite_vec_vector_store(
        self,
        vector_store_id: str,
        conf: SQLiteVecVectorStoreConf,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        with requires_extra(
            "sqlite-vec", f"sqlite-vec vector store '{vector_store_id}'"
        ):
            from memmachine_server.common.vector_store.sqlite_vec_vector_store import (
                SQLiteVecVectorStore,
                SQLiteVecVectorStoreParams,
            )

        return SQLiteVecVectorStore(
            SQLiteVecVectorStoreParams(
                engine=self._vector_store_sql_engine(vector_store_id, conf),
                vector_store_name=vector_store_name,
                store_schema=store_schema,
            )
        )

    def _vector_store_sql_engine(
        self,
        vector_store_id: str,
        conf: SQLiteVectorStoreConf | SQLiteVecVectorStoreConf,
    ) -> AsyncEngine:
        """The engine behind a configured SQLite vector store, shared by its stores."""
        engine = self.vector_store_sql_engines.get(vector_store_id)
        if engine is None:
            engine = create_async_engine(f"sqlite+aiosqlite:///{conf.path}")
            enable_sqlite_explicit_begin(engine)
            enable_sqlite_foreign_keys(engine)
            if isinstance(conf, SQLiteVecVectorStoreConf):
                from memmachine_server.common.vector_store.sqlite_vec_vector_store import (
                    load_sqlite_vec_extension,
                )

                load_sqlite_vec_extension(engine)
            self.vector_store_sql_engines[vector_store_id] = engine
        return engine

    # --- Vector stores ---

    async def get_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        """Return the store of one name on a configured vector store, building it on first use.

        The first call for a name builds the store with the given schema. The
        vector store name keeps stores on one configured vector store apart.

        Raises:
            VectorStoreConfigurationError:
                If the store fails to start.
        """
        key = (vector_store_id, vector_store_name)
        if key not in self._vector_store_locks:
            async with self._lock:
                self._vector_store_locks.setdefault(key, Lock())

        async with self._vector_store_locks[key]:
            store = self.vector_stores.get(key)
            if store is None:
                store = await self._build_vector_store(
                    vector_store_id,
                    vector_store_name,
                    store_schema,
                )
                self.vector_stores[key] = store
            return store

    async def prepare_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> None:
        """Prepare the store of one name on a configured vector store, without starting it."""
        store = await self._construct_vector_store(
            vector_store_id,
            self._vector_store_conf(vector_store_id),
            vector_store_name,
            store_schema,
        )
        await store.prepare()

    def _vector_store_conf(
        self, vector_store_id: str
    ) -> QdrantConf | MilvusConf | SQLiteVectorStoreConf | SQLiteVecVectorStoreConf:
        for confs in (
            self.conf.qdrant_confs,
            self.conf.milvus_confs,
            self.conf.sqlite_vector_store_confs,
            self.conf.sqlite_vec_vector_store_confs,
        ):
            if vector_store_id in confs:
                return confs[vector_store_id]
        raise ValueError(f"VectorStore '{vector_store_id}' not found")

    async def _build_vector_store(
        self,
        vector_store_id: str,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        conf = self._vector_store_conf(vector_store_id)
        try:
            store = await self._construct_vector_store(
                vector_store_id, conf, vector_store_name, store_schema
            )
            await store.startup()
        except Exception as e:
            raise VectorStoreConfigurationError(
                f"Vector store {vector_store_name!r} on '{vector_store_id}' failed to start: {e}",
            ) from e
        return store

    async def _construct_vector_store(
        self,
        vector_store_id: str,
        conf: QdrantConf
        | MilvusConf
        | SQLiteVectorStoreConf
        | SQLiteVecVectorStoreConf,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        """Construct the store of one name on a configured vector store, without starting it."""
        match conf:
            case QdrantConf():
                return await self._build_qdrant_store(
                    vector_store_id, conf, vector_store_name, store_schema
                )
            case MilvusConf():
                return await self._build_milvus_store(
                    vector_store_id, conf, vector_store_name, store_schema
                )
            case SQLiteVectorStoreConf():
                return await self._build_sqlite_vector_store(
                    vector_store_id, conf, vector_store_name, store_schema
                )
            case SQLiteVecVectorStoreConf():
                return await self._build_sqlite_vec_vector_store(
                    vector_store_id, conf, vector_store_name, store_schema
                )
