import importlib.util
import sqlite3
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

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
from memmachine_server.common.optional_dependencies import MissingExtraError
from memmachine_server.common.resource_manager.database_manager import DatabaseManager
from memmachine_server.common.sql import write_connection, write_session
from memmachine_server.common.vector_graph_store import VectorGraphStore
from memmachine_server.common.vector_store import VectorStoreSchema

requires_pymilvus = pytest.mark.skipif(
    importlib.util.find_spec("pymilvus") is None,
    reason="requires pymilvus optional dependency",
)

requires_sqlite_extension_loading = pytest.mark.skipif(
    not hasattr(sqlite3.Connection, "enable_load_extension"),
    reason="sqlite3 built without extension loading support",
)


_SCHEMA = VectorStoreSchema(
    vector_dimensions=3,
    similarity_metric=SimilarityMetric.COSINE,
    indexed_properties={},
)
_STORE: dict[str, Any] = {"vector_store_name": "c", "store_schema": _SCHEMA}


def _empty_vector_store_confs(conf: MagicMock) -> None:
    """Set vector-store-related conf dicts to empty on a DatabasesConf mock."""
    conf.qdrant_confs = {}
    conf.milvus_confs = {}
    conf.sqlite_vector_store_confs = {}
    conf.sqlite_vec_vector_store_confs = {}


@pytest.fixture
def mock_conf():
    """Mock StoragesConf with dummy connection configurations."""
    conf = MagicMock(spec=DatabasesConf)
    conf.neo4j_confs = {
        "neo1": Neo4jConf(
            host="localhost", port=1234, user="neo", password=SecretStr("pw")
        ),
    }
    conf.relational_db_confs = {
        "pg1": SqlAlchemyConf(
            dialect="postgresql",
            driver="asyncpg",
            host="localhost",
            port=5432,
            user="user",
            password=SecretStr("password"),
            db_name="testdb",
        ),
        "sqlite1": SqlAlchemyConf(
            dialect="sqlite",
            driver="aiosqlite",
            path="test.db",
        ),
    }
    conf.sqlite_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)
    return conf


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "driver_module", "names_the_extra"),
    [("pg1", "asyncpg", True), ("sqlite1", "aiosqlite", False)],
)
async def test_a_missing_sql_driver_names_the_postgres_extra_only_for_asyncpg(
    mock_conf, name, driver_module, names_the_extra
):
    builder = DatabaseManager(mock_conf)
    missing = ModuleNotFoundError(
        f"No module named '{driver_module}'", name=driver_module
    )
    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            side_effect=missing,
        ),
        patch(
            "memmachine_server.common.optional_dependencies.missing_distributions",
            return_value=["asyncpg", "pgvector"],
        ),
        pytest.raises(ImportError) as exc_info,
    ):
        await builder.async_get_sql_engine(name)

    assert isinstance(exc_info.value, MissingExtraError) is names_the_extra
    if not names_the_extra:
        assert exc_info.value is missing


@pytest.mark.asyncio
async def test_build_neo4j(mock_conf):
    builder = DatabaseManager(mock_conf)
    await builder._build_neo4j()

    assert "neo1" in builder.graph_stores
    driver = builder.graph_stores["neo1"]
    assert isinstance(driver, VectorGraphStore)


@pytest.mark.asyncio
async def test_validate_neo4j(mock_conf):
    builder = DatabaseManager(mock_conf)

    mock_driver = MagicMock()
    mock_session = AsyncMock()
    mock_result = AsyncMock()
    mock_record = {"ok": 1}

    mock_driver.close = AsyncMock()
    mock_result.single.return_value = mock_record
    mock_session.run.return_value = mock_result

    mock_driver.session.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_driver.session.return_value.__aexit__ = AsyncMock(return_value=None)

    builder.neo4j_drivers = {"neo1": mock_driver}

    await builder._validate_neo4j_drivers()
    mock_session.run.assert_awaited_once_with("RETURN 1 AS ok")


@pytest.mark.asyncio
async def test_neo4j_validation_failure():
    """validate_neo4j_driver closes the driver and raises on failure."""
    mock_driver = MagicMock()
    mock_driver.close = AsyncMock()
    mock_session = AsyncMock()
    mock_session.run = AsyncMock(side_effect=ConnectionError("refused"))
    mock_driver.session.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_driver.session.return_value.__aexit__ = AsyncMock(return_value=None)

    with pytest.raises(Neo4JConfigurationError, match="failed verification"):
        await DatabaseManager.validate_neo4j_driver("neo1", mock_driver)

    mock_driver.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_nebula_validation_failure():
    """validate_nebula_client closes the client and raises on failure."""
    mock_client = AsyncMock()
    mock_client.execute = AsyncMock(side_effect=ConnectionError("refused"))

    with pytest.raises(ValueError, match="failed verification"):
        await DatabaseManager.validate_nebula_client("nebula1", mock_client)

    mock_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_sql_ping_refuses_an_answer_other_than_1():
    row_result = MagicMock()
    row_result.fetchone.return_value = (2,)
    connection = AsyncMock()
    connection.execute = AsyncMock(return_value=row_result)
    engine = MagicMock()
    engine.connect.return_value.__aenter__ = AsyncMock(return_value=connection)
    engine.connect.return_value.__aexit__ = AsyncMock(return_value=None)

    with pytest.raises(ValueError, match="answered"):
        await DatabaseManager.ping_sql_engine(engine)


@pytest.mark.asyncio
async def test_a_neo4j_ping_refuses_an_answer_other_than_1():
    record_result = AsyncMock()
    record_result.single.return_value = {"ok": 2}
    session = AsyncMock()
    session.run = AsyncMock(return_value=record_result)
    driver = MagicMock()
    driver.session.return_value.__aenter__ = AsyncMock(return_value=session)
    driver.session.return_value.__aexit__ = AsyncMock(return_value=None)

    with pytest.raises(ValueError, match="answered"):
        await DatabaseManager.ping_neo4j_driver(driver)


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [[{"ok": 2}], []])
async def test_a_nebula_ping_refuses_an_answer_other_than_1(rows):
    client = AsyncMock()
    client.execute = AsyncMock(return_value=rows)

    with pytest.raises(ValueError, match=r"answered|no results"):
        await DatabaseManager.ping_nebula_client(client)


@pytest.mark.asyncio
async def test_a_sql_engine_that_fails_validation_is_disposed(tmp_path):
    conf = MagicMock(spec=DatabasesConf)
    conf.neo4j_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)
    conf.relational_db_confs = {
        "sqlite1": SqlAlchemyConf(
            dialect="sqlite",
            driver="aiosqlite",
            path=str(tmp_path / "missing_directory" / "sqlite1.db"),
        )
    }
    builder = DatabaseManager(conf)

    with (
        patch.object(AsyncEngine, "dispose", new=AsyncMock()) as dispose,
        pytest.raises(SQLConfigurationError, match="failed verification"),
    ):
        await builder.async_get_sql_engine("sqlite1", validate=True)

    dispose.assert_awaited_once()
    assert "sqlite1" not in builder.sql_engines


@pytest.mark.asyncio
async def test_build_sqlite(mock_conf):
    pytest.importorskip("asyncpg", reason="needs the postgres extra")
    builder = DatabaseManager(mock_conf)
    await builder._build_sql_engines()

    assert "sqlite1" in builder.sql_engines
    assert isinstance(builder.sql_engines["sqlite1"], AsyncEngine)


@pytest.mark.asyncio
async def test_build_and_validate_sqlite(tmp_path):
    conf = MagicMock(spec=DatabasesConf)
    conf.neo4j_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)
    conf.relational_db_confs = {
        "sqlite1": SqlAlchemyConf(
            dialect="sqlite",
            driver="aiosqlite",
            path=str(tmp_path / "sqlite1.db"),
        )
    }
    builder = DatabaseManager(conf)
    await builder.build_all(validate=True)
    # If no exception is raised, validation passed
    assert "sqlite1" in builder.sql_engines
    await builder.close()
    assert "sqlite1" not in builder.sql_engines


@pytest.mark.asyncio
async def test_build_all_without_validation(mock_conf):
    pytest.importorskip("asyncpg", reason="needs the postgres extra")
    builder = DatabaseManager(mock_conf)
    builder_any = cast(Any, builder)
    builder_any._build_neo4j = AsyncMock()
    builder_any._build_sql_engines = AsyncMock()
    builder_any._validate_neo4j_drivers = AsyncMock()
    builder_any._validate_sql_engines = AsyncMock()

    await builder.build_all(validate=False)

    assert "sqlite1" in builder.sql_engines
    assert "pg1" in builder.sql_engines
    assert "neo1" in builder.graph_stores


@pytest.mark.asyncio
async def test_neo4j_pool_lifecycle_kwargs():
    """max_connection_lifetime and liveness_check_timeout are forwarded to the driver."""
    conf = MagicMock(spec=DatabasesConf)
    neo4j_conf = Neo4jConf(
        host="localhost",
        port=7687,
        user="neo4j",
        password=SecretStr("pw"),
        max_connection_lifetime=3000.0,
        liveness_check_timeout=300.0,
    )
    conf.neo4j_confs = {"neo1": neo4j_conf}
    conf.relational_db_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)

    mock_driver = MagicMock()
    mock_driver.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.AsyncGraphDatabase.driver",
            return_value=mock_driver,
        ) as mock_driver_cls,
        patch(
            "memmachine_server.common.resource_manager.database_manager.Neo4jVectorGraphStoreParams",
        ),
        patch(
            "memmachine_server.common.resource_manager.database_manager.Neo4jVectorGraphStore",
        ),
    ):
        builder = DatabaseManager(conf)
        await builder.async_get_neo4j_driver("neo1")

    call_kwargs = mock_driver_cls.call_args.kwargs
    assert call_kwargs["max_connection_lifetime"] == 3000.0
    assert call_kwargs["liveness_check_timeout"] == 300.0


@pytest.mark.asyncio
async def test_sqlalchemy_pool_lifecycle_kwargs(tmp_path):
    """pool_timeout, pool_recycle, and pool_pre_ping are forwarded to create_async_engine."""
    conf = MagicMock(spec=DatabasesConf)
    sql_conf = SqlAlchemyConf(
        dialect="sqlite",
        driver="aiosqlite",
        path=str(tmp_path / "db1.db"),
        pool_timeout=30,
        pool_recycle=3000,
        pool_pre_ping=True,
    )
    conf.neo4j_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)
    conf.relational_db_confs = {"db1": sql_conf}

    with patch(
        "memmachine_server.common.resource_manager.database_manager.create_async_engine",
        wraps=create_async_engine,
    ) as mock_create:
        builder = DatabaseManager(conf)
        await builder.async_get_sql_engine("db1")
        await builder.close()

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["pool_timeout"] == 30
    assert call_kwargs["pool_recycle"] == 3000
    assert call_kwargs["pool_pre_ping"] is True


@pytest.mark.asyncio
async def test_neo4j_pool_lifecycle_kwargs_none_omitted():
    """When pool lifecycle fields are None, they are not forwarded to the driver."""
    conf = MagicMock(spec=DatabasesConf)
    neo4j_conf = Neo4jConf(
        host="localhost",
        port=7687,
        user="neo4j",
        password=SecretStr("pw"),
    )
    conf.neo4j_confs = {"neo1": neo4j_conf}
    conf.relational_db_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)

    mock_driver = MagicMock()
    mock_driver.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.AsyncGraphDatabase.driver",
            return_value=mock_driver,
        ) as mock_driver_cls,
        patch(
            "memmachine_server.common.resource_manager.database_manager.Neo4jVectorGraphStoreParams",
        ),
        patch(
            "memmachine_server.common.resource_manager.database_manager.Neo4jVectorGraphStore",
        ),
    ):
        builder = DatabaseManager(conf)
        await builder.async_get_neo4j_driver("neo1")

    call_kwargs = mock_driver_cls.call_args.kwargs
    assert "max_connection_lifetime" not in call_kwargs
    assert "liveness_check_timeout" not in call_kwargs


@pytest.mark.asyncio
async def test_sqlalchemy_pool_lifecycle_kwargs_none_omitted(tmp_path):
    """When pool lifecycle fields are None, they are not forwarded to create_async_engine."""
    conf = MagicMock(spec=DatabasesConf)
    sql_conf = SqlAlchemyConf(
        dialect="sqlite",
        driver="aiosqlite",
        path=str(tmp_path / "db1.db"),
    )
    conf.neo4j_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)
    conf.relational_db_confs = {"db1": sql_conf}

    with patch(
        "memmachine_server.common.resource_manager.database_manager.create_async_engine",
        wraps=create_async_engine,
    ) as mock_create:
        builder = DatabaseManager(conf)
        await builder.async_get_sql_engine("db1")
        await builder.close()

    call_kwargs = mock_create.call_args.kwargs
    assert "pool_timeout" not in call_kwargs
    assert "pool_recycle" not in call_kwargs
    assert "pool_pre_ping" not in call_kwargs


# --- Qdrant ---


def _qdrant_only_conf() -> MagicMock:
    """Build a DatabasesConf mock with only a Qdrant entry."""
    conf = MagicMock(spec=DatabasesConf)
    conf.neo4j_confs = {}
    conf.relational_db_confs = {}
    conf.nebula_graph_confs = {}
    conf.qdrant_confs = {
        "qdrant1": QdrantConf(
            host="localhost",
            port=6333,
        ),
    }
    conf.milvus_confs = {}
    conf.sqlite_vector_store_confs = {}
    conf.sqlite_vec_vector_store_confs = {}
    return conf


@pytest.mark.asyncio
async def test_qdrant_client_kwargs_forwarded(tmp_path):
    """host, port, grpc_port, prefer_grpc, https, api_key, and request_timeout_seconds are forwarded to AsyncQdrantClient."""
    conf = _qdrant_only_conf()
    conf.qdrant_confs["qdrant1"] = QdrantConf(
        host="qdrant.example.com",
        port=7333,
        grpc_port=7334,
        prefer_grpc=True,
        https=True,
        api_key=SecretStr("secret-key"),
        request_timeout_seconds=7,
    )

    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStore",
        ) as mock_store_cls,
        patch(
            "qdrant_client.AsyncQdrantClient",
            return_value=mock_client,
        ) as mock_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.async_get_qdrant_client("qdrant1")

    call_kwargs = mock_cls.call_args.kwargs
    assert call_kwargs["host"] == "qdrant.example.com"
    assert call_kwargs["port"] == 7333
    assert call_kwargs["grpc_port"] == 7334
    assert call_kwargs["prefer_grpc"] is True
    assert call_kwargs["https"] is True
    assert call_kwargs["timeout"] == 7
    assert call_kwargs["api_key"] == "secret-key"


async def _build_qdrant_client_kwargs(qdrant_conf: QdrantConf, tmp_path) -> dict:
    conf = _qdrant_only_conf()
    conf.qdrant_confs["qdrant1"] = qdrant_conf

    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStore",
        ) as mock_store_cls,
        patch(
            "qdrant_client.AsyncQdrantClient",
            return_value=mock_client,
        ) as mock_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.async_get_qdrant_client("qdrant1")

    return dict(mock_cls.call_args.kwargs)


@pytest.mark.asyncio
async def test_qdrant_pool_size_forwarded(tmp_path):
    """pool_size is forwarded to AsyncQdrantClient when configured."""
    call_kwargs = await _build_qdrant_client_kwargs(
        QdrantConf(host="localhost", pool_size=64),
        tmp_path,
    )

    assert call_kwargs["pool_size"] == 64


@pytest.mark.asyncio
async def test_qdrant_pool_size_omitted_by_default(tmp_path):
    """Unset pool_size keeps the Qdrant client's own default."""
    call_kwargs = await _build_qdrant_client_kwargs(
        QdrantConf(host="localhost"), tmp_path
    )

    assert "pool_size" not in call_kwargs


@pytest.mark.asyncio
async def test_qdrant_api_key_omitted_when_empty(tmp_path):
    """api_key is not forwarded when it is the empty default."""
    conf = _qdrant_only_conf()

    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStore",
        ) as mock_store_cls,
        patch(
            "qdrant_client.AsyncQdrantClient",
            return_value=mock_client,
        ) as mock_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.async_get_qdrant_client("qdrant1")

    assert "api_key" not in mock_cls.call_args.kwargs


@pytest.mark.asyncio
async def test_get_vector_store_builds_a_qdrant_store(tmp_path):
    """get_vector_store builds a QdrantVectorStore of the name and starts it up."""
    conf = _qdrant_only_conf()
    conf.qdrant_confs["qdrant1"] = QdrantConf()

    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStoreParams",
        ) as mock_params_cls,
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStore",
        ) as mock_store_cls,
        patch(
            "qdrant_client.AsyncQdrantClient",
            return_value=mock_client,
        ),
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.get_vector_store("qdrant1", **_STORE)

    mock_params_cls.assert_called_once()
    kwargs = mock_params_cls.call_args.kwargs
    assert kwargs["client"] is mock_client
    assert kwargs["vector_store_name"] == "c"
    assert kwargs["store_schema"] is _SCHEMA
    # Asserted as "not None" rather than pinned to a value: OperationTracker
    # accepts None and then discards every timing without error, so passing the
    # keyword is not the property that matters - passing a factory is.
    assert kwargs["metrics_factory"] is not None
    mock_store_cls.assert_called_once_with(mock_params_cls.return_value)
    mock_store_cls.return_value.startup.assert_awaited_once()
    assert ("qdrant1", "c") in builder.vector_stores


@pytest.mark.asyncio
async def test_get_vector_store_qdrant(tmp_path):
    """get_vector_store returns the VectorStore for a Qdrant config."""
    conf = _qdrant_only_conf()

    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStore",
        ) as mock_store_cls,
        patch(
            "qdrant_client.AsyncQdrantClient",
            return_value=mock_client,
        ),
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        store = await builder.get_vector_store("qdrant1", **_STORE)

    assert store is mock_store_cls.return_value


@pytest.mark.asyncio
async def test_qdrant_config_not_found(tmp_path):
    """async_get_qdrant_client raises ValueError for unknown names."""
    conf = _qdrant_only_conf()
    conf.qdrant_confs = {}
    builder = DatabaseManager(conf)
    with pytest.raises(ValueError, match="Qdrant config 'missing' not found"):
        await builder.async_get_qdrant_client("missing")


@pytest.mark.asyncio
async def test_qdrant_validation_failure():
    """validate_qdrant_client raises QdrantConfigurationError on failure."""
    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(side_effect=ConnectionError("refused"))
    mock_client.close = AsyncMock()

    with pytest.raises(QdrantConfigurationError, match="failed verification"):
        await DatabaseManager.validate_qdrant_client("qdrant1", mock_client)

    mock_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_qdrant_close(tmp_path):
    """close() cleans up Qdrant clients and vector stores."""
    conf = _qdrant_only_conf()

    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStore",
        ) as mock_store_cls,
        patch(
            "qdrant_client.AsyncQdrantClient",
            return_value=mock_client,
        ),
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        mock_store_cls.return_value.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.get_vector_store("qdrant1", **_STORE)

    assert "qdrant1" in builder.qdrant_clients
    assert ("qdrant1", "c") in builder.vector_stores

    await builder.close()

    assert builder.qdrant_clients == {}
    assert builder.vector_stores == {}
    mock_client.close.assert_awaited()


# --- Milvus ---


def _milvus_only_conf() -> MagicMock:
    """Build a DatabasesConf mock with only a Milvus entry."""
    conf = MagicMock(spec=DatabasesConf)
    conf.neo4j_confs = {}
    conf.relational_db_confs = {}
    conf.nebula_graph_confs = {}
    conf.qdrant_confs = {}
    conf.milvus_confs = {
        "milvus1": MilvusConf(uri="http://milvus:19530"),
    }
    conf.sqlite_vector_store_confs = {}
    conf.sqlite_vec_vector_store_confs = {}
    return conf


@pytest.mark.asyncio
@requires_pymilvus
async def test_milvus_client_kwargs_forwarded(tmp_path):
    """uri, token, db_name and the request timeout are forwarded to AsyncMilvusClient."""
    conf = _milvus_only_conf()
    conf.milvus_confs["milvus1"] = MilvusConf(
        uri="https://example.zillizcloud.com",
        token=SecretStr("secret-token"),
        db_name="memory",
        request_timeout_seconds=7,
    )

    mock_client = AsyncMock()
    mock_client.list_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStore",
        ) as mock_store_cls,
        patch("pymilvus.AsyncMilvusClient", return_value=mock_client) as mock_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.async_get_milvus_client("milvus1")

    call_kwargs = mock_cls.call_args.kwargs
    assert call_kwargs["uri"] == "https://example.zillizcloud.com"
    assert call_kwargs["token"] == "secret-token"
    assert call_kwargs["db_name"] == "memory"
    assert call_kwargs["timeout"] == 7


@pytest.mark.asyncio
@requires_pymilvus
async def test_milvus_token_and_db_name_omitted_when_empty(tmp_path):
    """Empty auth and database values are not forwarded."""
    conf = _milvus_only_conf()

    mock_client = AsyncMock()
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStore",
        ) as mock_store_cls,
        patch("pymilvus.AsyncMilvusClient", return_value=mock_client) as mock_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.async_get_milvus_client("milvus1")

    assert mock_cls.call_args.kwargs == {"uri": "http://milvus:19530", "timeout": 30}


@pytest.mark.asyncio
@requires_pymilvus
async def test_get_vector_store_builds_a_milvus_store(tmp_path):
    """get_vector_store builds a MilvusVectorStore of the name and starts it up."""
    conf = _milvus_only_conf()
    conf.milvus_confs["milvus1"] = MilvusConf(
        request_timeout_seconds=7,
        max_varchar_length=2048,
        purge_batch_size=500,
    )

    mock_client = AsyncMock()
    mock_client.list_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStoreParams",
        ) as mock_params_cls,
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStore",
        ) as mock_store_cls,
        patch("pymilvus.AsyncMilvusClient", return_value=mock_client),
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.get_vector_store("milvus1", **_STORE)

    mock_params_cls.assert_called_once_with(
        client=mock_client,
        vector_store_name="c",
        store_schema=_SCHEMA,
        request_timeout_seconds=7,
        max_varchar_length=2048,
        purge_batch_size=500,
        metrics_factory=conf.milvus_confs["milvus1"].get_metrics_factory(),
    )
    mock_store_cls.assert_called_once_with(mock_params_cls.return_value)
    mock_store_cls.return_value.startup.assert_awaited_once()
    assert ("milvus1", "c") in builder.vector_stores


@pytest.mark.asyncio
@requires_pymilvus
async def test_get_vector_store_milvus(tmp_path):
    """get_vector_store returns the VectorStore for a Milvus config."""
    conf = _milvus_only_conf()

    mock_client = AsyncMock()
    mock_client.list_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStore",
        ) as mock_store_cls,
        patch("pymilvus.AsyncMilvusClient", return_value=mock_client),
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        store = await builder.get_vector_store("milvus1", **_STORE)

    assert store is mock_store_cls.return_value


@pytest.mark.asyncio
async def test_milvus_config_not_found(tmp_path):
    """async_get_milvus_client raises ValueError for unknown names."""
    conf = _milvus_only_conf()
    conf.milvus_confs = {}
    builder = DatabaseManager(conf)
    with pytest.raises(ValueError, match="Milvus config 'missing' not found"):
        await builder.async_get_milvus_client("missing")


@pytest.mark.asyncio
async def test_milvus_validation_failure():
    """validate_milvus_client raises MilvusConfigurationError on failure."""
    mock_client = AsyncMock()
    mock_client.list_collections = AsyncMock(side_effect=ConnectionError("refused"))
    mock_client.close = AsyncMock()

    with pytest.raises(MilvusConfigurationError, match="failed verification"):
        await DatabaseManager.validate_milvus_client(
            "milvus1", mock_client, request_timeout_seconds=7
        )

    mock_client.close.assert_awaited_once()


@pytest.mark.asyncio
@requires_pymilvus
async def test_milvus_validation_is_bounded_by_the_request_timeout(tmp_path):
    """The connectivity check carries the configured request timeout, which
    the client's own timeout bounds only for connecting."""
    conf = _milvus_only_conf()
    conf.milvus_confs["milvus1"] = MilvusConf(
        uri="http://milvus.example.com:19530",
        request_timeout_seconds=7,
    )

    mock_client = AsyncMock()
    mock_client.list_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStore",
        ) as mock_store_cls,
        patch("pymilvus.AsyncMilvusClient", return_value=mock_client),
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.async_get_milvus_client("milvus1", validate=True)
        await builder._validate_milvus_clients()

    assert mock_client.list_collections.await_args_list == [
        call(timeout=7),
        call(timeout=7),
    ]


@pytest.mark.asyncio
@requires_pymilvus
async def test_milvus_close(tmp_path):
    """close() cleans up Milvus clients and vector stores."""
    conf = _milvus_only_conf()

    mock_client = AsyncMock()
    mock_client.list_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.milvus_vector_store.MilvusVectorStore",
        ) as mock_store_cls,
        patch("pymilvus.AsyncMilvusClient", return_value=mock_client),
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        mock_store_cls.return_value.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.get_vector_store("milvus1", **_STORE)

    assert "milvus1" in builder.milvus_clients
    assert ("milvus1", "c") in builder.vector_stores

    await builder.close()

    assert builder.milvus_clients == {}
    assert builder.vector_stores == {}
    mock_client.close.assert_awaited()


# --- SQLite-backed VectorStores ---


def _sqlite_vector_store_only_conf(**vs_overrides) -> MagicMock:
    """Build a DatabasesConf mock with only SQLite-based vector store entries."""
    conf = MagicMock(spec=DatabasesConf)
    conf.neo4j_confs = {}
    conf.relational_db_confs = {}
    conf.nebula_graph_confs = {}
    conf.qdrant_confs = {}
    conf.milvus_confs = {}
    conf.sqlite_vector_store_confs = vs_overrides.get("sqlite_vector_store_confs", {})
    conf.sqlite_vec_vector_store_confs = vs_overrides.get(
        "sqlite_vec_vector_store_confs", {}
    )
    return conf


@pytest.mark.asyncio
async def test_sqlite_vector_store_creates_store_and_engine():
    """get_vector_store builds an engine and a store of the name and starts it up."""
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={
            "vs1": SQLiteVectorStoreConf(
                path="vs.db",
                vector_search_engine=SQLiteVectorStoreEngine.USEARCH,
                index_directory="/tmp/vs",
                save_threshold=200,
            )
        }
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ) as mock_create,
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStoreParams",
        ) as mock_params_cls,
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStore",
        ) as mock_store_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        mock_store_cls.return_value.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        store = await builder.get_vector_store("vs1", **_STORE)

    assert store is mock_store_cls.return_value
    mock_create.assert_called_once()
    create_args = mock_create.call_args
    assert create_args.args[0] == "sqlite+aiosqlite:///vs.db"

    params_kwargs = mock_params_cls.call_args.kwargs
    assert params_kwargs["sqlalchemy_engine"] is mock_engine
    assert params_kwargs["vector_store_name"] == "c"
    assert params_kwargs["store_schema"] is _SCHEMA
    assert params_kwargs["index_directory"] == "/tmp/vs"
    assert params_kwargs["save_threshold"] == 200
    assert callable(params_kwargs["vector_search_engine_factory"])

    mock_store_cls.return_value.startup.assert_awaited_once()
    assert ("vs1", "c") in builder.vector_stores
    assert "vs1" in builder.vector_store_sql_engines


@pytest.mark.asyncio
async def test_a_sqlite_relational_engine_takes_the_write_lock_at_begin(tmp_path):
    """A relational SQLite engine is set up for write transactions."""
    path = tmp_path / "relational.db"
    conf = MagicMock(spec=DatabasesConf)
    conf.neo4j_confs = {}
    conf.nebula_graph_confs = {}
    _empty_vector_store_confs(conf)
    conf.relational_db_confs = {
        "sqlite1": SqlAlchemyConf(dialect="sqlite", driver="aiosqlite", path=str(path))
    }
    builder = DatabaseManager(conf)
    engine = await builder.async_get_sql_engine("sqlite1")
    other = create_async_engine(
        f"sqlite+aiosqlite:///{path}", connect_args={"timeout": 0.2}
    )
    try:
        # The write transaction has written nothing, and holds the lock already.
        async with write_connection(engine), other.connect() as connection:
            with pytest.raises(OperationalError):
                await connection.execute(text("CREATE TABLE probe (k INTEGER)"))
    finally:
        await other.dispose()
        await builder.close()


@pytest.mark.asyncio
async def test_a_sqlite_vector_store_engine_takes_the_write_lock_at_begin(tmp_path):
    """The engine behind a configured SQLite vector store is set up for write transactions."""
    path = tmp_path / "vs.db"
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={"vs1": SQLiteVectorStoreConf(path=str(path))}
    )
    builder = DatabaseManager(conf)
    await builder.prepare_vector_store("vs1", **_STORE)
    await builder.get_vector_store("vs1", **_STORE)
    other = create_async_engine(
        f"sqlite+aiosqlite:///{path}", connect_args={"timeout": 0.2}
    )
    try:
        engine = builder.vector_store_sql_engines["vs1"]
        # The write transaction has written nothing, and holds the lock already.
        async with (
            write_session(async_sessionmaker(engine)),
            other.connect() as connection,
        ):
            with pytest.raises(OperationalError):
                await connection.execute(text("CREATE TABLE probe (k INTEGER)"))
    finally:
        await other.dispose()
        await builder.close()


@pytest.mark.asyncio
async def test_a_sqlite_vector_store_engine_enforces_foreign_keys(tmp_path):
    """Every connection of a configured SQLite vector store's engine enforces foreign keys."""
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={
            "vs1": SQLiteVectorStoreConf(path=str(tmp_path / "vs.db"))
        }
    )
    builder = DatabaseManager(conf)
    try:
        await builder.prepare_vector_store("vs1", **_STORE)
        await builder.get_vector_store("vs1", **_STORE)
        engine = builder.vector_store_sql_engines["vs1"]
        async with engine.connect() as connection:
            result = await connection.execute(text("PRAGMA foreign_keys"))
            assert result.scalar_one() == 1
    finally:
        await builder.close()


@requires_sqlite_extension_loading
@pytest.mark.asyncio
async def test_a_sqlite_vec_vector_store_engine_loads_sqlite_vec(tmp_path):
    """Every connection of a configured sqlite-vec vector store's engine has sqlite-vec loaded."""
    pytest.importorskip("sqlite_vec", reason="needs the sqlite-vec extra")
    conf = _sqlite_vector_store_only_conf(
        sqlite_vec_vector_store_confs={
            "vec1": SQLiteVecVectorStoreConf(path=str(tmp_path / "vec.db"))
        }
    )
    builder = DatabaseManager(conf)
    try:
        await builder.get_vector_store("vec1", **_STORE)
        engine = builder.vector_store_sql_engines["vec1"]
        async with engine.connect() as connection:
            result = await connection.execute(text("SELECT vec_version()"))
            assert result.scalar_one()
    finally:
        await builder.close()


@pytest.mark.asyncio
async def test_stores_of_one_sqlite_vector_store_share_its_engine():
    """Two stores on one configured SQLite vector store share its engine."""
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={"vs1": SQLiteVectorStoreConf(path="vs.db")}
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    def build_store(_params: object) -> MagicMock:
        store = MagicMock()
        store.startup = AsyncMock()
        store.shutdown = AsyncMock()
        return store

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ) as mock_create,
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStoreParams",
        ) as mock_params_cls,
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStore",
            side_effect=build_store,
        ),
    ):
        builder = DatabaseManager(conf)
        first = await builder.get_vector_store("vs1", **_STORE)
        second = await builder.get_vector_store(
            "vs1",
            vector_store_name="d",
            store_schema=_SCHEMA,
        )

    assert first is not second
    assert builder.vector_stores == {("vs1", "c"): first, ("vs1", "d"): second}
    assert mock_create.call_count == 1
    assert [
        (params.kwargs["vector_store_name"], params.kwargs["sqlalchemy_engine"])
        for params in mock_params_cls.call_args_list
    ] == [("c", mock_engine), ("d", mock_engine)]


@pytest.mark.asyncio
async def test_sqlite_vector_store_default_engine_is_usearch():
    """When no engine is configured, the factory uses USearch (the default).

    Avoids touching the hnswlib import path so the test runs on CI, where
    hnswlib build caches mismatch CPU across GitHub-hosted runners.
    """
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={"vs1": SQLiteVectorStoreConf(path="vs.db")}
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStoreParams",
        ) as mock_params_cls,
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStore",
        ) as mock_store_cls,
        patch(
            "memmachine_server.common.vector_store.vector_search_engine.usearch_engine.USearchVectorSearchEngine",
        ) as mock_usearch_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        mock_store_cls.return_value.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.get_vector_store("vs1", **_STORE)

        # Invoke the factory the manager passed into params and confirm it
        # routes to the USearch engine.
        from memmachine_server.common.data_types import SimilarityMetric

        factory = mock_params_cls.call_args.kwargs["vector_search_engine_factory"]
        factory(8, SimilarityMetric.COSINE)

    mock_usearch_cls.assert_called_once()


@pytest.mark.asyncio
async def test_sqlite_vector_store_caches_after_first_call():
    """Repeat calls return the same store without rebuilding."""
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={"vs1": SQLiteVectorStoreConf(path="vs.db")}
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ) as mock_create,
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStore",
        ) as mock_store_cls,
    ):
        store = mock_store_cls.return_value
        store.startup = AsyncMock()
        store.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        first = await builder.get_vector_store("vs1", **_STORE)
        second = await builder.get_vector_store("vs1", **_STORE)

    assert first is second
    assert mock_create.call_count == 1
    mock_store_cls.return_value.startup.assert_awaited_once()


@pytest.mark.asyncio
async def test_sqlite_vector_store_startup_failure_keeps_no_store():
    """If startup() fails, no store is kept; the configured vector store's engine stays for close()."""
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={"vs1": SQLiteVectorStoreConf(path="vs.db")}
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStore",
        ) as mock_store_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock(
            side_effect=RuntimeError("boom")
        )
        builder = DatabaseManager(conf)
        with pytest.raises(VectorStoreConfigurationError, match="failed to start"):
            await builder.get_vector_store("vs1", **_STORE)

    assert ("vs1", "c") not in builder.vector_stores
    mock_engine.dispose.assert_not_awaited()
    await builder.close()
    mock_engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_sqlite_vec_vector_store_creates_store_and_engine():
    """get_vector_store builds an engine and a sqlite-vec store of the name."""
    pytest.importorskip("sqlite_vec", reason="needs the sqlite-vec extra")
    conf = _sqlite_vector_store_only_conf(
        sqlite_vec_vector_store_confs={"vec1": SQLiteVecVectorStoreConf(path="vec.db")}
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ) as mock_create,
        patch(
            "memmachine_server.common.vector_store.sqlite_vec_vector_store.SQLiteVecVectorStoreParams",
        ) as mock_params_cls,
        patch(
            "memmachine_server.common.vector_store.sqlite_vec_vector_store.SQLiteVecVectorStore",
        ) as mock_store_cls,
        patch(
            "memmachine_server.common.vector_store.sqlite_vec_vector_store.load_sqlite_vec_extension",
        ) as mock_load,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        mock_store_cls.return_value.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        store = await builder.get_vector_store("vec1", **_STORE)

    assert store is mock_store_cls.return_value
    mock_load.assert_called_once_with(mock_engine)
    create_args = mock_create.call_args
    assert create_args.args[0] == "sqlite+aiosqlite:///vec.db"

    params_kwargs = mock_params_cls.call_args.kwargs
    assert params_kwargs["engine"] is mock_engine
    assert params_kwargs["vector_store_name"] == "c"
    assert params_kwargs["store_schema"] is _SCHEMA

    mock_store_cls.return_value.startup.assert_awaited_once()
    assert ("vec1", "c") in builder.vector_stores
    assert "vec1" in builder.vector_store_sql_engines


@pytest.mark.asyncio
async def test_get_vector_store_dispatches_to_sqlite_backends():
    """get_vector_store routes to the right SQLite-backed builder."""
    pytest.importorskip("sqlite_vec", reason="needs the sqlite-vec extra")
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={"vs1": SQLiteVectorStoreConf(path="vs.db")},
        sqlite_vec_vector_store_confs={"vec1": SQLiteVecVectorStoreConf(path="vec.db")},
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStore",
        ) as mock_vs_cls,
        patch(
            "memmachine_server.common.vector_store.sqlite_vec_vector_store.SQLiteVecVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vec_vector_store.SQLiteVecVectorStore",
        ) as mock_vec_cls,
        patch(
            "memmachine_server.common.vector_store.sqlite_vec_vector_store.load_sqlite_vec_extension",
        ),
    ):
        mock_vs_cls.return_value.startup = AsyncMock()
        mock_vs_cls.return_value.shutdown = AsyncMock()
        mock_vec_cls.return_value.startup = AsyncMock()
        mock_vec_cls.return_value.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        vs = await builder.get_vector_store("vs1", **_STORE)
        vec = await builder.get_vector_store("vec1", **_STORE)

    assert vs is mock_vs_cls.return_value
    assert vec is mock_vec_cls.return_value


@pytest.mark.asyncio
async def test_get_vector_store_unknown_name_raises():
    conf = _sqlite_vector_store_only_conf()
    builder = DatabaseManager(conf)
    with pytest.raises(ValueError, match="VectorStore 'missing' not found"):
        await builder.get_vector_store("missing", **_STORE)


@pytest.mark.asyncio
async def test_close_disposes_vector_store_engines_and_shuts_down_stores():
    """close() shuts down vector stores and disposes their engines."""
    conf = _sqlite_vector_store_only_conf(
        sqlite_vector_store_confs={"vs1": SQLiteVectorStoreConf(path="vs.db")}
    )

    mock_engine = MagicMock(spec=AsyncEngine)
    mock_engine.dispose = AsyncMock()

    with (
        patch(
            "memmachine_server.common.resource_manager.database_manager.create_async_engine",
            return_value=mock_engine,
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.sqlite_vector_store.SQLiteVectorStore",
        ) as mock_store_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        mock_store_cls.return_value.shutdown = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.get_vector_store("vs1", **_STORE)

        assert ("vs1", "c") in builder.vector_stores
        assert "vs1" in builder.vector_store_sql_engines

        await builder.close()

    assert builder.vector_stores == {}
    assert builder.vector_store_sql_engines == {}
    mock_store_cls.return_value.shutdown.assert_awaited_once()
    mock_engine.dispose.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host", "expect_limits"),
    [("qdrant.example.com", True), ("localhost", False)],
)
async def test_qdrant_client_keepalive_expiry_below_server_timeout(host, expect_limits):
    """Remote hosts get a keep-alive expiry under Qdrant's ~5 s idle close."""
    conf = _qdrant_only_conf()
    conf.qdrant_confs["qdrant1"] = QdrantConf(host=host, port=6333)

    mock_client = AsyncMock()
    mock_client.get_collections = AsyncMock(return_value=[])
    mock_client.close = AsyncMock()

    with (
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStoreParams",
        ),
        patch(
            "memmachine_server.common.vector_store.qdrant_vector_store.QdrantVectorStore",
        ) as mock_store_cls,
        patch(
            "qdrant_client.AsyncQdrantClient",
            return_value=mock_client,
        ) as mock_cls,
    ):
        mock_store_cls.return_value.startup = AsyncMock()
        builder = DatabaseManager(conf)
        await builder.async_get_qdrant_client("qdrant1")

    call_kwargs = mock_cls.call_args.kwargs
    if expect_limits:
        limits = call_kwargs["limits"]
        assert limits.keepalive_expiry < 5
        assert limits.max_connections == 100
        assert limits.max_keepalive_connections == 20
    else:
        assert "limits" not in call_kwargs


@pytest.mark.asyncio
async def test_qdrant_remote_host_with_pool_size_uses_limits(tmp_path):
    """Remote host with pool_size sets both caps in limits without passing pool_size."""
    call_kwargs = await _build_qdrant_client_kwargs(
        QdrantConf(host="qdrant.example.com", pool_size=64),
        tmp_path,
    )

    assert "pool_size" not in call_kwargs
    limits = call_kwargs["limits"]
    assert limits.max_connections == 64
    assert limits.max_keepalive_connections == 64
    assert limits.keepalive_expiry == 4.0


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("pre_ping", [False, True])
async def test_command_timeout_does_not_wait_for_postgres_recovery(pg_server, pre_ping):
    import asyncio

    forwarding = asyncio.Event()
    forwarding.set()

    async def relay(reader, writer):
        try:
            while data := await reader.read(65536):
                await forwarding.wait()
                writer.write(data)
                await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()

    async def proxy(reader, writer):
        upstream, downstream = await asyncio.open_connection(
            pg_server["host"], pg_server["port"]
        )
        await asyncio.gather(relay(reader, downstream), relay(upstream, writer))

    async with await asyncio.start_server(proxy, "127.0.0.1", 0) as server:
        conf = SqlAlchemyConf(
            dialect="postgresql",
            driver="asyncpg",
            host="127.0.0.1",
            port=server.sockets[0].getsockname()[1],
            user=pg_server["user"],
            password=SecretStr(pg_server["password"]),
            db_name=pg_server["database"],
            command_timeout=0.5,
            pool_pre_ping=pre_ping,
        )
        manager = DatabaseManager(DatabasesConf(relational_db_confs={"semantic": conf}))
        engine = await manager.async_get_sql_engine("semantic")
        try:

            async def query():
                async with engine.connect() as connection:
                    return await connection.scalar(text("SELECT 1"))

            assert await query() == 1
            forwarding.clear()
            task = asyncio.create_task(query())
            try:
                done, _ = await asyncio.wait({task}, timeout=0.9)
            finally:
                forwarding.set()
            with pytest.raises(TimeoutError):
                await task
            assert done, "the timed-out checkout waited for PostgreSQL to recover"
            assert await query() == 1
        finally:
            await manager.close()
