# conftest.py
import os
import shutil
import subprocess
from importlib.util import find_spec
from unittest.mock import create_autospec
from uuid import uuid4

import pytest
import pytest_asyncio
from neo4j import AsyncGraphDatabase
from neo4j.exceptions import ServiceUnavailable
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from testcontainers.community.milvus import MilvusContainer
from testcontainers.core.wait_strategies import HttpWaitStrategy
from testcontainers.core.waiting_utils import wait_container_is_ready
from testcontainers.neo4j import Neo4jContainer
from testcontainers.postgres import PostgresContainer
from testcontainers.qdrant import QdrantContainer

from memmachine_server.common.configuration.database_conf import QdrantConf
from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.embedder.openai_embedder import (
    OpenAIEmbedder,
    OpenAIEmbedderParams,
)
from memmachine_server.common.episode_store import (
    CountCachingEpisodeStorage,
    EpisodeStorage,
)
from memmachine_server.common.episode_store.episode_sqlalchemy_store import (
    SqlAlchemyEpisodeStore,
)
from memmachine_server.common.language_model import LanguageModel
from memmachine_server.common.language_model.amazon_bedrock_language_model import (
    AmazonBedrockLanguageModel,
    AmazonBedrockLanguageModelParams,
)
from memmachine_server.common.language_model.openai_chat_completions_language_model import (
    OpenAIChatCompletionsLanguageModel,
    OpenAIChatCompletionsLanguageModelParams,
)
from memmachine_server.common.language_model.openai_responses_language_model import (
    OpenAIResponsesLanguageModel,
    OpenAIResponsesLanguageModelParams,
)
from memmachine_server.common.sql import (
    enable_sqlite_explicit_begin,
    enable_sqlite_foreign_keys,
)
from memmachine_server.common.vector_store import VectorStoreSchema
from memmachine_server.common.vector_store.sqlite_vector_store import (
    SQLiteVectorStore,
    SQLiteVectorStoreParams,
)
from memmachine_server.common.vector_store.vector_search_engine.usearch_engine import (
    USearchVectorSearchEngine,
)
from memmachine_server.semantic_memory.config_store.config_store_sqlalchemy import (
    BaseSemanticConfigStore,
    SemanticConfigStorageSqlAlchemy,
)
from memmachine_server.semantic_memory.storage.vector_store_semantic_storage import (
    VectorStoreSemanticStorage,
)
from server_tests.memmachine_server.common.reranker.fake_embedder import FakeEmbedder
from server_tests.memmachine_server.semantic_memory.storage.in_memory_semantic_storage import (
    InMemorySemanticStorage,
)


def is_docker_available() -> bool:
    """Check if Docker daemon is running and accessible."""
    if not shutil.which("docker"):
        return False
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    else:
        return result.returncode == 0


requires_sentence_transformers = pytest.mark.skipif(
    find_spec("sentence_transformers") is None,
    reason="sentence_transformers not installed",
)

requires_docker = pytest.mark.skipif(
    not is_docker_available(),
    reason="Docker is not available",
)


@pytest.fixture
def mock_llm_model():
    return create_autospec(LanguageModel, instance=True)


@pytest.fixture
def mock_llm_embedder():
    return FakeEmbedder()


# Tests that call paid APIs read MEMMACHINE_TEST_* variables only, so keys set
# for other uses never incur spend.
@pytest.fixture(scope="session")
def openai_integration_config():
    open_api_key = os.environ.get("MEMMACHINE_TEST_OPENAI_API_KEY")
    if not open_api_key:
        pytest.skip("MEMMACHINE_TEST_OPENAI_API_KEY environment variable not set")

    return {
        "api_key": open_api_key,
        "llm_model": "gpt-6-luna",
        "embedding_model": "text-embedding-3-small",
    }


@pytest.fixture(scope="session")
def openai_client(openai_integration_config):
    import openai

    return openai.AsyncOpenAI(api_key=openai_integration_config["api_key"])


@pytest.fixture(scope="session")
def openai_embedder(openai_client, openai_integration_config):
    return OpenAIEmbedder(
        OpenAIEmbedderParams(
            client=openai_client,
            model=openai_integration_config["embedding_model"],
            dimensions=1536,
            max_input_length=2000,
        ),
    )


@pytest.fixture(scope="session")
def openai_llm_model(openai_client, openai_integration_config):
    return OpenAIResponsesLanguageModel(
        OpenAIResponsesLanguageModelParams(
            client=openai_client,
            model=openai_integration_config["llm_model"],
        ),
    )


@pytest.fixture(scope="session")
def openai_chat_completions_llm_config():
    ollama_host = os.environ.get("OLLAMA_HOST")
    if not ollama_host:
        pytest.skip("OLLAMA_HOST environment variable not set")

    return {
        "api_url": ollama_host,
        "api_key": "-",
        "model": "qwen3:8b",
    }


@pytest.fixture(scope="session")
def openai_compat_client(openai_chat_completions_llm_config):
    import openai

    openai_compat_client = openai.AsyncOpenAI(
        api_key=openai_chat_completions_llm_config["api_key"],
        base_url=openai_chat_completions_llm_config["api_url"],
    )
    return openai_compat_client


@pytest.fixture(scope="session")
def openai_chat_completions_llm_model(
    openai_compat_client, openai_chat_completions_llm_config
):
    return OpenAIChatCompletionsLanguageModel(
        OpenAIChatCompletionsLanguageModelParams(
            client=openai_compat_client,
            model=openai_chat_completions_llm_config["model"],
        ),
    )


@pytest.fixture(scope="session")
def bedrock_integration_config():
    aws_access_key_id = os.environ.get("MEMMACHINE_TEST_AWS_ACCESS_KEY_ID")
    aws_secret_access_key = os.environ.get("MEMMACHINE_TEST_AWS_SECRET_ACCESS_KEY")
    aws_session_token = os.environ.get("MEMMACHINE_TEST_AWS_SESSION_TOKEN")
    aws_region = os.environ.get("MEMMACHINE_TEST_AWS_REGION")
    if not aws_access_key_id or not aws_secret_access_key or not aws_region:
        pytest.skip(
            "MEMMACHINE_TEST_AWS_ACCESS_KEY_ID, MEMMACHINE_TEST_AWS_SECRET_ACCESS_KEY,"
            " or MEMMACHINE_TEST_AWS_REGION environment variable not set"
        )

    return {
        "aws_access_key_id": aws_access_key_id,
        "aws_secret_access_key": aws_secret_access_key,
        "aws_session_token": aws_session_token,
        "aws_region": aws_region,
    }


@pytest.fixture(scope="session")
def cohere_integration_config():
    cohere_api_key = os.environ.get("MEMMACHINE_TEST_COHERE_API_KEY")
    if not cohere_api_key:
        pytest.skip("MEMMACHINE_TEST_COHERE_API_KEY environment variable not set")

    return {
        "api_key": cohere_api_key,
    }


@pytest.fixture(scope="session")
def cohere_client(cohere_integration_config):
    from cohere import AsyncClientV2

    return AsyncClientV2(api_key=cohere_integration_config["api_key"])


@pytest.fixture(scope="session")
def bedrock_integration_language_model_config(bedrock_integration_config):
    return bedrock_integration_config | {"model": "qwen.qwen3-32b-v1:0"}


@pytest.fixture(scope="session")
def boto3_bedrock_runtime_client(bedrock_integration_config):
    import boto3

    config = bedrock_integration_config

    return boto3.client(
        "bedrock-runtime",
        aws_access_key_id=config["aws_access_key_id"],
        aws_secret_access_key=config["aws_secret_access_key"],
        aws_session_token=config["aws_session_token"],
        region_name=config["aws_region"],
    )


@pytest.fixture(scope="session")
def boto3_bedrock_agent_runtime_client(bedrock_integration_config):
    import boto3

    config = bedrock_integration_config

    return boto3.client(
        "bedrock-agent-runtime",
        aws_access_key_id=config["aws_access_key_id"],
        aws_secret_access_key=config["aws_secret_access_key"],
        aws_session_token=config["aws_session_token"],
        region_name=config["aws_region"],
    )


@pytest.fixture(scope="session")
def bedrock_llm_model(
    boto3_bedrock_runtime_client, bedrock_integration_language_model_config
):
    config = bedrock_integration_language_model_config
    return AmazonBedrockLanguageModel(
        AmazonBedrockLanguageModelParams(
            client=boto3_bedrock_runtime_client,
            model_id=config["model"],
        )
    )


@pytest.fixture(
    params=[
        pytest.param("bedrock", marks=[pytest.mark.integration, pytest.mark.slow]),
        pytest.param("openai", marks=pytest.mark.integration),
        pytest.param("openai_chat_completions", marks=pytest.mark.integration),
    ],
)
def real_llm_model(request):
    match request.param:
        case "bedrock":
            return request.getfixturevalue("bedrock_llm_model")
        case "openai":
            return request.getfixturevalue("openai_llm_model")
        case "openai_chat_completions":
            return request.getfixturevalue("openai_chat_completions_llm_model")
        case _:
            raise ValueError(f"Unknown LLM model type: {request.param}")


@pytest.fixture(scope="session")
def pg_container():
    if not is_docker_available():
        pytest.skip("Docker is not available")
    pytest.importorskip("asyncpg", reason="needs the postgres extra")
    pytest.importorskip("pgvector", reason="needs the postgres extra")
    with PostgresContainer("pgvector/pgvector:pg18") as container:
        yield container


@pytest_asyncio.fixture(scope="session")
async def pg_server(pg_container):
    host = pg_container.get_container_host_ip()
    port = int(pg_container.get_exposed_port(5432))
    database = pg_container.dbname
    user = pg_container.username
    password = pg_container.password

    yield {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "database": database,
    }


@pytest_asyncio.fixture
async def sqlalchemy_pg_engine(pg_server):
    admin_url = URL.create(
        "postgresql+asyncpg",
        username=pg_server["user"],
        password=pg_server["password"],
        host=pg_server["host"],
        port=pg_server["port"],
        database=pg_server["database"],
    )
    database_name = f"memmachine_test_{uuid4().hex}"
    admin_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with admin_engine.connect() as conn:
            await conn.exec_driver_sql(f'CREATE DATABASE "{database_name}"')

        engine = create_async_engine(admin_url.set(database=database_name))
        try:
            yield engine
        finally:
            await engine.dispose()
            async with admin_engine.connect() as conn:
                await conn.exec_driver_sql(
                    f'DROP DATABASE "{database_name}" WITH (FORCE)'
                )
    finally:
        await admin_engine.dispose()


@pytest_asyncio.fixture
async def sqlalchemy_sqlite_engine(tmp_path):
    db_path = tmp_path / "test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    enable_sqlite_foreign_keys(engine)
    enable_sqlite_explicit_begin(engine)

    yield engine
    await engine.dispose()


@pytest.fixture(
    params=[
        "sqlalchemy_sqlite_engine",
        pytest.param("sqlalchemy_pg_engine", marks=pytest.mark.integration),
    ],
)
def sqlalchemy_engine(request):
    return request.getfixturevalue(request.param)


@pytest_asyncio.fixture
async def pgvector_semantic_storage(sqlalchemy_pg_engine):
    # Imported here: it needs pgvector, from the postgres extra.
    from memmachine_server.semantic_memory.storage.sqlalchemy_pgvector_semantic import (
        SqlAlchemyPgVectorSemanticStorage,
    )

    storage = SqlAlchemyPgVectorSemanticStorage(sqlalchemy_pg_engine)
    await storage.prepare()
    await storage.startup()
    yield storage
    await storage.delete_all()
    await storage.cleanup()


@pytest_asyncio.fixture
async def in_memory_semantic_storage():
    store = InMemorySemanticStorage()
    await store.prepare()
    await store.startup()
    yield store
    await store.cleanup()


@pytest.fixture(scope="session")
def neo4j_container():
    if not is_docker_available():
        pytest.skip("Docker is not available")

    class _Neo4jContainer(Neo4jContainer):
        @wait_container_is_ready(ServiceUnavailable)
        def _connect(self) -> None:
            with self.get_driver() as driver:
                driver.verify_connectivity()

    username = "neo4j"
    password = "password"
    with _Neo4jContainer(
        image="neo4j:5.23",
        username=username,
        password=password,
    ) as container:
        yield {
            "uri": container.get_connection_url(),
            "username": username,
            "password": password,
        }


@pytest_asyncio.fixture(scope="session")
async def neo4j_driver(neo4j_container):
    driver = AsyncGraphDatabase.driver(
        neo4j_container["uri"],
        auth=(neo4j_container["username"], neo4j_container["password"]),
    )
    yield driver
    await driver.close()


@pytest_asyncio.fixture
async def sqlite_vector_store_semantic_storage(sqlalchemy_sqlite_engine: AsyncEngine):
    vector_store = SQLiteVectorStore(
        SQLiteVectorStoreParams(
            sqlalchemy_engine=sqlalchemy_sqlite_engine,
            vector_store_name="semantic_memory",
            store_schema=VectorStoreSchema(
                vector_dimensions=2,
                similarity_metric=SimilarityMetric.COSINE,
                indexed_properties={},
            ),
            vector_search_engine_factory=lambda dimensions, metric: (
                USearchVectorSearchEngine(
                    num_dimensions=dimensions, similarity_metric=metric
                )
            ),
        )
    )
    await vector_store.prepare()
    await vector_store.startup()
    partition_uuid = uuid4()
    await vector_store.create_partition(partition_uuid)
    storage = VectorStoreSemanticStorage(
        sqlalchemy_sqlite_engine, await vector_store.get_partition(partition_uuid)
    )
    await storage.prepare()
    await storage.startup()
    yield storage
    await storage.delete_all()
    await storage.cleanup()
    await vector_store.shutdown()


@pytest.fixture(scope="session")
def qdrant_container():
    if not is_docker_available():
        pytest.skip("Docker is not available")
    # New collections default to strict mode as on Qdrant Cloud, where a
    # collection that leaves it on refuses a filter on a key without a payload
    # index.
    container = QdrantContainer(
        image="qdrant/qdrant:v1.19.1",
        env={
            "QDRANT__STORAGE__COLLECTION__STRICT_MODE__ENABLED": "true",
            "QDRANT__STORAGE__COLLECTION__STRICT_MODE__UNINDEXED_FILTERING_RETRIEVE": "false",
            "QDRANT__STORAGE__COLLECTION__STRICT_MODE__UNINDEXED_FILTERING_UPDATE": "false",
            "QDRANT__STORAGE__COLLECTION__STRICT_MODE__MAX_PAYLOAD_INDEX_COUNT": "100",
        },
    )
    with container:
        yield container


@pytest.fixture(scope="session")
def new_qdrant_client(qdrant_container):
    """Build a Qdrant client that times out as a configured store's does."""
    timeout = QdrantConf.model_fields["request_timeout_seconds"].default

    def build(**kwargs):
        return qdrant_container.get_async_client(timeout=timeout, **kwargs)

    return build


@pytest_asyncio.fixture(scope="session")
async def qdrant_client(new_qdrant_client):
    client = new_qdrant_client()
    yield client
    await client.close()


@pytest_asyncio.fixture(scope="session")
async def qdrant_grpc_client(new_qdrant_client):
    client = new_qdrant_client(prefer_grpc=True)
    yield client
    await client.close()


@pytest.fixture(scope="session")
def milvus_container():
    if not is_docker_available():
        pytest.skip("Docker is not available")
    # Milvus refuses embedded etcd unless the deploy mode says standalone, and
    # logs no banner the module's default wait can find; its health endpoint
    # says when it is ready.
    container = MilvusContainer(image="milvusdb/milvus:v2.6.24").with_env(
        "DEPLOY_MODE", "STANDALONE"
    )
    container.waiting_for(HttpWaitStrategy(container.healthcheck_port, "/healthz"))
    with container:
        yield container


@pytest.fixture(
    params=[
        pytest.param("pgvector_semantic_storage", marks=pytest.mark.integration),
        "in_memory_semantic_storage",
        "sqlite_vector_store_semantic_storage",
    ],
)
def semantic_storage(request):
    return request.getfixturevalue(request.param)


@pytest_asyncio.fixture
async def semantic_config_storage(sqlalchemy_engine: AsyncEngine):
    engine = sqlalchemy_engine
    storage = SemanticConfigStorageSqlAlchemy(engine)
    await storage.prepare()
    await storage.startup()

    yield storage

    async with engine.begin() as conn:
        await conn.run_sync(BaseSemanticConfigStore.metadata.drop_all)


@pytest_asyncio.fixture
async def sql_db_episode_storage(sqlalchemy_engine: AsyncEngine):
    engine = sqlalchemy_engine
    storage = SqlAlchemyEpisodeStore(engine)
    await storage.prepare()
    await storage.startup()
    try:
        await storage.delete_episode_messages()
        yield storage
    finally:
        await storage.delete_episode_messages()
        await engine.dispose()


@pytest.fixture
def count_cache_episode_storage(sql_db_episode_storage: EpisodeStorage):
    return CountCachingEpisodeStorage(sql_db_episode_storage)


@pytest.fixture(
    params=["sql_db_episode_storage", "count_cache_episode_storage"],
)
def episode_storage(
    request,
    sql_db_episode_storage: EpisodeStorage,
    count_cache_episode_storage: EpisodeStorage,
):
    match request.param:
        case "sql_db_episode_storage":
            return sql_db_episode_storage
        case "count_cache_episode_storage":
            return count_cache_episode_storage

    pytest.fail("Unknown episode storage type")
