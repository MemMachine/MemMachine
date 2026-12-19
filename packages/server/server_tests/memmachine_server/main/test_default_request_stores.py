"""
The stores a default request reaches are the stores readiness requires.

`Configuration.required_database_ids()` states, from the configuration alone,
which databases a default add or search (one that names no memory types) on a
new project reaches; readiness answers 503 only for those. These tests drive
the real `MemMachine` request path and record which database ids its database
manager is asked for, so the rule fails here when the code it describes
changes. The required ids are those either request reaches: an add always
writes the episode store, while a search on a new project need not read it.

The database manager serves every SQL database from a SQLite file and every
vector store from sqlite-vec, so the stores above it run unchanged. Only what
has no local backend is faked: the graph store a declarative long-term memory
uses, and the pgvector and Neo4j semantic storages. The getters record the id
either way, so the faked stores still show which database the code asked for.
Embedders and language models are faked; no store choice depends on them.
"""

import asyncio
import contextlib
import sqlite3
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from memmachine_server.common.configuration import (
    Configuration,
    EmbeddersConf,
    EpisodeStoreConf,
    LanguageModelsConf,
    LogConf,
    ResourcesConf,
    SemanticMemoryConf,
    SemanticMemoryStorageBackend,
    SessionManagerConf,
)
from memmachine_server.common.configuration.database_conf import (
    DatabasesConf,
    Neo4jConf,
    SqlAlchemyConf,
    SQLiteVecVectorStoreConf,
)
from memmachine_server.common.configuration.episodic_config import (
    EpisodicMemoryConfPartial,
    LongTermMemoryConfPartial,
    ShortTermMemoryConfPartial,
)
from memmachine_server.common.configuration.reranker_conf import RerankersConf
from memmachine_server.common.episode_store import EpisodeEntry
from memmachine_server.common.errors import ConfigurationError, ResourceNotReadyError
from memmachine_server.common.language_model import LanguageModel
from memmachine_server.common.resource_manager import semantic_manager
from memmachine_server.common.resource_manager.resource_manager import (
    ResourceManagerImpl,
)
from memmachine_server.common.vector_graph_store import VectorGraphStore
from memmachine_server.main.memmachine import (
    MemMachine,
    prepare_memmachine_partition_registry,
)
from memmachine_server.server.api_v2.router import get_memmachine
from memmachine_server.server.app import MemMachineAPI
from server_tests.memmachine_server.common.reranker.fake_embedder import FakeEmbedder
from server_tests.memmachine_server.semantic_memory.storage.in_memory_semantic_storage import (
    InMemorySemanticStorage,
)

_SQL_DATABASES = (
    "db_sessions",
    "db_episodes",
    "db_segments",
    "db_registry",
    "db_semantic",
    "db_features",
    "db_semantic_config",
)
_VECTOR_STORES = ("db_vectors", "db_collection")
_GRAPH_DATABASES = ("db_graph", "db_semantic_graph")


class _EmptyVectorGraphStore(VectorGraphStore):
    """A graph store that keeps nothing and finds nothing."""

    async def add_nodes(self, **kwargs: Any) -> None:
        pass

    async def add_edges(self, **kwargs: Any) -> None:
        pass

    async def search_similar_nodes(self, **kwargs: Any) -> list[Any]:
        return []

    async def search_related_nodes(self, **kwargs: Any) -> list[Any]:
        return []

    async def search_directional_nodes(self, **kwargs: Any) -> list[Any]:
        return []

    async def search_matching_nodes(self, **kwargs: Any) -> list[Any]:
        return []

    async def get_nodes(self, **kwargs: Any) -> list[Any]:
        return []

    async def delete_nodes(self, **kwargs: Any) -> None:
        pass

    async def delete_all_data(self) -> None:
        pass

    async def prepare(self) -> None:
        pass

    async def close(self) -> None:
        pass


class _UnusedLanguageModel(LanguageModel):
    """A language model a default add or search must not call."""

    async def generate_parsed_response(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a default request called a language model")

    async def generate_response(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a default request called a language model")

    async def generate_response_with_token_usage(
        self, *args: Any, **kwargs: Any
    ) -> Any:
        raise AssertionError("a default request called a language model")


@dataclass
class _SessionData:
    org_id: str
    project_id: str

    @property
    def session_key(self) -> str:
        return f"{self.org_id}/{self.project_id}"


def _configuration(
    tmp_path: Path,
    *,
    backend: Literal["declarative", "event"] | None,
    long_term_memory_enabled: bool | None,
    semantic_enabled: bool,
    storage_backend: SemanticMemoryStorageBackend = SemanticMemoryStorageBackend.AUTO,
    episodic_enabled: bool | None = True,
    unset: frozenset[str] = frozenset(),
) -> Configuration:
    """
    A deployment that names both long-term backends' stores and one semantic storage.

    The long-term memory fields `unset` names are left unset.
    """
    long_term_memory: dict[str, Any] = {
        "backend": backend,
        "embedder": "embedder",
        "reranker": "identity",
        "vector_graph_store": "db_graph",
        "vector_store": "db_vectors",
        "segment_store": "db_segments",
        "partition_registry": "db_registry",
    }
    for field in unset:
        long_term_memory[field] = None
    semantic_storage: dict[str, Any] = {
        SemanticMemoryStorageBackend.AUTO: {"database": "db_semantic"},
        SemanticMemoryStorageBackend.PGVECTOR: {"database": "db_semantic"},
        SemanticMemoryStorageBackend.NEO4J: {"database": "db_semantic_graph"},
        SemanticMemoryStorageBackend.VECTOR_STORE: {
            "feature_store": "db_features",
            "vector_collection": "db_collection",
        },
    }[storage_backend]
    semantic_memory = SemanticMemoryConf(
        storage_backend=storage_backend,
        config_database="db_semantic_config",
        llm_model="model",
        embedding_model="embedder",
        **semantic_storage,
    )
    assert semantic_memory.enabled
    semantic_memory.enabled = semantic_enabled
    return Configuration(
        episodic_memory=EpisodicMemoryConfPartial(
            enabled=episodic_enabled,
            long_term_memory_enabled=long_term_memory_enabled,
            long_term_memory=LongTermMemoryConfPartial(**long_term_memory),
            short_term_memory=ShortTermMemoryConfPartial(llm_model="model"),
        ),
        semantic_memory=semantic_memory,
        logging=LogConf(),
        session_manager=SessionManagerConf(database="db_sessions"),
        episode_store=EpisodeStoreConf(database="db_episodes"),
        resources=ResourcesConf(
            databases=DatabasesConf(
                relational_db_confs={
                    name: SqlAlchemyConf(
                        dialect="sqlite",
                        driver="aiosqlite",
                        path=str(tmp_path / f"{name}.db"),
                    )
                    for name in _SQL_DATABASES
                },
                sqlite_vec_vector_store_confs={
                    name: SQLiteVecVectorStoreConf(path=str(tmp_path / f"{name}.db"))
                    for name in _VECTOR_STORES
                },
                neo4j_confs={name: Neo4jConf(host=name) for name in _GRAPH_DATABASES},
            ),
            embedders=EmbeddersConf.parse(
                {
                    "embedders": {
                        "embedder": {
                            "provider": "openai",
                            "config": {
                                "model": "embedding-model",
                                "api_key": "unused",
                                "dimensions": 2,
                            },
                        }
                    }
                }
            ),
            language_models=LanguageModelsConf.parse(
                {
                    "language_models": {
                        "model": {
                            "provider": "openai-responses",
                            "config": {"model": "language-model", "api_key": "unused"},
                        }
                    }
                }
            ),
            rerankers=RerankersConf.parse(
                {"rerankers": {"identity": {"provider": "identity", "config": {}}}}
            ),
        ),
    )


def _resource_manager(
    configuration: Configuration, reached: set[str] | None = None
) -> ResourceManagerImpl:
    """
    A resource manager whose database manager records each database id it is asked for in `reached`.

    SQL databases and vector stores are served from their SQLite files; a graph
    database is served by a store that keeps nothing.
    """
    resources = ResourceManagerImpl(configuration)
    database_manager = resources.database_manager
    record = reached.add if reached is not None else (lambda name: None)
    get_sql_engine = database_manager.async_get_sql_engine
    get_vector_store = database_manager.get_vector_store

    async def async_get_sql_engine(name: str, validate: bool = False) -> Any:
        record(name)
        return await get_sql_engine(name, validate=validate)

    async def async_get_vector_store(vector_store_id: str, **kwargs: Any) -> Any:
        record(vector_store_id)
        return await get_vector_store(vector_store_id, **kwargs)

    async def get_vector_graph_store(name: str) -> VectorGraphStore:
        record(name)
        return _EmptyVectorGraphStore()

    async def async_get_neo4j_driver(name: str, validate: bool = False) -> Any:
        record(name)
        return MagicMock()

    async def unreachable_getter(name: str, validate: bool = False) -> Any:
        raise AssertionError(f"the test serves no store of the kind of {name!r}")

    getters: dict[str, Callable[..., Awaitable[Any]]] = {
        "async_get_sql_engine": async_get_sql_engine,
        "get_vector_store": async_get_vector_store,
        "get_vector_graph_store": get_vector_graph_store,
        "async_get_neo4j_driver": async_get_neo4j_driver,
        "async_get_nebula_client": unreachable_getter,
        "async_get_qdrant_client": unreachable_getter,
        "async_get_milvus_client": unreachable_getter,
    }
    for name, getter in getters.items():
        setattr(database_manager, name, getter)

    async def get_embedder(name: str) -> FakeEmbedder:
        return FakeEmbedder()

    async def get_language_model(name: str) -> LanguageModel:
        return _UnusedLanguageModel()

    for name, getter in (
        ("get_embedder", get_embedder),
        ("get_language_model", get_language_model),
    ):
        setattr(resources, name, getter)
    return resources


async def _reached_by(
    configuration: Configuration,
    request: Literal["add", "search"],
) -> tuple[set[str], Exception | None]:
    """
    Run one default request on a new project and return the database ids it reached, with the error that refused it, if any.

    Each request runs on a fresh `MemMachine`, so nothing another request
    built or cached hides a store this one reaches.
    """
    reached: set[str] = set()
    resources = _resource_manager(configuration, reached)
    memmachine = MemMachine(configuration, resources)
    session = _SessionData(org_id="org", project_id=f"new-project-{request}")
    refusal: Exception | None = None
    try:
        if request == "add":
            await memmachine.add_episodes(
                session,
                [
                    EpisodeEntry(
                        content="I keep my bicycle in the garage.",
                        producer_id="user",
                        producer_role="user",
                    )
                ],
            )
        else:
            await memmachine.query_search(session, query="Where is my bicycle?")
    except Exception as error:
        refusal = error
    finally:
        episodic_memory_manager = resources._episodic_memory_manager
        if episodic_memory_manager is not None:
            # Its instance check wakes every 2 seconds, and closing waits for
            # it; ending it first keeps each case quick.
            episodic_memory_manager._check_instance_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await episodic_memory_manager.close()
        await resources.close()
    return reached, refusal


def _skip_if_sqlite_cannot_load_the_vector_extension(
    configuration: Configuration,
) -> None:
    """Skip a case that opens a SQLite vector store where sqlite3 cannot load extensions."""
    # The vector stores here are real sqlite-vec stores, which need a sqlite3
    # built with extension loading; some Python builds lack it. A case opens
    # one when its requests reach the event backend's vector store, or when
    # semantic memory's storage is a vector store, which the prepare step
    # opens whether or not semantic memory is enabled. The required ids are
    # read before startup resolution, so an event case whose long-term memory
    # resolution turns off is skipped as well.
    if hasattr(sqlite3.Connection, "enable_load_extension"):
        return
    used = configuration.required_database_ids() | {
        configuration.semantic_memory.feature_store,
        configuration.semantic_memory.vector_collection,
    }
    if used & set(_VECTOR_STORES):
        pytest.skip("sqlite3 built without extension loading support")


async def _prepare(configuration: Configuration) -> None:
    """Prepare the stores, as the chart's prepare step does, with getters that record nothing."""
    preparing = _resource_manager(configuration)
    try:
        await preparing.prepare()
        await prepare_memmachine_partition_registry(preparing)
    finally:
        await preparing.close()


def _permutations() -> Iterable[Any]:
    for backend in ("declarative", "event"):
        for long_term_memory_enabled in (True, False):
            for semantic_enabled in (True, False):
                for storage_backend in SemanticMemoryStorageBackend:
                    yield pytest.param(
                        backend,
                        long_term_memory_enabled,
                        semantic_enabled,
                        storage_backend,
                        id=(
                            f"{backend}"
                            f"-ltm_{'on' if long_term_memory_enabled else 'off'}"
                            f"-semantic_{'on' if semantic_enabled else 'off'}"
                            f"-{storage_backend.value}"
                        ),
                    )


@pytest.fixture
def local_semantic_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the pgvector and Neo4j semantic storages from memory, as no local backend runs them."""
    monkeypatch.setattr(
        semantic_manager,
        "_build_pgvector_semantic_storage",
        lambda engine, *, database, storage_backend: InMemorySemanticStorage(),
    )
    monkeypatch.setattr(
        semantic_manager,
        "Neo4jSemanticStorage",
        lambda driver: InMemorySemanticStorage(),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_semantic_storage")
@pytest.mark.parametrize(
    ("backend", "long_term_memory_enabled", "semantic_enabled", "storage_backend"),
    list(_permutations()),
)
async def test_default_requests_on_a_new_project_reach_exactly_the_required_stores(
    tmp_path,
    backend,
    long_term_memory_enabled,
    semantic_enabled,
    storage_backend,
):
    configuration = _configuration(
        tmp_path,
        backend=backend,
        long_term_memory_enabled=long_term_memory_enabled,
        semantic_enabled=semantic_enabled,
        storage_backend=storage_backend,
    )
    _skip_if_sqlite_cannot_load_the_vector_extension(configuration)
    await _prepare(configuration)

    reached_by_add, add_refusal = await _reached_by(configuration, "add")
    reached_by_search, search_refusal = await _reached_by(configuration, "search")
    # Read after MemMachine resolved the configuration, as readiness does.
    required = configuration.required_database_ids()

    assert add_refusal is None
    assert search_refusal is None
    assert reached_by_add <= required
    assert reached_by_search <= required
    assert reached_by_add | reached_by_search == required


_ALWAYS = {"db_sessions", "db_episodes"}
_DECLARATIVE = {"db_graph"}
_EVENT = {"db_vectors", "db_segments", "db_registry"}
_SEMANTIC = {"db_semantic", "db_semantic_config"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_semantic_storage")
@pytest.mark.parametrize(
    ("settings", "required_ids", "refusal"),
    [
        # An unset `long_term_memory_enabled` is on, as a new project's merge
        # resolves it.
        pytest.param(
            {"backend": "declarative", "long_term_memory_enabled": None},
            _ALWAYS | _DECLARATIVE | _EVENT,
            None,
            id="long_term_memory_enabled_unset-declarative",
        ),
        pytest.param(
            {"backend": "event", "long_term_memory_enabled": None},
            _ALWAYS | _EVENT,
            None,
            id="long_term_memory_enabled_unset-event",
        ),
        # An unset backend is declarative.
        pytest.param(
            {"backend": None, "long_term_memory_enabled": True},
            _ALWAYS | _DECLARATIVE | _EVENT,
            None,
            id="backend_unset",
        ),
        pytest.param(
            {"backend": None, "long_term_memory_enabled": None},
            _ALWAYS | _DECLARATIVE | _EVENT,
            None,
            id="backend_and_long_term_memory_enabled_unset",
        ),
        # The event backend needs no reranker, so resolution leaves its
        # long-term memory on.
        pytest.param(
            {
                "backend": "event",
                "long_term_memory_enabled": None,
                "unset": frozenset({"reranker"}),
            },
            _ALWAYS | _EVENT,
            None,
            id="event-no_reranker",
        ),
        # Resolution turns long-term memory off when the declarative backend
        # has no embedder or reranker, or the event backend no embedder or one
        # of its stores. Every episodic request is then refused, because a
        # new project's long-term memory configuration cannot be built.
        pytest.param(
            {
                "backend": "declarative",
                "long_term_memory_enabled": None,
                "unset": frozenset({"embedder"}),
            },
            _ALWAYS,
            ConfigurationError,
            id="declarative-no_embedder",
        ),
        pytest.param(
            {
                "backend": "declarative",
                "long_term_memory_enabled": None,
                "unset": frozenset({"reranker"}),
            },
            _ALWAYS | _EVENT,
            ConfigurationError,
            id="declarative-no_reranker",
        ),
        pytest.param(
            {
                "backend": "event",
                "long_term_memory_enabled": None,
                "unset": frozenset({"embedder"}),
            },
            _ALWAYS,
            ConfigurationError,
            id="event-no_embedder",
        ),
        pytest.param(
            {
                "backend": "event",
                "long_term_memory_enabled": None,
                "unset": frozenset({"segment_store"}),
            },
            _ALWAYS,
            ConfigurationError,
            id="event-no_segment_store",
        ),
        # Episodic memory refuses every request while `enabled` is false or
        # null; omitting the key leaves its default, true.
        pytest.param(
            {
                "backend": "event",
                "long_term_memory_enabled": None,
                "episodic_enabled": False,
            },
            _ALWAYS | _EVENT,
            ResourceNotReadyError,
            id="episodic_memory_disabled",
        ),
        pytest.param(
            {
                "backend": "event",
                "long_term_memory_enabled": None,
                "episodic_enabled": None,
            },
            _ALWAYS | _EVENT,
            ResourceNotReadyError,
            id="episodic_memory_enabled_null",
        ),
        # Semantic memory stays required while episodic memory is off: the
        # add still writes semantic memory beside the refused episodic write,
        # and the search still reads it.
        pytest.param(
            {
                "backend": "event",
                "long_term_memory_enabled": None,
                "episodic_enabled": False,
                "semantic_enabled": True,
            },
            _ALWAYS | _SEMANTIC | _EVENT,
            ResourceNotReadyError,
            id="episodic_memory_disabled-semantic_on",
        ),
        pytest.param(
            {
                "backend": "event",
                "long_term_memory_enabled": None,
                "episodic_enabled": None,
                "semantic_enabled": True,
            },
            _ALWAYS | _SEMANTIC | _EVENT,
            ResourceNotReadyError,
            id="episodic_memory_enabled_null-semantic_on",
        ),
    ],
)
async def test_unset_and_resolved_settings_reach_exactly_the_required_stores(
    tmp_path, settings, required_ids, refusal
):
    options: dict[str, Any] = {"semantic_enabled": False, **settings}
    configuration = _configuration(tmp_path, **options)
    _skip_if_sqlite_cannot_load_the_vector_extension(configuration)
    await _prepare(configuration)

    reached_by_add, add_refusal = await _reached_by(configuration, "add")
    reached_by_search, search_refusal = await _reached_by(configuration, "search")
    required = configuration.required_database_ids()

    assert required == required_ids
    assert reached_by_add <= required
    assert reached_by_search <= required
    assert reached_by_add | reached_by_search == required
    if refusal is None:
        assert add_refusal is None
        assert search_refusal is None
    else:
        # Refused whatever the stores do. An add still writes the episode
        # store and creates the project first, so the required stores are
        # still the ones reached.
        assert isinstance(add_refusal, refusal)
        assert isinstance(search_refusal, refusal)


@pytest.mark.asyncio
async def test_search_refuses_reserved_filter_without_long_term_memory(tmp_path):
    configuration = _configuration(
        tmp_path,
        backend="declarative",
        long_term_memory_enabled=False,
        semantic_enabled=False,
        unset=frozenset({"vector_store", "segment_store", "partition_registry"}),
    )
    resources = ResourceManagerImpl(configuration)
    machine = MemMachine(configuration, resources)
    app = MemMachineAPI()
    app.dependency_overrides[get_memmachine] = lambda: machine
    path = "/api/v2/memories/search"
    payload = {"org_id": "org", "project_id": "project", "query": "hello"}
    try:
        await (await resources._build_session_data_manager()).prepare()
        await (await resources._build_sql_lock_service()).prepare()
        await (await resources._build_episode_storage()).prepare()
        await prepare_memmachine_partition_registry(resources)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                path, json={**payload, "filter": "m.owner = 'memmachine_owner'"}
            )
            assert response.status_code == 200, response.text
            for field in (
                "metadata.memmachine_owner",
                "m.memmachine_owner",
                "metadata.memmachine_ltm_producer_id",
                "metadata.memmachine_em_x",
                "memmachine_ltm_session_key",
            ):
                response = await client.post(
                    path,
                    json={**payload, "filter": f"{field} = 'x'"},
                )
                assert response.status_code == 422, response.text
                assert field in response.text

            response = await client.post(
                path,
                json={
                    **payload,
                    "types": ["semantic"],
                    "filter": "m.owner = 'x' OR NOT m.memmachine_owner IS NULL",
                },
            )
            assert response.status_code == 422, response.text
            assert "m.memmachine_owner" in response.text
    finally:
        await resources.close()
