"""Resource manager wiring together storage, embedders, and models."""

import asyncio
import logging
from asyncio import Lock
from collections.abc import Iterable

from neo4j import AsyncDriver
from sqlalchemy.ext.asyncio import AsyncEngine

from memmachine_server.common.configuration import Configuration, EpisodeStoreConf
from memmachine_server.common.configuration.mixin_confs import MetricsFactoryIdMixin
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.episode_store import (
    CountCachingEpisodeStorage,
    EpisodeStorage,
)
from memmachine_server.common.episode_store.episode_sqlalchemy_store import (
    SqlAlchemyEpisodeStore,
)
from memmachine_server.common.errors import NotPreparedReport
from memmachine_server.common.language_model import LanguageModel
from memmachine_server.common.metrics_factory import MetricsFactory, OperationTracker
from memmachine_server.common.partition_registry import (
    PartitionedStore,
    PartitionManager,
    PartitionRegistry,
)
from memmachine_server.common.partition_registry.sqlalchemy_partition_registry import (
    SQLAlchemyPartitionRegistry,
    SQLAlchemyPartitionRegistryParams,
)
from memmachine_server.common.reranker import Reranker
from memmachine_server.common.resource_manager.database_manager import DatabaseManager
from memmachine_server.common.resource_manager.embedder_manager import EmbedderManager
from memmachine_server.common.resource_manager.language_model_manager import (
    LanguageModelManager,
)
from memmachine_server.common.resource_manager.reranker_manager import RerankerManager
from memmachine_server.common.resource_manager.semantic_manager import (
    SemanticResourceManager,
)
from memmachine_server.common.session_manager.session_data_manager import (
    SessionDataManager,
)
from memmachine_server.common.session_manager.session_data_manager_sql_impl import (
    SessionDataManagerSQL,
)
from memmachine_server.common.sql_lease_lock import SQLLeaseLockService
from memmachine_server.common.vector_graph_store import VectorGraphStore
from memmachine_server.common.vector_store import VectorStore, VectorStoreSchema
from memmachine_server.episodic_memory.episodic_memory_manager import (
    EpisodicMemoryManager,
    EpisodicMemoryManagerParams,
)
from memmachine_server.episodic_memory.event_memory.segment_store import (
    SegmentStore,
)
from memmachine_server.episodic_memory.event_memory.segment_store.sqlalchemy_segment_store import (
    SQLAlchemySegmentStore,
    SQLAlchemySegmentStoreParams,
)
from memmachine_server.episodic_memory.long_term_memory.service_locator import (
    check_event_memory_storage_prepared,
    prepare_event_memory_storage,
)
from memmachine_server.semantic_memory.semantic_memory import SemanticService
from memmachine_server.semantic_memory.semantic_session_manager import (
    SemanticSessionManager,
)
from memmachine_server.semantic_memory.storage.storage_base import SemanticStorage

logger = logging.getLogger(__name__)

_PARTITION_REGISTRY_PURGE_PAUSE_SECONDS = 1.0


async def _run_purge_rounds_forever(
    partition_manager: PartitionManager,
    partition_namespace: str,
) -> None:
    """Run a partition namespace's purge rounds for as long as the task runs.

    The next call follows a short pause, whether the call ran a round, found
    none due, or raised; a raise is logged. A tombstone whose round failed
    backs off on its own, so the next call moves on to another. Sweepers in
    other processes may run the same namespace's purge rounds at the same
    time.

    A module-level coroutine on purpose: the event loop keeps a pending task
    alive while it sleeps, so the task pins whatever its frame references,
    which for a method would include the resource manager.
    """
    while True:
        try:
            await partition_manager.run_purge_round()
        except Exception:
            logger.exception(
                "Purge round of partition namespace %r failed", partition_namespace
            )
        await asyncio.sleep(_PARTITION_REGISTRY_PURGE_PAUSE_SECONDS)


class ResourceManagerImpl:
    """Concrete resource manager for MemMachine services."""

    def __init__(self, conf: Configuration) -> None:
        """Initialize managers from configuration."""
        self._conf = conf
        self._conf.logging.apply()
        self._database_manager: DatabaseManager = DatabaseManager(
            self._conf.resources.databases.resolve_paths(self._conf.database_directory)
        )
        self._embedder_manager: EmbedderManager = EmbedderManager(
            self._conf.resources.embedders
        )
        self._model_manager: LanguageModelManager = LanguageModelManager(
            self._conf.resources.language_models,
        )
        self._reranker_manager: RerankerManager = RerankerManager(
            self._conf.resources.rerankers,
            embedder_factory=self._embedder_manager,
        )

        self._session_data_manager: SessionDataManager | None = None
        self._sql_lock_service: SQLLeaseLockService | None = None
        self._episodic_memory_manager: EpisodicMemoryManager | None = None

        self._episode_storage: EpisodeStorage | None = None
        self._semantic_manager: SemanticResourceManager | None = None
        self._segment_stores: dict[str, SegmentStore] = {}
        # The (database, partition namespace) pairs whose registry is started
        # and purging.
        self._started_partition_namespaces: set[tuple[str, str]] = set()
        self._partition_registry_purge_tasks: list[asyncio.Task[None]] = []

        self._session_data_manager_lock = Lock()
        self._sql_lock_service_lock = Lock()
        self._episodic_memory_manager_lock = Lock()
        self._episode_storage_lock = Lock()
        self._semantic_manager_lock = Lock()
        self._segment_store_lock = Lock()
        self._partition_registry_lock = Lock()

    async def build(self) -> None:
        """Build all configured resources in parallel."""
        tasks = [
            self._database_manager.build_all(validate=True),
            self._embedder_manager.build_all(),
            self._model_manager.build_all(),
            self._reranker_manager.build_all(),
        ]

        await asyncio.gather(*tasks)

        # TODO: Build semantic storage, episodic storage, and session data storage lazily when actually used

    async def prepare(self) -> None:
        """
        Prepare every store the configuration names.

        Run it with no server using the configured databases, before one
        starts. Each store is prepared without being started, except the
        stores semantic memory opens to create its own partition.
        """
        await (await self._build_session_data_manager()).prepare()
        await (await self._build_sql_lock_service()).prepare()
        await (await self._build_episode_storage()).prepare()
        await prepare_event_memory_storage(self)
        await self._database_manager.prepare_graph_stores()
        await (await self.get_semantic_manager()).prepare()

    async def check_prepared(self, report: NotPreparedReport) -> None:
        """
        Validate every store `prepare` prepares, store for store, changing nothing.

        Each store not prepared is added to the report. Each is built
        unstarted, as `prepare` builds it, and never through a `get_*` method,
        which would start it; semantic memory's manager is built here on an
        unstarted episode store for the same reason.
        """
        await report.validate(
            "Session data manager",
            (await self._build_session_data_manager()).validate_prepared(),
        )
        await report.validate(
            "SQL lease lock",
            (await self._build_sql_lock_service()).validate_prepared(),
        )
        episode_storage = await self._build_episode_storage()
        await report.validate("Episode store", episode_storage.validate_prepared())
        await check_event_memory_storage_prepared(self, report)
        self._database_manager.check_graph_stores_prepared(report)
        await SemanticResourceManager(
            semantic_conf=self._conf.semantic_memory,
            prompt_conf=self._conf.prompt,
            resource_manager=self,
            episode_storage=episode_storage,
        ).check_prepared(report)

    async def close(self) -> None:
        """Close resources and clean up state."""
        purge_tasks = list(self._partition_registry_purge_tasks)
        self._partition_registry_purge_tasks.clear()
        self._started_partition_namespaces.clear()
        segment_stores = list(self._segment_stores.values())
        self._segment_stores.clear()

        for purge_task in purge_tasks:
            purge_task.cancel()
        await asyncio.gather(*purge_tasks, return_exceptions=True)

        tasks = []
        if self._semantic_manager is not None:
            tasks.append(self._semantic_manager.close())

        tasks.extend(segment_store.shutdown() for segment_store in segment_stores)

        tasks.append(self._database_manager.close())

        await asyncio.gather(*tasks)

    async def get_sql_engine(self, name: str, validate: bool = False) -> AsyncEngine:
        """Return a SQL engine by name."""
        return await self._database_manager.async_get_sql_engine(
            name, validate=validate
        )

    async def get_neo4j_driver(self, name: str, validate: bool = False) -> AsyncDriver:
        """Return a Neo4j driver by name."""
        return await self._database_manager.async_get_neo4j_driver(
            name, validate=validate
        )

    async def get_vector_graph_store(self, name: str) -> VectorGraphStore:
        """Return a vector graph store by name."""
        return await self._database_manager.get_vector_graph_store(name)

    async def get_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        """Return the store of one name on a configured vector store."""
        return await self._database_manager.get_vector_store(
            vector_store_id,
            vector_store_name=vector_store_name,
            store_schema=store_schema,
        )

    async def prepare_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> None:
        """Prepare the store of one name on a configured vector store, without starting it."""
        await self._database_manager.prepare_vector_store(
            vector_store_id,
            vector_store_name=vector_store_name,
            store_schema=store_schema,
        )

    async def validate_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> None:
        """Validate the store of one name on a configured vector store, without starting it."""
        await self._database_manager.validate_vector_store(
            vector_store_id,
            vector_store_name=vector_store_name,
            store_schema=store_schema,
        )

    async def get_segment_store(self, name: str) -> SegmentStore:
        """Return a segment store by name, constructing it on first access."""
        if name not in self._segment_stores:
            async with self._segment_store_lock:
                if name not in self._segment_stores:
                    store = await self._build_segment_store(name)
                    await store.startup()
                    self._segment_stores[name] = store
        return self._segment_stores[name]

    async def prepare_segment_store(self, name: str) -> None:
        """Prepare a segment store, without starting it."""
        await (await self._build_segment_store(name)).prepare()

    async def validate_segment_store(self, name: str) -> None:
        """Validate a segment store, without starting it."""
        await (await self._build_segment_store(name)).validate_prepared()

    async def _build_segment_store(self, name: str) -> SegmentStore:
        return SQLAlchemySegmentStore(
            SQLAlchemySegmentStoreParams(
                engine=await self.get_sql_engine(name),
                metrics_factory=await ResourceManagerImpl.get_metrics_factory(
                    "prometheus"
                ),
            ),
        )

    async def get_partition_registry(
        self,
        database: str,
        *,
        partition_namespace: str,
        tombstone_retention_seconds: int,
        partitioned_stores: Iterable[PartitionedStore],
    ) -> PartitionRegistry:
        """Return a started registry of a partition namespace in a database.

        Each call builds a registry. The first call for a namespace in a
        database starts its registry, and runs the namespace's purge rounds
        over that call's `partitioned_stores` in the background until close(),
        with the namespace as their metrics prefix.
        """
        registry = await self.build_partition_registry(
            database,
            partition_namespace=partition_namespace,
            tombstone_retention_seconds=tombstone_retention_seconds,
        )
        key = (database, partition_namespace)
        if key not in self._started_partition_namespaces:
            async with self._partition_registry_lock:
                if key not in self._started_partition_namespaces:
                    await registry.startup()
                    self._started_partition_namespaces.add(key)
                    self._partition_registry_purge_tasks.append(
                        asyncio.create_task(
                            _run_purge_rounds_forever(
                                PartitionManager(
                                    registry,
                                    partitioned_stores,
                                    tracker=OperationTracker(
                                        await ResourceManagerImpl.get_metrics_factory(
                                            "prometheus"
                                        ),
                                        prefix=partition_namespace,
                                    ),
                                ),
                                partition_namespace,
                            )
                        )
                    )
        return registry

    async def build_partition_registry(
        self,
        database: str,
        *,
        partition_namespace: str,
        tombstone_retention_seconds: int,
    ) -> PartitionRegistry:
        """Build a registry of a partition namespace in a database, neither started nor running purge rounds."""
        return SQLAlchemyPartitionRegistry(
            SQLAlchemyPartitionRegistryParams(
                engine=await self.get_sql_engine(database),
                partition_namespace=partition_namespace,
                tombstone_retention_seconds=tombstone_retention_seconds,
            ),
        )

    async def get_embedder(self, name: str) -> Embedder:
        """Return an embedder by name."""
        return await self._embedder_manager.get_embedder(name)

    async def get_language_model(self, name: str) -> LanguageModel:
        """Return a language model by name."""
        return await self._model_manager.get_language_model(name)

    async def get_reranker(self, name: str) -> Reranker:
        """Return a reranker by name."""
        return await self._reranker_manager.get_reranker(name)

    @property
    def config(self) -> Configuration:
        """Return the configuration instance."""
        return self._conf

    async def get_session_data_manager(self) -> SessionDataManager:
        """Lazy-load the session data manager."""
        if self._session_data_manager is None:
            async with self._session_data_manager_lock:
                if self._session_data_manager is None:
                    session_data_manager = await self._build_session_data_manager()
                    await session_data_manager.startup()
                    self._session_data_manager = session_data_manager
        assert self._session_data_manager is not None
        return self._session_data_manager

    async def _build_session_data_manager(self) -> SessionDataManager:
        return SessionDataManagerSQL(
            await self.get_sql_engine(self._conf.session_manager.database),
            metrics_factory=await ResourceManagerImpl.get_metrics_factory("prometheus"),
        )

    async def get_sql_lock_service(self) -> SQLLeaseLockService:
        """Return the SQL lock service backed by the session database."""
        if self._sql_lock_service is None:
            async with self._sql_lock_service_lock:
                if self._sql_lock_service is None:
                    service = await self._build_sql_lock_service()
                    await service.startup()
                    self._sql_lock_service = service
        assert self._sql_lock_service is not None
        return self._sql_lock_service

    async def _build_sql_lock_service(self) -> SQLLeaseLockService:
        return SQLLeaseLockService(
            await self.get_sql_engine(self._conf.session_manager.database)
        )

    async def get_episodic_memory_manager(self) -> EpisodicMemoryManager:
        """Lazy-load the episodic memory manager."""
        if self._episodic_memory_manager is None:
            async with self._episodic_memory_manager_lock:
                if self._episodic_memory_manager is None:
                    session_data_manager = await self.get_session_data_manager()
                    params = EpisodicMemoryManagerParams(
                        instance_cache_size=self._conf.session_manager.instance_cache_size,
                        resource_manager=self,
                        session_data_manager=session_data_manager,
                    )
                    self._episodic_memory_manager = EpisodicMemoryManager(params)
        assert self._episodic_memory_manager is not None
        return self._episodic_memory_manager

    async def get_episode_storage(self) -> EpisodeStorage:
        """Return the episode storage instance."""
        if self._episode_storage is None:
            async with self._episode_storage_lock:
                if self._episode_storage is None:
                    episode_storage = await self._build_episode_storage()
                    await episode_storage.startup()

                    if self._episode_storage_conf().with_count_cache:
                        episode_storage = CountCachingEpisodeStorage(episode_storage)

                    self._episode_storage = episode_storage
        assert self._episode_storage is not None
        return self._episode_storage

    async def _build_episode_storage(self) -> EpisodeStorage:
        return SqlAlchemyEpisodeStore(
            await self.get_sql_engine(self._episode_storage_conf().database),
            metrics_factory=await ResourceManagerImpl.get_metrics_factory("prometheus"),
        )

    def _episode_storage_conf(self) -> EpisodeStoreConf:
        episode_storage_conf = getattr(self._conf, "episode_storage", None)
        if episode_storage_conf is None:
            episode_storage_conf = self._conf.episode_store
        return episode_storage_conf

    async def get_semantic_service(self) -> SemanticService:
        """Return the semantic service manager."""
        semantic_manager = await self.get_semantic_manager()
        return await semantic_manager.get_semantic_service()

    async def get_semantic_manager(self) -> SemanticResourceManager:
        """Return the semantic resource manager, constructing if needed."""
        if self._semantic_manager is None:
            async with self._semantic_manager_lock:
                if self._semantic_manager is None:
                    episode_storage = await self.get_episode_storage()
                    self._semantic_manager = SemanticResourceManager(
                        semantic_conf=self._conf.semantic_memory,
                        prompt_conf=self._conf.prompt,
                        resource_manager=self,
                        episode_storage=episode_storage,
                    )
        assert self._semantic_manager is not None
        return self._semantic_manager

    async def get_semantic_session_manager(self) -> SemanticSessionManager:
        """Return the semantic session manager."""
        semantic_manager = await self.get_semantic_manager()
        return await semantic_manager.get_semantic_session_manager()

    async def get_semantic_storage(self) -> SemanticStorage:
        """Return the semantic storage the semantic service uses."""
        semantic_manager = await self.get_semantic_manager()
        return await semantic_manager.get_semantic_storage()

    @staticmethod
    async def get_metrics_factory(name: str) -> MetricsFactory:
        """Return the metrics factory by name."""
        factory_cache = MetricsFactoryIdMixin(metrics_factory_id=name)
        ret = factory_cache.get_metrics_factory()
        if ret is None:
            raise ValueError(f"MetricsFactory '{name}' could not be created.")
        return ret

    @property
    def embedder_manager(self) -> EmbedderManager:
        """Return the embedder manager."""
        return self._embedder_manager

    @property
    def language_model_manager(self) -> LanguageModelManager:
        """Return the language model manager."""
        return self._model_manager

    @property
    def reranker_manager(self) -> RerankerManager:
        """Return the reranker manager."""
        return self._reranker_manager

    @property
    def database_manager(self) -> DatabaseManager:
        """Return the database manager."""
        return self._database_manager

    def save_config(self, path: str | None = None) -> None:
        """
        Save the current configuration to file.

        This persists any runtime changes made to resources (embedders,
        language models, etc.) back to the configuration file.

        Args:
            path: Optional path to save to. If None, saves to the original
                  configuration file path.

        """
        self._conf.save(path)
