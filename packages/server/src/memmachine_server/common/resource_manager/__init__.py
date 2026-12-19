"""Protocols for accessing shared MemMachine resources."""

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from neo4j import AsyncDriver
from sqlalchemy.ext.asyncio import AsyncEngine

from memmachine_server.common.configuration import Configuration
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.episode_store import EpisodeStorage
from memmachine_server.common.language_model import LanguageModel
from memmachine_server.common.metrics_factory import MetricsFactory
from memmachine_server.common.partition_registry import (
    PartitionedStore,
    PartitionRegistry,
)
from memmachine_server.common.reranker import Reranker
from memmachine_server.common.session_manager.session_data_manager import (
    SessionDataManager,
)
from memmachine_server.common.sql_lease_lock import SQLLeaseLockService
from memmachine_server.common.vector_graph_store import VectorGraphStore
from memmachine_server.common.vector_store import VectorStore, VectorStoreSchema
from memmachine_server.episodic_memory.event_memory.segment_store import (
    SegmentStore,
)


@runtime_checkable
class CommonResourceManager(Protocol):
    """Protocol for constructing and retrieving shared resources."""

    async def build(self) -> None:
        """Construct underlying resource instances."""
        raise NotImplementedError

    async def close(self) -> None:
        """Release resources and close connections."""
        raise NotImplementedError

    async def get_sql_engine(self, name: str, validate: bool = False) -> AsyncEngine:
        """Return the SQL engine by name."""
        raise NotImplementedError

    async def get_neo4j_driver(self, name: str, validate: bool = False) -> AsyncDriver:
        """Return the Neo4j driver by name."""
        raise NotImplementedError

    async def get_vector_graph_store(self, name: str) -> VectorGraphStore:
        """Return the vector graph store by name."""
        raise NotImplementedError

    async def get_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> VectorStore:
        """Return the store of one name on a configured vector store."""
        raise NotImplementedError

    async def prepare_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> None:
        """Prepare the store of one name on a configured vector store."""
        raise NotImplementedError

    async def validate_vector_store(
        self,
        vector_store_id: str,
        *,
        vector_store_name: str,
        store_schema: VectorStoreSchema,
    ) -> None:
        """Validate the store of one name on a configured vector store, without starting it."""
        raise NotImplementedError

    async def get_segment_store(self, name: str) -> SegmentStore:
        """Return the segment store by name."""
        raise NotImplementedError

    async def prepare_segment_store(self, name: str) -> None:
        """Prepare the segment store of the given name."""
        raise NotImplementedError

    async def validate_segment_store(self, name: str) -> None:
        """Validate the segment store of the given name, without starting it."""
        raise NotImplementedError

    async def get_partition_registry(
        self,
        database: str,
        *,
        partition_namespace: str,
        tombstone_retention_seconds: int,
        partitioned_stores: Iterable[PartitionedStore],
    ) -> PartitionRegistry:
        """
        Return a started registry of a partition namespace in a database.

        The first call for a namespace in a database starts its registry, and
        runs the namespace's purge rounds over that call's `partitioned_stores`
        in the background for as long as the resource manager is open, with the
        namespace as their metrics prefix.
        """
        raise NotImplementedError

    async def build_partition_registry(
        self,
        database: str,
        *,
        partition_namespace: str,
        tombstone_retention_seconds: int,
    ) -> PartitionRegistry:
        """Build a registry of a partition namespace in a database, neither started nor running purge rounds."""
        raise NotImplementedError

    async def get_embedder(self, name: str) -> Embedder:
        """Return the embedder by name."""
        raise NotImplementedError

    async def get_language_model(self, name: str) -> LanguageModel:
        """Return the language model by name."""
        raise NotImplementedError

    async def get_reranker(self, name: str) -> Reranker:
        """Return the reranker by name."""
        raise NotImplementedError

    async def get_metrics_factory(self, name: str) -> MetricsFactory:
        """Return the metrics factory by name."""
        raise NotImplementedError

    async def get_session_data_manager(self) -> SessionDataManager:
        """Return the session data manager."""
        raise NotImplementedError

    async def get_sql_lock_service(self) -> SQLLeaseLockService:
        """Return the SQL lock service backed by the session database."""
        raise NotImplementedError

    async def get_episode_storage(self) -> EpisodeStorage:
        """Return the episode storage instance."""
        raise NotImplementedError

    @property
    def config(self) -> Configuration:
        """Return the configuration instance."""
        raise NotImplementedError
