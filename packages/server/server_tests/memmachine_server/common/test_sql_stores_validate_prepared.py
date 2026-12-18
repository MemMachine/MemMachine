"""Every SQL store refuses a database `prepare` has not created its tables in."""

from unittest.mock import MagicMock

import pytest

from memmachine_server.common.episode_store.episode_sqlalchemy_store import (
    SqlAlchemyEpisodeStore,
)
from memmachine_server.common.errors import NotPreparedError
from memmachine_server.common.partition_registry.sqlalchemy_partition_registry import (
    SQLAlchemyPartitionRegistry,
    SQLAlchemyPartitionRegistryParams,
)
from memmachine_server.common.session_manager.session_data_manager_sql_impl import (
    SessionDataManagerSQL,
)
from memmachine_server.common.sql_lease_lock.service import SQLLeaseLockService
from memmachine_server.episodic_memory.event_memory.segment_store.sqlalchemy_segment_store import (
    SQLAlchemySegmentStore,
    SQLAlchemySegmentStoreParams,
)
from memmachine_server.semantic_memory.cluster_store.cluster_store_sqlalchemy import (
    ClusterStateStorageSqlAlchemy,
)
from memmachine_server.semantic_memory.config_store.config_store_sqlalchemy import (
    SemanticConfigStorageSqlAlchemy,
)
from memmachine_server.semantic_memory.storage.vector_store_semantic_storage import (
    VectorStoreSemanticStorage,
)

_STORES = {
    "episode-store": SqlAlchemyEpisodeStore,
    "session-data-manager": SessionDataManagerSQL,
    "lease-lock-service": SQLLeaseLockService,
    "partition-registry": lambda engine: SQLAlchemyPartitionRegistry(
        SQLAlchemyPartitionRegistryParams(
            engine=engine, partition_namespace="a", tombstone_retention_seconds=1
        )
    ),
    "segment-store": lambda engine: SQLAlchemySegmentStore(
        SQLAlchemySegmentStoreParams(engine=engine)
    ),
    "semantic-storage": lambda engine: VectorStoreSemanticStorage(engine, MagicMock()),
    "semantic-config-storage": SemanticConfigStorageSqlAlchemy,
    "cluster-state-storage": ClusterStateStorageSqlAlchemy,
}


@pytest.fixture(params=list(_STORES))
def store(request, sqlalchemy_engine):
    return _STORES[request.param](sqlalchemy_engine)


@pytest.mark.asyncio
async def test_a_store_is_refused_until_it_is_prepared(store):
    with pytest.raises(NotPreparedError, match="memmachine-server prepare"):
        await store.validate_prepared()
    with pytest.raises(NotPreparedError, match="memmachine-server prepare"):
        await store.startup()

    await store.prepare()

    await store.validate_prepared()
    await store.startup()
