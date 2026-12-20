"""
Partitioned stores over the components that hold a MemMachine partition's data.

Each component stores a partition's data under one key, the value of the
component's `session_key` parameter. The key is the string of the partition's
UUID.
"""

import contextlib
from collections.abc import Awaitable, Callable
from typing import Final, override
from uuid import UUID

from memmachine_server.common.configuration.episodic_config import (
    DeclarativeLongTermMemoryConf,
)
from memmachine_server.common.errors import SessionNotFoundError
from memmachine_server.common.filter.filter_parser import (
    Comparison as FilterComparison,
)
from memmachine_server.common.partition_registry import PartitionedStore
from memmachine_server.common.resource_manager.resource_manager import (
    ResourceManagerImpl,
)
from memmachine_server.episodic_memory.long_term_memory.service_locator import (
    create_event_memory_storage,
    delete_event_memory_storage,
    delete_long_term_memory_storage,
)

EPISODE_DELETE_BATCH_SIZE: Final[int] = 1000


class SessionDataPartitionedStore(PartitionedStore):
    """
    The session data manager as a partitioned store.

    Creating a partition writes the partition's record. Purging deletes
    nothing, so the purge is finished at once. Dropping deletes the record,
    and the short-term memory summary stored beside it.
    """

    def __init__(
        self,
        resource_manager: ResourceManagerImpl,
        create_session_record: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        """
        Initialize with the resource manager that provides the session data manager.

        Args:
            resource_manager:
                Provides the session data manager.
            create_session_record:
                Writes the record of a partition being created, under the
                partition key passed to it. If None, `create_partition`
                raises RuntimeError (default: None).
        """
        self._resource_manager = resource_manager
        self._create_session_record = create_session_record

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        if self._create_session_record is None:
            raise RuntimeError("Built without a function that writes session records")
        await self._create_session_record(str(partition_uuid))

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        return False

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        session_data_manager = await self._resource_manager.get_session_data_manager()
        # The partition has no record if its creation stopped before this
        # store's create step, or if an earlier drop deleted the record.
        with contextlib.suppress(SessionNotFoundError):
            await session_data_manager.delete_session(str(partition_uuid))


class EpisodePartitionedStore(PartitionedStore):
    """
    The episode store as a partitioned store.

    Purging deletes one batch of the episodes stored under the partition's
    key, and the purge is finished once none remain. When the deployment
    configures semantic storage, it first deletes the history and citations
    that semantic memory has for those episodes.
    """

    def __init__(self, resource_manager: ResourceManagerImpl) -> None:
        """Initialize with the resource manager that provides the episode store and semantic storage."""
        self._resource_manager = resource_manager

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        return

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        episode_storage = await self._resource_manager.get_episode_storage()
        episode_ids = await episode_storage.get_episode_ids(
            filter_expr=FilterComparison(
                field="session_key", op="=", value=str(partition_uuid)
            ),
            page_size=EPISODE_DELETE_BATCH_SIZE,
        )
        if not episode_ids:
            return False
        if self._resource_manager.config.semantic_memory.storage_configured():
            semantic_storage = await self._resource_manager.get_semantic_storage()
            # The history is deleted before the episodes, so a failure leaves
            # the episodes in place for the next purge to find.
            await semantic_storage.delete_history(episode_ids)
        await episode_storage.delete_episodes(episode_ids)
        return True

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        return


class LongTermMemoryPartitionedStore(PartitionedStore):
    """
    Long-term memory as a partitioned store.

    Creating a partition creates its event memory partition, when the
    deployment configures event memory. Purging deletes that event memory
    partition by name and, when the partition's record selects declarative
    memory, the partition's episodes in declarative memory. The purge is
    finished after that one call. Event memory's own registry and purge
    rounds delete the event memory partition's data afterward.
    """

    def __init__(self, resource_manager: ResourceManagerImpl) -> None:
        """Initialize with the resource manager that provides the long-term memory backends."""
        self._resource_manager = resource_manager

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        await create_event_memory_storage(str(partition_uuid), self._resource_manager)

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        session_key = str(partition_uuid)
        await delete_event_memory_storage(session_key, self._resource_manager)
        session_data_manager = await self._resource_manager.get_session_data_manager()
        session_info = await session_data_manager.get_session_info(session_key)
        if session_info is not None and isinstance(
            session_info.episode_memory_conf.long_term_memory,
            DeclarativeLongTermMemoryConf,
        ):
            await delete_long_term_memory_storage(
                session_info.episode_memory_conf.long_term_memory,
                self._resource_manager,
            )
        return False

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        return
