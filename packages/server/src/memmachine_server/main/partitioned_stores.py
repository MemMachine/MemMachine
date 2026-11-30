"""
Partitioned stores over the components that hold a MemMachine partition's data.

Each component stores a partition's data under one key, the value of the
component's `session_key` parameter. MemMachine passes the string of the
partition's UUID as that key, so each store here addresses a partition's data
in its component by `str(partition_uuid)`.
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

    The session data manager stores a partition's record, and the
    partition's short-term memory summary, under the partition's key.
    Creating the partition writes the record, so every live partition has
    one. The drop deletes the record. A drop runs after every store's purge
    has finished, so a purge can read the record.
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
                A function that writes the record of the partition being
                created, under the key passed to it. A store built without
                it raises when it is asked to create a partition.
        """
        self._resource_manager = resource_manager
        self._create_session_record = create_session_record

    @override
    async def create_partition(self, partition_uuid: UUID) -> None:
        if self._create_session_record is None:
            raise RuntimeError("Built without a session record to create")
        await self._create_session_record(str(partition_uuid))

    @override
    async def purge_partition(self, partition_uuid: UUID) -> bool:
        return False

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        session_data_manager = await self._resource_manager.get_session_data_manager()
        # The partition has no record when its creation stopped before this
        # store's create step, or when an earlier drop deleted the record.
        with contextlib.suppress(SessionNotFoundError):
            await session_data_manager.delete_session(str(partition_uuid))


class EpisodePartitionedStore(PartitionedStore):
    """
    The episode store as a partitioned store.

    A partition's episodes are the episodes stored under the partition's
    key. A purge deletes one batch of them. When the deployment configures
    semantic storage, the purge first deletes the history and citations that
    semantic memory holds for those episodes, which semantic memory records
    by episode UUID.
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
            # First, so a failure leaves the episodes in place for a retry.
            await semantic_storage.delete_history(episode_ids)
        await episode_storage.delete_episodes(episode_ids)
        return True

    @override
    async def drop_partition(self, partition_uuid: UUID) -> None:
        return


class LongTermMemoryPartitionedStore(PartitionedStore):
    """
    Long-term memory as a partitioned store.

    Event memory holds one event memory partition for each partition here,
    named for the partition's key. Event memory has its own registry:
    deleting the event memory partition by name is one transaction in that
    registry, and event memory's own purge rounds then delete its records.
    Declarative memory holds a partition's episodes in collections named for
    the partition's key. The partition's record says whether the partition
    uses declarative memory, and with which configuration.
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
