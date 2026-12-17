"""Helpers for building long-term memory from configuration."""

import asyncio
import hashlib
import logging

from pydantic import InstanceOf

from memmachine_server.common.configuration import Configuration
from memmachine_server.common.configuration.episodic_config import (
    DeclarativeLongTermMemoryConf,
    DeriverConf,
    EventLongTermMemoryConf,
    LongTermMemoryConf,
    PassthroughSegmenterConf,
    SegmenterConf,
    SentenceTextDeriverConf,
    TextSegmenterConf,
    WholeTextDeriverConf,
)
from memmachine_server.common.data_types import PropertyType
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.errors import ConfigurationError, NotPreparedReport
from memmachine_server.common.partition_registry import (
    PartitionAlreadyExistsError,
    PartitionCreateAttemptsExhaustedError,
    PartitionDeletedError,
    PartitionPendingError,
    PartitionRegistry,
    validate_partition_name,
)
from memmachine_server.common.reranker import Reranker
from memmachine_server.common.resource_manager import CommonResourceManager
from memmachine_server.common.vector_store import VectorStore, VectorStoreSchema
from memmachine_server.episodic_memory.declarative_memory import (
    DeclarativeMemory,
    DeclarativeMemoryParams,
)
from memmachine_server.episodic_memory.event_memory.deriver import Deriver
from memmachine_server.episodic_memory.event_memory.deriver.text_deriver import (
    SentenceTextDeriver,
    WholeTextDeriver,
)
from memmachine_server.episodic_memory.event_memory.event_memory import (
    EventMemory,
    EventMemoryParams,
    EventMemoryPartition,
)
from memmachine_server.episodic_memory.event_memory.segment_store import (
    SegmentStore,
)
from memmachine_server.episodic_memory.event_memory.segmenter import Segmenter
from memmachine_server.episodic_memory.event_memory.segmenter.passthrough_segmenter import (
    PassthroughSegmenter,
)
from memmachine_server.episodic_memory.event_memory.segmenter.text_segmenter import (
    TextSegmenter,
)

from .long_term_memory import (
    EVENT_BACKEND_SYSTEM_FIELDS,
    LongTermMemory,
)

logger = logging.getLogger(__name__)

_EVENT_MEMORY_VECTOR_STORE_NAME = "event_memory"
"""The name of event memory's one vector store, whatever its backend and embedder.

Fixed, because the name locates the store's data.
"""
_EVENT_MEMORY_PARTITION_NAMESPACE = "event_memory"
"""The partition namespace of every session's event memory partition.

Fixed, because the namespace locates the partitions' registrations.
"""

# The attempts `_get_or_create_event_memory_partition` makes,
# _GET_OR_CREATE_RETRY_DELAY_SECONDS apart, before giving up on a partition
# that stays pending or a name other creators keep taking.
_MAX_GET_OR_CREATE_ATTEMPTS = 10
_GET_OR_CREATE_RETRY_DELAY_SECONDS = 1


async def long_term_memory_from_config(
    config: LongTermMemoryConf,
    resource_manager: InstanceOf[CommonResourceManager],
) -> LongTermMemory:
    """Build a session's LongTermMemory from its configuration and the deployment's resources."""
    match config:
        case DeclarativeLongTermMemoryConf():
            return LongTermMemory(await _declarative_memory(config, resource_manager))
        case EventLongTermMemoryConf():
            reranker = (
                await resource_manager.get_reranker(config.reranker)
                if config.reranker is not None
                else None
            )
            event_memory = await _event_memory(
                config, resource_manager, reranker=reranker
            )
            return LongTermMemory(
                await _get_or_create_event_memory_partition(
                    event_memory, partition_name_for_session(config.session_id)
                ),
                episode_storage=await resource_manager.get_episode_storage(),
                reranker=reranker,
            )
        case _:
            raise NotImplementedError(
                f"Unsupported long-term memory backend: {type(config).__name__}"
            )


async def _get_or_create_event_memory_partition(
    event_memory: EventMemory, partition_name: str
) -> EventMemoryPartition:
    """
    Get the live event memory partition under a name, creating it if no partition holds the name.

    Read-then-create, retried a bounded number of times: a live partition is
    returned; a pending one is another creator's, which the call waits for;
    no partition means create, then read again. The call retries when the
    creation finds the name taken or the partition deleted while the stores
    created it, and when the partition is deleted before the read after the
    creation.

    Raises:
        PartitionPendingError:
            If the partition was another creator's and still pending at the
            last attempt.
        PartitionCreateAttemptsExhaustedError:
            If the attempts ran out with the last one losing the name to
            another creator or deleter, or if the registry gave up after
            repeated attempts to reserve the free name failed.
    """
    pending_error: PartitionPendingError | None = None
    lost_race: PartitionAlreadyExistsError | PartitionDeletedError | None = None
    for attempt in range(_MAX_GET_OR_CREATE_ATTEMPTS):
        if attempt:
            await asyncio.sleep(_GET_OR_CREATE_RETRY_DELAY_SECONDS)
        try:
            partition = await event_memory.get_partition(partition_name)
            if partition is None:
                await event_memory.create_partition(partition_name)
                partition = await event_memory.get_partition(partition_name)
        except PartitionPendingError as err:
            pending_error = err
            continue
        except (PartitionAlreadyExistsError, PartitionDeletedError) as err:
            pending_error = None
            lost_race = err
            continue
        pending_error = None
        if partition is not None:
            return partition
    # The last lookup found the partition pending.
    if pending_error is not None:
        raise pending_error
    raise PartitionCreateAttemptsExhaustedError(
        f"Getting or creating partition {partition_name!r} made no progress "
        f"after {_MAX_GET_OR_CREATE_ATTEMPTS} attempts"
    ) from lost_race


async def delete_long_term_memory_storage(
    config: LongTermMemoryConf,
    resource_manager: InstanceOf[CommonResourceManager],
) -> None:
    """
    Delete a session's long-term memory storage.

    The event backend deletes the session's partition by name, without
    getting or creating it.
    """
    match config:
        case DeclarativeLongTermMemoryConf():
            declarative_memory = await _declarative_memory(config, resource_manager)
            episodes = await declarative_memory.get_matching_episodes()
            await declarative_memory.delete_episodes(
                episode.uid for episode in episodes
            )
        case EventLongTermMemoryConf():
            # Deleting a partition uses no reranker.
            event_memory = await _event_memory(config, resource_manager, reranker=None)
            await event_memory.delete_partition(
                partition_name_for_session(config.session_id)
            )
        case _:
            raise NotImplementedError(
                f"Unsupported long-term memory backend: {type(config).__name__}"
            )


async def create_event_memory_storage(
    session_id: str,
    resource_manager: InstanceOf[CommonResourceManager],
) -> None:
    """
    Create a session's event memory partition, on a deployment that configures event memory.

    Raises:
        PartitionAlreadyExistsError:
            If event memory already has a partition under the name derived
            from the session id.
        PartitionDeletedError:
            If event memory's partition is deleted before its reservation is
            confirmed.
        PartitionCreateAttemptsExhaustedError:
            If event memory's registry gave up reserving the name.
        Exception:
            Whatever one of event memory's stores raised while creating the
            partition.
    """
    if resource_manager.config.event_memory_ids() is None:
        return
    # Creating a partition uses no reranker, segmenter, or deriver.
    event_memory = await _event_memory(
        EventLongTermMemoryConf(session_id=session_id), resource_manager, reranker=None
    )
    await event_memory.create_partition(partition_name_for_session(session_id))


async def delete_event_memory_storage(
    session_id: str,
    resource_manager: InstanceOf[CommonResourceManager],
) -> None:
    """Delete a session's event memory partition by name, on a deployment that configures event memory."""
    if resource_manager.config.event_memory_ids() is None:
        return
    await delete_long_term_memory_storage(
        EventLongTermMemoryConf(session_id=session_id), resource_manager
    )


async def _declarative_memory(
    config: DeclarativeLongTermMemoryConf,
    resource_manager: InstanceOf[CommonResourceManager],
) -> DeclarativeMemory:
    return DeclarativeMemory(
        DeclarativeMemoryParams(
            session_id=config.session_id,
            vector_graph_store=await resource_manager.get_vector_graph_store(
                config.vector_graph_store,
            ),
            embedder=await resource_manager.get_embedder(config.embedder),
            reranker=await resource_manager.get_reranker(config.reranker),
            message_sentence_chunking=config.message_sentence_chunking,
        ),
    )


async def _event_memory(
    config: EventLongTermMemoryConf,
    resource_manager: InstanceOf[CommonResourceManager],
    *,
    reranker: Reranker | None,
) -> EventMemory:
    """An EventMemory on the deployment's stores and embedder, with the session's segmenter and deriver."""
    _, segment_store_id, embedder_id = deployment_event_memory_ids(
        resource_manager.config
    )
    embedder = await resource_manager.get_embedder(embedder_id)
    segment_store = await resource_manager.get_segment_store(segment_store_id)
    vector_store = await event_backend_vector_store(resource_manager)
    return EventMemory(
        EventMemoryParams(
            segment_store=segment_store,
            vector_store=vector_store,
            partition_registry=await _event_memory_partition_registry(
                resource_manager, segment_store, vector_store
            ),
            segmenter=_build_segmenter(config.segmenter),
            deriver=_build_deriver(config.deriver),
            embedder=embedder,
            reranker=reranker,
            metrics_factory=await resource_manager.get_metrics_factory("prometheus"),
        )
    )


async def _event_memory_partition_registry(
    resource_manager: InstanceOf[CommonResourceManager],
    segment_store: SegmentStore,
    vector_store: VectorStore,
) -> PartitionRegistry:
    """
    The registry of event memory's partition namespace, whose purge rounds run over the given stores in the background.

    The stores must be the ones event memory is built over, so the purge
    rounds reach every store holding the namespace's partitions.

    Raises:
        ConfigurationError: If the deployment configures no event memory.

    """
    deployment = resource_manager.config.episodic_memory.long_term_memory
    if deployment is None or deployment.partition_registry is None:
        raise ConfigurationError("The deployment configures no event memory")
    return await resource_manager.get_partition_registry(
        deployment.partition_registry,
        partition_namespace=_EVENT_MEMORY_PARTITION_NAMESPACE,
        tombstone_retention_seconds=deployment.tombstone_retention_seconds,
        partitioned_stores=[segment_store, vector_store],
    )


async def prepare_event_memory_storage(
    resource_manager: InstanceOf[CommonResourceManager],
) -> None:
    """
    Prepare the deployment's event memory stores and partition registry.

    Does nothing when the deployment configures no event memory.
    """
    try:
        vector_store_id, segment_store_id, embedder_id = deployment_event_memory_ids(
            resource_manager.config
        )
    except ConfigurationError:
        return
    deployment = resource_manager.config.episodic_memory.long_term_memory
    assert deployment is not None
    assert deployment.partition_registry is not None
    await resource_manager.prepare_segment_store(segment_store_id)
    embedder = await resource_manager.get_embedder(embedder_id)
    await resource_manager.prepare_vector_store(
        vector_store_id,
        vector_store_name=_EVENT_MEMORY_VECTOR_STORE_NAME,
        store_schema=_event_backend_store_schema(embedder),
    )
    partition_registry = await resource_manager.build_partition_registry(
        deployment.partition_registry,
        partition_namespace=_EVENT_MEMORY_PARTITION_NAMESPACE,
        tombstone_retention_seconds=deployment.tombstone_retention_seconds,
    )
    await partition_registry.prepare()


async def check_event_memory_storage_prepared(
    resource_manager: InstanceOf[CommonResourceManager],
    report: NotPreparedReport,
) -> None:
    """
    Validate the stores `prepare_event_memory_storage` prepares, without starting them.

    Each store not prepared is added to the report. Does nothing when the
    deployment configures no event memory.
    """
    # Only the configuration lookup is in the `try`: a store's validation
    # inside it would turn a database that is down, which raises plain
    # `ConfigurationError`, into a deployment with no event memory.
    try:
        vector_store_id, segment_store_id, embedder_id = deployment_event_memory_ids(
            resource_manager.config
        )
    except ConfigurationError:
        return
    deployment = resource_manager.config.episodic_memory.long_term_memory
    assert deployment is not None
    assert deployment.partition_registry is not None
    await report.validate(
        f"Event memory's segment store on '{segment_store_id}'",
        resource_manager.validate_segment_store(segment_store_id),
    )
    embedder = await resource_manager.get_embedder(embedder_id)
    await report.validate(
        f"Event memory's vector store on '{vector_store_id}'",
        resource_manager.validate_vector_store(
            vector_store_id,
            vector_store_name=_EVENT_MEMORY_VECTOR_STORE_NAME,
            store_schema=_event_backend_store_schema(embedder),
        ),
    )
    partition_registry = await resource_manager.build_partition_registry(
        deployment.partition_registry,
        partition_namespace=_EVENT_MEMORY_PARTITION_NAMESPACE,
        tombstone_retention_seconds=deployment.tombstone_retention_seconds,
    )
    await report.validate(
        f"Event memory's partition registry on '{deployment.partition_registry}'",
        partition_registry.validate_prepared(),
    )


def deployment_event_memory_ids(configuration: Configuration) -> tuple[str, str, str]:
    """
    The deployment's event memory vector store, segment store, and embedder ids.

    Every session's event memory uses them, with the deployment's
    partition registry.

    Raises:
        ConfigurationError: If the deployment configures no event memory,
            or leaves its vector store, segment store, partition registry, or
            embedder unset.

    """
    event_memory_ids = configuration.event_memory_ids()
    if event_memory_ids is None:
        raise ConfigurationError("The deployment configures no event memory")
    return (
        event_memory_ids.vector_store,
        event_memory_ids.segment_store,
        event_memory_ids.embedder,
    )


async def event_backend_vector_store(
    resource_manager: InstanceOf[CommonResourceManager],
) -> VectorStore:
    """The deployment's event memory vector store, built for its embedder."""
    vector_store_id, _, embedder_id = deployment_event_memory_ids(
        resource_manager.config
    )
    embedder = await resource_manager.get_embedder(embedder_id)
    return await resource_manager.get_vector_store(
        vector_store_id,
        vector_store_name=_EVENT_MEMORY_VECTOR_STORE_NAME,
        store_schema=_event_backend_store_schema(embedder),
    )


def _event_backend_store_schema(embedder: Embedder) -> VectorStoreSchema:
    """The schema of the event backend's vector store, for its embedder."""
    return VectorStoreSchema(
        vector_dimensions=embedder.dimensions,
        similarity_metric=embedder.similarity_metric,
        indexed_properties=event_backend_indexed_properties(),
    )


def event_backend_indexed_properties() -> dict[str, PropertyType]:
    """The system keys the event backend declares for its vector records."""
    return {
        **EventMemory.expected_vector_store_indexed_properties(),
        **EVENT_BACKEND_SYSTEM_FIELDS,
    }


def partition_name_for_session(session_id: str) -> str:
    """
    Derive the name of a session's event memory partition.

    A session id that is a valid partition name is the name as it is, which
    keeps debug paths legible. Any other is hashed to a stable hex digest,
    and the mapping is logged at DEBUG so operators can correlate partition
    names back to sessions.
    """
    try:
        validate_partition_name(session_id)
    except ValueError:
        pass
    else:
        return session_id
    partition_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    logger.debug(
        "partition_name_for_session: hashed session_id %r -> partition name %r",
        session_id,
        partition_name,
    )
    return partition_name


def _build_segmenter(conf: SegmenterConf) -> Segmenter:
    match conf:
        case PassthroughSegmenterConf():
            return PassthroughSegmenter()
        case TextSegmenterConf(max_chunk_length=max_chunk_length):
            return TextSegmenter(max_chunk_length=max_chunk_length)
        case _:
            raise NotImplementedError(
                f"Unsupported segmenter config: {type(conf).__name__}"
            )


def _build_deriver(conf: DeriverConf) -> Deriver:
    match conf:
        case WholeTextDeriverConf():
            return WholeTextDeriver()
        case SentenceTextDeriverConf():
            return SentenceTextDeriver()
        case _:
            raise NotImplementedError(
                f"Unsupported deriver config: {type(conf).__name__}"
            )
