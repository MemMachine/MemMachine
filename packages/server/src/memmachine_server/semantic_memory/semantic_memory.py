"""
Core module for the Semantic Memory engine.

This module contains the `SemanticMemoryManager` class, which is the central component
for creating, managing, and searching feature sets based on their
conversation history. It integrates with language models for intelligent
information extraction and a vector database for semantic search capabilities.
"""

import asyncio
import contextlib
import logging
from asyncio import Task
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    MutableMapping,
    Sequence,
)
from datetime import datetime, timedelta
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

import numpy as np
from pydantic import BaseModel, Field, InstanceOf

from memmachine_server.common.embedder import Embedder
from memmachine_server.common.episode_store import Episode, EpisodeStorage
from memmachine_server.common.errors import (
    CategoryNotFoundError,
    InvalidSetIdConfigurationError,
)
from memmachine_server.common.filter.filter_parser import (
    And,
    Comparison,
    FilterExpr,
    In,
)
from memmachine_server.common.language_model import LanguageModel
from memmachine_server.common.utils import merge_async_iterators

from .config_store.config_store import SemanticConfigStorage
from .semantic_ingestion import IngestionService
from .semantic_model import (
    CategoryIdT,
    FeatureIdT,
    Resources,
    SemanticCategory,
    SemanticFeature,
    SetIdT,
    TagIdT,
)
from .storage.storage_base import SemanticStorage

logger = logging.getLogger(__name__)


def _consolidate_errors_and_raise(possible_errors: Sequence[Any], msg: str) -> None:
    errors = [r for r in possible_errors if isinstance(r, Exception)]
    if len(errors) > 0:
        raise ExceptionGroup(msg, errors)


DefaultCategoryRetriever = Callable[[SetIdT], Sequence[SemanticCategory]]


@runtime_checkable
class ResourceManager(Protocol):
    """Resource Retriever interface for Semantic Memory."""

    async def get_embedder(self, embedder_name: str) -> Embedder: ...

    async def get_language_model(self, language_model_name: str) -> LanguageModel: ...


def with_has_set_ids(
    set_ids: Sequence[SetIdT],
    filter_expr: FilterExpr | None,
) -> FilterExpr:
    """Restrict a filter to the given set ids, leaving it unchanged if none."""
    if len(set_ids) == 0:
        return filter_expr

    set_expr = In(
        field="set_id",
        values=list(set_ids),
    )

    if filter_expr is None:
        return set_expr
    return And(left=set_expr, right=filter_expr)


class SemanticService:
    """High-level coordinator for ingesting history and serving semantic features."""

    class Params(BaseModel):
        """Infrastructure dependencies and background-update configuration."""

        semantic_storage: InstanceOf[SemanticStorage]
        episode_storage: InstanceOf[EpisodeStorage]
        semantic_config_storage: InstanceOf[SemanticConfigStorage]
        consolidation_threshold: int = 20

        feature_update_interval_sec: float = 2.0

        uningested_message_limit: int = 5
        uningested_time_limit: timedelta = timedelta(minutes=5)
        missing_episode_grace_period_sec: float = Field(default=30.0, ge=0)

        max_features_per_update: int = 50

        resource_manager: InstanceOf[ResourceManager]

        default_embedder: InstanceOf[Embedder]
        default_embedder_name: str
        default_language_model: InstanceOf[LanguageModel]
        default_category_retriever: DefaultCategoryRetriever

        debug_fail_loudly: bool = False

    def __init__(
        self,
        params: Params,
    ) -> None:
        """Set up semantic memory services and background ingestion tracking."""
        self._semantic_storage = params.semantic_storage
        self._episode_storage = params.episode_storage
        self._semantic_config_storage: SemanticConfigStorage = (
            params.semantic_config_storage
        )
        self._background_ingestion_interval_sec = params.feature_update_interval_sec

        self._resource_manager = params.resource_manager
        self._default_embedder: Embedder = params.default_embedder
        self._default_embedder_name: str = params.default_embedder_name
        self._default_language_model: LanguageModel = params.default_language_model
        self._default_category_retriever: Callable[
            [SetIdT], Sequence[SemanticCategory]
        ] = params.default_category_retriever

        self._consolidation_threshold = params.consolidation_threshold
        self._max_features_per_update = params.max_features_per_update

        self._feature_update_message_limit = max(
            params.uningested_message_limit,
            1,
        )
        self._feature_time_limit = params.uningested_time_limit
        self._missing_episode_grace_period_sec = params.missing_episode_grace_period_sec

        self._ingestion_task: Task | None = None
        self._is_shutting_down = False
        self._shutdown_event = asyncio.Event()
        self._debug_fail_loudly = params.debug_fail_loudly

    async def start(
        self,
        *,
        is_episode_live: Callable[[Episode], Awaitable[bool]],
    ) -> None:
        """
        Start background ingestion.

        Args:
            is_episode_live:
                Whether an episode is still live, rather than deleted while
                it remains stored. Ingestion deletes the history of an episode
                it reports as not live, and extracts no features from it.
        """
        logger.info("Starting semantic memory services")

        if self._ingestion_task is not None:
            return

        self._is_shutting_down = False
        self._shutdown_event.clear()
        self._ingestion_task = asyncio.create_task(
            self._background_ingestion_task(is_episode_live)
        )

    async def stop(self) -> None:
        logger.info("Stopping semantic memory services")

        if self._ingestion_task is None:
            return

        self._is_shutting_down = True
        self._shutdown_event.set()
        await self._ingestion_task
        self._ingestion_task = None

    async def _set_id_search(
        self,
        *,
        set_id: str,
        embedding: Sequence[float],
        min_distance: float | None = None,
        limit: int | None = 30,
        load_citations: bool = False,
        filter_expr: FilterExpr | None = None,
    ) -> AsyncIterator[SemanticFeature]:
        filter_expr = with_has_set_ids(
            set_ids=[set_id],
            filter_expr=filter_expr,
        )

        async for feature in self._semantic_storage.get_feature_set(
            filter_expr=filter_expr,
            page_size=limit,
            vector_search_opts=SemanticStorage.VectorSearchOpts(
                query_embedding=np.array(embedding),
                min_distance=min_distance,
            ),
            load_citations=load_citations,
        ):
            yield feature

    async def search(
        self,
        set_ids: Sequence[SetIdT],
        query: str,
        *,
        min_distance: float | None = None,
        limit: int | None = 30,
        load_citations: bool = False,
        filter_expr: FilterExpr | None = None,
    ) -> AsyncIterator[SemanticFeature]:
        logger.debug("Searching for %s in set ids %s", query, set_ids)

        embeddings: Mapping[str, Sequence[float]] = await self._set_ids_embed(
            set_ids=set_ids,
            query=query,
        )

        assert set(set_ids) == set(embeddings.keys())

        # Create iterators for each set_id search (parallel)
        iterators = [
            self._set_id_search(
                set_id=set_id,
                embedding=embeddings[set_id],
                min_distance=min_distance,
                limit=limit,
                load_citations=load_citations,
                filter_expr=filter_expr,
            )
            for set_id in set_ids
        ]

        # Merge and yield results as they become available
        async for feature in merge_async_iterators(iterators):
            yield feature

    async def add_messages(self, set_id: SetIdT, history_ids: Sequence[UUID]) -> None:
        logger.debug("Adding %d messages to set %s", len(history_ids), set_id)
        if not history_ids:
            return

        episodes_by_id = {
            episode.uid: episode
            for episode in await self._episode_storage.get_episodes(history_ids)
        }
        res = await asyncio.gather(
            *[
                self._semantic_storage.add_history_to_set(
                    set_id=set_id,
                    history_id=h_id,
                    # Missing episodes remain queued for ingestion's recovery path.
                    created_at=episodes_by_id[h_id].created_at
                    if h_id in episodes_by_id
                    else None,
                )
                for h_id in history_ids
            ],
            return_exceptions=True,
        )

        _consolidate_errors_and_raise(res, "Failed to add messages to set")

    async def add_message_to_sets(
        self,
        history_id: UUID,
        set_ids: Sequence[SetIdT],
        *,
        created_at: datetime | None = None,
        registered_at: datetime | None = None,
    ) -> None:
        """Register an episode; ``registered_at`` is a test clock override."""
        assert len(set_ids) == len(set(set_ids))
        if not set_ids:
            return

        logger.debug("Adding message id %s to sets %s", history_id, set_ids)
        if created_at is None:
            episode = await self._episode_storage.get_episode(history_id)
            if episode is not None:
                created_at = episode.created_at

        res = await asyncio.gather(
            *[
                self._semantic_storage.add_history_to_set(
                    set_id=set_id,
                    history_id=history_id,
                    created_at=created_at,
                    registered_at=registered_at,
                )
                for set_id in set_ids
            ],
            return_exceptions=True,
        )

        _consolidate_errors_and_raise(res, "Failed to add message to sets")

    async def delete_messages(self, *, set_ids: Sequence[SetIdT]) -> None:
        logger.info("Deleting messages from sets %s", set_ids)

        await self._semantic_storage.delete_history_set(set_ids=set_ids)

    async def number_of_uningested(self, set_ids: Sequence[SetIdT]) -> int:
        logger.debug("Getting number of uningested messages for set ids %s", set_ids)

        return await self._semantic_storage.get_history_messages_count(
            set_ids=set_ids,
            is_ingested=False,
        )

    async def add_new_feature(
        self,
        *,
        set_id: SetIdT,
        category_name: str,
        feature: str,
        value: str,
        tag: str,
        metadata: Mapping[str, str] | None = None,
        citations: Sequence[UUID] | None = None,
    ) -> FeatureIdT:
        logger.debug("Adding new feature %s to set %s", feature, set_id)

        resources = await self._set_id_resource(set_id=set_id)

        # Validate that the category exists
        category_names = {cat.name for cat in resources.semantic_categories}
        if category_name not in category_names:
            raise CategoryNotFoundError(set_id=set_id, category_name=category_name)

        embedding = (await resources.embedder.ingest_embed([value]))[0]

        f_id = await self._semantic_storage.add_feature(
            set_id=set_id,
            category_name=category_name,
            feature=feature,
            value=value,
            tag=tag,
            metadata=metadata,
            embedding=np.array(embedding),
        )

        if citations is not None:
            await self._semantic_storage.add_citations(f_id, citations)

        return f_id

    async def get_feature(
        self,
        feature_id: FeatureIdT,
        load_citations: bool,
    ) -> SemanticFeature | None:
        logger.debug("Getting feature %s", feature_id)

        return await self._semantic_storage.get_feature(
            feature_id,
            load_citations=load_citations,
        )

    async def get_set_features(
        self,
        *,
        set_ids: Sequence[SetIdT],
        filter_expr: FilterExpr | None = None,
        page_size: int | None = None,
        page_num: int | None = None,
        with_citations: bool = False,
    ) -> AsyncIterator[SemanticFeature]:
        logger.debug("Getting features for set ids %s", set_ids)

        async for feature in self._semantic_storage.get_feature_set(
            filter_expr=with_has_set_ids(
                set_ids=set_ids,
                filter_expr=filter_expr,
            ),
            page_size=page_size,
            page_num=page_num,
            load_citations=with_citations,
        ):
            yield feature

    async def update_feature(
        self,
        feature_id: FeatureIdT,
        *,
        set_id: SetIdT | None = None,
        category_name: str | None = None,
        feature: str | None = None,
        value: str | None = None,
        tag: str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        logger.debug("Updating feature %s", feature_id)
        embedding = None

        if category_name is not None or value is not None:
            if set_id is None:
                original_feature = await self._semantic_storage.get_feature(feature_id)
                if original_feature is None or original_feature.set_id is None:
                    raise ValueError(
                        "Unable to deduce set_id, the feature_id may be incorrect. "
                        "set_id is required to update a feature",
                    )
                str_set_id = original_feature.set_id
            else:
                str_set_id = set_id
            resources = await self._set_id_resource(set_id=str_set_id)

            if value is not None:
                e = (await resources.embedder.ingest_embed([value]))[0]
                embedding = np.array(e)

            if category_name is not None:
                category_names = {cat.name for cat in resources.semantic_categories}

                if category_name not in category_names:
                    raise CategoryNotFoundError(
                        set_id=str_set_id, category_name=category_name
                    )

        await self._semantic_storage.update_feature(
            feature_id=feature_id,
            set_id=set_id,
            category_name=category_name,
            feature=feature,
            value=value,
            tag=tag,
            metadata=metadata,
            embedding=embedding,
        )

    async def delete_history(self, history_ids: Sequence[UUID]) -> None:
        logger.info("Deleting history ids %s", history_ids)

        await self._semantic_storage.delete_history(history_ids)

    async def delete_features(self, feature_ids: Sequence[FeatureIdT]) -> None:
        logger.info("Deleting features ids %s", feature_ids)

        await self._semantic_storage.delete_features(feature_ids)

    async def delete_feature_set(
        self,
        *,
        set_ids: Sequence[SetIdT],
        filter_expr: FilterExpr | None = None,
    ) -> None:
        logger.debug("Deleting filter feature set ids %s", set_ids)

        await self._semantic_storage.delete_feature_set(
            filter_expr=with_has_set_ids(
                set_ids=set_ids,
                filter_expr=filter_expr,
            ),
        )

    async def _set_ids_embed(
        self,
        *,
        set_ids: Sequence[SetIdT],
        query: str,
    ) -> Mapping[str, Sequence[float]]:
        set_id_embedders: Mapping[str, str | None]
        embedders: Mapping[str, Embedder]
        has_default_embedder: bool

        (
            set_id_embedders,
            embedders,
            has_default_embedder,
        ) = await self._set_ids_embedders(set_ids=set_ids)

        tasks: MutableMapping[str, asyncio.Task[Sequence[Sequence[float]]]] = {}
        default_task: asyncio.Task[Sequence[Sequence[float]]] | None = None
        async with asyncio.TaskGroup() as tg:
            for e_str, e_cls in embedders.items():
                tasks[e_str] = tg.create_task(e_cls.search_embed(queries=[query]))

            if has_default_embedder:
                default_task = tg.create_task(
                    self._default_embedder.search_embed(queries=[query])
                )

        results: MutableMapping[str, Sequence[float]] = {}
        for set_id in set_ids:
            embedder_str = set_id_embedders[set_id]

            if embedder_str is None:
                assert default_task is not None

                results[set_id] = default_task.result()[0]
            else:
                results[set_id] = tasks[embedder_str].result()[0]

        return results

    async def _set_ids_embedders(
        self,
        *,
        set_ids: Sequence[SetIdT],
    ) -> tuple[Mapping[str, str | None], Mapping[str, Embedder], bool]:
        async def _get_embedder_name(s_id: SetIdT) -> str | None:
            cfg = await self._semantic_config_storage.get_setid_config(set_id=s_id)
            return cfg.embedder_name

        tasks: MutableMapping[str, asyncio.Task[str | None]] = {}
        async with asyncio.TaskGroup() as tg:
            for s_id in set_ids:
                tasks[s_id] = tg.create_task(_get_embedder_name(s_id))

        set_id_embedders = {s_id: task.result() for s_id, task in tasks.items()}

        embedders: MutableMapping[str, Embedder] = {}
        has_default_embedder = False
        for embedder_name in set_id_embedders.values():
            if embedder_name is None:
                has_default_embedder = True
                continue

            if embedder_name in embedders:
                continue

            embed = await self._resource_manager.get_embedder(embedder_name)
            embedders[embedder_name] = embed

        return set_id_embedders, embedders, has_default_embedder

    async def _set_id_resource(
        self,
        set_id: SetIdT,
    ) -> Resources:
        config = await self._semantic_config_storage.get_setid_config(set_id=set_id)

        embedder: Embedder
        if config.embedder_name is None:
            # When no embedder is specified, use the default embedder and store it in the set_id config.
            await self._semantic_config_storage.set_setid_config(
                set_id=set_id,
                embedder_name=self._default_embedder_name,
            )

            embedder = self._default_embedder
        else:
            embedder = await self._resource_manager.get_embedder(config.embedder_name)

        llm_model: LanguageModel
        if config.llm_name is None:
            llm_model = self._default_language_model
        else:
            llm_model = await self._resource_manager.get_language_model(config.llm_name)

        if config.disabled_categories is None:
            disabled_categories = []
        else:
            disabled_categories = config.disabled_categories

        user_categories = config.categories

        default_categories = self._default_category_retriever(set_id)
        enabled_default = [
            category
            for category in default_categories
            if category.name not in disabled_categories
        ]

        categories = [*user_categories, *enabled_default]

        return Resources(
            embedder=embedder,
            language_model=llm_model,
            semantic_categories=categories,
        )

    async def delete_set_id(self, *, set_ids: Sequence[SetIdT]) -> None:
        logger.info("Deleting set ids %s", set_ids)

        async with asyncio.TaskGroup() as tg:
            tg.create_task(
                self._semantic_storage.delete_feature_set(
                    filter_expr=with_has_set_ids(set_ids=set_ids, filter_expr=None),
                )
            )
            tg.create_task(self._semantic_storage.reset_set_ids(set_ids=set_ids))

    async def get_set_id_category_names(self, *, set_id: SetIdT) -> list[str]:
        logger.debug("Getting category names for set id %s", set_id)

        resources = await self._set_id_resource(set_id=set_id)

        return list({c.name for c in resources.semantic_categories})

    async def set_set_id_config(
        self,
        *,
        set_id: SetIdT,
        embedder_name: str | None = None,
        llm_name: str | None = None,
    ) -> None:
        logger.info("Setting set id config for %s", set_id)

        current_set_id_embedder_name = (
            await self._semantic_config_storage.get_setid_config(set_id=set_id)
        ).embedder_name

        if embedder_name != current_set_id_embedder_name:
            has_features = False
            async for _ in self.get_set_features(set_ids=[set_id]):
                has_features = True
                break
            valid_changing_embedder = (
                current_set_id_embedder_name is None and not has_features
            )
            if not valid_changing_embedder:
                raise InvalidSetIdConfigurationError(set_id=set_id)

            dimensions = self._semantic_storage.vector_dimensions
            if embedder_name is not None and dimensions is not None:
                embedder = await self._resource_manager.get_embedder(embedder_name)
                if embedder.dimensions != dimensions:
                    raise ValueError(
                        f"Embedder {embedder_name!r} has {embedder.dimensions} dimensions; "
                        f"the semantic store has {dimensions}"
                    )

            # Reset any indexes that the set id may have referencing it.
            await self.delete_set_id(set_ids=[set_id])

        await self._semantic_config_storage.set_setid_config(
            set_id=set_id, embedder_name=embedder_name, llm_name=llm_name
        )

    async def get_set_id_config(
        self, *, set_id: SetIdT
    ) -> SemanticConfigStorage.Config:
        logger.debug("Getting set id config for %s", set_id)

        return await self._semantic_config_storage.get_setid_config(set_id=set_id)

    async def get_category(
        self,
        *,
        category_id: CategoryIdT,
    ) -> SemanticConfigStorage.Category | None:
        logger.debug("Getting category %s", category_id)

        return await self._semantic_config_storage.get_category(category_id=category_id)

    async def add_new_category_to_set_id(
        self,
        *,
        set_id: SetIdT,
        category_name: str,
        prompt: str,
        description: str | None,
    ) -> CategoryIdT:
        logger.info("Adding new category %s to set %s", category_name, set_id)

        category_id = await self._semantic_config_storage.create_category(
            set_id=set_id,
            category_name=category_name,
            prompt=prompt,
            description=description,
        )

        return category_id

    async def add_new_category_to_set_type(
        self,
        *,
        set_type_id: str,
        category_name: str,
        prompt: str,
        description: str | None,
    ) -> CategoryIdT:
        logger.info("Adding new category %s to set type %s", category_name, set_type_id)

        return await self._semantic_config_storage.create_set_type_category(
            set_type_id=set_type_id,
            category_name=category_name,
            prompt=prompt,
            description=description,
        )

    async def get_set_type_categories(
        self, *, set_type_id: str
    ) -> Sequence[SemanticCategory]:
        logger.debug("Getting set type categories for %s", set_type_id)

        return await self._semantic_config_storage.get_set_type_categories(
            set_type_id=set_type_id
        )

    async def clone_category(
        self,
        *,
        category_id: CategoryIdT,
        new_set_id: SetIdT,
        new_category_name: str,
    ) -> CategoryIdT:
        logger.info("Cloning category %s to %s", category_id, new_category_name)

        return await self._semantic_config_storage.clone_category(
            category_id=category_id,
            new_set_id=new_set_id,
            new_name=new_category_name,
        )

    async def disable_category(self, *, set_id: SetIdT, category_name: str) -> None:
        logger.info("Disabling default category %s for set %s", category_name, set_id)

        await self._semantic_config_storage.add_disabled_category_to_setid(
            set_id=set_id,
            category_name=category_name,
        )

    async def get_category_set_ids(
        self,
        *,
        category_id: CategoryIdT,
    ) -> Sequence[SetIdT]:
        logger.debug("Getting set_ids for category %s", category_id)

        return await self._semantic_config_storage.get_category_set_ids(
            category_id=category_id
        )

    async def delete_category(
        self,
        *,
        category_id: CategoryIdT,
    ) -> None:
        logger.info("Deleting category %s", category_id)

        async with asyncio.TaskGroup() as tg:
            set_ids_task = tg.create_task(
                self._semantic_config_storage.get_category_set_ids(
                    category_id=category_id,
                )
            )

            category_task = tg.create_task(
                self._semantic_config_storage.get_category(
                    category_id=category_id,
                )
            )

        set_ids = set_ids_task.result()
        category = category_task.result()

        if category is not None and set_ids:
            logger.debug(
                "Deleting features for category %s for set_ids: %s",
                category.name,
                set_ids,
            )

            await self.delete_feature_set(
                set_ids=set_ids,
                filter_expr=Comparison(
                    field="category_name",
                    op="=",
                    value=category.name,
                ),
            )
        else:
            logger.debug(
                "No features found for category %s, nothing to delete",
                category_id,
            )

        await self._semantic_config_storage.delete_category(category_id=category_id)

    async def add_tag(
        self,
        *,
        category_id: CategoryIdT,
        tag_name: str,
        tag_description: str,
    ) -> TagIdT:
        logger.info("Adding tag %s to category %s", tag_name, category_id)

        return await self._semantic_config_storage.add_tag(
            category_id=category_id,
            tag_name=tag_name,
            description=tag_description,
        )

    async def update_tag(
        self,
        *,
        tag_id: TagIdT,
        tag_name: str,
        tag_description: str,
    ) -> None:
        logger.info("Updating tag %s", tag_id)

        await self._semantic_config_storage.update_tag(
            tag_id=tag_id,
            tag_name=tag_name,
            tag_description=tag_description,
        )

    async def delete_tag(self, *, tag_id: TagIdT) -> None:
        logger.info("Deleting tag %s", tag_id)

        await self._semantic_config_storage.delete_tag(tag_id=tag_id)

    async def list_set_id_starts_with(self, prefix: str) -> AsyncIterator[SetIdT]:
        logger.debug("Listing set ids starts with %s", prefix)

        async for set_id in self._semantic_storage.get_set_ids_starts_with(prefix):
            yield set_id

    async def _interruptible_sleep(self, seconds: float) -> None:
        """Sleep that wakes early when shutdown is requested."""
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._shutdown_event.wait(), timeout=seconds)

    async def _background_ingestion_task(
        self, is_episode_live: Callable[[Episode], Awaitable[bool]]
    ) -> None:
        ingestion_service = IngestionService(
            params=IngestionService.Params(
                semantic_storage=self._semantic_storage,
                resource_retriever=self._set_id_resource,
                history_store=self._episode_storage,
                is_episode_live=is_episode_live,
                max_features_per_update=self._max_features_per_update,
                missing_episode_grace_period_sec=self._missing_episode_grace_period_sec,
                debug_fail_loudly=self._debug_fail_loudly,
            ),
        )

        backoff_sec = self._background_ingestion_interval_sec

        while not self._is_shutting_down:
            dirty_sets = [
                s
                async for s in self._semantic_storage.get_history_set_ids(
                    min_uningested_messages=self._feature_update_message_limit,
                    older_than=(await self._semantic_storage.get_storage_time())
                    - self._feature_time_limit,
                )
            ]

            if len(dirty_sets) == 0:
                # Reset backoff so prior error-induced backoff doesn't carry
                # over across long idle periods.
                backoff_sec = self._background_ingestion_interval_sec
                await self._interruptible_sleep(self._background_ingestion_interval_sec)
                continue

            had_errors = False
            try:
                await ingestion_service.process_set_ids(dirty_sets)
            except Exception:
                if self._debug_fail_loudly:
                    raise
                had_errors = True
                logger.exception(
                    "background ingestion failed, backing off %.1fs", backoff_sec
                )

            # Always attempt purge — purge_ingested_rows only deletes rows
            # for fully-ingested sets, so partially-failed sets are skipped
            # and their duplicate guard is preserved.
            purged = await self._semantic_storage.purge_ingested_rows(dirty_sets)
            if purged:
                logger.info(
                    "purged %d ingested rows for %d sets", purged, len(dirty_sets)
                )

            if had_errors:
                await self._interruptible_sleep(backoff_sec)
                backoff_sec = min(backoff_sec * 2, 60.0)
            else:
                backoff_sec = self._background_ingestion_interval_sec
                await self._interruptible_sleep(self._background_ingestion_interval_sec)
