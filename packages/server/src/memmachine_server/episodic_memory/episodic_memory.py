"""
Defines the core memory instance for a specific conversational context.

This module provides the `EpisodicMemory` class, which acts as the primary
orchestrator for an individual memory session. It wraps long-term episodic
memory storage to provide a unified interface for adding, deleting, and
retrieving conversational episodes.

Key responsibilities include:
- Managing the lifecycle of the memory instance through reference counting.
- Adding new conversational `Episode` objects to long-term memory.
- Retrieving relevant context for a query from long-term memory.
- Each instance is managed by the `EpisodicMemoryManager`.
"""

import logging
import time
from collections.abc import Iterable
from typing import get_args
from uuid import UUID

from pydantic import BaseModel, Field, InstanceOf

from memmachine_server.common.data_types import PropertyValue
from memmachine_server.common.episode_store import (
    Episode,
    EpisodeResponse,
)
from memmachine_server.common.filter.filter_parser import (
    FilterExpr,
)
from memmachine_server.common.metrics_factory import MetricsFactory
from memmachine_server.episodic_memory.long_term_memory.long_term_memory import (
    LongTermMemory,
)

logger = logging.getLogger(__name__)


class EpisodicMemoryParams(BaseModel):
    """
    Parameters for configuring the EpisodicMemory.

    Attributes:
        session_key (str): The unique identifier for the session.
        metrics_factory (MetricsFactory): The metrics factory.
        long_term_memory (LongTermMemory | None): The long-term memory.
        enabled (bool): Whether the episodic memory is enabled.

    """

    session_key: str = Field(
        ...,
        min_length=1,
        description="The unique identifier for the session",
    )
    metrics_factory: InstanceOf[MetricsFactory] = Field(
        ...,
        description="The metrics factory",
    )
    long_term_memory: InstanceOf[LongTermMemory] | None = Field(
        default=None,
        description="The long-term memory",
    )
    enabled: bool = Field(
        default=True,
        description="Whether the episodic memory is enabled",
    )


class EpisodicMemory:
    """
    Represents a single, isolated memory instance for a specific session.

    This class orchestrates access to long-term episodic memory. It manages
    the lifecycle of the memory, handles adding and deleting episodes, and
    provides methods to retrieve contextual information for queries.

    Each instance is tied to a unique session key.
    """

    def __init__(
        self,
        params: EpisodicMemoryParams,
    ) -> None:
        """
        Initialize an EpisodicMemory instance.

        Args:
            params (EpisodicMemoryParams): Parameters for the EpisodicMemory.

        """
        self._closed = False

        self._session_key = params.session_key
        self._long_term_memory: LongTermMemory | None = params.long_term_memory

        self._enabled = params.enabled
        if not self._enabled:
            return

        metrics_manager = params.metrics_factory
        # Initialize metrics
        self._ingestion_latency_summary = metrics_manager.get_summary(
            "Ingestion_latency",
            "Latency of Episode ingestion in milliseconds",
        )
        self._query_latency_summary = metrics_manager.get_summary(
            "query_latency",
            "Latency of query processing in milliseconds",
        )
        self._ingestion_counter = metrics_manager.get_counter(
            "Ingestion_count",
            "Count of Episode ingestion",
        )
        self._query_counter = metrics_manager.get_counter(
            "query_count",
            "Count of query processing",
        )

    @property
    def long_term_memory(self) -> LongTermMemory | None:
        """
        Get the long-term memory of the episodic memory instance.

        Returns:
            The long-term memory of the episodic memory instance.

        """
        return self._long_term_memory

    @long_term_memory.setter
    def long_term_memory(self, value: LongTermMemory | None) -> None:
        """
        Set the long-term memory of the episodic memory instance.

        This allows the long-term memory to be injected.

        Args:
            value: The new long-term memory of the episodic memory instance.

        """
        self._long_term_memory = value

    @property
    def session_key(self) -> str:
        """
        Get the session key of the episodic memory instance.

        Returns:
            The session key of the episodic memory instance.

        """
        return self._session_key

    async def add_memory_episodes(self, episodes: list[Episode]) -> None:
        """
        Add new memory episodes to long-term memory.

        Args:
            episodes: Episode instances to ingest.

        """
        if not self._enabled:
            return
        start_time = time.monotonic_ns()

        if self._closed:
            raise RuntimeError(f"Memory is closed {self._session_key}")
        # Create filterable property
        for episode in episodes:
            if episode.metadata is not None and episode.filterable_metadata is None:
                episode.filterable_metadata = {}
                for key, value in episode.metadata.items():
                    if isinstance(value, get_args(PropertyValue)):
                        episode.filterable_metadata[key] = value

        if self._long_term_memory:
            await self._long_term_memory.add_episodes(episodes)
        end_time = time.monotonic_ns()
        delta = (end_time - start_time) / 1000000
        self._ingestion_latency_summary.observe(delta)
        self._ingestion_counter.increment()

    async def close(self) -> None:
        """Mark the episodic memory instance as closed."""
        self._closed = True

    async def delete_episodes(self, uids: Iterable[UUID]) -> None:
        """Delete episodes by UID."""
        if not self._enabled:
            return

        uids = list(uids)
        if self._long_term_memory:
            await self._long_term_memory.delete_episodes(uids)

    class QueryResponse(BaseModel):
        """Search results from episodic memory."""

        class LongTermMemoryResponse(BaseModel):
            """Search results from long-term memory."""

            episodes: list[EpisodeResponse]

        long_term_memory: LongTermMemoryResponse

    async def _query_long_term_memory(
        self,
        *,
        query: str,
        limit: int,
        expand_context: int,
        score_threshold: float,
        property_filter: FilterExpr | None,
    ) -> list[tuple[float, Episode]]:
        """Query long-term memory or return an empty result if unavailable."""
        if self._long_term_memory is None:
            return []

        return await self._long_term_memory.query(
            query,
            num_episodes_limit=limit,
            expand_context=expand_context,
            score_threshold=score_threshold,
            property_filter=property_filter,
        )

    async def query_memory(
        self,
        query: str,
        *,
        limit: int | None = None,
        expand_context: int = 0,
        score_threshold: float = -float("inf"),
        property_filter: FilterExpr | None = None,
    ) -> QueryResponse | None:
        """
        Retrieve relevant context for a given query from long-term memory.

        Args:
            query: The query string to find context for.
            limit: The maximum number of episodes to return. The default
                   value is 20.
            expand_context: The number of additional episodes to include
                            around each matched episode from long-term memory.
            score_threshold: Minimum score to consider a match.
            property_filter: Properties to filter episodic memory searches.

        Returns:
            A QueryResponse containing matched episodes, or None when disabled.

        """
        if not self._enabled:
            return None
        start_time = time.monotonic_ns()
        search_limit = limit if limit is not None else 20

        scored_long_episodes = await self._query_long_term_memory(
            query=query,
            limit=search_limit,
            expand_context=expand_context,
            score_threshold=score_threshold,
            property_filter=property_filter,
        )

        end_time = time.monotonic_ns()
        delta = (end_time - start_time) / 1000000
        self._query_latency_summary.observe(delta)
        self._query_counter.increment()

        return EpisodicMemory.QueryResponse(
            long_term_memory=EpisodicMemory.QueryResponse.LongTermMemoryResponse(
                episodes=[
                    EpisodeResponse(score=score, **episode.model_dump())
                    for score, episode in scored_long_episodes
                ],
            ),
        )
