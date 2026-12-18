"""Abstract interfaces for semantic storage implementations."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import numpy as np
from pydantic import InstanceOf

from memmachine_server.common.filter.filter_parser import FilterExpr
from memmachine_server.semantic_memory.semantic_model import (
    FeatureIdT,
    SemanticFeature,
    SetIdT,
)


class SemanticStorage(ABC):
    """Base class for semantic storage backends."""

    backend_name: str | None = None

    @abstractmethod
    async def prepare(self) -> None:
        """
        Create the storage's durable resources, starting from none.

        The caller runs it before `startup`, while no other process uses the
        storage. Run again on what it created, it changes nothing.
        """
        raise NotImplementedError

    @abstractmethod
    async def validate_prepared(self) -> None:
        """
        Validate that what `prepare` creates is there, and is what the storage needs.

        It changes nothing, and can be called without `startup`.

        Raises:
            NotPreparedError:
                If a durable resource is missing, or is not what the storage
                needs.
        """
        raise NotImplementedError

    @abstractmethod
    async def startup(self) -> None:
        """
        Start the storage on the durable resources `prepare` created, creating none.

        Raises:
            NotPreparedError:
                If `validate_prepared` refuses them.
        """
        raise NotImplementedError

    @abstractmethod
    async def cleanup(self) -> None:
        """Clean up semantic storage resources."""
        raise NotImplementedError

    @abstractmethod
    async def delete_all(self) -> None:
        """Delete all semantic features in the storage."""
        raise NotImplementedError

    @abstractmethod
    async def reset_set_ids(self, set_ids: Sequence[SetIdT]) -> None:
        """Reset the set ids for the provided feature sets."""
        raise NotImplementedError

    @abstractmethod
    async def get_feature(
        self,
        feature_id: FeatureIdT,
        load_citations: bool = False,
    ) -> SemanticFeature | None:
        """Fetch a feature by id, optionally loading citation details."""
        raise NotImplementedError

    @abstractmethod
    async def add_feature(
        self,
        *,
        set_id: SetIdT,
        category_name: str,
        feature: str,
        value: str,
        tag: str,
        embedding: InstanceOf[np.ndarray],
        metadata: Mapping[str, Any] | None = None,
    ) -> FeatureIdT:
        """Add a new feature to the user."""
        raise NotImplementedError

    @abstractmethod
    async def update_feature(
        self,
        feature_id: FeatureIdT,
        *,
        set_id: SetIdT | None = None,
        category_name: str | None = None,
        feature: str | None = None,
        value: str | None = None,
        tag: str | None = None,
        embedding: InstanceOf[np.ndarray] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Update an existing feature with any provided fields."""
        raise NotImplementedError

    @abstractmethod
    async def delete_features(self, feature_ids: Sequence[FeatureIdT]) -> None:
        """Delete the requested feature ids."""
        raise NotImplementedError

    @dataclass
    class VectorSearchOpts:
        """Parameters controlling vector similarity constraints for retrieval."""

        query_embedding: InstanceOf[np.ndarray]
        min_distance: float | None = None

    @abstractmethod
    def get_feature_set(
        self,
        *,
        filter_expr: FilterExpr | None = None,
        page_size: int | None = None,
        page_num: int | None = None,
        vector_search_opts: VectorSearchOpts | None = None,
        tag_threshold: int | None = None,
        load_citations: bool = False,
    ) -> AsyncIterator[SemanticFeature]:
        """
        Retrieve features matching the provided filters.

        Returns:
            An async iterator of features with their metadata and timestamps.

        """
        raise NotImplementedError

    @abstractmethod
    async def delete_feature_set(
        self,
        *,
        filter_expr: FilterExpr | None = None,
    ) -> None:
        """Delete features matching the given filters."""
        raise NotImplementedError

    @abstractmethod
    async def add_citations(
        self,
        feature_id: FeatureIdT,
        history_ids: Sequence[UUID],
    ) -> None:
        """Associate history ids as citations for a feature."""
        raise NotImplementedError

    @abstractmethod
    def get_history_messages(
        self,
        *,
        set_ids: Sequence[SetIdT] | None = None,
        limit: int | None = None,
        is_ingested: bool | None = None,
    ) -> AsyncIterator[UUID]:
        """Order by episode time, then episode UUID."""
        raise NotImplementedError

    @abstractmethod
    async def get_history_registration_times(
        self, set_id: SetIdT, history_ids: Sequence[UUID]
    ) -> dict[UUID, datetime]:
        """Return registration times for history rows in a set."""
        raise NotImplementedError

    @abstractmethod
    async def get_storage_time(self) -> datetime:
        """Return the clock used to stamp history registrations."""
        raise NotImplementedError

    @abstractmethod
    async def get_history_messages_count(
        self,
        *,
        set_ids: Sequence[SetIdT] | None = None,
        is_ingested: bool | None = None,
    ) -> int:
        """Return the count of history messages."""
        raise NotImplementedError

    @abstractmethod
    async def add_history_to_set(
        self,
        set_id: SetIdT,
        history_id: UUID,
        *,
        created_at: datetime | None = None,
        registered_at: datetime | None = None,
    ) -> None:
        """Attach an episode with event time; registered_at overrides the test clock."""
        raise NotImplementedError

    @abstractmethod
    async def delete_history(self, history_ids: Sequence[UUID]) -> None:
        """Delete history references and citations for the episode IDs."""
        raise NotImplementedError

    @abstractmethod
    async def delete_history_set(self, set_ids: Sequence[SetIdT]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def mark_messages_ingested(
        self,
        *,
        set_id: SetIdT,
        history_ids: Sequence[UUID],
    ) -> None:
        """Mark the provided history messages as ingested."""
        raise NotImplementedError

    @abstractmethod
    def get_history_set_ids(
        self,
        *,
        min_uningested_messages: int | None = None,
        older_than: datetime | None = None,
    ) -> AsyncIterator[SetIdT]:
        """Return all set id's that match the specified filters."""
        raise NotImplementedError

    @abstractmethod
    async def purge_ingested_rows(self, set_ids: list[SetIdT]) -> int:
        """Delete history rows for the provided set_ids where all messages are marked as ingested.

        Skips any set that still has un-ingested messages to preserve the duplicate guard.

        Returns:
            int: Total number of history rows deleted across all provided set_ids.
        """
        raise NotImplementedError

    @abstractmethod
    def get_set_ids_starts_with(self, prefix: str) -> AsyncIterator[SetIdT]:
        """Return all set id's that start with the specified prefix."""
        raise NotImplementedError
