"""Episodic memory configuration and merge utilities."""

from typing import Annotated, Any, Literal, Self, cast

from pydantic import BaseModel, Discriminator, Field, Tag

from memmachine_server.common.configuration.mixin_confs import (
    MetricsFactoryIdMixin,
    YamlSerializableMixin,
)


def _long_term_memory_backend_discriminator(value: object) -> str:
    """
    Resolve the long-term-memory backend tag for the discriminated union.

    Parse-time default: a missing/None `backend` means the writer predates the
    discriminator, so deserialize as `"declarative"` (the legacy backend).
    Code that *creates* new configs is responsible for explicitly setting
    `backend="event"` if it wants the new default.

    Raises TypeError for inputs that cannot legitimately carry a `backend`
    discriminator (e.g. an int) or for non-string `backend` values, instead
    of silently coercing them into a declarative parse attempt that would
    then fail downstream with a less actionable error.
    """
    if isinstance(value, dict):
        backend = cast(dict[str, Any], value).get("backend")
    elif isinstance(value, BaseModel):
        backend = getattr(value, "backend", None)
    else:
        raise TypeError(
            "Cannot determine long-term-memory backend: expected a dict or a "
            f"LongTermMemoryConf instance, got {type(value).__name__}: "
            f"{value!r}."
        )

    if backend is None:
        return "declarative"
    if isinstance(backend, str):
        return backend
    raise TypeError(
        "Long-term-memory `backend` discriminator must be a string or omitted "
        f"(legacy default); got {type(backend).__name__}: {backend!r}."
    )


def merge_partial_configs[TFull: BaseModel, TPartial: BaseModel](
    primary: TPartial,
    fallback: TPartial,
    full_cls: type[TFull],
) -> TFull:
    """
    Merge partial Pydantic configs into a full configuration.

    - `primary` overrides `fallback`
    - Missing required fields (after merge) raise ValueError
    - Returns an instance of `full_cls`
    """
    data = {}

    for field in full_cls.model_fields:
        v1 = getattr(primary, field, None)
        v2 = getattr(fallback, field, None)

        if v1 is not None:
            data[field] = v1
        elif v2 is not None:
            data[field] = v2

    return full_cls(**data)


# Segmenter / Deriver sub-configurations for the event-backed long-term memory.


class PassthroughSegmenterConf(BaseModel):
    """One segment per block; no splitting."""

    type: Literal["passthrough"] = "passthrough"


class TextSegmenterConf(BaseModel):
    """Recursive-character text segmenter."""

    type: Literal["text"] = "text"
    max_chunk_length: int = Field(
        500,
        description="Max code-point length for text chunks",
    )


SegmenterConf = Annotated[
    PassthroughSegmenterConf | TextSegmenterConf,
    Field(discriminator="type"),
]


class WholeTextDeriverConf(BaseModel):
    """Whole-text deriver: one derivative per segment."""

    type: Literal["whole_text"] = "whole_text"


class SentenceTextDeriverConf(BaseModel):
    """Per-sentence text deriver."""

    type: Literal["sentence_text"] = "sentence_text"


DeriverConf = Annotated[
    WholeTextDeriverConf | SentenceTextDeriverConf,
    Field(discriminator="type"),
]


class DeclarativeLongTermMemoryConf(BaseModel):
    """Declarative-backend long-term memory (VectorGraphStore)."""

    backend: Literal["declarative"] = "declarative"
    session_id: str = Field(
        ...,
        description="Session identifier",
    )
    vector_graph_store: str = Field(
        ...,
        description="ID of the VectorGraphStore instance for storing and retrieving memories",
    )
    embedder: str = Field(
        ...,
        description="ID of the Embedder instance for creating embeddings",
    )
    reranker: str = Field(
        ...,
        description="ID of the Reranker instance for reranking search results",
    )
    message_sentence_chunking: bool = Field(
        False,
        description="Whether to chunk message episodes into sentences for embedding",
    )


class EventLongTermMemoryConf(BaseModel):
    """
    A session's event-backend long-term memory (VectorStore + SegmentStore).

    Its vector store, segment store, partition registry, and embedder are the
    deployment's.
    """

    backend: Literal["event"] = "event"
    session_id: str = Field(
        ...,
        description="Session identifier",
    )
    reranker: str | None = Field(
        default=None,
        description=(
            "ID of the Reranker instance. If None, embedding similarity scores "
            "are used for ordering."
        ),
    )
    segmenter: SegmenterConf = Field(
        default_factory=PassthroughSegmenterConf,
        description="Segmenter sub-configuration (default: passthrough)",
    )
    deriver: DeriverConf = Field(
        default_factory=WholeTextDeriverConf,
        description="Deriver sub-configuration (default: whole_text)",
    )


LongTermMemoryConf = Annotated[
    Annotated[DeclarativeLongTermMemoryConf, Tag("declarative")]
    | Annotated[EventLongTermMemoryConf, Tag("event")],
    Discriminator(_long_term_memory_backend_discriminator),
]


class EpisodicMemoryConf(MetricsFactoryIdMixin, YamlSerializableMixin):
    """Configuration for episodic memory service."""

    session_key: str = Field(
        ...,
        min_length=1,
        description="The unique identifier for the session",
    )
    metrics_factory_id: str = Field(
        default="prometheus",
        description="ID of the metrics factory",
    )
    long_term_memory: LongTermMemoryConf | None = Field(
        default=None,
        description="The episodic storage backend configuration",
    )
    enabled: bool = Field(
        default=True,
        description="Whether episodic memory is enabled",
    )


class EpisodicMemoryConfPartial(YamlSerializableMixin):
    """
    Partial configuration for episodic memory.

    A flat partial that can describe either backend. `merge()` resolves the
    discriminator (None -> declarative for backwards compat) and produces a
    complete `EpisodicMemoryConf`.
    """

    session_key: str | None = Field(
        default=None,
        min_length=1,
        description="The unique identifier for the session",
    )
    metrics_factory_id: str | None = Field(
        default=None,
        description="ID of the metrics factory",
    )
    enabled: bool | None = Field(
        default=True,
        description="Whether episodic memory is enabled",
    )
    backend: Literal["declarative", "event"] | None = Field(
        default=None,
        description=(
            "Episodic memory backend. None or 'declarative' uses the legacy "
            "VectorGraphStore-backed declarative memory. 'event' uses the "
            "VectorStore + SegmentStore event memory."
        ),
    )

    # Declarative-backend fields.
    vector_graph_store: str | None = Field(
        default=None,
        description="ID of the VectorGraphStore (declarative backend only)",
    )
    message_sentence_chunking: bool | None = Field(
        default=None,
        description="Sentence-chunk message episodes (declarative backend only)",
    )

    # Event-backend fields.
    vector_store: str | None = Field(
        default=None,
        description="ID of the VectorStore (event backend only)",
    )
    segment_store: str | None = Field(
        default=None,
        description="ID of the SQL engine resource for the segment store (event backend only)",
    )
    partition_registry: str | None = Field(
        default=None,
        description=(
            "ID of the SQL engine resource that holds the registry of event "
            "memory's partitions (event backend only)"
        ),
    )
    tombstone_retention_seconds: int = Field(
        default=86400,
        gt=0,
        description=(
            "Seconds a deleted partition's records are kept before its purge "
            "starts, so every write in flight at the deletion has landed and is "
            "reclaimed (event backend only)"
        ),
    )
    segmenter: SegmenterConf | None = Field(
        default=None,
        description="Segmenter sub-configuration (event backend only)",
    )
    deriver: DeriverConf | None = Field(
        default=None,
        description="Deriver sub-configuration (event backend only)",
    )

    # Shared fields.
    embedder: str | None = Field(
        default=None,
        description="ID of the Embedder instance for creating embeddings",
    )
    reranker: str | None = Field(
        default=None,
        description="ID of the Reranker instance for reranking search results",
    )

    def _merge_backend_conf(
        self,
        other: Self,
        session_key: str,
    ) -> LongTermMemoryConf:
        """Resolve the backend discriminator and merge backend-specific fields."""
        backend: Literal["declarative", "event"] = (
            self.backend
            if self.backend is not None
            else (other.backend if other.backend is not None else "declarative")
        )
        primary = self.model_copy(update={"backend": backend})
        fallback = other.model_copy(update={"backend": backend})
        full_cls: type[DeclarativeLongTermMemoryConf | EventLongTermMemoryConf] = (
            DeclarativeLongTermMemoryConf
            if backend == "declarative"
            else EventLongTermMemoryConf
        )
        data: dict[str, Any] = {"session_id": session_key}
        for field in full_cls.model_fields:
            if field == "session_id":
                continue
            v1 = getattr(primary, field, None)
            v2 = getattr(fallback, field, None)
            if v1 is not None:
                data[field] = v1
            elif v2 is not None:
                data[field] = v2
        return full_cls(**data)

    def merge(self, other: Self) -> EpisodicMemoryConf:
        """Merge with another partial into a complete episodic memory config."""
        merged = merge_partial_configs(self, other, EpisodicMemoryConfPartial)
        session_key = merged.session_key
        if session_key is None:
            raise ValueError("EpisodicMemoryConfPartial.merge() requires session_key")

        ltm_merged = self._merge_backend_conf(other, session_key)

        return EpisodicMemoryConf(
            session_key=session_key,
            metrics_factory_id=merged.metrics_factory_id
            if merged.metrics_factory_id is not None
            else "prometheus",
            long_term_memory=ltm_merged,
            enabled=True if merged.enabled is None else merged.enabled,
        )
