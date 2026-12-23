"""Episodic memory configuration and merge utilities."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field

from memmachine_server.common.configuration.mixin_confs import (
    MetricsFactoryIdMixin,
    YamlSerializableMixin,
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


# Segmenter / Deriver sub-configurations for long-term memory.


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


class LongTermMemoryConf(BaseModel):
    """
    A session's long-term memory, held in event memory (VectorStore + SegmentStore).

    Its vector store, segment store, partition registry, and embedder are the
    deployment's.
    """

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


class LongTermMemoryConfPartial(BaseModel):
    """Partial configuration for long-term memory."""

    backend: Literal["event"] | None = Field(
        default=None,
        description="Long-term memory backend. None is the same as 'event'.",
    )
    session_id: str | None = Field(
        default=None,
        description="Session identifier",
    )

    vector_store: str | None = Field(
        default=None,
        description="ID of the VectorStore",
    )
    segment_store: str | None = Field(
        default=None,
        description="ID of the SQL engine resource for the segment store",
    )
    partition_registry: str | None = Field(
        default=None,
        description=(
            "ID of the SQL engine resource that holds the registry of event "
            "memory's partitions"
        ),
    )
    tombstone_retention_seconds: int = Field(
        default=86400,
        gt=0,
        description=(
            "Seconds a deleted partition's records are kept before its purge "
            "starts, so every write in flight at the deletion has landed and is "
            "reclaimed"
        ),
    )
    segmenter: SegmenterConf | None = Field(
        default=None,
        description="Segmenter sub-configuration",
    )
    deriver: DeriverConf | None = Field(
        default=None,
        description="Deriver sub-configuration",
    )

    embedder: str | None = Field(
        default=None,
        description="ID of the Embedder instance for creating embeddings",
    )
    reranker: str | None = Field(
        default=None,
        description="ID of the Reranker instance for reranking search results",
    )

    def merge(self, other: Self) -> LongTermMemoryConf:
        """Merge with another partial into a complete long-term config."""
        return merge_partial_configs(self, other, LongTermMemoryConf)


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
        description="The long-term memory configuration",
    )
    long_term_memory_enabled: bool = Field(
        default=True,
        description="Whether the long-term memory is enabled",
    )
    enabled: bool = Field(
        default=True,
        description="Whether the episodic memory is enabled",
    )


class EpisodicMemoryConfPartial(YamlSerializableMixin):
    """Partial configuration for episodic memory with nested sections."""

    session_key: str | None = Field(
        default=None,
        min_length=1,
        description="The unique identifier for the session",
    )
    metrics_factory_id: str | None = Field(
        default=None,
        description="ID of the metrics factory",
    )
    long_term_memory: LongTermMemoryConfPartial | None = Field(
        default=None,
        description="Partial configuration for long-term memory in episodic memory",
    )
    long_term_memory_enabled: bool | None = Field(
        default=None,
        description="Whether the long-term memory is enabled",
    )
    enabled: bool | None = Field(
        default=True,
        description="Whether the episodic memory is enabled",
    )

    def merge(self, other: Self) -> EpisodicMemoryConf:
        """Merge scalar fields, then merge nested configuration blocks."""
        # ---- Step 1: merge scalar fields (this ignores nested configs) ----
        merged = merge_partial_configs(self, other, EpisodicMemoryConfPartial)

        # ---- Step 2: normalize partial nested configs ----
        # Convert None -> empty partial so merge() always works
        ltm_self = self.long_term_memory or LongTermMemoryConfPartial()
        ltm_other = other.long_term_memory or LongTermMemoryConfPartial()

        # ---- Step 3: perform merges using each component's own merge() method ----
        session_key = merged.session_key
        if session_key is None:
            raise ValueError("EpisodicMemoryConfPartial.merge() requires session_key")

        ltm_self.session_id = session_key
        ltm_merged = ltm_self.merge(ltm_other)

        # ---- Step 4: update nested configuration in the base result ----
        return EpisodicMemoryConf(
            session_key=session_key,
            metrics_factory_id=merged.metrics_factory_id
            if merged.metrics_factory_id is not None
            else "prometheus",
            long_term_memory=ltm_merged,
            long_term_memory_enabled=True
            if merged.long_term_memory_enabled is None
            else merged.long_term_memory_enabled,
            enabled=True if merged.enabled is None else merged.enabled,
        )
