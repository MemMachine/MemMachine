"""The event memory that the LongMemEval scripts ingest into and search, on SQLite."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
import openai
from memmachine_server.common.embedder.openai_embedder import (
    OpenAIEmbedder,
    OpenAIEmbedderParams,
)
from memmachine_server.common.partition_registry.sqlalchemy_partition_registry import (
    SQLAlchemyPartitionRegistry,
    SQLAlchemyPartitionRegistryParams,
)
from memmachine_server.common.reranker.amazon_bedrock_reranker import (
    AmazonBedrockReranker,
    AmazonBedrockRerankerParams,
)
from memmachine_server.common.sql import (
    enable_sqlite_explicit_begin,
    enable_sqlite_foreign_keys,
)
from memmachine_server.common.vector_store import VectorStoreSchema
from memmachine_server.common.vector_store.sqlite_vec_vector_store import (
    SQLiteVecVectorStore,
    SQLiteVecVectorStoreParams,
    load_sqlite_vec_extension,
)
from memmachine_server.episodic_memory.event_memory.deriver.text_deriver import (
    SentenceTextDeriver,
)
from memmachine_server.episodic_memory.event_memory.event_memory import (
    EventMemory,
    EventMemoryParams,
)
from memmachine_server.episodic_memory.event_memory.segment_store.sqlalchemy_segment_store import (
    SQLAlchemySegmentStore,
    SQLAlchemySegmentStoreParams,
)
from memmachine_server.episodic_memory.event_memory.segmenter.passthrough_segmenter import (
    PassthroughSegmenter,
)
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

DEFAULT_DATABASE_DIRECTORY = "longmemeval_databases"


def _create_directory(directory: str) -> Path:
    directory_path = Path(directory)
    directory_path.mkdir(parents=True, exist_ok=True)
    return directory_path


def _create_sqlite_engine(database_path: Path) -> AsyncEngine:
    engine = create_async_engine(f"sqlite+aiosqlite:///{database_path}")
    enable_sqlite_explicit_begin(engine)
    enable_sqlite_foreign_keys(engine)
    return engine


@asynccontextmanager
async def open_event_memory(
    database_directory: str, openai_client: openai.AsyncOpenAI
) -> AsyncIterator[EventMemory]:
    """Open the event memory in a directory, creating its databases if they are missing."""
    directory_path = _create_directory(database_directory)

    embedder = OpenAIEmbedder(
        OpenAIEmbedderParams(
            client=openai_client,
            model="text-embedding-3-small",
            dimensions=1536,
            max_input_length=2048,
        )
    )

    region = "us-west-2"
    reranker = AmazonBedrockReranker(
        AmazonBedrockRerankerParams(
            client=boto3.client(
                "bedrock-agent-runtime",
                region_name=region,
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            ),
            region=region,
            model_id="cohere.rerank-v3-5:0",
        )
    )

    segment_engine = _create_sqlite_engine(directory_path / "segments.db")
    vector_engine = _create_sqlite_engine(directory_path / "vectors.db")
    load_sqlite_vec_extension(vector_engine)

    segment_store = SQLAlchemySegmentStore(
        SQLAlchemySegmentStoreParams(engine=segment_engine)
    )
    partition_registry = SQLAlchemyPartitionRegistry(
        SQLAlchemyPartitionRegistryParams(
            engine=segment_engine,
            partition_namespace="longmemeval",
            tombstone_retention_seconds=0,
        )
    )
    vector_store = SQLiteVecVectorStore(
        SQLiteVecVectorStoreParams(
            engine=vector_engine,
            vector_store_name="longmemeval",
            store_schema=VectorStoreSchema(
                vector_dimensions=embedder.dimensions,
                similarity_metric=embedder.similarity_metric,
                indexed_properties=EventMemory.expected_vector_store_indexed_properties(),
            ),
        )
    )

    stores = (segment_store, partition_registry, vector_store)
    try:
        for store in stores:
            await store.prepare()
            await store.startup()

        yield EventMemory(
            EventMemoryParams(
                segment_store=segment_store,
                vector_store=vector_store,
                partition_registry=partition_registry,
                segmenter=PassthroughSegmenter(),
                deriver=SentenceTextDeriver(),
                embedder=embedder,
                reranker=reranker,
            )
        )
    finally:
        for engine in (segment_engine, vector_engine):
            await engine.dispose()
