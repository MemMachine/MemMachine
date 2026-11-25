"""Unit tests for the Embedder base class."""

import asyncio
from typing import Any

import pytest

from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.embedder.embedder import Embedder, gather_or_cancel


class MockEmbedder(Embedder):
    """Mock implementation of Embedder for testing."""

    def __init__(self, batch_size: int | None = None) -> None:
        """Initialize the mock embedder."""
        super().__init__(batch_size=batch_size)
        self.ingest_calls: list[list[Any]] = []
        self.search_calls: list[list[Any]] = []

    async def _ingest_embed(
        self,
        inputs: list[Any],
        max_attempts: int = 1,
    ) -> list[list[float]]:
        self.ingest_calls.append(inputs)
        # Return dummy embeddings of dimension 2
        return [[0.1, 0.2] for _ in inputs]

    async def _search_embed(
        self,
        queries: list[Any],
        max_attempts: int = 1,
    ) -> list[list[float]]:
        self.search_calls.append(queries)
        # Return dummy embeddings of dimension 2
        return [[0.3, 0.4] for _ in queries]

    @property
    def model_id(self) -> str:
        return "mock-model"

    @property
    def dimensions(self) -> int:
        return 2

    @property
    def similarity_metric(self) -> SimilarityMetric:
        return SimilarityMetric.COSINE


@pytest.mark.asyncio
async def test_embedder_batching() -> None:
    """Test that the embedder correctly batches inputs."""
    batch_size = 2
    embedder = MockEmbedder(batch_size=batch_size)

    # Test ingest_embed batching
    inputs = ["a", "b", "c", "d", "e"]
    # Expected batches: ["a", "b"], ["c", "d"], ["e"]

    embeddings = await embedder.ingest_embed(inputs)

    assert len(embeddings) == 5
    assert len(embedder.ingest_calls) == 3
    assert embedder.ingest_calls[0] == ["a", "b"]
    assert embedder.ingest_calls[1] == ["c", "d"]
    assert embedder.ingest_calls[2] == ["e"]

    # Test search_embed batching
    queries = ["q1", "q2", "q3"]
    # Expected batches: ["q1", "q2"], ["q3"]

    search_embeddings = await embedder.search_embed(queries)

    assert len(search_embeddings) == 3
    assert len(embedder.search_calls) == 2
    assert embedder.search_calls[0] == ["q1", "q2"]
    assert embedder.search_calls[1] == ["q3"]


class _OneFailingBatchEmbedder(MockEmbedder):
    """Fails the batch holding "bad"; the other batches run until cancelled."""

    def __init__(self) -> None:
        super().__init__(batch_size=1)
        self.cancelled: list[Any] = []

    async def _embed(self, inputs: list[Any]) -> list[list[float]]:
        if inputs == ["bad"]:
            await asyncio.sleep(0.01)
            raise ValueError("bad input")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            self.cancelled.extend(inputs)
            raise
        return [[0.1, 0.2] for _ in inputs]

    async def _ingest_embed(
        self, inputs: list[Any], max_attempts: int = 1
    ) -> list[list[float]]:
        return await self._embed(inputs)

    async def _search_embed(
        self, queries: list[Any], max_attempts: int = 1
    ) -> list[list[float]]:
        return await self._embed(queries)


@pytest.mark.asyncio
@pytest.mark.parametrize("embed", ["ingest_embed", "search_embed"])
async def test_a_failed_batch_cancels_the_other_batches(embed) -> None:
    """A batch that fails ends the call, and the other batches end with it."""
    embedder = _OneFailingBatchEmbedder()

    with pytest.raises(ValueError, match="bad input"):
        await getattr(embedder, embed)(["a", "bad", "c"])

    # Cancelled and finished before the error reached the caller.
    assert sorted(embedder.cancelled) == ["a", "c"]


@pytest.mark.asyncio
async def test_a_cancelled_call_lets_every_batch_finish_its_cleanup() -> None:
    """Cancelling the caller cancels each batch once, so each cleans up in full."""
    cleaned: list[str] = []
    interrupted: list[str] = []

    async def batch(name: str, cleanup_seconds: float) -> list[list[float]]:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            try:
                await asyncio.sleep(cleanup_seconds)
                cleaned.append(name)
            except asyncio.CancelledError:
                interrupted.append(name)
            raise
        return []

    caller = asyncio.create_task(
        gather_or_cancel(batch("quick", 0.01), batch("slow", 0.1))
    )
    await asyncio.sleep(0.01)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    assert interrupted == []
    assert sorted(cleaned) == ["quick", "slow"]


@pytest.mark.asyncio
async def test_embedder_no_batching() -> None:
    """Test that the embedder works correctly without batching."""
    embedder = MockEmbedder(batch_size=None)

    inputs = ["a", "b", "c"]
    embeddings = await embedder.ingest_embed(inputs)

    assert len(embeddings) == 3
    assert len(embedder.ingest_calls) == 1
    assert embedder.ingest_calls[0] == ["a", "b", "c"]
