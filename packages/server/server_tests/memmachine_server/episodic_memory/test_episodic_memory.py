"""Tests for the EpisodicMemory class."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, create_autospec
from uuid import uuid4

import pytest

from memmachine_server.common.episode_store import Episode, EpisodeResponse
from memmachine_server.common.metrics_factory import MetricsFactory
from memmachine_server.episodic_memory.episodic_memory import (
    EpisodicMemory,
    EpisodicMemoryParams,
)
from memmachine_server.episodic_memory.long_term_memory.long_term_memory import (
    LongTermMemory,
)


def create_test_episode(**kwargs):
    """Helper function to create a valid Episode for testing."""
    defaults: dict[str, object] = {
        "uid": str(uuid4()),
        "session_key": "test_session",
        "content": "test content",
        "created_at": datetime.now(tz=UTC),
        "producer_id": "test_producer",
        "producer_role": "user",
    }
    defaults.update(kwargs)
    return Episode.model_validate(defaults)


@pytest.fixture
def mock_metrics_factory():
    return MagicMock(spec=MetricsFactory)


@pytest.fixture
def mock_long_term_memory():
    """Fixture for a mocked LongTermMemory."""
    return create_autospec(LongTermMemory, instance=True)


@pytest.fixture
def episodic_memory_params(
    mock_metrics_factory,
    mock_long_term_memory,
):
    """Fixture for EpisodicMemoryParams."""
    return EpisodicMemoryParams(
        session_key="test_session",
        metrics_factory=mock_metrics_factory,
        long_term_memory=mock_long_term_memory,
        enabled=True,
    )


@pytest.fixture
def episodic_memory(episodic_memory_params):
    """Fixture for an EpisodicMemory instance."""
    return EpisodicMemory(episodic_memory_params)


@pytest.mark.asyncio
async def test_init_success(episodic_memory_params, mock_metrics_factory):
    """Test successful initialization of EpisodicMemory."""
    memory = EpisodicMemory(episodic_memory_params)
    assert memory.session_key == "test_session"
    assert memory.long_term_memory is not None
    mock_metrics_factory.get_summary.assert_any_call(
        "Ingestion_latency",
        "Latency of Episode ingestion in milliseconds",
    )
    mock_metrics_factory.get_counter.assert_any_call(
        "Ingestion_count",
        "Count of Episode ingestion",
    )


@pytest.mark.asyncio
async def test_init_without_long_term_memory_allows_noop_operations(
    episodic_memory_params,
):
    """An enabled EpisodicMemory with long_term_memory=None accepts adds, deletes, and queries."""
    episodic_memory_params.long_term_memory = None
    memory = EpisodicMemory(episodic_memory_params)

    episode = create_test_episode()
    await memory.add_memory_episodes([episode])
    await memory.delete_episodes([episode.uid])
    response = await memory.query_memory("test query")

    assert response is not None
    assert response.long_term_memory.episodes == []


def test_init_disabled(episodic_memory_params, mock_metrics_factory):
    """Test initialization when memory is disabled."""
    episodic_memory_params.enabled = False
    episodic_memory_params.long_term_memory = None
    memory = EpisodicMemory(episodic_memory_params)
    assert not memory._enabled
    mock_metrics_factory.get_summary.assert_not_called()


@pytest.mark.asyncio
async def test_add_memory_episode(
    episodic_memory,
    mock_long_term_memory,
):
    """Test adding a memory episode."""
    episode = create_test_episode()
    await episodic_memory.add_memory_episodes([episode])
    mock_long_term_memory.add_episodes.assert_awaited_once_with([episode])


@pytest.mark.asyncio
async def test_add_memory_episode_when_disabled(
    episodic_memory_params,
    mock_long_term_memory,
):
    """Test that add_memory_episode does nothing when disabled."""
    episodic_memory_params.enabled = False
    memory = EpisodicMemory(episodic_memory_params)
    episode = create_test_episode()
    await memory.add_memory_episodes([episode])
    mock_long_term_memory.add_episodes.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_memory_episode_when_closed(episodic_memory):
    """Test that adding an episode to a closed memory raises RuntimeError."""
    await episodic_memory.close()
    with pytest.raises(RuntimeError, match="Memory is closed test_session"):
        await episodic_memory.add_memory_episodes([create_test_episode()])


@pytest.mark.asyncio
async def test_close(episodic_memory):
    """Test closing the episodic memory."""
    await episodic_memory.close()
    assert episodic_memory._closed


@pytest.mark.asyncio
async def test_close_when_disabled(episodic_memory_params):
    """Test that close marks disabled memory as closed."""
    episodic_memory_params.enabled = False
    memory = EpisodicMemory(episodic_memory_params)
    await memory.close()
    assert memory._closed


@pytest.mark.asyncio
async def test_delete_episodes(
    episodic_memory,
    mock_long_term_memory,
):
    """Test deleting episodes by UID."""
    uid1, uid2 = uuid4(), uuid4()
    await episodic_memory.delete_episodes([uid1, uid2])
    mock_long_term_memory.delete_episodes.assert_awaited_once_with([uid1, uid2])


@pytest.mark.asyncio
async def test_query_memory(
    episodic_memory,
    mock_long_term_memory,
):
    """Test querying episodic memory."""
    ep1 = create_test_episode(uid=str(uuid4()), content="first")
    ep2 = create_test_episode(uid=str(uuid4()), content="second")
    ep1_rsp = EpisodeResponse(score=0.4, **ep1.model_dump())
    ep2_rsp = EpisodeResponse(score=0.3, **ep2.model_dump())

    mock_long_term_memory.query.return_value = [(0.4, ep1), (0.3, ep2)]

    response = await episodic_memory.query_memory("test query")

    assert response is not None
    assert response.long_term_memory.episodes == [ep1_rsp, ep2_rsp]
    mock_long_term_memory.query.assert_awaited_once()


@pytest.mark.asyncio
async def test_query_memory_when_disabled(episodic_memory_params):
    """Test that query_memory returns None when disabled."""
    episodic_memory_params.enabled = False
    memory = EpisodicMemory(episodic_memory_params)
    response = await memory.query_memory("test query")
    assert response is None


def test_property_setters(episodic_memory):
    """Test the property setter for long-term memory."""
    new_ltm = AsyncMock()
    episodic_memory.long_term_memory = new_ltm
    assert episodic_memory.long_term_memory is new_ltm
