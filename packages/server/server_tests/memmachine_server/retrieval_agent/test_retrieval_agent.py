from __future__ import annotations

import importlib.util
import logging
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, Mock, patch
from uuid import NAMESPACE_URL, uuid5

import pytest

from memmachine_server.common.configuration.retrieval_config import OptimizedCoqConf
from memmachine_server.common.episode_store import Episode, EpisodeResponse
from memmachine_server.common.language_model.language_model import LanguageModel
from memmachine_server.common.reranker.reranker import Reranker
from memmachine_server.episodic_memory import EpisodicMemory
from memmachine_server.retrieval_agent import create_retrieval_agent
from memmachine_server.retrieval_agent.agents import (
    ChainOfQueryAgent,
    MemMachineAgent,
    SplitQueryAgent,
    ToolSelectAgent,
)
from memmachine_server.retrieval_agent.common.agent_api import (
    AgentToolBase,
    AgentToolBaseParam,
    QueryParam,
    QueryPolicy,
)


class DummyLanguageModel(LanguageModel):
    """Lightweight language model stub for unit tests."""

    def __init__(self, responses: list[str] | str) -> None:
        if isinstance(responses, str):
            responses = [responses]
        self._responses = responses
        self.call_count = 0

    async def generate_parsed_response(
        self,
        output_format: type[Any],
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        max_attempts: int = 1,
    ) -> Any | None:
        return None

    async def generate_response(
        self,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, str] | None = None,
        max_attempts: int = 1,
    ) -> tuple[str, Any]:
        return "", None

    async def generate_response_with_token_usage(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[str, Any, int, int]:
        idx = min(self.call_count, len(self._responses) - 1)
        response = self._responses[idx]
        self.call_count += 1
        return response, None, 1, 1


class DummyReranker(Reranker):
    """Reranker stub returning predefined scores."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self._scores = scores or []
        self.call_count = 0

    async def score(self, query: str, candidates: list[str]) -> list[float]:
        self.call_count += 1
        if self._scores and len(self._scores) == len(candidates):
            return list(self._scores)
        return [float(len(candidates) - idx) for idx in range(len(candidates))]


class FakeEpisodicMemory(EpisodicMemory):
    """EpisodicMemory stub that returns preset long-term episodes by query."""

    def __init__(self, episodes_by_query: dict[str, list[Episode]]) -> None:
        self._episodes_by_query = episodes_by_query
        self._session_key = "test-session"
        self.queries: list[str] = []
        self.calls: list[dict[str, Any]] = []

    async def query_memory(
        self,
        query: str,
        *,
        limit: int | None = None,
        expand_context: int = 0,
        score_threshold: float = -float("inf"),
        property_filter: Any | None = None,
        mode: EpisodicMemory.QueryMode = EpisodicMemory.QueryMode.BOTH,
    ) -> EpisodicMemory.QueryResponse | None:
        self.queries.append(query)
        self.calls.append(
            {
                "query": query,
                "limit": limit,
                "expand_context": expand_context,
                "score_threshold": score_threshold,
                "property_filter": property_filter,
                "mode": mode,
            }
        )
        episodes = self._episodes_by_query.get(query, [])
        search_limit = limit if limit is not None else len(episodes)
        return EpisodicMemory.QueryResponse(
            long_term_memory=EpisodicMemory.QueryResponse.LongTermMemoryResponse(
                episodes=[
                    EpisodeResponse(score=1.0, **episode.model_dump())
                    for episode in episodes[:search_limit]
                ]
            ),
            short_term_memory=EpisodicMemory.QueryResponse.ShortTermMemoryResponse(
                episodes=[],
                episode_summary=[],
            ),
        )


@pytest.fixture
def query_policy() -> QueryPolicy:
    return QueryPolicy(
        token_cost=0,
        time_cost=0,
        accuracy_score=0.0,
        confidence_score=0.0,
    )


def _build_episode(*, uid: str, content: str, created_at: datetime) -> Episode:
    return Episode(
        uid=uuid5(NAMESPACE_URL, uid),
        content=content,
        session_key="test-session",
        created_at=created_at,
        producer_id="unit-test",
        producer_role="assistant",
    )


@pytest.mark.asyncio
async def test_memmachine_agent_returns_episodes(query_policy: QueryPolicy) -> None:
    now = datetime.now(tz=UTC)
    episode = _build_episode(uid="e1", content="hello", created_at=now)
    memory = FakeEpisodicMemory({"hello": [episode]})
    reranker = DummyReranker()
    agent = MemMachineAgent(
        AgentToolBaseParam(
            model=None,
            children_tools=[],
            extra_params={},
            reranker=reranker,
        ),
    )

    result, metrics = await agent.do_query(
        query_policy,
        QueryParam(query="hello", limit=5, memory=memory),
    )

    assert result == [episode]
    assert metrics["memory_search_called"] == 1


@pytest.mark.asyncio
async def test_memmachine_agent_queries_long_term_memory_only(
    query_policy: QueryPolicy,
) -> None:
    now = datetime.now(tz=UTC)
    episode = _build_episode(uid="callback-e1", content="from-memory", created_at=now)
    memory = FakeEpisodicMemory({"callback-query": [episode]})
    agent = MemMachineAgent(
        AgentToolBaseParam(
            model=None,
            children_tools=[],
            extra_params={},
            reranker=DummyReranker(),
        ),
    )

    result, metrics = await agent.do_query(
        query_policy,
        QueryParam(
            query="callback-query",
            limit=3,
            expand_context=2,
            score_threshold=0.55,
            memory=memory,
        ),
    )

    assert result == [episode]
    assert metrics["memory_search_called"] == 1
    assert memory.calls == [
        {
            "query": "callback-query",
            "limit": 3,
            "expand_context": 2,
            "score_threshold": 0.55,
            "property_filter": None,
            "mode": EpisodicMemory.QueryMode.LONG_TERM_ONLY,
        }
    ]


@pytest.mark.asyncio
async def test_split_query_agent_aggregates_sub_queries(
    query_policy: QueryPolicy,
) -> None:
    now = datetime.now(tz=UTC)
    episode_a = _build_episode(uid="a", content="alpha", created_at=now)
    episode_b = _build_episode(
        uid="b",
        content="beta",
        created_at=now + timedelta(seconds=1),
    )
    memory = FakeEpisodicMemory({"Q1?": [episode_a], "Q2?": [episode_b]})
    reranker = DummyReranker()
    memory_agent = MemMachineAgent(
        AgentToolBaseParam(
            model=None,
            children_tools=[],
            extra_params={},
            reranker=reranker,
        ),
    )
    split_model = DummyLanguageModel("Q1?\nQ2?")
    split_agent = SplitQueryAgent(
        AgentToolBaseParam(
            model=split_model,
            children_tools=[memory_agent],
            extra_params={},
            reranker=reranker,
        ),
    )

    results, metrics = await split_agent.do_query(
        query_policy,
        QueryParam(query="original?", limit=10, memory=memory),
    )

    assert results == [episode_a, episode_b]
    assert metrics["queries"] == ["Q1?", "Q2?"]
    assert metrics["memory_search_called"] == 2


@pytest.mark.asyncio
async def test_tool_select_agent_uses_selected_tool(
    query_policy: QueryPolicy,
) -> None:
    now = datetime.now(tz=UTC)
    episode = _build_episode(uid="tool", content="tool-select", created_at=now)
    memory = FakeEpisodicMemory({"tool query": [episode]})
    reranker = DummyReranker()
    memory_agent = MemMachineAgent(
        AgentToolBaseParam(
            model=None,
            children_tools=[],
            extra_params={},
            reranker=reranker,
        ),
    )

    # LLM for the selector picks ChainOfQueryAgent directly.
    selector_model = DummyLanguageModel("ChainOfQueryAgent")
    split_agent = SplitQueryAgent(
        AgentToolBaseParam(
            model=DummyLanguageModel("unused"),
            children_tools=[memory_agent],
            extra_params={},
            reranker=reranker,
        ),
    )
    coq_agent = ChainOfQueryAgent(
        AgentToolBaseParam(
            model=DummyLanguageModel(
                '{"is_sufficient": true, "evidence_indices": [], "new_query": "", "confidence_score": 1.0}'
            ),
            children_tools=[memory_agent],
            extra_params={},
            reranker=reranker,
        ),
    )
    tool_select_agent = ToolSelectAgent(
        AgentToolBaseParam(
            model=selector_model,
            children_tools=[coq_agent, split_agent, memory_agent],
            extra_params={"default_tool_name": "MemMachineAgent"},
            reranker=reranker,
        ),
    )

    results, metrics = await tool_select_agent.do_query(
        query_policy,
        QueryParam(query="tool query", limit=5, memory=memory),
    )

    assert results == [episode]
    assert metrics["selected_tool"] == "ChainOfQueryAgent"
    assert selector_model.call_count == 1


@pytest.mark.asyncio
async def test_chain_of_query_agent_rewrites_and_accumulates_evidence(
    query_policy: QueryPolicy,
) -> None:
    now = datetime.now(tz=UTC)
    fact1 = _build_episode(uid="fact1", content="fact1", created_at=now)
    fact2 = _build_episode(
        uid="fact2",
        content="fact2",
        created_at=now + timedelta(seconds=1),
    )
    fact3 = _build_episode(
        uid="fact3",
        content="fact3",
        created_at=now + timedelta(seconds=2),
    )

    memory = FakeEpisodicMemory(
        {
            "original_query?": [fact1],
            "sub_query_1": [fact2],
            "sub_query_2": [fact3],
        },
    )
    reranker = DummyReranker()
    memory_agent = MemMachineAgent(
        AgentToolBaseParam(
            model=None,
            children_tools=[],
            extra_params={},
            reranker=reranker,
        ),
    )
    coq_model = DummyLanguageModel(
        [
            '{"is_sufficient": false, "evidence_indices": [0], "new_query": "sub_query_1", "confidence_score": 1.0}',
            '{"is_sufficient": false, "evidence_indices": [0, 1], "new_query": "sub_query_2", "confidence_score": 1.0}',
            '{"is_sufficient": true, "evidence_indices": [0, 1, 2], "new_query": "", "confidence_score": 1.0}',
        ]
    )
    coq_agent = ChainOfQueryAgent(
        AgentToolBaseParam(
            model=coq_model,
            children_tools=[memory_agent],
            extra_params={"max_attempts": 3},
            reranker=reranker,
        ),
    )

    results, metrics = await coq_agent.do_query(
        query_policy,
        QueryParam(query="original_query?", limit=10, memory=memory),
    )

    assert {episode.uid for episode in results} == {
        uuid5(NAMESPACE_URL, uid) for uid in ("fact1", "fact2", "fact3")
    }
    assert coq_model.call_count == 3
    assert memory.queries == ["original_query?", "sub_query_1", "sub_query_2"]
    assert metrics["queries"] == ["original_query?", "sub_query_1", "sub_query_2"]
    assert metrics["memory_search_called"] == 3


@pytest.mark.asyncio
async def test_chain_of_query_agent_handles_empty_query_without_retrieval(
    query_policy: QueryPolicy,
) -> None:
    memory = FakeEpisodicMemory({})
    reranker = DummyReranker()
    memory_agent = MemMachineAgent(
        AgentToolBaseParam(
            model=None,
            children_tools=[],
            extra_params={},
            reranker=reranker,
        ),
    )
    coq_model = DummyLanguageModel(
        '{"is_sufficient": true, "evidence_indices": [], "new_query": "", "confidence_score": 1.0}'
    )
    coq_agent = ChainOfQueryAgent(
        AgentToolBaseParam(
            model=coq_model,
            children_tools=[memory_agent],
            extra_params={"max_attempts": 3},
            reranker=reranker,
        ),
    )

    results, metrics = await coq_agent.do_query(
        query_policy,
        QueryParam(query="", limit=10, memory=memory),
    )

    assert results == []
    assert metrics["queries"] == []
    assert metrics["memory_search_called"] == 0
    assert coq_model.call_count == 0
    assert memory.queries == []


@pytest.mark.asyncio
async def test_rerank_orders_equal_timestamps_by_uuid() -> None:
    now = datetime.now(tz=UTC)
    episodes = [
        _build_episode(uid=seed, content=seed, created_at=now) for seed in ("c", "b")
    ]
    agent = MemMachineAgent(
        AgentToolBaseParam(model=None, children_tools=[], extra_params={})
    )

    result = await agent._do_rerank(
        QueryParam(query="ties", limit=0, memory=FakeEpisodicMemory({})), episodes
    )

    assert [episode.uid for episode in result] == sorted(
        episode.uid for episode in episodes
    )


@pytest.mark.asyncio
async def test_rerank_logic(
    query_policy: QueryPolicy,
) -> None:
    now = datetime.now(tz=UTC)
    episode_a = _build_episode(
        uid="a",
        content="alpha",
        created_at=now + timedelta(seconds=1),
    )
    episode_b = _build_episode(
        uid="b",
        content="beta",
        created_at=now + timedelta(seconds=3),
    )
    episode_c = _build_episode(
        uid="c",
        content="gamma",
        created_at=now + timedelta(seconds=2),
    )
    memory_agent = MemMachineAgent(
        AgentToolBaseParam(
            model=None,
            children_tools=[],
            extra_params={},
        ),
    )

    reranker = DummyReranker([0.2, 0.9, 0.5])
    coq_model = DummyLanguageModel(
        [
            '{"is_sufficient": true, "evidence_indices": [0, 1, 2], "new_query": "", "confidence_score": 1.0}',
        ]
    )
    coq_agent = ChainOfQueryAgent(
        AgentToolBaseParam(
            model=coq_model,
            children_tools=[memory_agent],
            extra_params={"max_attempts": 3},
            reranker=reranker,
        ),
    )

    reranked = await coq_agent._do_rerank(
        QueryParam(query="rerank?", limit=2, memory=FakeEpisodicMemory({})),
        [episode_a, episode_b, episode_c],
    )

    # Top scores are episode_b (0.9) and episode_c (0.5); returned sorted by time.
    assert reranked == [episode_c, episode_b]


DECOMPOSER_MODULE = "memmachine_server.retrieval_agent.agents.decomposer.decomposer"
MULTI_HOP_QUESTION = "Why did the founder of Versus die?"
LLM_SPLIT = "Who founded Versus?\nWhy did he die?"


@pytest.fixture
def install_spacy(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[dict[str, ModuleType | None]], None]]:
    """Give a test its own spaCy modules; the decomposer is imported afresh with them."""

    def install(modules: dict[str, ModuleType | None]) -> None:
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)

    with patch.dict(sys.modules):
        sys.modules.pop(DECOMPOSER_MODULE, None)
        yield install


def _fake_spacy(load: Mock) -> dict[str, ModuleType | None]:
    spacy = ModuleType("spacy")
    tokens = ModuleType("spacy.tokens")
    vars(spacy).update(load=load, tokens=tokens)
    vars(tokens).update(Doc=object, Token=object)
    return {"spacy": spacy, "spacy.tokens": tokens}


def _optimized_agent(
    model: DummyLanguageModel, *, multi_hop_decomposer: bool
) -> AgentToolBase:
    return create_retrieval_agent(
        model=model,
        reranker=DummyReranker(),
        agent_name="ChainOfQueryAgent",
        use_optimized_coq=True,
        optimized_coq=OptimizedCoqConf(multi_hop_decomposer=multi_hop_decomposer),
    )


async def _first_sub_query(
    agent: AgentToolBase, policy: QueryPolicy, question: str = MULTI_HOP_QUESTION
) -> str:
    """Ask the question and return the first sub-query, which shows how it was split."""
    _, metrics = await agent.do_query(
        policy,
        QueryParam(query=question, limit=10, memory=FakeEpisodicMemory({})),
    )
    return metrics["queries"][0]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize(
    "spacy_modules",
    [
        pytest.param({"spacy": None}, id="spacy-missing"),
        pytest.param(_fake_spacy(Mock()), id="spacy-installed"),
    ],
)
def test_importing_the_agent_logs_nothing_and_leaves_the_decomposer_out(
    spacy_modules: dict[str, ModuleType | None],
    install_spacy: Callable[[dict[str, ModuleType | None]], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    install_spacy(spacy_modules)
    spec = importlib.util.find_spec(
        "memmachine_server.retrieval_agent.agents.rarag_query_agent"
    )
    assert spec is not None
    assert spec.loader is not None

    # The agent is already imported, so run its module again as a separate copy.
    with caplog.at_level(logging.DEBUG):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))

    assert caplog.records == []
    assert DECOMPOSER_MODULE not in sys.modules


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spacy_modules", "reason"),
    [
        pytest.param(
            {"spacy": None},
            "ModuleNotFoundError: import of spacy halted",
            id="spacy-missing",
        ),
        pytest.param(
            {"spacy": ModuleType("spacy"), "spacy.tokens": ModuleType("spacy.tokens")},
            "ImportError: cannot import name 'Doc' from 'spacy.tokens'",
            id="spacy-broken",
        ),
        pytest.param(
            _fake_spacy(Mock(side_effect=OSError("[E050] Can't find model"))),
            "OSError: [E050] Can't find model",
            id="model-missing",
        ),
    ],
)
async def test_decomposer_that_cannot_load_warns_once_and_the_llm_splits(
    spacy_modules: dict[str, ModuleType | None],
    reason: str,
    install_spacy: Callable[[dict[str, ModuleType | None]], None],
    query_policy: QueryPolicy,
    caplog: pytest.LogCaptureFixture,
) -> None:
    install_spacy(spacy_modules)
    model = DummyLanguageModel(LLM_SPLIT)

    agent = _optimized_agent(model, multi_hop_decomposer=True)
    first_sub_query = await _first_sub_query(agent, query_policy)

    (warning,) = _warnings(caplog)
    assert warning.levelno == logging.WARNING
    assert warning.exc_info is None
    assert "multi_hop_decomposer is on" in warning.getMessage()
    assert reason in warning.getMessage()
    assert first_sub_query == "Who founded Versus?"
    assert model.call_count == 1


@pytest.mark.asyncio
async def test_decomposer_that_is_off_never_loads_the_model(
    install_spacy: Callable[[dict[str, ModuleType | None]], None],
    query_policy: QueryPolicy,
    caplog: pytest.LogCaptureFixture,
) -> None:
    load = Mock()
    install_spacy(_fake_spacy(load))

    agent = _optimized_agent(DummyLanguageModel(LLM_SPLIT), multi_hop_decomposer=False)
    first_sub_query = await _first_sub_query(agent, query_policy)

    load.assert_not_called()
    assert DECOMPOSER_MODULE not in sys.modules
    assert _warnings(caplog) == []
    assert first_sub_query == "Who founded Versus?"


@pytest.mark.asyncio
async def test_decomposer_that_loads_splits_without_the_llm(
    install_spacy: Callable[[dict[str, ModuleType | None]], None],
    query_policy: QueryPolicy,
    caplog: pytest.LogCaptureFixture,
) -> None:
    load = MagicMock()
    install_spacy(_fake_spacy(load))
    model = DummyLanguageModel(LLM_SPLIT)

    agent = _optimized_agent(model, multi_hop_decomposer=True)
    first_sub_query = await _first_sub_query(agent, query_policy)

    load.assert_called_once_with("en_core_web_sm")
    assert first_sub_query == "the founder of Versus"
    assert model.call_count == 0
    assert _warnings(caplog) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pipeline", "question"),
    [
        pytest.param(MagicMock(), "Who runs Versus?", id="not-multi-hop"),
        pytest.param(
            Mock(side_effect=ValueError("[E088] Text exceeds maximum")),
            MULTI_HOP_QUESTION,
            id="decomposer-raises",
        ),
    ],
)
async def test_question_the_decomposer_cannot_split_goes_to_the_llm(
    pipeline: Mock,
    question: str,
    install_spacy: Callable[[dict[str, ModuleType | None]], None],
    query_policy: QueryPolicy,
) -> None:
    install_spacy(_fake_spacy(Mock(return_value=pipeline)))
    model = DummyLanguageModel(LLM_SPLIT)

    agent = _optimized_agent(model, multi_hop_decomposer=True)
    first_sub_query = await _first_sub_query(agent, query_policy, question)

    assert first_sub_query == "Who founded Versus?"
    assert model.call_count == 1
