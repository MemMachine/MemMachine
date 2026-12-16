import copy
import importlib
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from memmachine_server.common.configuration.reranker_conf import (
    AmazonBedrockRerankerConf,
    BM25RerankerConf,
    CohereRerankerConf,
    CrossEncoderRerankerConf,
    IdentityRerankerConf,
    RerankersConf,
    RRFHybridRerankerConf,
)
from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.errors import InvalidRerankerError
from memmachine_server.common.resource_manager.reranker_manager import (
    EmbedderFactory,
    RerankerManager,
)
from server_tests.memmachine_server.conftest import requires_sentence_transformers


@pytest.fixture
def mock_conf():
    conf = RerankersConf(
        rrf_hybrid={
            "my_reranker_id": RRFHybridRerankerConf(
                reranker_ids=["bm_ranker_id", "ce_ranker_id", "id_ranker_id"],
            ),
        },
        identity={"id_ranker_id": IdentityRerankerConf()},
        bm25={"bm_ranker_id": BM25RerankerConf(tokenizer="simple")},
        cohere={
            "cohere_reranker_id": CohereRerankerConf(
                cohere_key=SecretStr("test-cohere-key"),
                model="rerank-english-v3.0",
                base_url="http://localhost:8000",
            ),
        },
        cross_encoder={
            "ce_ranker_id": CrossEncoderRerankerConf(
                model_name="cross-encoder/qnli-electra-base",
            ),
        },
        amazon_bedrock={
            "aws_reranker_id": AmazonBedrockRerankerConf(
                model_id="amazon.rerank-v1:0",
                aws_access_key_id=SecretStr("<AWS_ACCESS_KEY_ID>"),
                aws_secret_access_key=SecretStr("<AWS_SECRET_ACCESS_KEY>"),
                region="us-west-2",
            ),
        },
    )
    return conf


class FakeEmbedder(Embedder):
    async def ingest_embed(
        self,
        inputs: list[object],
        max_attempts: int = 1,
    ) -> list[list[float]]:
        return []

    async def search_embed(
        self,
        queries: list[object],
        max_attempts: int = 1,
    ) -> list[list[float]]:
        return []

    @property
    def model_id(self) -> str:
        return "fake"

    @property
    def dimensions(self) -> int:
        return 0

    @property
    def similarity_metric(self) -> SimilarityMetric:
        return SimilarityMetric.COSINE


class FakeEmbedderFactory:
    async def get_embedder(self, _: str) -> Embedder:
        return FakeEmbedder()


@pytest.fixture
def reranker_manager(mock_conf):
    return RerankerManager(
        conf=mock_conf,
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )


@pytest.mark.asyncio
async def test_build_bm25_rerankers(reranker_manager):
    await reranker_manager.build_all()

    assert reranker_manager.has_reranker("bm_ranker_id")
    reranker = reranker_manager.get_reranker("bm_ranker_id")
    assert reranker is not None


@pytest.mark.asyncio
async def test_lazy_initialization(reranker_manager):
    assert reranker_manager.num_of_rerankers == 0

    await reranker_manager.get_reranker("bm_ranker_id")
    assert reranker_manager.has_reranker("bm_ranker_id")
    assert reranker_manager.num_of_rerankers == 1


@pytest.mark.asyncio
async def test_reranker_not_found(reranker_manager):
    with pytest.raises(
        InvalidRerankerError,
        match=r"Reranker with name unknown_reranker_id not found\.",
    ):
        await reranker_manager.get_reranker("unknown_reranker_id")


@pytest.mark.asyncio
async def test_build_cohere_rerankers(reranker_manager):
    pytest.importorskip("cohere", reason="needs the cohere extra")
    await reranker_manager.build_all()

    assert reranker_manager.has_reranker("cohere_reranker_id")
    reranker = reranker_manager.get_reranker("cohere_reranker_id")
    assert reranker is not None


@pytest.mark.asyncio
async def test_build_cohere_reranker_passes_base_url(monkeypatch):
    cohere = pytest.importorskip("cohere", reason="needs the cohere extra")
    from memmachine_server.common.reranker.cohere_reranker import CohereReranker

    captured_kwargs = {}
    fake_client = AsyncMock(spec=cohere.AsyncClientV2)

    def fake_client_v2(**kwargs):
        captured_kwargs.update(kwargs)
        return fake_client

    monkeypatch.setattr("cohere.AsyncClientV2", fake_client_v2)

    conf = RerankersConf(
        cohere={
            "cohere_reranker_id": CohereRerankerConf(
                cohere_key=SecretStr("test-cohere-key"),
                model="rerank-english-v3.0",
                base_url="http://localhost:8000",
            ),
        },
    )
    reranker_manager = RerankerManager(
        conf=conf,
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")

    assert isinstance(reranker, CohereReranker)
    assert captured_kwargs == {
        "api_key": "test-cohere-key",
        "base_url": "http://localhost:8000",
    }


@pytest.mark.asyncio
async def test_build_cohere_reranker_omits_base_url_when_not_configured(monkeypatch):
    cohere = pytest.importorskip("cohere", reason="needs the cohere extra")
    from memmachine_server.common.reranker.cohere_reranker import CohereReranker

    captured_kwargs = {}
    fake_client = AsyncMock(spec=cohere.AsyncClientV2)

    def fake_client_v2(**kwargs):
        captured_kwargs.update(kwargs)
        return fake_client

    monkeypatch.setattr("cohere.AsyncClientV2", fake_client_v2)

    conf = RerankersConf(
        cohere={
            "cohere_reranker_id": CohereRerankerConf(
                cohere_key=SecretStr("test-cohere-key"),
                model="rerank-english-v3.0",
            ),
        },
    )
    reranker_manager = RerankerManager(
        conf=conf,
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")

    assert isinstance(reranker, CohereReranker)
    assert captured_kwargs == {"api_key": "test-cohere-key"}


@pytest.mark.asyncio
async def test_build_cohere_reranker_passes_key_from_environment(monkeypatch):
    cohere = pytest.importorskip("cohere", reason="needs the cohere extra")
    from memmachine_server.common.reranker.cohere_reranker import CohereReranker

    captured_kwargs = {}
    fake_client = AsyncMock(spec=cohere.AsyncClientV2)

    def fake_client_v2(**kwargs):
        captured_kwargs.update(kwargs)
        return fake_client

    monkeypatch.setattr("cohere.AsyncClientV2", fake_client_v2)
    monkeypatch.setenv("MEMMACHINE_RERANKER_MANAGER_TEST_KEY", "key-from-env")

    conf = RerankersConf(
        cohere={
            "cohere_reranker_id": CohereRerankerConf(
                cohere_key=SecretStr("${MEMMACHINE_RERANKER_MANAGER_TEST_KEY}"),
            ),
        },
    )
    reranker_manager = RerankerManager(
        conf=conf,
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")

    assert isinstance(reranker, CohereReranker)
    assert captured_kwargs == {"api_key": "key-from-env"}


@pytest.mark.asyncio
async def test_build_cohere_reranker_passes_prompt(monkeypatch):
    cohere = pytest.importorskip("cohere", reason="needs the cohere extra")

    fake_client = AsyncMock(spec=cohere.AsyncClientV2)
    fake_client.rerank.return_value = SimpleNamespace(
        results=[SimpleNamespace(index=0, relevance_score=0.5)]
    )
    monkeypatch.setattr("cohere.AsyncClientV2", lambda **kwargs: fake_client)

    conf = RerankersConf(
        cohere={
            "cohere_reranker_id": CohereRerankerConf(
                cohere_key=SecretStr("test-cohere-key"),
                model="Qwen/Qwen3-Reranker-8B",
                base_url="http://localhost:8000",
                additional_body_parameters={"instruction": "Find memories."},
                query_template="Question: {query}",
                document_template="Memory: {document}",
            ),
        },
    )
    reranker_manager = RerankerManager(
        conf=conf,
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    await reranker.score("Where does Alice live?", ["Alice lives in Paris."])

    fake_client.rerank.assert_awaited_once_with(
        model="Qwen/Qwen3-Reranker-8B",
        query="Question: Where does Alice live?",
        documents=["Memory: Alice lives in Paris."],
        request_options={
            "additional_body_parameters": {"instruction": "Find memories."}
        },
    )


@requires_sentence_transformers
@pytest.mark.asyncio
async def test_build_cross_encoder_rerankers(reranker_manager):
    await reranker_manager.build_all()

    assert reranker_manager.has_reranker("ce_ranker_id")
    reranker = reranker_manager.get_reranker("ce_ranker_id")
    assert reranker is not None


def _install_fake_cross_encoder(
    monkeypatch, shipped_default: str | None = "query"
) -> list:
    """Replace CrossEncoder with a fake that records its arguments.

    By default, like Qwen/Qwen3-Reranker-0.6B, the fake model ships a default
    prompt named "query". As in CrossEncoder, default_prompt_name overrides it,
    and a default_prompt_name that names no prompt is refused.
    """
    from sentence_transformers import CrossEncoder

    # Import the reranker module before the patch, so that the class it checks
    # instances against is the real CrossEncoder, which the fake subclasses.
    importlib.import_module("memmachine_server.common.reranker.cross_encoder_reranker")

    calls = []

    class FakeCrossEncoder(CrossEncoder):
        def __init__(self, *args, **kwargs):
            calls.append((args, copy.deepcopy(kwargs)))
            # CrossEncoder writes max_length into processor_kwargs.
            if "processor_kwargs" in kwargs:
                kwargs["processor_kwargs"]["model_max_length"] = kwargs["max_length"]
            prompt_names = set(kwargs.get("prompts", {}))
            if shipped_default is not None:
                prompt_names.add(shipped_default)
            default_prompt_name = kwargs.get("default_prompt_name")
            if default_prompt_name is None:
                default_prompt_name = shipped_default
            elif default_prompt_name not in prompt_names:
                raise ValueError(
                    f"Default prompt name {default_prompt_name!r} not found"
                )
            object.__setattr__(self, "default_prompt_name", default_prompt_name)

    monkeypatch.setattr("sentence_transformers.CrossEncoder", FakeCrossEncoder)
    return calls


def _cross_encoder_reranker_manager(
    cross_encoder_kwargs: dict,
) -> tuple[RerankersConf, RerankerManager]:
    conf = RerankersConf(
        cross_encoder={
            "ce_ranker_id": CrossEncoderRerankerConf(
                model_name="Qwen/Qwen3-Reranker-0.6B",
                cross_encoder_kwargs=cross_encoder_kwargs,
            ),
        },
    )
    reranker_manager = RerankerManager(
        conf=conf,
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )
    return conf, reranker_manager


@requires_sentence_transformers
@pytest.mark.parametrize(
    "cross_encoder_kwargs",
    [
        {},
        {
            "prompts": {"query": "Find memories: "},
            "default_prompt_name": "query",
            "max_length": 512,
            "processor_kwargs": {"padding_side": "left"},
        },
    ],
)
@pytest.mark.asyncio
async def test_build_cross_encoder_reranker_passes_cross_encoder_kwargs(
    monkeypatch, cross_encoder_kwargs
):
    calls = _install_fake_cross_encoder(monkeypatch)
    conf, reranker_manager = _cross_encoder_reranker_manager(cross_encoder_kwargs)

    await reranker_manager.get_reranker("ce_ranker_id")

    # CrossEncoder gets exactly the configured arguments, so without
    # cross_encoder_kwargs, the model is built as before.
    assert calls == [(("Qwen/Qwen3-Reranker-0.6B",), cross_encoder_kwargs)]
    assert (
        conf.cross_encoder["ce_ranker_id"].cross_encoder_kwargs == cross_encoder_kwargs
    )


@requires_sentence_transformers
@pytest.mark.parametrize(
    ("cross_encoder_kwargs", "error"),
    [
        # A misspelled name adds a prompt next to the model's own "query" one.
        (
            {"prompts": {"qeury": "Find memories."}},
            (
                r"never use the prompts \['qeury'\]: "
                r"it applies only the default prompt 'query'"
            ),
        ),
        (
            {"prompts": {"memory": "Find memories.", "query": "Find memories."}},
            r"never use the prompts \['memory'\]: ",
        ),
        # An empty prompt with a misspelled name, meant to switch the model's own
        # prompt off, is never used either.
        ({"prompts": {"qeury": ""}}, r"never use the prompts \['qeury'\]: "),
        # An empty default prompt replaces the model's own one.
        ({"prompts": {"query": ""}}, None),
        (
            {"prompts": {"memory": "Find memories."}, "default_prompt_name": "memory"},
            None,
        ),
    ],
)
@pytest.mark.asyncio
async def test_build_cross_encoder_reranker_rejects_prompts_it_never_uses(
    monkeypatch, cross_encoder_kwargs, error
):
    _install_fake_cross_encoder(monkeypatch)
    _, reranker_manager = _cross_encoder_reranker_manager(cross_encoder_kwargs)

    if error is None:
        await reranker_manager.get_reranker("ce_ranker_id")
    else:
        with pytest.raises(ValueError, match=error):
            await reranker_manager.get_reranker("ce_ranker_id")
        assert not reranker_manager.has_reranker("ce_ranker_id")


@requires_sentence_transformers
@pytest.mark.asyncio
async def test_build_cross_encoder_reranker_rejects_prompt_without_default(
    monkeypatch,
):
    # A model that ships no default prompt, such as
    # cross-encoder/ms-marco-MiniLM-L6-v2, applies no prompt unless
    # default_prompt_name names one.
    _install_fake_cross_encoder(monkeypatch, shipped_default=None)
    _, reranker_manager = _cross_encoder_reranker_manager(
        {"prompts": {"memory": "Find memories."}}
    )

    with pytest.raises(
        ValueError,
        match=(
            r"never use the prompts \['memory'\]: it applies no prompt, since "
            "neither the config nor the model sets default_prompt_name"
        ),
    ):
        await reranker_manager.get_reranker("ce_ranker_id")
    assert not reranker_manager.has_reranker("ce_ranker_id")


@requires_sentence_transformers
@pytest.mark.integration
@pytest.mark.asyncio
async def test_cross_encoder_reranker_puts_prompt_before_query():
    model_name = "cross-encoder/ms-marco-MiniLM-L6-v2"
    prompt = "Given a question, retrieve the memories that answer it: "
    reranker_manager = RerankerManager(
        conf=RerankersConf(
            cross_encoder={
                "plain": CrossEncoderRerankerConf(model_name=model_name),
                "prompted": CrossEncoderRerankerConf(
                    model_name=model_name,
                    cross_encoder_kwargs={
                        "prompts": {"memory_search": prompt},
                        "default_prompt_name": "memory_search",
                    },
                ),
            },
        ),
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )
    plain = await reranker_manager.get_reranker("plain")
    prompted = await reranker_manager.get_reranker("prompted")

    query = "When is Alice's trip to Kyoto?"
    candidates = [
        "Kyoto is a city famous for its temples.",
        "Alice booked a hotel in Kyoto for May 10.",
    ]
    prompted_scores = await prompted.score(query, candidates)

    # A model that reads plain text pairs gets the prompt before the query.
    assert prompted_scores == pytest.approx(
        await plain.score(prompt + query, candidates), abs=1e-5
    )
    assert prompted_scores != pytest.approx(
        await plain.score(query, candidates), abs=1e-5
    )


@pytest.mark.asyncio
async def test_amazon_bedrock_rerankers(reranker_manager):
    pytest.importorskip("boto3", reason="needs the bedrock extra")
    await reranker_manager.build_all()

    assert reranker_manager.has_reranker("aws_reranker_id")
    reranker = reranker_manager.get_reranker("aws_reranker_id")
    assert reranker is not None


@pytest.mark.asyncio
async def test_build_amazon_bedrock_reranker_passes_credentials_from_environment(
    monkeypatch,
):
    pytest.importorskip("boto3", reason="needs the bedrock extra")

    captured_kwargs = {}

    def fake_boto3_client(service_name, **kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr("boto3.client", fake_boto3_client)
    monkeypatch.setenv("MEMMACHINE_RERANKER_MANAGER_TEST_KEY_ID", "key-id-from-env")
    monkeypatch.setenv("MEMMACHINE_RERANKER_MANAGER_TEST_SECRET", "secret-from-env")
    monkeypatch.setenv("MEMMACHINE_RERANKER_MANAGER_TEST_TOKEN", "token-from-env")

    conf = RerankersConf(
        amazon_bedrock={
            "aws_reranker_id": AmazonBedrockRerankerConf(
                model_id="amazon.rerank-v1:0",
                region="us-west-2",
                aws_access_key_id=SecretStr("$MEMMACHINE_RERANKER_MANAGER_TEST_KEY_ID"),
                aws_secret_access_key=SecretStr(
                    "${MEMMACHINE_RERANKER_MANAGER_TEST_SECRET}"
                ),
                aws_session_token=SecretStr("$MEMMACHINE_RERANKER_MANAGER_TEST_TOKEN"),
            ),
        },
    )
    reranker_manager = RerankerManager(
        conf=conf,
        embedder_factory=cast(EmbedderFactory, FakeEmbedderFactory()),
    )

    await reranker_manager.get_reranker("aws_reranker_id")

    assert captured_kwargs == {
        "region_name": "us-west-2",
        "aws_access_key_id": "key-id-from-env",
        "aws_secret_access_key": "secret-from-env",
        "aws_session_token": "token-from-env",
    }


@pytest.mark.asyncio
async def test_identity_rerankers(reranker_manager):
    await reranker_manager.build_all()

    assert reranker_manager.has_reranker("id_ranker_id")
    reranker = reranker_manager.get_reranker("id_ranker_id")
    assert reranker is not None


@requires_sentence_transformers
@pytest.mark.asyncio
async def test_build_rrf_hybrid_rerankers(reranker_manager):
    await reranker_manager.build_all()

    assert reranker_manager.has_reranker("my_reranker_id")
    reranker = reranker_manager.get_reranker("my_reranker_id")
    assert reranker is not None
