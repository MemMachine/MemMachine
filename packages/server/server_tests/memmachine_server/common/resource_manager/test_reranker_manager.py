import asyncio
import copy
import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from memmachine_common.api.config_spec import ResourceStatus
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
from memmachine_server.common.data_types import (
    ExternalServiceAPIError,
    SimilarityMetric,
)
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.errors import InvalidRerankerError
from memmachine_server.common.resource_manager.reranker_manager import RerankerManager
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
    async def get_embedder(self, name: str) -> Embedder:
        return FakeEmbedder()


@pytest_asyncio.fixture
async def reranker_manager(mock_conf):
    reranker_manager = RerankerManager(
        conf=mock_conf,
        embedder_factory=FakeEmbedderFactory(),
    )
    yield reranker_manager
    await reranker_manager.close()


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
    await reranker_manager.build_all()

    assert reranker_manager.has_reranker("cohere_reranker_id")
    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    assert reranker is not None


class RecordedHttpClients:
    """Make the reranker manager's HTTP clients answer like a rerank API.

    Each request gets the next of answers, an httpx.Response to send or an
    exception to raise, and then an answer that scores every document 0.5.
    """

    def __init__(self, monkeypatch) -> None:
        self.requests: list[httpx.Request] = []
        self.answers: list[httpx.Response | Exception] = []
        self.clients: list[tuple[dict, httpx.AsyncClient]] = []
        recorder = self

        class RecordedAsyncClient(httpx.AsyncClient):
            def __init__(self, **kwargs) -> None:
                super().__init__(
                    transport=httpx.MockTransport(recorder.answer), **kwargs
                )
                recorder.clients.append((kwargs, self))

        # Import the reranker module before the patch, so that the class it
        # checks clients against is the real AsyncClient, which the fake
        # subclasses.
        importlib.import_module("memmachine_server.common.reranker.cohere_reranker")
        monkeypatch.setattr(httpx, "AsyncClient", RecordedAsyncClient)

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.answers:
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        documents = json.loads(request.content)["documents"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": index, "relevance_score": 0.5}
                    for index in range(len(documents))
                ]
            },
        )


@pytest.fixture
def http_clients(monkeypatch) -> RecordedHttpClients:
    return RecordedHttpClients(monkeypatch)


def cohere_reranker_manager(**config) -> RerankerManager:
    return RerankerManager(
        conf=RerankersConf(
            cohere={"cohere_reranker_id": CohereRerankerConf(**config)},
            bm25={"bm_ranker_id": BM25RerankerConf(tokenizer="simple")},
        ),
        embedder_factory=FakeEmbedderFactory(),
    )


@pytest.fixture
def without_cohere_environment(monkeypatch):
    for variable in ("CO_API_URL", "CO_API_KEY", "COHERE_API_KEY"):
        monkeypatch.delenv(variable, raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "rerank_path", "expected_url"),
    [
        ("http://localhost:8000", "/v2/rerank", "http://localhost:8000/v2/rerank"),
        (
            "https://api.assetfeed.com/",
            "/api/v1/models/rerank",
            "https://api.assetfeed.com/api/v1/models/rerank",
        ),
        (
            "http://localhost:8000/prefix",
            "/rerank",
            "http://localhost:8000/prefix/rerank",
        ),
        (None, "/v2/rerank", "https://api.cohere.com/v2/rerank"),
    ],
)
async def test_build_cohere_reranker_sends_to_base_url_and_rerank_path(
    http_clients, without_cohere_environment, base_url, rerank_path, expected_url
):
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"),
        base_url=base_url,
        rerank_path=rerank_path,
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    assert await reranker.score("query", ["a"]) == [0.5]

    (request,) = http_clients.requests
    assert request.url == expected_url
    assert request.headers["authorization"] == "Bearer test-cohere-key"
    ((client_kwargs, _),) = http_clients.clients
    assert client_kwargs == {"timeout": 30, "follow_redirects": True}
    await reranker_manager.close()


@pytest.mark.asyncio
async def test_build_cohere_reranker_passes_key_from_environment(
    http_clients, monkeypatch
):
    monkeypatch.setenv("MEMMACHINE_RERANKER_MANAGER_TEST_KEY", "key-from-env")
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("${MEMMACHINE_RERANKER_MANAGER_TEST_KEY}"),
        base_url="http://localhost:8000",
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    await reranker.score("query", ["a"])

    (request,) = http_clients.requests
    assert request.headers["authorization"] == "Bearer key-from-env"
    await reranker_manager.close()


@pytest.mark.asyncio
async def test_build_cohere_reranker_sends_no_key_to_a_server_that_needs_none(
    http_clients, monkeypatch
):
    # Neither variable is read for an unset cohere_key.
    monkeypatch.setenv("CO_API_KEY", "key-from-co-api-key")
    monkeypatch.setenv("COHERE_API_KEY", "key-from-cohere-api-key")
    reranker_manager = cohere_reranker_manager(base_url="http://localhost:8000")

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    await reranker.score("query", ["a"])

    (request,) = http_clients.requests
    assert "authorization" not in request.headers
    await reranker_manager.close()


@pytest.mark.asyncio
async def test_build_cohere_reranker_with_base_url_does_not_read_co_api_url(
    http_clients, monkeypatch
):
    monkeypatch.setenv("CO_API_URL", "http://co-api-url.test")
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"), base_url="http://localhost:8000"
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    await reranker.score("query", ["a"])

    (request,) = http_clients.requests
    assert request.url == "http://localhost:8000/v2/rerank"
    await reranker_manager.close()


@pytest.mark.asyncio
async def test_build_cohere_reranker_fails_alone_when_its_client_cannot_be_made(
    tmp_path, monkeypatch
):
    # The HTTP client reads SSL_CERT_FILE, as it reads the proxy variables.
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing-ca.pem"))
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"), base_url="https://localhost:8000"
    )

    await reranker_manager.build_all()

    assert reranker_manager.get_resource_status("cohere_reranker_id") == (
        ResourceStatus.FAILED
    )
    assert isinstance(
        reranker_manager.get_resource_error("cohere_reranker_id"), OSError
    )
    assert reranker_manager.has_reranker("bm_ranker_id")


@pytest.mark.asyncio
async def test_build_cohere_reranker_passes_timeouts(http_clients, monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    http_clients.answers += [
        httpx.Response(429, headers={"retry-after": "120"}),
        TimeoutError(),
    ]
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"),
        base_url="http://localhost:8000",
        request_timeout_seconds=7,
        max_retry_interval_seconds=3,
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    with pytest.raises(ExternalServiceAPIError, match="didn't answer within 7 seconds"):
        await reranker.score("query", ["a"])

    # The 120 seconds that the answer asks for are capped.
    sleep.assert_awaited_once_with(3)
    ((client_kwargs, _),) = http_clients.clients
    assert client_kwargs == {"timeout": 7, "follow_redirects": True}
    await reranker_manager.close()


@pytest.mark.asyncio
async def test_build_cohere_reranker_passes_model_and_prompt(http_clients):
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"),
        model="Qwen/Qwen3-Reranker-8B",
        base_url="http://localhost:8000",
        additional_body_parameters={"instruction": "Find memories."},
        query_template="Question: {query}",
        document_template="Memory: {document}",
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    await reranker.score("Where does Alice live?", ["Alice lives in Paris."])

    (request,) = http_clients.requests
    assert json.loads(request.content) == {
        "model": "Qwen/Qwen3-Reranker-8B",
        "query": "Question: Where does Alice live?",
        "documents": ["Memory: Alice lives in Paris."],
        "instruction": "Find memories.",
    }
    await reranker_manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [307, 308])
async def test_cohere_reranker_sends_no_key_to_another_host_it_is_redirected_to(
    http_clients, status
):
    http_clients.answers.append(
        httpx.Response(status, headers={"location": "http://other.test/v2/rerank"})
    )
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"), base_url="http://localhost:8000"
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    assert await reranker.score("query", ["a"]) == [0.5]

    first_request, redirected_request = http_clients.requests
    assert first_request.headers["authorization"] == "Bearer test-cohere-key"
    assert redirected_request.url == "http://other.test/v2/rerank"
    assert "authorization" not in redirected_request.headers
    assert redirected_request.content == first_request.content
    await reranker_manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("environment", "cohere_key", "error"),
    [
        ({}, None, "has no cohere_key, which Cohere's API needs"),
        ({}, SecretStr(""), "has no cohere_key, which Cohere's API needs"),
        # Neither variable is read for an unset cohere_key.
        (
            {"CO_API_KEY": "key", "COHERE_API_KEY": "key"},
            None,
            "has no cohere_key, which Cohere's API needs",
        ),
        (
            {"CO_API_URL": "http://localhost:8000"},
            SecretStr("test-cohere-key"),
            "the CO_API_URL environment variable is set",
        ),
    ],
)
async def test_build_cohere_reranker_without_base_url_fails_in_place_of_a_silent_mistake(
    http_clients,
    without_cohere_environment,
    monkeypatch,
    environment,
    cohere_key,
    error,
):
    for variable, value in environment.items():
        monkeypatch.setenv(variable, value)
    reranker_manager = cohere_reranker_manager(cohere_key=cohere_key)

    await reranker_manager.build_all()

    # The reranker fails, and the rest are built.
    assert reranker_manager.get_resource_status("cohere_reranker_id") == (
        ResourceStatus.FAILED
    )
    assert error in str(reranker_manager.get_resource_error("cohere_reranker_id"))
    assert reranker_manager.has_reranker("bm_ranker_id")
    assert http_clients.clients == []


@pytest.mark.asyncio
async def test_build_cohere_reranker_without_base_url_ignores_an_empty_co_api_url(
    http_clients, without_cohere_environment, monkeypatch
):
    # An empty variable names no URL.
    monkeypatch.setenv("CO_API_URL", "")
    reranker_manager = cohere_reranker_manager(cohere_key=SecretStr("test-cohere-key"))

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    await reranker.score("query", ["a"])

    (request,) = http_clients.requests
    assert request.url == "https://api.cohere.com/v2/rerank"
    await reranker_manager.close()


@pytest.mark.asyncio
async def test_cohere_reranker_redirect_loop_fails_and_is_not_sent_again(
    http_clients,
):
    http_clients.answers += [
        httpx.Response(307, headers={"location": "http://localhost:8000/v2/rerank"})
        for _ in range(30)
    ]
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"), base_url="http://localhost:8000"
    )

    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    with pytest.raises(ExternalServiceAPIError, match="due to TooManyRedirects"):
        await reranker.score("query", ["a"])

    # The request and the 20 redirects that httpx follows, with no retry.
    assert len(http_clients.requests) == 21
    await reranker_manager.close()


@pytest.mark.asyncio
async def test_cohere_reranker_kept_after_close_fails_without_sending(http_clients):
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"), base_url="http://localhost:8000"
    )
    reranker = await reranker_manager.get_reranker("cohere_reranker_id")

    await reranker_manager.close()

    with pytest.raises(ExternalServiceAPIError):
        await reranker.score("query", ["a"])
    assert http_clients.requests == []


@pytest.mark.asyncio
async def test_build_cohere_reranker_closes_its_client_when_the_build_fails(
    http_clients, monkeypatch
):
    from memmachine_server.common.reranker import cohere_reranker

    def fail(self, params):
        raise RuntimeError("build failed")

    monkeypatch.setattr(cohere_reranker.CohereReranker, "__init__", fail)
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"), base_url="http://localhost:8000"
    )

    with pytest.raises(RuntimeError, match="build failed"):
        await reranker_manager.get_reranker("cohere_reranker_id")

    ((_, client),) = http_clients.clients
    assert client.is_closed
    assert reranker_manager._http_clients == {}


@pytest.mark.asyncio
async def test_close_closes_the_http_clients_and_forgets_the_rerankers(http_clients):
    reranker_manager = cohere_reranker_manager(
        cohere_key=SecretStr("test-cohere-key"), base_url="http://localhost:8000"
    )
    await reranker_manager.build_all()
    ((_, first_client),) = http_clients.clients

    await reranker_manager.close()

    assert first_client.is_closed
    assert reranker_manager.num_of_rerankers == 0
    # A reranker asked for again is built again, with a new client.
    reranker = await reranker_manager.get_reranker("cohere_reranker_id")
    assert await reranker.score("query", ["a"]) == [0.5]
    (_, (_, second_client)) = http_clients.clients
    assert not second_client.is_closed
    await reranker_manager.close()
    assert second_client.is_closed


@pytest.mark.asyncio
async def test_close_forgets_build_errors(without_cohere_environment):
    # With neither base_url nor cohere_key, the build fails.
    reranker_manager = cohere_reranker_manager()
    await reranker_manager.build_all()
    assert reranker_manager.get_resource_status("cohere_reranker_id") == (
        ResourceStatus.FAILED
    )

    await reranker_manager.close()

    assert reranker_manager.get_resource_status("cohere_reranker_id") == (
        ResourceStatus.PENDING
    )
    assert reranker_manager.get_resource_error("cohere_reranker_id") is None


@pytest.mark.asyncio
async def test_close_closes_every_client_when_one_fails_to_close(
    http_clients, caplog, monkeypatch
):
    reranker_manager = RerankerManager(
        conf=RerankersConf(
            cohere={
                name: CohereRerankerConf(
                    cohere_key=SecretStr("test-cohere-key"),
                    base_url="http://localhost:8000",
                )
                for name in ("first", "second")
            },
        ),
        embedder_factory=FakeEmbedderFactory(),
    )
    await reranker_manager.build_all()
    clients = dict(reranker_manager._http_clients)
    monkeypatch.setattr(
        clients["first"], "aclose", AsyncMock(side_effect=RuntimeError("stuck"))
    )

    await reranker_manager.close()

    assert clients["second"].is_closed
    assert "Error closing HTTP client of reranker 'first': stuck" in caplog.text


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
        embedder_factory=FakeEmbedderFactory(),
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
        embedder_factory=FakeEmbedderFactory(),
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
        embedder_factory=FakeEmbedderFactory(),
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
