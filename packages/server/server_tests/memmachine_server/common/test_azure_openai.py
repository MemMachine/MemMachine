import os
import time

import httpx
import pytest
from pydantic import ValidationError

from memmachine_server.common.azure_openai_client import (
    AZURE_OPENAI_TOKEN_SCOPE,
    build_azure_openai_client,
)
from memmachine_server.common.configuration import EmbeddersConf, LanguageModelsConf
from memmachine_server.common.configuration.embedder_conf import (
    AzureOpenAIEmbedderConf,
)
from memmachine_server.common.embedder.openai_embedder import OpenAIEmbedder
from memmachine_server.common.language_model.openai_chat_completions_language_model import (
    OpenAIChatCompletionsLanguageModel,
)
from memmachine_server.common.language_model.openai_responses_language_model import (
    OpenAIResponsesLanguageModel,
)
from memmachine_server.common.resource_manager.embedder_manager import EmbedderManager
from memmachine_server.common.resource_manager.language_model_manager import (
    LanguageModelManager,
)

ENDPOINT = "https://my-resource.openai.azure.com"


def _embedders_input(config: dict) -> dict:
    return {
        "embedders": {
            "azure_embedder": {"provider": "azure-openai", "config": config},
        }
    }


def test_parse_embedder_resolves_environment_variables(monkeypatch):
    monkeypatch.setenv("TEST_AZURE_OPENAI_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("TEST_AZURE_OPENAI_API_KEY", "azure-key")

    conf = EmbeddersConf.parse(
        _embedders_input(
            {
                "endpoint": "${TEST_AZURE_OPENAI_ENDPOINT}",
                "api_key": "$TEST_AZURE_OPENAI_API_KEY",
                "model": "text-embedding-3-small",
            }
        )
    )

    embedder_conf = conf.azure_openai["azure_embedder"]
    assert embedder_conf.endpoint == ENDPOINT
    assert embedder_conf.api_key is not None
    assert embedder_conf.api_key.get_secret_value() == "azure-key"
    assert conf.contains_embedder("azure_embedder")


def test_parse_embedder_without_api_key_uses_entra_id(monkeypatch):
    monkeypatch.delenv("TEST_AZURE_OPENAI_API_KEY", raising=False)

    conf = EmbeddersConf.parse(
        _embedders_input(
            {
                "endpoint": ENDPOINT,
                # An unset variable resolves to nothing, which leaves the key unset.
                "api_key": "",
                "model": "text-embedding-3-small",
            }
        )
    )

    assert conf.azure_openai["azure_embedder"].api_key is None


def test_embedders_yaml_round_trip():
    conf = EmbeddersConf.parse(
        _embedders_input(
            {
                "endpoint": ENDPOINT,
                "model": "text-embedding-3-small",
                "dimensions": 512,
            }
        )
    )

    reparsed = EmbeddersConf.parse({"embedders": conf.to_yaml_dict()})

    assert reparsed.azure_openai == conf.azure_openai


@pytest.mark.parametrize("endpoint", ["my-resource.openai.azure.com", "ftp://host"])
def test_invalid_endpoint_is_rejected(endpoint):
    with pytest.raises(ValidationError, match="Invalid Azure OpenAI endpoint"):
        AzureOpenAIEmbedderConf(endpoint=endpoint, model="text-embedding-3-small")


@pytest.mark.parametrize(
    ("provider", "conf_attribute"),
    [
        ("azure-openai-responses", "azure_openai_responses_language_model_confs"),
        (
            "azure-openai-chat-completions",
            "azure_openai_chat_completions_language_model_confs",
        ),
    ],
)
def test_parse_language_model_and_round_trip(provider, conf_attribute):
    conf = LanguageModelsConf.parse(
        {
            "language_models": {
                "azure_model": {
                    "provider": provider,
                    "config": {"endpoint": ENDPOINT, "model": "gpt-4.1-mini"},
                }
            }
        }
    )

    assert "azure_model" in getattr(conf, conf_attribute)
    assert conf.contains_language_model("azure_model")
    reparsed = LanguageModelsConf.parse({"language_models": conf.to_yaml_dict()})
    assert getattr(reparsed, conf_attribute) == getattr(conf, conf_attribute)


def _record_requests(requests: list[httpx.Request]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.5]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_client_sends_api_key_to_v1_api():
    conf = AzureOpenAIEmbedderConf(
        endpoint=f"{ENDPOINT}/", api_key="azure-key", model="text-embedding-3-small"
    )
    requests: list[httpx.Request] = []

    client = build_azure_openai_client(conf, "test").with_options(
        http_client=_record_requests(requests)
    )
    await client.embeddings.create(input="hello", model=conf.model)

    assert str(requests[0].url) == f"{ENDPOINT}/openai/v1/embeddings"
    assert requests[0].headers["Authorization"] == "Bearer azure-key"


@pytest.mark.asyncio
async def test_client_without_api_key_sends_entra_id_token(monkeypatch):
    pytest.importorskip("azure.identity", reason="needs the azure extra")
    from azure.core.credentials import AccessToken

    requested_scopes: list[tuple[str, ...]] = []

    class FakeCredential:
        def get_token(self, *scopes: str, **kwargs: object) -> AccessToken:
            requested_scopes.append(scopes)
            return AccessToken("entra-token", int(time.time()) + 3600)

    monkeypatch.setattr("azure.identity.DefaultAzureCredential", FakeCredential)
    conf = AzureOpenAIEmbedderConf(endpoint=ENDPOINT, model="text-embedding-3-small")
    requests: list[httpx.Request] = []

    client = build_azure_openai_client(conf, "test").with_options(
        http_client=_record_requests(requests)
    )
    await client.embeddings.create(input="hello", model=conf.model)

    assert requests[0].headers["Authorization"] == "Bearer entra-token"
    assert requested_scopes == [(AZURE_OPENAI_TOKEN_SCOPE,)]


@pytest.mark.asyncio
async def test_managers_build_azure_openai_resources():
    embedder_manager = EmbedderManager(
        EmbeddersConf.parse(
            _embedders_input(
                {
                    "endpoint": ENDPOINT,
                    "api_key": "azure-key",
                    "model": "text-embedding-3-small",
                }
            )
        )
    )
    language_model_manager = LanguageModelManager(
        LanguageModelsConf.parse(
            {
                "language_models": {
                    "responses": {
                        "provider": "azure-openai-responses",
                        "config": {
                            "endpoint": ENDPOINT,
                            "api_key": "azure-key",
                            "model": "gpt-4.1-mini",
                        },
                    },
                    "chat_completions": {
                        "provider": "azure-openai-chat-completions",
                        "config": {
                            "endpoint": ENDPOINT,
                            "api_key": "azure-key",
                            "model": "gpt-4.1-mini",
                        },
                    },
                }
            }
        )
    )

    embedder = await embedder_manager.get_embedder("azure_embedder")
    responses = await language_model_manager.get_language_model("responses")
    chat_completions = await language_model_manager.get_language_model(
        "chat_completions"
    )

    assert isinstance(embedder, OpenAIEmbedder)
    assert isinstance(responses, OpenAIResponsesLanguageModel)
    assert isinstance(chat_completions, OpenAIChatCompletionsLanguageModel)


# Calls the Azure OpenAI resource at MEMMACHINE_TEST_AZURE_OPENAI_ENDPOINT, with
# MEMMACHINE_TEST_AZURE_OPENAI_API_KEY if set and otherwise with Microsoft Entra ID.
@pytest.fixture(scope="module")
def azure_openai_integration_config() -> dict[str, str | None]:
    endpoint = os.environ.get("MEMMACHINE_TEST_AZURE_OPENAI_ENDPOINT")
    if not endpoint:
        pytest.skip(
            "MEMMACHINE_TEST_AZURE_OPENAI_ENDPOINT environment variable not set"
        )
    return {
        "endpoint": endpoint,
        "api_key": os.environ.get("MEMMACHINE_TEST_AZURE_OPENAI_API_KEY"),
        "llm_model": os.environ.get(
            "MEMMACHINE_TEST_AZURE_OPENAI_LLM_DEPLOYMENT", "gpt-4.1-mini"
        ),
        "embedding_model": os.environ.get(
            "MEMMACHINE_TEST_AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
            "text-embedding-3-small",
        ),
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_azure_openai_embedder_and_language_models(
    azure_openai_integration_config,
):
    config = azure_openai_integration_config
    resource = {"endpoint": config["endpoint"], "api_key": config["api_key"]}
    embedder_manager = EmbedderManager(
        EmbeddersConf.parse(
            _embedders_input(
                resource | {"model": config["embedding_model"], "dimensions": 256}
            )
        )
    )
    language_model_manager = LanguageModelManager(
        LanguageModelsConf.parse(
            {
                "language_models": {
                    "responses": {
                        "provider": "azure-openai-responses",
                        "config": resource | {"model": config["llm_model"]},
                    },
                    "chat_completions": {
                        "provider": "azure-openai-chat-completions",
                        "config": resource | {"model": config["llm_model"]},
                    },
                }
            }
        )
    )

    embedder = await embedder_manager.get_embedder("azure_embedder")
    embeddings = await embedder.ingest_embed(["hello", "world"])
    assert [len(embedding) for embedding in embeddings] == [256, 256]

    for name in ("responses", "chat_completions"):
        language_model = await language_model_manager.get_language_model(name)
        output, _ = await language_model.generate_response(
            user_prompt="Reply with the single word: pong"
        )
        assert "pong" in output.lower()
