import re
from typing import Any

import pytest
import yaml
from pydantic import SecretStr, ValidationError

from memmachine_server.common.configuration import ResourcesConf
from memmachine_server.common.configuration.reranker_conf import (
    AmazonBedrockRerankerConf,
    BM25RerankerConf,
    CohereRerankerConf,
    CrossEncoderRerankerConf,
    EmbedderRerankerConf,
    IdentityRerankerConf,
    RerankersConf,
    RRFHybridRerankerConf,
)


@pytest.fixture
def bm25_reranker_conf() -> dict:
    return {
        "provider": "bm25",
        "config": {
            "language": "english",
            "k1": 1.5,
            "b": 0.75,
            "epsilon": 0.25,
            "tokenizer": "default",
        },
    }


@pytest.fixture
def identity_reranker_conf() -> dict:
    return {"provider": "identity"}


@pytest.fixture
def amazon_bedrock_reranker_conf() -> dict:
    return {
        "provider": "amazon-bedrock",
        "config": {
            "region": "us-west-2",
            "aws_access_key_id": "key-id",
            "aws_secret_access_key": "secret-key",
            "model_id": "amazon.rerank-v1:0",
        },
    }


@pytest.fixture
def cohere_reranker_conf() -> dict:
    return {
        "provider": "cohere",
        "config": {
            "cohere_key": "test-cohere-key",
            "model": "rerank-english-v3.0",
            "base_url": "http://localhost:8000",
        },
    }


@pytest.fixture
def cross_encoder_reranker_conf() -> dict:
    return {
        "provider": "cross-encoder",
        "config": {
            "model_name": "cross-encoder/qnli-electra-base",
        },
    }


@pytest.fixture
def embedder_reranker_conf() -> dict:
    return {
        "provider": "embedder",
        "config": {
            "embedder_id": "sentence-transformers/all-MiniLM-L6-v2",
        },
    }


@pytest.fixture
def rrf_hybrid_reranker_conf(bm25_reranker_conf, identity_reranker_conf) -> dict:
    return {
        "provider": "rrf-hybrid",
        "config": {
            "reranker_ids": ["id_ranker_id", "bm_ranker_id"],
            "k": 60,
        },
    }


@pytest.fixture
def full_reranker_input(
    bm25_reranker_conf,
    identity_reranker_conf,
    amazon_bedrock_reranker_conf,
    cohere_reranker_conf,
    cross_encoder_reranker_conf,
    embedder_reranker_conf,
    rrf_hybrid_reranker_conf,
) -> dict:
    return {
        "rerankers": {
            "my_reranker_id": rrf_hybrid_reranker_conf,
            "id_ranker_id": identity_reranker_conf,
            "bm_ranker_id": bm25_reranker_conf,
            "aws_reranker_id": amazon_bedrock_reranker_conf,
            "cohere_reranker_id": cohere_reranker_conf,
            "cross_encoder_id": cross_encoder_reranker_conf,
            "embedder_id": embedder_reranker_conf,
        },
    }


def test_valid_bm25_reranker_conf(bm25_reranker_conf):
    conf = BM25RerankerConf(**bm25_reranker_conf["config"])
    assert conf.language == "english"
    assert conf.k1 == 1.5
    assert conf.b == 0.75
    assert conf.epsilon == 0.25
    assert conf.tokenizer == "default"


def test_valid_identity_reranker_conf(identity_reranker_conf):
    conf = IdentityRerankerConf()
    assert conf is not None  # IdentityRerankerConf has no fields


def test_valid_amazon_bedrock_reranker_conf(amazon_bedrock_reranker_conf):
    conf = AmazonBedrockRerankerConf(**amazon_bedrock_reranker_conf["config"])
    assert conf.region == "us-west-2"
    assert conf.aws_access_key_id == SecretStr("key-id")
    assert conf.aws_secret_access_key == SecretStr("secret-key")
    assert conf.model_id == "amazon.rerank-v1:0"


def test_valid_cohere_reranker_conf(cohere_reranker_conf):
    conf = CohereRerankerConf(**cohere_reranker_conf["config"])
    assert conf.cohere_key == SecretStr("test-cohere-key")
    assert conf.model == "rerank-english-v3.0"
    assert conf.base_url == "http://localhost:8000"


def test_valid_cross_encoder_reranker_conf(cross_encoder_reranker_conf):
    conf = CrossEncoderRerankerConf(**cross_encoder_reranker_conf["config"])
    assert conf.model_name == "cross-encoder/qnli-electra-base"


def test_valid_embedder_reranker_conf(embedder_reranker_conf):
    conf = EmbedderRerankerConf(**embedder_reranker_conf["config"])
    assert conf.embedder_id == "sentence-transformers/all-MiniLM-L6-v2"


def test_valid_rrf_hybrid_reranker_conf(rrf_hybrid_reranker_conf):
    conf = RRFHybridRerankerConf(**rrf_hybrid_reranker_conf["config"])
    assert conf.reranker_ids == ["id_ranker_id", "bm_ranker_id"]
    assert conf.k == 60


def test_full_reranker_conf(full_reranker_input):
    conf = RerankersConf.parse(full_reranker_input)
    assert "my_reranker_id" in conf.rrf_hybrid
    hybrid = conf.rrf_hybrid["my_reranker_id"]
    assert hybrid.reranker_ids == ["id_ranker_id", "bm_ranker_id"]

    assert "bm_ranker_id" in conf.bm25
    assert conf.bm25["bm_ranker_id"].k1 == 1.5

    assert "id_ranker_id" in conf.identity

    assert "aws_reranker_id" in conf.amazon_bedrock
    assert conf.amazon_bedrock["aws_reranker_id"].region == "us-west-2"
    assert "cohere_reranker_id" in conf.cohere
    assert conf.cohere["cohere_reranker_id"].base_url == "http://localhost:8000"

    assert "cross_encoder_id" in conf.cross_encoder
    assert (
        conf.cross_encoder["cross_encoder_id"].model_name
        == "cross-encoder/qnli-electra-base"
    )

    assert "embedder_id" in conf.embedder
    assert (
        conf.embedder["embedder_id"].embedder_id
        == "sentence-transformers/all-MiniLM-L6-v2"
    )


def test_serialize_deserialize_reranker_conf(full_reranker_input):
    conf = RerankersConf.parse(full_reranker_input)
    serialized = conf.to_yaml()
    conf_cp = RerankersConf.parse(yaml.safe_load(serialized))
    assert conf == conf_cp


def test_missing_required_field_in_bedrock_reranker():
    config: dict[str, Any] = {
        "region": "us-west-2",
        "aws_access_key_id": "key-id",
        # Missing aws_secret_access_key
        "model_id": "amazon.rerank-v1:0",
    }
    with pytest.raises(ValidationError) as exc_info:
        AmazonBedrockRerankerConf(**config)
    assert "missing" in str(exc_info.value)
    assert "aws_secret_access_key" in str(exc_info.value)


KEY_VARIABLE = "MEMMACHINE_RERANKER_CONF_TEST_KEY"
SECRET_VARIABLE = "MEMMACHINE_RERANKER_CONF_TEST_SECRET"
EMPTY_VARIABLE = "MEMMACHINE_RERANKER_CONF_TEST_EMPTY"
UNSET_VARIABLE = "MEMMACHINE_RERANKER_CONF_TEST_UNSET"


@pytest.fixture(autouse=True)
def without_co_api_url(monkeypatch):
    # With it set, a Cohere reranker without a base_url doesn't load.
    monkeypatch.delenv("CO_API_URL", raising=False)


@pytest.fixture
def key_environment(monkeypatch):
    monkeypatch.setenv(KEY_VARIABLE, "key-from-env")
    monkeypatch.setenv(SECRET_VARIABLE, "secret-from-env")
    monkeypatch.setenv(EMPTY_VARIABLE, "")
    monkeypatch.delenv(UNSET_VARIABLE, raising=False)


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (f"${KEY_VARIABLE}", "key-from-env"),
        (f"${{{KEY_VARIABLE}}}", "key-from-env"),
        (f"prefix-${{{KEY_VARIABLE}}}", "prefix-key-from-env"),
        ("plain-key", "plain-key"),
        (f"${{{EMPTY_VARIABLE}}}", ""),
        (f"${UNSET_VARIABLE}", f"${UNSET_VARIABLE}"),
        (f"${{{UNSET_VARIABLE}}}", f"${{{UNSET_VARIABLE}}}"),
    ],
)
def test_cohere_key_resolves_environment_variables(key_environment, written, expected):
    conf = CohereRerankerConf(
        cohere_key=SecretStr(written), base_url="http://localhost:8000"
    )
    assert conf.cohere_key == SecretStr(expected)


@pytest.mark.parametrize("config", [{}, {"cohere_key": None}])
@pytest.mark.parametrize(
    "base_url", ["http://localhost:8000", "https://api.notcohere.com"]
)
def test_cohere_key_can_be_left_out_for_another_server(base_url, config):
    conf = CohereRerankerConf(base_url=base_url, **config)
    assert conf.cohere_key is None


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"cohere_key": None},
        {"cohere_key": ""},
        {"cohere_key": f"${{{EMPTY_VARIABLE}}}"},
        {"base_url": "https://api.cohere.com"},
        {"base_url": "https://api.cohere.ai/", "cohere_key": ""},
    ],
)
def test_cohere_key_is_required_for_cohere_api(key_environment, monkeypatch, config):
    # Neither variable is read for an unset cohere_key.
    monkeypatch.setenv("CO_API_KEY", "key-from-co-api-key")
    monkeypatch.setenv("COHERE_API_KEY", "key-from-cohere-api-key")

    # Loaded as the server loads the config file.
    with pytest.raises(ValidationError, match="cohere_key is needed for Cohere's API"):
        ResourcesConf.model_validate(
            {
                "rerankers": {
                    "cohere_reranker_id": {"provider": "cohere", "config": config}
                }
            }
        )


@pytest.mark.parametrize("config", [{}, {"base_url": None}])
def test_co_api_url_without_a_base_url_is_refused_unrepeated(monkeypatch, config):
    monkeypatch.setenv("CO_API_URL", "http://user:SECRET-password@localhost:8000")

    # Loaded as the server loads the config file, whose errors show inputs.
    with pytest.raises(
        ValidationError, match="the CO_API_URL environment variable is set"
    ) as exc_info:
        ResourcesConf.model_validate(
            {
                "rerankers": {
                    "cohere_reranker_id": {
                        "provider": "cohere",
                        "config": {"cohere_key": "SECRET-key", **config},
                    }
                }
            }
        )

    assert "SECRET" not in str(exc_info.value)


@pytest.mark.parametrize(
    "cohere_key",
    [
        "SECRET-key\n",
        "SECRET-key\r\n",
        " SECRET-key",
        "SECRET-key ",
        "SECRET-\tkey",
        "SECRET-\x00key",
        "SECRET-k\u00e9y",
    ],
)
def test_malformed_cohere_key_is_refused_unrepeated(cohere_key):
    # Loaded as the server loads the config file, whose errors show inputs.
    with pytest.raises(ValidationError) as exc_info:
        ResourcesConf.model_validate(
            {
                "rerankers": {
                    "cohere_reranker_id": {
                        "provider": "cohere",
                        "config": {"cohere_key": cohere_key},
                    }
                }
            }
        )

    assert "cohere_key must be printable ASCII" in str(exc_info.value)
    assert "SECRET" not in str(exc_info.value)


@pytest.mark.parametrize("key_first", [True, False])
def test_cohere_base_url_error_does_not_repeat_the_key(key_first):
    cohere_key = "SECRET-0123456789-abcdefghijklmnopqrstu"
    config = (
        {"cohere_key": cohere_key, "base_url": "ftp://localhost:8000"}
        if key_first
        else {"base_url": "ftp://localhost:8000", "cohere_key": cohere_key}
    )

    # Loaded as the server loads the config file, whose errors show inputs.
    with pytest.raises(ValidationError) as exc_info:
        ResourcesConf.model_validate(
            {
                "rerankers": {
                    "cohere_reranker_id": {"provider": "cohere", "config": config}
                }
            }
        )

    assert "base_url must be an http or https URL" in str(exc_info.value)
    assert not any(
        cohere_key[start : start + 4] in str(exc_info.value)
        for start in range(len(cohere_key) - 3)
    )


def test_cohere_key_from_environment_is_checked(monkeypatch):
    monkeypatch.setenv("MEMMACHINE_RERANKER_CONF_TEST_KEY", "SECRET-key\n")

    with pytest.raises(ValidationError) as exc_info:
        CohereRerankerConf(cohere_key="$MEMMACHINE_RERANKER_CONF_TEST_KEY")

    assert "cohere_key must be printable ASCII" in str(exc_info.value)
    assert "SECRET" not in str(exc_info.value)


@pytest.mark.parametrize("cohere_key", ["", "EMPTY", "co-key with inner spaces"])
def test_cohere_key_that_an_http_header_can_carry_is_kept(cohere_key):
    conf = CohereRerankerConf(cohere_key=cohere_key, base_url="http://localhost:8000")
    assert conf.cohere_key is not None
    assert conf.cohere_key.get_secret_value() == cohere_key


@pytest.mark.parametrize(
    ("conf_class", "config"),
    [
        (CohereRerankerConf, {"cohere_key": 12345}),
        (
            AmazonBedrockRerankerConf,
            {
                "region": "us-west-2",
                "model_id": "amazon.rerank-v1:0",
                "aws_access_key_id": 12345,
                "aws_secret_access_key": "secret-key",
            },
        ),
    ],
)
def test_reranker_keys_reject_non_string(conf_class, config):
    with pytest.raises(ValidationError, match="should be a valid string"):
        conf_class.model_validate(config)


@pytest.mark.parametrize(
    "field_name",
    ["aws_access_key_id", "aws_secret_access_key", "aws_session_token"],
)
@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (f"${SECRET_VARIABLE}", "secret-from-env"),
        (f"${{{SECRET_VARIABLE}}}", "secret-from-env"),
        ("plain-secret", "plain-secret"),
        (f"${{{EMPTY_VARIABLE}}}", ""),
        (f"${UNSET_VARIABLE}", f"${UNSET_VARIABLE}"),
    ],
)
def test_bedrock_reranker_credentials_resolve_environment_variables(
    key_environment, field_name, written, expected
):
    config = {
        "region": "us-west-2",
        "model_id": "amazon.rerank-v1:0",
        "aws_access_key_id": "key-id",
        "aws_secret_access_key": "secret-key",
        field_name: written,
    }
    conf = AmazonBedrockRerankerConf.model_validate(config)
    assert getattr(conf, field_name) == SecretStr(expected)


def test_bedrock_reranker_credentials_accept_null():
    conf = AmazonBedrockRerankerConf.model_validate(
        {
            "region": "us-west-2",
            "model_id": "amazon.rerank-v1:0",
            "aws_access_key_id": None,
            "aws_secret_access_key": None,
            "aws_session_token": None,
        }
    )
    assert conf.aws_access_key_id is None
    assert conf.aws_secret_access_key is None
    assert conf.aws_session_token is None


def test_reranker_keys_resolve_environment_variables_from_yaml(key_environment):
    conf = RerankersConf.parse(
        yaml.safe_load(
            f"""
rerankers:
  cohere_reranker_id:
    provider: cohere
    config:
      cohere_key: "${{{KEY_VARIABLE}}}"
      base_url: https://rerank.example.com
  aws_reranker_id:
    provider: amazon-bedrock
    config:
      region: us-west-2
      model_id: amazon.rerank-v1:0
      aws_access_key_id: ${KEY_VARIABLE}
      aws_secret_access_key: ${{{SECRET_VARIABLE}}}
"""
        )
    )
    assert conf.cohere["cohere_reranker_id"].cohere_key == SecretStr("key-from-env")
    bedrock = conf.amazon_bedrock["aws_reranker_id"]
    assert bedrock.aws_access_key_id == SecretStr("key-from-env")
    assert bedrock.aws_secret_access_key == SecretStr("secret-from-env")
    assert bedrock.aws_session_token is None


def test_invalid_cohere_base_url():
    with pytest.raises(ValidationError, match="Invalid base URL"):
        CohereRerankerConf(
            cohere_key=SecretStr("test-cohere-key"),
            model="rerank-english-v3.0",
            base_url="localhost:8000",
        )


@pytest.mark.parametrize(
    ("base_url", "rerank_path", "expected_url"),
    [
        (None, "/v2/rerank", "https://api.cohere.com/v2/rerank"),
        ("http://localhost:8000", "/v2/rerank", "http://localhost:8000/v2/rerank"),
        ("http://localhost:8000/", "/v1/rerank", "http://localhost:8000/v1/rerank"),
        (
            "https://api.assetfeed.com",
            "/api/v1/models/rerank",
            "https://api.assetfeed.com/api/v1/models/rerank",
        ),
        # A path in base_url is kept.
        ("http://gateway/cohere", "/v2/rerank", "http://gateway/cohere/v2/rerank"),
        ("http://gateway/cohere/", "/", "http://gateway/cohere/"),
        # The lowest and highest ports, and an IPv6 host, load.
        ("http://localhost:1", "/v2/rerank", "http://localhost:1/v2/rerank"),
        ("http://localhost:65535", "/v2/rerank", "http://localhost:65535/v2/rerank"),
        ("http://[::1]:8000", "/v2/rerank", "http://[::1]:8000/v2/rerank"),
        # /v1 is refused only on Cohere's own hosts.
        ("http://localhost:8000/v1", "/rerank", "http://localhost:8000/v1/rerank"),
        (
            "https://api.notcohere.com/v1",
            "/v2/rerank",
            "https://api.notcohere.com/v1/v2/rerank",
        ),
    ],
)
def test_cohere_rerank_url_joins_base_url_and_rerank_path(
    base_url, rerank_path, expected_url
):
    conf = CohereRerankerConf(
        cohere_key=SecretStr("test-cohere-key"),
        base_url=base_url,
        rerank_path=rerank_path,
    )
    assert conf.rerank_url == expected_url


@pytest.mark.parametrize(
    "rerank_path",
    [
        "v2/rerank",
        "",
        "//other-host/v2/rerank",
        "https://other-host/v2/rerank",
        "/v2/rerank?api_key=secret",
        "/v2/rerank?",
        "/v2/rerank#results",
        "/v2/rerank ",
        "/v2/re rank",
        "/v2/rerank\n",
        "/v2/rerank\t",
        "/v2/rerank\x00",
    ],
)
def test_cohere_rerank_path_must_be_a_path(rerank_path):
    with pytest.raises(ValidationError, match="rerank_path must start with a single /"):
        CohereRerankerConf(rerank_path=rerank_path)


@pytest.mark.parametrize(
    "base_url",
    [
        "ftp://localhost:8000",
        "http://localhost:8000/?api_key=secret",
        "http://localhost:8000/?",
        "http://localhost:8000/#results",
        "http://localhost:port",
        " http://localhost:8000",
        "http://localhost:8000 ",
        "http://local host:8000",
        "http://localhost:8000\n",
        "http://localhost:0",
        "http://localhost:65536",
        "http://:8000",
    ],
)
def test_cohere_base_url_must_be_an_http_url_that_httpx_can_send(base_url):
    with pytest.raises(
        ValidationError, match="base_url must be an http or https URL with a host"
    ):
        CohereRerankerConf(base_url=base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.cohere.com/v1",
        "https://api.cohere.com/v1/",
        "https://api.cohere.ai/v1",
        "https://cohere.com/v1",
        "https://API.Cohere.com/v1",
        "https://api.cohere.com./v1",
        "https://api.cohere.com/v1/rerank-proxy",
    ],
)
def test_cohere_base_url_with_v1_on_cohere_api_is_refused(base_url):
    with pytest.raises(ValidationError, match="drop /v1"):
        CohereRerankerConf(cohere_key=SecretStr("test-cohere-key"), base_url=base_url)


@pytest.mark.parametrize(
    "field_name", ["request_timeout_seconds", "max_retry_interval_seconds"]
)
@pytest.mark.parametrize("value", [0, -1])
def test_cohere_seconds_must_be_positive(field_name, value):
    with pytest.raises(ValidationError, match="greater than 0"):
        CohereRerankerConf(**{field_name: value})


@pytest.mark.parametrize(
    "field_name", ["request_timeout_seconds", "max_retry_interval_seconds"]
)
def test_cohere_seconds_must_be_whole(field_name):
    with pytest.raises(ValidationError, match="fractional part"):
        CohereRerankerConf.model_validate({field_name: 2.5})


@pytest.mark.parametrize("cohere_key", [None, "test-cohere-key"])
def test_cohere_reranker_conf_survives_save_and_reload(cohere_key):
    conf = RerankersConf.parse(
        {
            "rerankers": {
                "cohere_reranker_id": {
                    "provider": "cohere",
                    "config": {
                        "cohere_key": cohere_key,
                        "base_url": "https://api.assetfeed.com",
                        "rerank_path": "/api/v1/models/rerank",
                        "request_timeout_seconds": 10,
                        "max_retry_interval_seconds": 5,
                    },
                }
            }
        }
    )

    reloaded = RerankersConf.parse(yaml.safe_load(conf.to_yaml()))

    assert reloaded.cohere == conf.cohere
    reloaded_conf = reloaded.cohere["cohere_reranker_id"]
    assert reloaded_conf.rerank_url == "https://api.assetfeed.com/api/v1/models/rerank"
    assert reloaded_conf.request_timeout_seconds == 10
    assert reloaded_conf.max_retry_interval_seconds == 5


def test_cohere_reranker_conf_prompt_defaults(cohere_reranker_conf):
    conf = CohereRerankerConf(**cohere_reranker_conf["config"])
    assert conf.additional_body_parameters == {}
    assert conf.query_template is None
    assert conf.document_template is None
    # A config without a prompt serializes no prompt fields.
    assert conf.to_yaml_dict() == cohere_reranker_conf["config"] | {
        "rerank_path": "/v2/rerank",
        "request_timeout_seconds": 30,
        "max_retry_interval_seconds": 60,
    }


def test_cohere_reranker_conf_with_prompt():
    conf = RerankersConf.parse(
        yaml.safe_load(
            """
rerankers:
  memory_search:
    provider: cohere
    config:
      cohere_key: test-cohere-key
      base_url: http://vllm:8000
      model: Qwen/Qwen3-Reranker-8B
      additional_body_parameters:
        instruction: Find memories that answer the question.
        chat_template_kwargs:
          enable_thinking: false
          weights: [1, 0.5]
        max_tokens_per_doc: 512
      query_template: "Question: {query}"
      document_template: "Memory: {document}"
"""
        )
    )
    cohere_conf = conf.cohere["memory_search"]
    assert cohere_conf.additional_body_parameters == {
        "instruction": "Find memories that answer the question.",
        "chat_template_kwargs": {"enable_thinking": False, "weights": [1, 0.5]},
        "max_tokens_per_doc": 512,
    }
    assert cohere_conf.query_template == "Question: {query}"
    assert cohere_conf.document_template == "Memory: {document}"

    assert RerankersConf.parse(yaml.safe_load(conf.to_yaml())) == conf


@pytest.mark.parametrize(
    ("key", "remedy"),
    [
        ("model", "set model instead"),
        ("query", "set query_template to change it"),
        ("documents", "set document_template to change them"),
        ("top_n", "every candidate needs a score"),
    ],
)
def test_cohere_additional_body_parameters_reject_fields_the_reranker_sends(
    key, remedy
):
    with pytest.raises(
        ValidationError, match=rf"must not contain '{key}': .*{re.escape(remedy)}"
    ):
        CohereRerankerConf(
            cohere_key=SecretStr("test-cohere-key"),
            additional_body_parameters={key: "value"},
        )


@pytest.mark.parametrize(
    "parameters_yaml",
    [
        "since: 2026-12-07",
        "weight: .nan",
        "weight: .inf",
        "weight: -.inf",
        "chat_template_kwargs: {weights: [1, .nan]}",
    ],
)
def test_cohere_additional_body_parameters_reject_non_json_values(parameters_yaml):
    with pytest.raises(ValidationError, match="additional_body_parameters"):
        CohereRerankerConf(
            cohere_key=SecretStr("test-cohere-key"),
            additional_body_parameters=yaml.safe_load(parameters_yaml),
        )


@pytest.mark.parametrize("query_template", ["", "Question:", "Question: {{query}}"])
def test_cohere_query_template_requires_query_placeholder(query_template):
    with pytest.raises(ValidationError, match=r"query_template must contain \{query\}"):
        CohereRerankerConf(
            cohere_key=SecretStr("test-cohere-key"),
            query_template=query_template,
        )


@pytest.mark.parametrize("document_template", ["", "Memory:", "Memory: {{document}}"])
def test_cohere_document_template_requires_document_placeholder(document_template):
    with pytest.raises(
        ValidationError, match=r"document_template must contain \{document\}"
    ):
        CohereRerankerConf(
            cohere_key=SecretStr("test-cohere-key"),
            document_template=document_template,
        )


@pytest.mark.parametrize(
    ("field_name", "template", "written"),
    [
        ("query_template", "Question: {}", "{}"),
        ("query_template", "Question: {0}", "{0}"),
        ("query_template", "Question: {Query}", "{Query}"),
        ("query_template", "Question: {query} {document}", "{document}"),
        ("query_template", "Question: {query!r}", "{query!r}"),
        ("query_template", "Question: {query:>10}", "{query:>10}"),
        ("query_template", "Question: {query.upper}", "{query.upper}"),
        ("query_template", "Question: {query[0]}", "{query[0]}"),
        ("query_template", '{"task": "memory search"} {query}', '{"task"'),
        ("document_template", "Memory: {}", "{}"),
        ("document_template", "Memory: {query}", "{query}"),
        ("document_template", "Memory: {document!s}", "{document!s}"),
    ],
)
def test_cohere_templates_reject_other_fields(field_name, template, written):
    placeholder = field_name.removesuffix("_template")
    with pytest.raises(
        ValidationError,
        match=(
            rf"{field_name} can contain only the field \{{{placeholder}\}}, "
            rf"not {re.escape(written)}"
        ),
    ):
        CohereRerankerConf(
            cohere_key=SecretStr("test-cohere-key"), **{field_name: template}
        )


@pytest.mark.parametrize(
    ("field_name", "template"),
    [
        ("query_template", "Question: {query"),
        ("query_template", "Question: {query} }"),
        ("document_template", "{ Memory: {document}"),
    ],
)
def test_cohere_templates_reject_unescaped_braces(field_name, template):
    with pytest.raises(
        ValidationError, match=rf"{field_name} is not a valid template .*\{{\{{"
    ):
        CohereRerankerConf(
            cohere_key=SecretStr("test-cohere-key"), **{field_name: template}
        )


def test_cohere_templates_accept_escaped_braces():
    cohere_conf = CohereRerankerConf(
        cohere_key=SecretStr("test-cohere-key"),
        query_template='{{"task": "memory search"}} {query}',
        document_template="{{memory}} {document} {{}}",
    )

    assert cohere_conf.query_template == '{{"task": "memory search"}} {query}'
    assert cohere_conf.document_template == "{{memory}} {document} {{}}"


def test_cross_encoder_reranker_conf_kwargs_default(cross_encoder_reranker_conf):
    conf = CrossEncoderRerankerConf(**cross_encoder_reranker_conf["config"])
    assert conf.cross_encoder_kwargs == {}
    # A config without cross_encoder_kwargs serializes as before.
    assert conf.to_yaml_dict() == cross_encoder_reranker_conf["config"]


def test_cross_encoder_reranker_conf_with_kwargs():
    conf = RerankersConf.parse(
        yaml.safe_load(
            """
rerankers:
  memory_search:
    provider: cross-encoder
    config:
      model_name: Qwen/Qwen3-Reranker-0.6B
      cross_encoder_kwargs:
        prompts:
          query: Given a question, retrieve the memories that answer it
        default_prompt_name: query
        max_length: 2048
        model_kwargs:
          torch_dtype: bfloat16
"""
        )
    )
    cross_encoder_conf = conf.cross_encoder["memory_search"]
    assert cross_encoder_conf.cross_encoder_kwargs == {
        "prompts": {"query": "Given a question, retrieve the memories that answer it"},
        "default_prompt_name": "query",
        "max_length": 2048,
        "model_kwargs": {"torch_dtype": "bfloat16"},
    }

    assert RerankersConf.parse(yaml.safe_load(conf.to_yaml())) == conf


@pytest.mark.parametrize(
    ("key", "remedy"),
    [
        ("model_name_or_path", "set model_name instead"),
        ("model_name", "set model_name outside cross_encoder_kwargs instead"),
        ("activation_fn", "a config file can't give"),
        ("default_activation_function", "a config file can't give"),
        ("modules", "a config file can't give"),
        ("model_card_data", "a config file can't give"),
    ],
)
def test_cross_encoder_kwargs_reject_reserved_arguments(key, remedy):
    with pytest.raises(
        ValidationError, match=rf"must not contain '{key}': .*{re.escape(remedy)}"
    ):
        CrossEncoderRerankerConf(cross_encoder_kwargs={key: "value"})
