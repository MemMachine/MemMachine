import re
from typing import Any

import pytest
import yaml
from pydantic import SecretStr, ValidationError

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
    conf = CohereRerankerConf(cohere_key=SecretStr(written))
    assert conf.cohere_key == SecretStr(expected)


def test_cohere_key_accepts_null():
    conf = CohereRerankerConf(cohere_key=None)
    assert conf.cohere_key is None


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


def test_cohere_reranker_conf_prompt_defaults(cohere_reranker_conf):
    conf = CohereRerankerConf(**cohere_reranker_conf["config"])
    assert conf.additional_body_parameters == {}
    assert conf.query_template is None
    assert conf.document_template is None
    # A config without a prompt serializes as before.
    assert conf.to_yaml_dict() == cohere_reranker_conf["config"]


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
