"""Reranker configuration models."""

import json
import string
from typing import ClassVar, Self
from urllib.parse import urlparse

import yaml
from pydantic import (
    BaseModel,
    Field,
    JsonValue,
    PrivateAttr,
    SecretStr,
    field_validator,
)

from memmachine_server.common.configuration.mixin_confs import (
    MetricsFactoryIdMixin,
    WithValueFromEnv,
    YamlSerializableMixin,
)

# The Cohere SDK merges additional_body_parameters over the request body, so
# model, query and documents would replace what CohereReranker sends, and
# top_n would drop candidates.
_COHERE_RESERVED_BODY_PARAMETERS = {
    "model": "it would replace the model field; set model instead",
    "query": "it would replace the query; set query_template to change it",
    "documents": "it would replace the documents; set document_template to change them",
    "top_n": "it would drop candidates, but every candidate needs a score",
}


def _validate_template(field_name: str, template: str, placeholder: str) -> None:
    """Ensure a str.format template has the placeholder and no other field."""
    try:
        fields = [
            (name, conversion, format_spec)
            for _, name, format_spec, conversion in string.Formatter().parse(template)
            if name is not None
        ]
    except ValueError as e:
        raise ValueError(
            f"{field_name} is not a valid template ({e}); "
            f"write a literal brace as {{{{ or }}}}: {field_name}={template!r}"
        ) from e
    for name, conversion, format_spec in fields:
        if name != placeholder or conversion is not None or format_spec:
            written = (
                "{"
                + name
                + (f"!{conversion}" if conversion is not None else "")
                + (f":{format_spec}" if format_spec else "")
                + "}"
            )
            raise ValueError(
                f"{field_name} can contain only the field {{{placeholder}}}, "
                f"not {written}; write a literal brace as {{{{ or }}}}: "
                f"{field_name}={template!r}"
            )
    if not fields:
        raise ValueError(
            f"{field_name} must contain {{{placeholder}}}: {field_name}={template!r}"
        )


class BM25RerankerConf(YamlSerializableMixin):
    """Parameters for BM25Reranker."""

    k1: float = Field(default=1.5, description="BM25 k1 parameter")
    b: float = Field(default=0.75, description="BM25 b parameter")
    epsilon: float = Field(default=0.25, description="BM25 epsilon parameter")
    tokenizer: str = Field(
        default="default",
        description="Tokenizer function to split text into tokens",
    )
    language: str = Field(
        default="english",
        description="Language for stop words in default tokenizer",
    )


class AmazonBedrockRerankerConf(
    MetricsFactoryIdMixin, YamlSerializableMixin, WithValueFromEnv
):
    """Parameters for AmazonBedrockReranker."""

    model_id: str = Field(..., description="The Bedrock model ID to use for reranking")
    region: str = Field(
        ...,
        description="The AWS region of the Bedrock service",
    )
    aws_access_key_id: SecretStr | None = Field(
        ...,
        description=(
            "AWS access key ID for authentication. Can reference an "
            "environment variable using $ENV_NAME syntax."
        ),
    )
    aws_secret_access_key: SecretStr | None = Field(
        ...,
        description=(
            "AWS secret access key for authentication. Can reference an "
            "environment variable using $ENV_NAME syntax."
        ),
    )
    aws_session_token: SecretStr | None = Field(
        default=None,
        description=(
            "AWS session token for authentication. Can reference an "
            "environment variable using $ENV_NAME syntax."
        ),
    )
    additional_model_request_fields: dict = Field(
        default_factory=dict,
        description="Additional fields to include in the Bedrock model request",
    )

    @field_validator(
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        mode="before",
    )
    @classmethod
    def resolve_aws_credentials(
        cls, v: SecretStr | str | None
    ) -> SecretStr | str | None:
        """Resolve environment variable references in the AWS credentials."""
        if v is None:
            return None
        resolved = cls._resolve_env(v)
        return SecretStr(resolved) if isinstance(resolved, str) else resolved


class CohereRerankerConf(YamlSerializableMixin, WithValueFromEnv):
    """Parameters for CohereReranker."""

    cohere_key: SecretStr | None = Field(
        ...,
        description=(
            "Cohere API key for authentication. Can reference an "
            "environment variable using $ENV_NAME syntax."
        ),
    )
    model: str = Field(
        default="rerank-english-v3.0",
        description="Cohere rerank model",
    )
    base_url: str | None = Field(
        default=None,
        description="Cohere-compatible Rerank API base URL",
    )
    additional_body_parameters: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Fields to merge into the body of every rerank request, "
            "such as the instruction or chat_template_kwargs "
            "that vLLM's rerank API accepts"
        ),
    )
    query_template: str | None = Field(
        default=None,
        description=(
            "Template for the query text sent to the rerank API, "
            "filled with str.format: {query} is the query, "
            "and a literal brace is written {{ or }}"
        ),
    )
    document_template: str | None = Field(
        default=None,
        description=(
            "Template for the text of each document sent to the rerank API, "
            "filled with str.format: {document} is the document, "
            "and a literal brace is written {{ or }}"
        ),
    )

    @field_validator("cohere_key", mode="before")
    @classmethod
    def resolve_cohere_key(cls, v: SecretStr | str | None) -> SecretStr | str | None:
        """Resolve environment variable references in the Cohere API key."""
        if v is None:
            return None
        resolved = cls._resolve_env(v)
        return SecretStr(resolved) if isinstance(resolved, str) else resolved

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str | None) -> str | None:
        """Ensure the base URL includes a scheme and host."""
        if v is not None:
            parsed_url = urlparse(v)
            if not parsed_url.scheme or not parsed_url.netloc:
                raise ValueError(f"Invalid base URL: base_url={v}")
        return v

    @field_validator("additional_body_parameters")
    @classmethod
    def validate_additional_body_parameters(
        cls, v: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        """Reject fields that the reranker sends itself, and values JSON can't carry."""
        for key, reason in _COHERE_RESERVED_BODY_PARAMETERS.items():
            if key in v:
                raise ValueError(
                    f"additional_body_parameters must not contain {key!r}: {reason}"
                )
        # JsonValue accepts NaN and infinity, but a request body can't carry them.
        try:
            json.dumps(v, allow_nan=False)
        except ValueError as e:
            raise ValueError(
                f"additional_body_parameters must be valid JSON: {e}"
            ) from e
        return v

    @field_validator("query_template")
    @classmethod
    def validate_query_template(cls, v: str | None) -> str | None:
        """Ensure the template has {query} and no other field."""
        if v is not None:
            _validate_template("query_template", v, "query")
        return v

    @field_validator("document_template")
    @classmethod
    def validate_document_template(cls, v: str | None) -> str | None:
        """Ensure the template has {document} and no other field."""
        if v is not None:
            _validate_template("document_template", v, "document")
        return v


# The reranker builds CrossEncoder(model_name, **cross_encoder_kwargs). These
# arguments would pass the model a second time, or take a Python object.
_PYTHON_OBJECT_ARGUMENT = "it takes a Python object, which a config file can't give"
_CROSS_ENCODER_RESERVED_KWARGS = {
    "model_name_or_path": (
        "the reranker already passes model_name as the model; set model_name instead"
    ),
    "model_name": (
        "CrossEncoder reads it as model_name_or_path, which the reranker already "
        "passes; set model_name outside cross_encoder_kwargs instead"
    ),
    "activation_fn": _PYTHON_OBJECT_ARGUMENT,
    "default_activation_function": (
        f"CrossEncoder reads it as activation_fn, and {_PYTHON_OBJECT_ARGUMENT}"
    ),
    "modules": _PYTHON_OBJECT_ARGUMENT,
    "model_card_data": _PYTHON_OBJECT_ARGUMENT,
}


class CrossEncoderRerankerConf(YamlSerializableMixin):
    """Parameters for CrossEncoderReranker."""

    model_name: str = Field(
        default="cross-encoder/qnli-electra-base",
        description="The cross-encoder model name to use for reranking",
        min_length=1,
    )
    max_input_length: int | None = Field(
        default=None,
        description="Maximum input length for the model (in Unicode code points)",
        gt=0,
    )
    cross_encoder_kwargs: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Keyword arguments for sentence-transformers' CrossEncoder, "
            "such as prompts and default_prompt_name"
        ),
    )

    @field_validator("cross_encoder_kwargs")
    @classmethod
    def validate_cross_encoder_kwargs(
        cls, v: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        """Reject arguments that would pass the model again or take a Python object."""
        for key, reason in _CROSS_ENCODER_RESERVED_KWARGS.items():
            if key in v:
                raise ValueError(
                    f"cross_encoder_kwargs must not contain {key!r}: {reason}"
                )
        return v


class EmbedderRerankerConf(YamlSerializableMixin):
    """Parameters for EmbedderReranker."""

    embedder_id: str = Field(
        ...,
        description="The embedder model resource id to use for reranking",
    )


class IdentityRerankerConf(YamlSerializableMixin):
    """Parameters for IdentityReranker."""


class RRFHybridRerankerConf(YamlSerializableMixin):
    """Parameters for RrfHybridReranker."""

    reranker_ids: list[str] = Field(
        ...,
        description="The IDs of the rerankers to combine in the hybrid",
        examples=["bm", "cross-encoder"],
    )
    k: int = Field(default=60, description="The k parameter for RRF scoring")


class RerankersConf(BaseModel):
    """Top-level configuration for available rerankers."""

    bm25: dict[str, BM25RerankerConf] = {}
    amazon_bedrock: dict[str, AmazonBedrockRerankerConf] = {}
    cohere: dict[str, CohereRerankerConf] = {}
    cross_encoder: dict[str, CrossEncoderRerankerConf] = {}
    embedder: dict[str, EmbedderRerankerConf] = {}
    identity: dict[str, IdentityRerankerConf] = {}
    rrf_hybrid: dict[str, RRFHybridRerankerConf] = {}

    _saved_reranker_ids: set[str] = PrivateAttr(default_factory=set)

    def contains_reranker(self, reranker_id: str) -> bool:
        """Check if a reranker ID is defined in the configuration."""
        return reranker_id in self._saved_reranker_ids

    BM25: ClassVar[str] = "bm25"
    COHERE: ClassVar[str] = "cohere"
    CROSS_ENCODER: ClassVar[str] = "cross-encoder"
    EMBEDDER: ClassVar[str] = "embedder"
    IDENTITY: ClassVar[str] = "identity"
    RRF_HYBRID: ClassVar[str] = "rrf-hybrid"
    AMAZON_BEDROCK: ClassVar[str] = "amazon-bedrock"
    PROVIDER_KEY: ClassVar[str] = "provider"
    CONFIG_KEY: ClassVar[str] = "config"

    def to_yaml_dict(self) -> dict:
        """Serialize the reranker configuration to a YAML-compatible dictionary."""
        rerankers: dict[str, dict] = {}

        def add_reranker(name: str, provider: str, config: dict) -> None:
            """Add a reranker entry to the YAML dictionary."""
            rerankers[name] = {
                self.PROVIDER_KEY: provider,
                self.CONFIG_KEY: config,
            }

        for reranker_id, conf in self.bm25.items():
            add_reranker(reranker_id, self.BM25, conf.to_yaml_dict())

        for reranker_id, conf in self.amazon_bedrock.items():
            add_reranker(reranker_id, self.AMAZON_BEDROCK, conf.to_yaml_dict())

        for reranker_id, conf in self.cohere.items():
            add_reranker(reranker_id, self.COHERE, conf.to_yaml_dict())

        for reranker_id, conf in self.cross_encoder.items():
            add_reranker(reranker_id, self.CROSS_ENCODER, conf.to_yaml_dict())

        for reranker_id, conf in self.embedder.items():
            add_reranker(reranker_id, self.EMBEDDER, conf.to_yaml_dict())

        for reranker_id, conf in self.identity.items():
            add_reranker(reranker_id, self.IDENTITY, conf.to_yaml_dict())

        for reranker_id, conf in self.rrf_hybrid.items():
            add_reranker(reranker_id, self.RRF_HYBRID, conf.to_yaml_dict())

        return rerankers

    def to_yaml(self) -> str:
        data = {"rerankers": self.to_yaml_dict()}
        return yaml.safe_dump(data, sort_keys=True)

    @classmethod
    def parse(cls, input_dict: dict) -> Self:
        """Parse reranker configuration from a raw mapping."""
        reranker = input_dict.get("rerankers", {})

        if isinstance(reranker, cls):
            return reranker

        bm25_dict = {}
        amazon_bedrock_dict = {}
        cohere_dict = {}
        cross_encoder_dict = {}
        embedder_dict = {}
        identity_dict = {}
        rrf_hybrid_dict = {}
        saved_reranker_ids = set(reranker.keys())

        for reranker_id, value in reranker.items():
            provider = value.get(cls.PROVIDER_KEY)
            conf = value.get(cls.CONFIG_KEY, {})
            if provider == cls.BM25:
                bm25_dict[reranker_id] = BM25RerankerConf(**conf)
            elif provider == cls.AMAZON_BEDROCK:
                amazon_bedrock_dict[reranker_id] = AmazonBedrockRerankerConf(**conf)
            elif provider == cls.COHERE:
                cohere_dict[reranker_id] = CohereRerankerConf(**conf)
            elif provider == cls.CROSS_ENCODER:
                cross_encoder_dict[reranker_id] = CrossEncoderRerankerConf(**conf)
            elif provider == cls.EMBEDDER:
                embedder_dict[reranker_id] = EmbedderRerankerConf(**conf)
            elif provider == cls.IDENTITY:
                identity_dict[reranker_id] = IdentityRerankerConf()
            elif provider == cls.RRF_HYBRID:
                rrf_hybrid_dict[reranker_id] = RRFHybridRerankerConf(**conf)
            else:
                raise ValueError(
                    f"Unknown reranker_type '{provider}' for reranker id '{reranker_id}'",
                )

        ret = cls(
            bm25=bm25_dict,
            amazon_bedrock=amazon_bedrock_dict,
            cohere=cohere_dict,
            cross_encoder=cross_encoder_dict,
            embedder=embedder_dict,
            identity=identity_dict,
            rrf_hybrid=rrf_hybrid_dict,
        )
        ret._saved_reranker_ids = saved_reranker_ids
        return ret
