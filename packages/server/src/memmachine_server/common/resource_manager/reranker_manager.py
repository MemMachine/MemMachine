"""Manager for constructing and caching reranker instances."""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import re
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import httpx
from pydantic import InstanceOf, SecretStr

from memmachine_server.common.configuration.reranker_conf import RerankersConf
from memmachine_server.common.embedder import Embedder
from memmachine_server.common.errors import InvalidRerankerError
from memmachine_server.common.optional_dependencies import requires_extra
from memmachine_server.common.reranker import Reranker
from memmachine_server.common.resource_manager.base_manager import BaseResourceManager

logger = logging.getLogger(__name__)


@runtime_checkable
class EmbedderFactory(Protocol):
    """Protocol for retrieving embedder instances."""

    async def get_embedder(self, name: str) -> Embedder:
        """Return an embedder by name."""
        raise NotImplementedError


class RerankerManager(BaseResourceManager[Reranker]):
    """Create and cache configured rerankers."""

    def __init__(
        self,
        conf: RerankersConf,
        embedder_factory: InstanceOf[EmbedderFactory],
    ) -> None:
        """Store configuration and factories, initializing caches."""
        super().__init__()
        self.conf = conf
        self._embedder_factory: EmbedderFactory = embedder_factory
        # Alias for backward compatibility
        self._rerankers = self._resources
        self._http_clients: dict[str, httpx.AsyncClient] = {}

    @property
    def _resource_type_name(self) -> str:
        return "reranker"

    def _is_configured(self, name: str) -> bool:
        """Check if a reranker is configured."""
        return (
            name in self.conf.bm25
            or name in self.conf.cohere
            or name in self.conf.cross_encoder
            or name in self.conf.amazon_bedrock
            or name in self.conf.embedder
            or name in self.conf.identity
            or name in self.conf.rrf_hybrid
        )

    def _get_not_found_error(self, name: str) -> Exception:
        """Return InvalidRerankerError for unknown rerankers."""
        return InvalidRerankerError(name)

    def get_all_names(self) -> set[str]:
        """Return all configured reranker names."""
        names = set()
        names.update(self.conf.bm25.keys())
        names.update(self.conf.cohere.keys())
        names.update(self.conf.cross_encoder.keys())
        names.update(self.conf.amazon_bedrock.keys())
        names.update(self.conf.embedder.keys())
        names.update(self.conf.identity.keys())
        names.update(self.conf.rrf_hybrid.keys())
        return names

    async def build_all(self) -> dict[str, Reranker]:
        """Build all configured rerankers and return the cache."""
        return await self.build_all_with_error_tracking(self.get_all_names())

    @property
    def num_of_rerankers(self) -> int:
        """Return the number of cached rerankers."""
        return len(self._rerankers)

    def has_reranker(self, name: str) -> bool:
        """Check if a reranker with the given name exists."""
        return name in self._rerankers

    async def get_reranker(self, name: str) -> Reranker:
        """Return a named reranker, building it on first access."""
        return await self._get_resource_with_locking(name)

    async def _build_resource(self, name: str) -> Reranker:
        """Build a reranker by name."""
        return await self._build_reranker(name)

    async def _build_reranker(self, name: str) -> Reranker:
        """Create a reranker based on provider-specific configuration."""
        ret: Reranker | None = None
        if name in self.conf.bm25:
            ret = await self._build_bm25_reranker(name)
        if name in self.conf.cohere:
            ret = await self._build_cohere_reranker(name)
        if name in self.conf.cross_encoder:
            ret = await self._build_cross_encoder_reranker(name)
        if name in self.conf.amazon_bedrock:
            ret = await self._build_amazon_bedrock_reranker(name)
        if name in self.conf.embedder:
            ret = await self._build_embedder_reranker(name)
        if name in self.conf.identity:
            ret = await self._build_identity_reranker(name)
        if name in self.conf.rrf_hybrid:
            ret = await self._build_rrf_hybrid_reranker(name)
        if ret is None:
            raise InvalidRerankerError(f"Reranker with name {name} not found.")
        return ret

    async def _build_bm25_reranker(self, name: str) -> Reranker:
        from memmachine_server.common.reranker.bm25_reranker import (
            BM25Reranker,
            BM25RerankerParams,
        )

        def get_tokenizer(name: str, language: str) -> Callable[[str], list[str]]:
            if name == "default":
                from nltk import word_tokenize
                from nltk.corpus import stopwords

                stop_words = stopwords.words(language)

                def _default_tokenize(text: str) -> list[str]:
                    """Tokenize text by normalizing and filtering stop words."""
                    alphanumeric_text = re.sub(r"\W+", " ", text)
                    lower_text = alphanumeric_text.lower()
                    words = word_tokenize(lower_text, language)
                    tokens = [word for word in words if word and word not in stop_words]
                    return tokens

                return _default_tokenize
            if name == "simple":
                return lambda text: re.sub(r"\W+", " ", text).lower().split()
            raise ValueError(f"Unknown tokenizer: {name}")

        conf = self.conf.bm25[name]
        self._rerankers[name] = BM25Reranker(
            BM25RerankerParams(
                k1=conf.k1,
                b=conf.b,
                epsilon=conf.epsilon,
                tokenize=get_tokenizer(conf.tokenizer, conf.language),
            ),
        )
        return self._rerankers[name]

    async def _build_cohere_reranker(self, name: str) -> Reranker:
        from memmachine_server.common.reranker.cohere_reranker import (
            CohereReranker,
            CohereRerankerParams,
        )

        conf = self.conf.cohere[name]

        if conf.base_url is None:
            if os.environ.get("CO_API_URL"):
                raise ValueError(
                    f"Cohere reranker '{name}' has no base_url, so it would send "
                    "requests to Cohere's API, but the CO_API_URL environment "
                    "variable is set, and MemMachine doesn't read it. Set "
                    "base_url to the rerank API's URL, or unset CO_API_URL."
                )
            if conf.cohere_key is None or not conf.cohere_key.get_secret_value():
                raise ValueError(
                    f"Cohere reranker '{name}' has no cohere_key, which Cohere's "
                    "API needs. Set cohere_key, such as to $COHERE_API_KEY to "
                    "read that environment variable, or set base_url to a rerank "
                    "API that needs no key."
                )

        client = httpx.AsyncClient(
            timeout=conf.request_timeout_seconds, follow_redirects=True
        )
        try:
            reranker = CohereReranker(
                CohereRerankerParams(
                    client=client,
                    url=conf.rerank_url,
                    api_key=conf.cohere_key,
                    request_timeout_seconds=conf.request_timeout_seconds,
                    max_retry_interval_seconds=conf.max_retry_interval_seconds,
                    model=conf.model,
                    additional_body_parameters=conf.additional_body_parameters,
                    query_template=conf.query_template,
                    document_template=conf.document_template,
                )
            )
        except Exception:
            await client.aclose()
            raise
        self._http_clients[name] = client
        self._rerankers[name] = reranker
        return self._rerankers[name]

    async def _build_cross_encoder_reranker(self, name: str) -> Reranker:
        with requires_extra("gpu", f"cross-encoder reranker '{name}'"):
            from sentence_transformers import CrossEncoder

            from memmachine_server.common.reranker.cross_encoder_reranker import (
                CrossEncoderReranker,
                CrossEncoderRerankerParams,
            )

        conf = self.conf.cross_encoder[name]

        # CrossEncoder writes into some of the dicts it is given, such as
        # config_kwargs, so it gets a copy and the configuration isn't changed.
        cross_encoder = CrossEncoder(
            conf.model_name, **copy.deepcopy(conf.cross_encoder_kwargs)
        )

        # The reranker applies only the default prompt, so another prompt set
        # here is never used, even an empty one. It is most likely a misspelled
        # prompt name, which would leave the model's own prompt, if it has one,
        # in place without an error.
        prompts = conf.cross_encoder_kwargs.get("prompts")
        if isinstance(prompts, dict):
            default_prompt_name = cross_encoder.default_prompt_name
            unused_prompt_names = sorted(
                prompt_name
                for prompt_name in prompts
                if prompt_name != default_prompt_name
            )
            if unused_prompt_names:
                applied = (
                    f"only the default prompt {default_prompt_name!r}"
                    if default_prompt_name is not None
                    else (
                        "no prompt, since neither the config nor the model "
                        "sets default_prompt_name"
                    )
                )
                raise ValueError(
                    f"Cross-encoder reranker '{name}' would never use the prompts "
                    f"{unused_prompt_names}: it applies {applied}. Fix the "
                    "prompt's name, set default_prompt_name to it, or remove it."
                )

        self._rerankers[name] = CrossEncoderReranker(
            CrossEncoderRerankerParams(
                cross_encoder=cross_encoder, max_input_length=conf.max_input_length
            ),
        )
        return self._rerankers[name]

    async def _build_amazon_bedrock_reranker(self, name: str) -> Reranker:
        with requires_extra("bedrock", f"Amazon Bedrock reranker '{name}'"):
            import boto3

        from memmachine_server.common.reranker.amazon_bedrock_reranker import (
            AmazonBedrockReranker,
            AmazonBedrockRerankerParams,
        )

        conf = self.conf.amazon_bedrock[name]

        def _get_secret_value(secret: SecretStr | None) -> str | None:
            if secret is None:
                return None
            return secret.get_secret_value()

        client = boto3.client(
            "bedrock-agent-runtime",
            region_name=conf.region,
            aws_access_key_id=_get_secret_value(conf.aws_access_key_id),
            aws_secret_access_key=_get_secret_value(conf.aws_secret_access_key),
            aws_session_token=_get_secret_value(conf.aws_session_token),
        )
        params = AmazonBedrockRerankerParams(
            client=client,
            region=conf.region,
            model_id=conf.model_id,
            additional_model_request_fields=conf.additional_model_request_fields,
            metrics_factory=conf.get_metrics_factory(),
        )
        self._rerankers[name] = AmazonBedrockReranker(params)
        return self._rerankers[name]

    async def _build_embedder_reranker(self, name: str) -> Reranker:
        from memmachine_server.common.reranker.embedder_reranker import (
            EmbedderReranker,
            EmbedderRerankerParams,
        )

        conf = self.conf.embedder[name]
        embedder = await self._embedder_factory.get_embedder(conf.embedder_id)
        params = EmbedderRerankerParams(embedder=embedder)
        self._rerankers[name] = EmbedderReranker(params)
        return self._rerankers[name]

    async def _build_identity_reranker(self, name: str) -> Reranker:
        from memmachine_server.common.reranker.identity_reranker import IdentityReranker

        self._rerankers[name] = IdentityReranker()
        return self._rerankers[name]

    async def _build_rrf_hybrid_reranker(self, name: str) -> Reranker:
        """Build an RRF hybrid reranker by combining existing rerankers."""
        from memmachine_server.common.reranker.rrf_hybrid_reranker import (
            RRFHybridReranker,
            RRFHybridRerankerParams,
        )

        conf = self.conf.rrf_hybrid[name]
        rerankers = []
        for reranker_id in conf.reranker_ids:
            try:
                reranker = await self.get_reranker(reranker_id)
                rerankers.append(reranker)
            except Exception as e:
                raise ValueError(
                    f"Failed to get reranker with id {reranker_id} for "
                    f"RRFHybridReranker {name}: {e}",
                ) from e
        params = RRFHybridRerankerParams(rerankers=rerankers, k=conf.k)
        self._rerankers[name] = RRFHybridReranker(params)
        return self._rerankers[name]

    async def close(self) -> None:
        """Close the HTTP clients of the rerankers built here, and forget the rerankers."""
        async with self._lock:
            http_clients = list(self._http_clients.items())
            self._http_clients.clear()
            self._rerankers.clear()
            self._build_errors.clear()
            self._resource_locks.clear()
            await asyncio.gather(
                *(
                    self._close_http_client(name, client)
                    for name, client in http_clients
                )
            )

    @staticmethod
    async def _close_http_client(name: str, client: httpx.AsyncClient) -> None:
        try:
            await client.aclose()
        except Exception as ex:
            logger.warning("Error closing HTTP client of reranker '%s': %s", name, ex)
