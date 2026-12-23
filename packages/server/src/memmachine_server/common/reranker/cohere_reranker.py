"""Reranker for Cohere's rerank API and other APIs that accept its requests."""

import asyncio
import logging
import math
import random
import re
import time
from datetime import UTC
from email.utils import parsedate_to_datetime

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    JsonValue,
    SecretStr,
    ValidationError,
)

from memmachine_server.common.data_types import ExternalServiceAPIError

from .reranker import Reranker

logger = logging.getLogger(__name__)

# A request that gets one of these statuses, any status from 500, or a
# ConnectError is sent again after a wait, at most _MAX_RETRIES times in all.
_RETRIED_STATUS_CODES = frozenset({408, 409, 429})
_MAX_RETRIES = 2
_FIRST_RETRY_INTERVAL_SECONDS = 1.0

# The errors a request gets when its connection breaks before the whole
# response is read, as when the rerank API closes an idle pooled connection
# just as a request is sent on it: httpx raises ReadError if the API resets
# the connection, and RemoteProtocolError if it closes it cleanly. httpx also
# raises RemoteProtocolError for a response it can't parse, so that request
# is sent again too. It is sent once more, at once, apart from _MAX_RETRIES.
_CONNECTION_DROPPED_ERRORS = (httpx.ReadError, httpx.RemoteProtocolError)

# An error response's body can repeat the query and documents, so error
# messages carry only its first characters.
_MAX_ERROR_BODY_CHARACTERS = 500


class _RerankResult(BaseModel):
    """One result of a rerank response."""

    model_config = ConfigDict(strict=True, hide_input_in_errors=True)

    index: int
    relevance_score: float = Field(allow_inf_nan=False)


class _RerankResponse(BaseModel):
    """The fields of a rerank response that the reranker reads."""

    model_config = ConfigDict(strict=True, hide_input_in_errors=True)

    results: list[_RerankResult]


class CohereRerankerParams(BaseModel):
    """Configuration parameters for CohereReranker."""

    client: InstanceOf[httpx.AsyncClient] = Field(
        ...,
        description=(
            "HTTP client that sends the rerank requests. The caller closes it."
        ),
    )
    url: str = Field(
        ...,
        description="URL of the rerank endpoint",
    )
    api_key: SecretStr | None = Field(
        None,
        description=(
            "Key sent as a Bearer token; none is sent when it is None or empty"
        ),
    )
    request_timeout_seconds: float = Field(
        30,
        description=(
            "Seconds a rerank request may take, including any wait for a "
            "free connection of the client"
        ),
        gt=0,
    )
    max_retry_interval_seconds: float = Field(
        60,
        description="Maximal wait in seconds before a rerank request is retried",
        gt=0,
    )
    model: str = Field(
        "rerank-english-v3.0",
        description="Cohere rerank model",
    )
    additional_body_parameters: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Fields to merge into the body of every rerank request. "
            "A key that the request already has, such as query, "
            "replaces that field."
        ),
    )
    query_template: str | None = Field(
        None,
        description=(
            "Template for the query text sent to the rerank API, "
            "filled with str.format: {query} is the query."
        ),
    )
    document_template: str | None = Field(
        None,
        description=(
            "Template for the text of each document sent to the rerank API, "
            "filled with str.format: {document} is the document."
        ),
    )


class CohereReranker(Reranker):
    """Reranker using Cohere's rerank API, or another API that accepts its requests."""

    def __init__(self, params: CohereRerankerParams) -> None:
        """Initialize a CohereReranker with the provided parameters."""
        super().__init__()

        self._client = params.client
        self._url = params.url
        self._api_key = params.api_key
        self._request_timeout_seconds = params.request_timeout_seconds
        self._max_retry_interval_seconds = params.max_retry_interval_seconds
        self._model = params.model
        self._additional_body_parameters = params.additional_body_parameters
        self._query_template = params.query_template
        self._document_template = params.document_template

    async def score(self, query: str, candidates: list[str]) -> list[float]:
        """Score candidates using the rerank API."""
        if len(candidates) == 0:
            return []

        query = query.strip() or "."
        if all(not candidate.strip() for candidate in candidates):
            return [0.0] * len(candidates)

        if self._query_template is not None:
            query = self._query_template.format(query=query)
        documents = (
            [
                self._document_template.format(document=candidate)
                for candidate in candidates
            ]
            if self._document_template is not None
            else candidates
        )

        body: dict[str, JsonValue] = {
            "model": self._model,
            "query": query,
            "documents": documents,
            **self._additional_body_parameters,
        }
        try:
            response = await self._send_rerank_request(body)
        except (TimeoutError, httpx.TimeoutException) as e:
            raise self._scoring_error(
                "because the rerank request timed out: request_timeout_seconds is "
                f"{self._request_timeout_seconds:g}, including any wait for a free "
                "connection",
                e,
            ) from e
        except Exception as e:
            raise self._scoring_error(f"due to {type(e).__name__}: {e}", e) from e

        if not response.is_success:
            response_body = response.text
            if len(response_body) > _MAX_ERROR_BODY_CHARACTERS:
                response_body = response_body[:_MAX_ERROR_BODY_CHARACTERS] + "..."
            raise self._scoring_error(
                f"because the rerank API answered {response.status_code}: "
                f"{response_body}"
            )

        try:
            rerank_response = _RerankResponse.model_validate_json(response.content)
        except ValidationError as e:
            error = e.errors(include_url=False, include_input=False)[0]
            location = ".".join(str(part) for part in error["loc"]) or "the body"
            raise self._scoring_error(
                "because the rerank API's response is not valid at "
                f"{location}: {error['msg']}",
                e,
            ) from e

        return self._scores_from_response(rerank_response, documents)

    def _scores_from_response(
        self, rerank_response: _RerankResponse, documents: list[str]
    ) -> list[float]:
        """Map the results, in ranked order, back to the documents' positions."""
        scores: list[float | None] = [None] * len(documents)
        for result in rerank_response.results:
            if not 0 <= result.index < len(documents):
                raise self._scoring_error(
                    f"because the rerank API's response has index {result.index} "
                    f"for {len(documents)} documents"
                )
            if scores[result.index] is not None:
                raise self._scoring_error(
                    "because the rerank API's response has index "
                    f"{result.index} more than once"
                )
            scores[result.index] = result.relevance_score

        missing_count = sum(
            1
            for score, document in zip(scores, documents, strict=True)
            if score is None and document.strip()
        )
        if missing_count > 0:
            raise self._scoring_error(
                "because the rerank API's response has no result for "
                f"{missing_count} of the {len(documents)} documents"
            )

        # A document sent blank may have no result, and then scores 0.0.
        return [0.0 if score is None else score for score in scores]

    def _scoring_error(
        self, reason: str, cause: Exception | None = None
    ) -> ExternalServiceAPIError:
        """Log why scoring failed, and return the error to raise."""
        error_message = (
            f"Failed to score candidates with Cohere model {self._model} {reason}"
        )
        logger.error(error_message, exc_info=cause)
        return ExternalServiceAPIError(error_message)

    async def _send_rerank_request(self, body: dict[str, JsonValue]) -> httpx.Response:
        """
        Send the rerank request, and return the first response not retried.

        Reranking changes nothing on the server, so sending the request
        again is safe.
        """
        api_key = self._api_key.get_secret_value() if self._api_key is not None else ""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        retries = 0
        resent_after_connection_dropped = False
        while True:
            try:
                async with asyncio.timeout(self._request_timeout_seconds):
                    response = await self._client.post(
                        self._url, json=body, headers=headers
                    )
            except _CONNECTION_DROPPED_ERRORS as e:
                # The pool has dropped the broken connection.
                if resent_after_connection_dropped:
                    raise
                resent_after_connection_dropped = True
                self._log_retry(type(e).__name__, 0.0)
                continue
            except httpx.ConnectError as e:
                if retries == _MAX_RETRIES:
                    raise
                wait_seconds = min(
                    _backoff_seconds(retries), self._max_retry_interval_seconds
                )
                reason = type(e).__name__
            else:
                if not _is_retried_status(response.status_code) or (
                    retries == _MAX_RETRIES
                ):
                    return response
                wait_seconds = min(
                    _retry_wait_seconds(response.headers, retries),
                    self._max_retry_interval_seconds,
                )
                reason = f"status {response.status_code}"

            self._log_retry(reason, wait_seconds)
            await asyncio.sleep(wait_seconds)
            retries += 1

    def _log_retry(self, reason: str, wait_seconds: float) -> None:
        logger.info(
            "Retrying rerank with Cohere model %s in %.2f seconds after %s",
            self._model,
            wait_seconds,
            reason,
        )


def _is_retried_status(status_code: int) -> bool:
    return status_code in _RETRIED_STATUS_CODES or status_code >= 500


def _retry_wait_seconds(headers: httpx.Headers, retries: int) -> float:
    """
    Return the seconds to wait before retrying a response.

    It is what the retry-after-ms or Retry-After header asks for, else the
    time until X-RateLimit-Reset plus up to 20% jitter, else the backoff.
    """
    retry_after_seconds = _retry_after_seconds(headers)
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return retry_after_seconds
    rate_limit_reset_seconds = _rate_limit_reset_seconds(headers)
    if rate_limit_reset_seconds is not None:
        return rate_limit_reset_seconds * random.uniform(1.0, 1.2)
    return _backoff_seconds(retries)


def _backoff_seconds(retries: int) -> float:
    """Return the exponential backoff before a retry, with ±10% jitter."""
    return _FIRST_RETRY_INTERVAL_SECONDS * 2**retries * random.uniform(0.9, 1.1)


def _retry_after_seconds(headers: httpx.Headers) -> float | None:
    """
    Return the seconds that the retry-after-ms or Retry-After header asks for.

    retry-after-ms counts if it is a positive number of milliseconds.
    Retry-After is whole seconds or an HTTP date, and a date already past is
    0. None if neither header is valid.
    """
    retry_after_milliseconds = headers.get("retry-after-ms")
    if retry_after_milliseconds is not None:
        try:
            milliseconds = float(retry_after_milliseconds)
        except ValueError:
            milliseconds = math.nan
        if 0 < milliseconds < math.inf:
            return milliseconds / 1000

    retry_after = headers.get("retry-after")
    if retry_after is None:
        return None
    if re.fullmatch(r"\s*[0-9]+\s*", retry_after, re.ASCII):
        return float(retry_after)
    try:
        retry_time = parsedate_to_datetime(retry_after)
    except (ValueError, OverflowError):
        return None
    if retry_time.tzinfo is None:
        retry_time = retry_time.replace(tzinfo=UTC)
    return max(retry_time.timestamp() - time.time(), 0.0)


def _rate_limit_reset_seconds(headers: httpx.Headers) -> float | None:
    """Return the seconds until the X-RateLimit-Reset Unix time, if it's later."""
    rate_limit_reset = headers.get("x-ratelimit-reset")
    if rate_limit_reset is None:
        return None
    try:
        seconds = int(rate_limit_reset) - time.time()
    except (ValueError, OverflowError):
        return None
    return seconds if seconds > 0 else None
