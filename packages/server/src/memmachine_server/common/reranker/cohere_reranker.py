"""Cohere reranker implementation."""

import logging

import cohere
import httpx
from pydantic import BaseModel, Field, InstanceOf, JsonValue

from memmachine_server.common.data_types import ExternalServiceAPIError

from .reranker import Reranker

logger = logging.getLogger(__name__)

# The errors a request gets when its connection breaks before the whole
# response is read, as when the rerank API closes an idle pooled connection
# just as a request is sent on it: httpx raises ReadError if the API resets
# the connection, and RemoteProtocolError if it closes it cleanly. httpx also
# raises RemoteProtocolError for a response it can't parse, so that request
# is sent again too.
_CONNECTION_DROPPED_ERRORS = (httpx.ReadError, httpx.RemoteProtocolError)


class CohereRerankerParams(BaseModel):
    """Configuration parameters for CohereReranker."""

    client: InstanceOf[cohere.AsyncClientV2] = Field(
        ...,
        description="AsyncClientV2 to use for making API calls.",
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
    """Reranker using Cohere's rerank API."""

    def __init__(self, params: CohereRerankerParams) -> None:
        """Initialize a CohereReranker with the provided parameters."""
        super().__init__()

        self._client = params.client
        self._model = params.model
        self._additional_body_parameters = params.additional_body_parameters
        self._query_template = params.query_template
        self._document_template = params.document_template

    async def score(self, query: str, candidates: list[str]) -> list[float]:
        """Score candidates using Cohere's rerank API."""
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

        try:
            try:
                response = await self._send_rerank_request(query, documents)
            except _CONNECTION_DROPPED_ERRORS as e:
                # Reranking changes nothing on the server, so sending the
                # request again is safe, and the pool has dropped the broken
                # connection.
                logger.info(
                    "Retrying rerank with Cohere model %s once after %s",
                    self._model,
                    type(e).__name__,
                )
                response = await self._send_rerank_request(query, documents)
        except Exception as e:
            error_message = (
                f"Failed to score candidates with Cohere model {self._model} "
                f"due to {type(e).__name__}: {e}"
            )
            logger.exception(error_message)
            raise ExternalServiceAPIError(error_message) from e

        # Cohere returns ranked order — map scores back to original positions
        scores = [0.0] * len(candidates)
        for result in response.results:
            scores[result.index] = float(result.relevance_score)

        return scores

    async def _send_rerank_request(
        self, query: str, documents: list[str]
    ) -> cohere.V2RerankResponse:
        """Call the rerank API once for the query and documents as given."""
        return await self._client.rerank(
            model=self._model,
            query=query,
            documents=documents,
            request_options=(
                {"additional_body_parameters": self._additional_body_parameters}
                if self._additional_body_parameters
                else None
            ),
        )
