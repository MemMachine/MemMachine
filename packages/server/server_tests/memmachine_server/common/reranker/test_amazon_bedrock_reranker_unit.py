"""Unit tests for AmazonBedrockReranker error preservation."""

from unittest.mock import MagicMock

import pytest

from memmachine_server.common.data_types import ExternalServiceAPIError
from memmachine_server.common.reranker.amazon_bedrock_reranker import (
    AmazonBedrockReranker,
    AmazonBedrockRerankerParams,
)


@pytest.mark.asyncio
async def test_score_preserves_throttling_exception_in_error_message():
    botocore_exceptions = pytest.importorskip("botocore.exceptions")
    client = MagicMock()
    client.rerank.side_effect = botocore_exceptions.ClientError(
        {
            "Error": {
                "Code": "ThrottlingException",
                "Message": "Too many requests",
            }
        },
        "Rerank",
    )
    reranker = AmazonBedrockReranker(
        AmazonBedrockRerankerParams(
            client=client,
            region="us-east-1",
            model_id="amazon.rerank-v1:0",
        )
    )

    with pytest.raises(ExternalServiceAPIError, match="ThrottlingException"):
        await reranker.score("query", ["candidate 1"])


@pytest.mark.asyncio
async def test_score_preserves_throttling_exception_on_paginated_batch():
    botocore_exceptions = pytest.importorskip("botocore.exceptions")
    client = MagicMock()
    client.rerank.side_effect = [
        {
            "results": [{"index": 0, "relevanceScore": 0.9}],
            "nextToken": "page-2",
        },
        botocore_exceptions.ClientError(
            {
                "Error": {
                    "Code": "ThrottlingException",
                    "Message": "Too many requests",
                }
            },
            "Rerank",
        ),
    ]
    reranker = AmazonBedrockReranker(
        AmazonBedrockRerankerParams(
            client=client,
            region="us-east-1",
            model_id="amazon.rerank-v1:0",
        )
    )

    with pytest.raises(ExternalServiceAPIError, match="ThrottlingException"):
        await reranker.score("query", ["candidate 1", "candidate 2"])
