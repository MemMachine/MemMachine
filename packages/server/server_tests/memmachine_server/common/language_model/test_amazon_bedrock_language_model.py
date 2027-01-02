"""Unit tests for AmazonBedrockLanguageModel error handling."""

from unittest.mock import AsyncMock, patch

import pytest
from pydantic import BaseModel

from memmachine_server.common.data_types import (
    ContextLengthExceededError,
    ExternalServiceAPIError,
)
from memmachine_server.common.language_model.amazon_bedrock_language_model import (
    AmazonBedrockLanguageModel,
    AmazonBedrockLanguageModelParams,
)


class _ParsedOutput(BaseModel):
    answer: str


def _make_bedrock_client():
    boto3 = pytest.importorskip("boto3")
    return boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def _make_client_error(code: str, message: str):
    botocore_exceptions = pytest.importorskip("botocore.exceptions")
    return botocore_exceptions.ClientError(
        {"Error": {"Code": code, "Message": message}},
        "Converse",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Input is too long for requested model.",
        "The model returned the following errors: prompt is too long: 210000 tokens > 200000 maximum",
    ],
)
async def test_generate_parsed_response_raises_context_length_exceeded(message: str):
    pytest.importorskip("instructor")
    client = _make_bedrock_client()
    model = AmazonBedrockLanguageModel(
        AmazonBedrockLanguageModelParams(
            client=client,
            model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        )
    )

    with (
        patch.object(
            client,
            "converse",
            side_effect=_make_client_error("ValidationException", message),
        ),
        pytest.raises(ContextLengthExceededError),
    ):
        await model.generate_parsed_response(_ParsedOutput, user_prompt="too long")


@pytest.mark.asyncio
async def test_generate_parsed_response_does_not_classify_non_context_validation_error():
    pytest.importorskip("instructor")
    from instructor.core.exceptions import InstructorRetryException

    client = _make_bedrock_client()
    model = AmazonBedrockLanguageModel(
        AmazonBedrockLanguageModelParams(
            client=client,
            model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        )
    )

    with (
        patch.object(
            client,
            "converse",
            side_effect=_make_client_error(
                "ValidationException", "Malformed input request"
            ),
        ),
        pytest.raises(InstructorRetryException) as exc_info,
    ):
        await model.generate_parsed_response(_ParsedOutput, user_prompt="bad")
    assert not isinstance(exc_info.value, ContextLengthExceededError)


@pytest.mark.asyncio
async def test_generate_response_raises_context_length_exceeded_without_retrying():
    client = _make_bedrock_client()
    model = AmazonBedrockLanguageModel(
        AmazonBedrockLanguageModelParams(
            client=client,
            model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        )
    )

    with (
        patch.object(
            client,
            "converse",
            side_effect=_make_client_error(
                "ValidationException", "Input is too long for requested model."
            ),
        ) as converse_mock,
        patch("asyncio.sleep", new_callable=AsyncMock) as sleep_mock,
        pytest.raises(ContextLengthExceededError, match="Input is too long"),
    ):
        await model.generate_response(user_prompt="too long", max_attempts=3)

    assert converse_mock.call_count == 1
    sleep_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "message", "expected_match"),
    [
        (
            "ThrottlingException",
            "Too many tokens, please wait before trying again.",
            "ThrottlingException",
        ),
        ("ValidationException", "", "ValidationException"),
        (
            "ValidationException",
            "Malformed input request",
            "Malformed input request",
        ),
    ],
)
async def test_generate_response_preserves_provider_message_without_misclassifying(
    code: str,
    message: str,
    expected_match: str,
):
    client = _make_bedrock_client()
    model = AmazonBedrockLanguageModel(
        AmazonBedrockLanguageModelParams(
            client=client,
            model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        )
    )

    with (
        patch.object(
            client,
            "converse",
            side_effect=_make_client_error(code, message),
        ),
        pytest.raises(ExternalServiceAPIError, match=expected_match) as exc_info,
    ):
        await model.generate_response(user_prompt="hi", max_attempts=1)
    assert not isinstance(exc_info.value, ContextLengthExceededError)
