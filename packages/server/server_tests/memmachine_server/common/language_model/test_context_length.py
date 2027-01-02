"""Unit tests for context-length error classification helpers."""

import httpx
import openai
import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from memmachine_server.common.data_types import (
    ContextLengthExceededError,
    ExternalServiceAPIError,
)
from memmachine_server.common.language_model.context_length import (
    is_context_length_exceeded_error,
)


class _RequiredCommand(BaseModel):
    command: str
    value: str


def test_non_api_validation_error_with_context_window_phrase_is_false():
    with pytest.raises(ValidationError) as exc_info:
        TypeAdapter(_RequiredCommand).validate_python(
            {"value": "User asked about context window size"}
        )

    assert "context window" in str(exc_info.value).lower()
    assert not is_context_length_exceeded_error(exc_info.value)


def test_non_api_retry_wrapper_around_validation_error_is_false():
    instructor_exceptions = pytest.importorskip("instructor.core.exceptions")
    with pytest.raises(ValidationError) as exc_info:
        TypeAdapter(_RequiredCommand).validate_python(
            {"value": "User asked about context window size"}
        )

    retry_err = instructor_exceptions.InstructorRetryException(
        messages=[],
        n_attempts=1,
        total_usage=None,
    )
    retry_err.__cause__ = exc_info.value

    assert not is_context_length_exceeded_error(retry_err)


def test_context_length_exceeded_error_returns_true():
    assert is_context_length_exceeded_error(ContextLengthExceededError("too long"))


def test_context_window_exceeded_type_precedes_non_context_provider_code():
    class ContextWindowExceededError(openai.OpenAIError):
        status_code = 500

    api_err = ExternalServiceAPIError("provider failed")
    api_err.__cause__ = ContextWindowExceededError("prompt overflow")

    assert is_context_length_exceeded_error(api_err)


def test_openai_non_status_error_with_context_phrase_is_false():
    conn_err = openai.APIConnectionError(
        message="Connection dropped while reporting context length",
        request=httpx.Request("POST", "http://localhost:8000/v1/chat/completions"),
    )
    api_err = ExternalServiceAPIError("request failed")
    api_err.__cause__ = conn_err

    assert not is_context_length_exceeded_error(api_err)


def test_boolean_status_code_is_not_treated_as_non_context_http_status():
    class _BoolStatusError(Exception):
        status_code = False

    api_err = ExternalServiceAPIError("context_length_exceeded")
    api_err.__cause__ = _BoolStatusError("context length exceeded")

    assert is_context_length_exceeded_error(api_err)


def test_non_context_http_status_code_returns_false():
    class _ServerError(Exception):
        status_code = 503

    api_err = ExternalServiceAPIError("context_length_exceeded")
    api_err.__cause__ = _ServerError("context length exceeded")

    assert not is_context_length_exceeded_error(api_err)


def test_empty_external_service_api_error_is_false():
    assert not is_context_length_exceeded_error(ExternalServiceAPIError(""))
