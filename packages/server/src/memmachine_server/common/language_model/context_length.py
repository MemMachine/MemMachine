"""Helpers for classifying context-length errors across language model providers."""

from collections.abc import Iterator
from typing import Final

import openai

from memmachine_server.common.data_types import (
    ContextLengthExceededError,
    ExternalServiceAPIError,
)

_CONTEXT_LENGTH_ERROR_PHRASES: Final[tuple[str, ...]] = (
    "context_length_exceeded",
    "context length",
    "context window",
    "context size",
    "prompt is too long",
    "input is too long",
    "maximum input length",
    "too many input tokens",
    "exceeds the maximum number of tokens",
)

_CONTEXT_LENGTH_HTTP_STATUS_CODES: Final[frozenset[int]] = frozenset({400, 413, 422})


def _iter_exception_chain(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _has_context_length_message(message: str) -> bool:
    lowered = message.lower()
    return any(phrase in lowered for phrase in _CONTEXT_LENGTH_ERROR_PHRASES)


def _has_context_length_code(error: BaseException) -> bool:
    code = getattr(error, "code", None)
    return isinstance(code, str) and code.lower() == "context_length_exceeded"


def _is_openai_context_length_candidate(error: openai.OpenAIError) -> bool:
    if isinstance(error, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return True
    return (
        isinstance(error, openai.APIStatusError)
        and error.status_code in _CONTEXT_LENGTH_HTTP_STATUS_CODES
    )


def _bedrock_error_fields(error: BaseException) -> tuple[str, str] | None:
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return None
    error_info = response.get("Error")
    if not isinstance(error_info, dict):
        return None
    error_code = error_info.get("Code")
    if not isinstance(error_code, str):
        return None
    error_message = error_info.get("Message")
    return error_code, error_message if isinstance(error_message, str) else ""


def _is_context_window_exceeded_type(error: BaseException) -> bool:
    return any(
        cls.__name__ == "ContextWindowExceededError" for cls in type(error).__mro__
    )


def _has_non_context_provider_code(error: BaseException) -> bool:
    if isinstance(error, openai.OpenAIError):
        return not _is_openai_context_length_candidate(error)
    status_code = getattr(error, "status_code", None)
    if (
        isinstance(status_code, int)
        and not isinstance(status_code, bool)
        and status_code not in _CONTEXT_LENGTH_HTTP_STATUS_CODES
    ):
        return True
    fields = _bedrock_error_fields(error)
    return fields is not None and fields[0] != "ValidationException"


def _is_litellm_bad_request_candidate(error: BaseException) -> bool:
    if type(error).__name__ in {"BadRequestError", "UnprocessableEntityError"}:
        return True
    status_code = getattr(error, "status_code", None)
    return (
        isinstance(status_code, int)
        and not isinstance(status_code, bool)
        and status_code in _CONTEXT_LENGTH_HTTP_STATUS_CODES
    )


def _is_openai_context_length_error(error: openai.OpenAIError) -> bool:
    if not _is_openai_context_length_candidate(error):
        return False
    return _has_context_length_code(error) or _has_context_length_message(str(error))


def _is_litellm_context_length_entry(error: BaseException) -> bool:
    if _is_context_window_exceeded_type(error):
        return True
    if isinstance(error, openai.OpenAIError):
        return _is_openai_context_length_error(error)
    return _is_litellm_bad_request_candidate(error) and (
        _has_context_length_code(error) or _has_context_length_message(str(error))
    )


def openai_api_error(
    message: str, error: openai.OpenAIError
) -> ExternalServiceAPIError:
    """Wrap an OpenAI SDK error as ContextLengthExceededError when applicable."""
    if _is_openai_context_length_error(error):
        return ContextLengthExceededError(message)
    return ExternalServiceAPIError(message)


def litellm_api_error(message: str, error: BaseException) -> ExternalServiceAPIError:
    """Wrap a LiteLLM error as ContextLengthExceededError when applicable."""
    chain = list(_iter_exception_chain(error))
    if any(_is_context_window_exceeded_type(current) for current in chain):
        return ContextLengthExceededError(message)
    if any(_has_non_context_provider_code(current) for current in chain):
        return ExternalServiceAPIError(message)
    if any(_is_litellm_context_length_entry(current) for current in chain):
        return ContextLengthExceededError(message)
    return ExternalServiceAPIError(message)


def is_bedrock_context_length_error(error: BaseException) -> bool:
    """Return True when an Amazon Bedrock exception chain is a context-length error."""
    for current in _iter_exception_chain(error):
        fields = _bedrock_error_fields(current)
        if fields is None:
            continue
        error_code, error_message = fields
        if error_code == "ValidationException" and _has_context_length_message(
            error_message
        ):
            return True
    return False


def _matches_context_length_fallback(chain: list[BaseException]) -> bool:
    if any(_is_context_window_exceeded_type(current) for current in chain):
        return True
    if any(_has_non_context_provider_code(current) for current in chain):
        return False
    return any(
        _has_context_length_code(current) or _has_context_length_message(str(current))
        for current in chain
    )


def is_context_length_exceeded_error(error: BaseException) -> bool:
    """Return True when an exception chain represents a context-length error."""
    chain = list(_iter_exception_chain(error))
    if any(isinstance(current, ContextLengthExceededError) for current in chain):
        return True
    if not any(isinstance(current, ExternalServiceAPIError) for current in chain):
        return False
    return _matches_context_length_fallback(chain)
