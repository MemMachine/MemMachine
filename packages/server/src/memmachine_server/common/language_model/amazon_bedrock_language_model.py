"""Amazon Bedrock-based language model implementation."""

import asyncio
import logging
import re
from collections.abc import Callable
from typing import Any, TypeVar
from uuid import uuid4

import json_repair
from pydantic import BaseModel, Field, InstanceOf, TypeAdapter

from memmachine_server.common.data_types import (
    ContextLengthExceededError,
    ExternalServiceAPIError,
)
from memmachine_server.common.metrics_factory import MetricsFactory, OperationTracker
from memmachine_server.common.optional_dependencies import requires_extra

from .context_length import is_bedrock_context_length_error
from .language_model import LanguageModel

T = TypeVar("T")

logger = logging.getLogger(__name__)


class AmazonBedrockConverseInferenceConfig(BaseModel):
    """
    Inference configuration for Amazon Bedrock Converse API.

    Attributes:
        max_tokens (int | None):
            The maximum number of tokens to allow in the generated response.
            If None, uses the maximum allowed value
            for the model that you are using
            (default: None).
        stop_sequences (list[str] | None):
            A list of stop sequences that will stop response generation
            (default: None).
        temperature (float | None):
            What sampling temperature to use, between 0 and 1.
            The default value is the default value
            for the model that you are using, applied when None
            (default: None).
        top_p (float | None):
            The percentage of probability mass to consider for the next token
            (default: None).

    """

    max_tokens: int | None = Field(
        None,
        description=(
            "The maximum number of tokens to allow in the generated response. "
            "If None, uses the maximum allowed value "
            "for the model that you are using"
        ),
        gt=0,
    )
    stop_sequences: list[str] | None = Field(
        None,
        description="A list of stop sequences that will stop response generation",
    )
    temperature: float | None = Field(
        None,
        description=(
            "What sampling temperature to use, between 0 and 1. "
            "The default value is the default value "
            "for the model that you are using, applied when None"
        ),
        ge=0.0,
        le=1.0,
    )
    top_p: float | None = Field(
        None,
        description=(
            "The percentage of probability mass to consider for the next token"
        ),
        ge=0.0,
        le=1.0,
    )


class AmazonBedrockLanguageModelParams(BaseModel):
    """
    Parameters for AmazonBedrockLanguageModel.

    Attributes:
        client (Any):
            Boto3 Bedrock Runtime client
            to use for making API calls.
        model_id (str):
            ID of the Bedrock model to use for generation
            (e.g. 'openai.gpt-oss-20b-1:0').
        inference_config (AmazonBedrockConverseInferenceConfig | None):
            Inference configuration for the Bedrock Converse API
            (default: None).
        additional_model_request_fields (dict[str, Any] | None):
            Keys are request fields for the model
            and values are values for those fields
            (default: None).
        max_retry_interval_seconds (int):
            Maximal retry interval in seconds when retrying API calls
            (default: 120).
        metrics_factory (MetricsFactory | None):
            An instance of MetricsFactory
            for collecting usage metrics
            (default: None).
    """

    client: Any = Field(
        ...,
        description=(
            "Boto3 Agents for Amazon Bedrock Runtime client to use for making API calls"
        ),
    )

    model_id: str = Field(
        ...,
        description=(
            "ID of the Bedrock model to use for generation "
            "(e.g. 'openai.gpt-oss-20b-1:0')."
        ),
    )
    inference_config: AmazonBedrockConverseInferenceConfig | None = Field(
        None,
        description=(
            "Inference configuration for the Bedrock Converse API (default: None)."
        ),
    )
    additional_model_request_fields: dict[str, Any] | None = Field(
        None,
        description=(
            "Keys are request fields for the model "
            "and values are values for those fields "
            "(default: None)."
        ),
    )
    max_retry_interval_seconds: int = Field(
        120,
        description=(
            "Maximal retry interval in seconds when retrying API calls (default: 120)."
        ),
        gt=0,
    )
    metrics_factory: InstanceOf[MetricsFactory] | None = Field(
        None,
        description=(
            "An instance of MetricsFactory "
            "for collecting usage metrics "
            "(default: None)."
        ),
    )


class AmazonBedrockLanguageModel(LanguageModel):
    """Language model that uses Amazon Bedrock models to generate responses."""

    def __init__(self, params: AmazonBedrockLanguageModelParams) -> None:
        """
        Initialize with Bedrock client parameters.

        See https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html.

        Args:
            params (AmazonBedrockLanguageModelParams): Parameters for the language model.

        """
        super().__init__()

        self._client = params.client

        self._model_id = params.model_id

        self._inference_config = (
            {
                key: value
                for key, value in {
                    "maxTokens": params.inference_config.max_tokens,
                    "stopSequences": params.inference_config.stop_sequences,
                    "temperature": params.inference_config.temperature,
                    "topP": params.inference_config.top_p,
                }.items()
                if value is not None
            }
            if params.inference_config is not None
            else None
        )

        self._additional_model_request_fields = params.additional_model_request_fields
        self._max_retry_interval_seconds = params.max_retry_interval_seconds

        metrics_factory = params.metrics_factory

        self._tracker = OperationTracker(
            metrics_factory, prefix="language_model_amazon_bedrock"
        )

        self._should_collect_metrics = False
        if metrics_factory is not None:
            self._should_collect_metrics = True

            self._input_tokens_usage_counter = metrics_factory.get_counter(
                "language_model_amazon_bedrock_usage_input_tokens",
                "Number of input tokens used for Amazon Bedrock language model",
            )
            self._output_tokens_usage_counter = metrics_factory.get_counter(
                "language_model_amazon_bedrock_usage_output_tokens",
                "Number of output tokens used for Amazon Bedrock language model",
            )
            self._total_tokens_usage_counter = metrics_factory.get_counter(
                "language_model_amazon_bedrock_usage_total_tokens",
                "Number of tokens used for Amazon Bedrock language model",
            )
            self._cache_read_input_tokens_usage_counter = metrics_factory.get_counter(
                "language_model_amazon_bedrock_usage_cache_read_input_tokens",
                "Number of cache read input tokens used for Amazon Bedrock language model",
            )
            self._cache_write_input_tokens_usage_counter = metrics_factory.get_counter(
                "language_model_amazon_bedrock_usage_cache_write_input_tokens",
                "Number of cache write input tokens used for Amazon Bedrock language model",
            )

    async def generate_parsed_response(
        self,
        output_format: type[T],
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        max_attempts: int = 1,
    ) -> T:
        """Generate a structured response parsed into the given Pydantic model."""
        with requires_extra("bedrock", "Amazon Bedrock language model"):
            import instructor
            from instructor.core.exceptions import InstructorRetryException

        async with self._tracker("generate_parsed_response"):
            from_bedrock: Callable[..., Any] | None = getattr(
                instructor, "from_bedrock", None
            )
            if from_bedrock is None:
                msg = "instructor.from_bedrock is not available"
                logger.error(msg)
                raise AttributeError(msg)

            client = from_bedrock(self._client, async_client=True)

            if max_attempts <= 0:
                raise ValueError("max_attempts must be a positive integer")

            converse_kwargs: dict[str, Any] = {
                "modelId": self._model_id,
                "system": [{"text": system_prompt or "."}],
                "messages": [
                    {"role": "user", "content": [{"text": user_prompt or "."}]}
                ],
                "response_model": output_format,
                "max_retries": max_attempts,
            }

            if self._inference_config is not None:
                converse_kwargs["inferenceConfig"] = self._inference_config

            if self._additional_model_request_fields is not None:
                converse_kwargs["additionalModelRequestFields"] = (
                    self._additional_model_request_fields
                )

            try:
                (
                    response,
                    raw_response,
                ) = await client.chat.completions.create_with_completion(
                    **converse_kwargs
                )
            except Exception as exc:
                parsed = self._recover_parsed_response_error(
                    exc=exc,
                    output_format=output_format,
                    retry_exception_type=InstructorRetryException,
                )
                if parsed is not None:
                    return parsed
                raise

            self._collect_usage_metrics(raw_response)

            parsed_response = self._try_parse_bedrock_completion(
                completion=response,
                output_format=output_format,
            )
            return parsed_response if parsed_response is not None else response

    async def generate_response(
        self,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, str] | None = None,
        max_attempts: int = 1,
    ) -> tuple[str, Any]:
        output, function_calls_arguments, _, _ = await self._generate_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=tools,
            tool_choice=tool_choice,
            max_attempts=max_attempts,
        )
        return output, function_calls_arguments

    async def generate_response_with_token_usage(
        self,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, str] | None = None,
        max_attempts: int = 1,
    ) -> tuple[str, Any, int, int]:
        return await self._generate_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=tools,
            tool_choice=tool_choice,
            max_attempts=max_attempts,
        )

    async def _generate_response(  # noqa: C901
        self,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, str] | None = None,
        max_attempts: int = 1,
    ) -> tuple[str, list[dict[str, Any]], int, int]:
        """Generate a raw text response (and optional tool call) from Bedrock."""
        async with self._tracker("generate_response"):
            if max_attempts <= 0:
                raise ValueError("max_attempts must be a positive integer")

            converse_kwargs: dict[str, Any] = {
                "modelId": self._model_id,
                "system": [{"text": system_prompt or "."}],
                "messages": [
                    {"role": "user", "content": [{"text": user_prompt or "."}]}
                ],
            }

            if self._inference_config is not None:
                converse_kwargs["inferenceConfig"] = self._inference_config

            if self._additional_model_request_fields is not None:
                converse_kwargs["additionalModelRequestFields"] = (
                    self._additional_model_request_fields
                )

            if tools is not None and len(tools) > 0:
                tool_config: dict[str, Any] = {
                    "tools": AmazonBedrockLanguageModel._format_tools(tools),
                }
                if tool_choice is not None:
                    tool_config["toolChoice"] = (
                        AmazonBedrockLanguageModel._format_tool_choice(tool_choice)
                    )
                converse_kwargs["toolConfig"] = tool_config

            generate_response_call_uuid = uuid4()

            sleep_seconds = 1
            for attempt in range(1, max_attempts + 1):
                logger.debug(
                    "[call uuid: %s] Attempting to generate response using %s Amazon Bedrock model: "
                    "on attempt %d with max attempts %d",
                    generate_response_call_uuid,
                    self._model_id,
                    attempt,
                    max_attempts,
                )

                try:
                    response = await asyncio.to_thread(
                        self._client.converse,
                        **converse_kwargs,
                    )
                    break
                except Exception as e:
                    self._raise_if_context_length_error(
                        e,
                        call_uuid=generate_response_call_uuid,
                        attempt=attempt,
                    )

                    # Exception may be retried.
                    if attempt >= max_attempts:
                        error_message = (
                            f"[call uuid: {generate_response_call_uuid}] "
                            "Giving up generating response "
                            f"after failed attempt {attempt} "
                            f"due to assumed retryable {type(e).__name__}: "
                            f"max attempts {max_attempts} reached: {e}"
                        )
                        logger.exception(error_message)
                        raise ExternalServiceAPIError(error_message) from e

                    logger.info(
                        "[call uuid: %s] "
                        "Retrying generating response in %d seconds "
                        "after failed attempt %d due to assumed retryable %s...",
                        generate_response_call_uuid,
                        sleep_seconds,
                        attempt,
                        type(e).__name__,
                    )
                    await asyncio.sleep(sleep_seconds)
                    sleep_seconds *= 2
                    sleep_seconds = min(sleep_seconds, self._max_retry_interval_seconds)
                    continue

            self._collect_usage_metrics(response)

            text_block_strings = []
            function_calls_arguments = []

            content_blocks = response["output"]["message"]["content"]
            for content_block in content_blocks:
                if "text" in content_block:
                    text_block = content_block["text"]
                    text_block_strings.append(text_block)

                elif "toolUse" in content_block:
                    tool_use_block = content_block["toolUse"]
                    function_calls_arguments.append(
                        {
                            "call_id": tool_use_block["toolUseId"],
                            "function": {
                                "name": tool_use_block["name"],
                                "arguments": tool_use_block["input"],
                            },
                        },
                    )
                else:
                    logger.info(
                        "[call uuid: %s] "
                        "Ignoring unsupported content block type in response: "
                        "Received block with keys %s",
                        generate_response_call_uuid,
                        list(content_block.keys()),
                    )

            # This approach is similar to how OpenAI handles multiple text blocks.
            output_text = "\n".join(text_block_strings)
            usage = response.get("usage", {})
            input_tokens = (
                int(usage.get("inputTokens", 0)) if isinstance(usage, dict) else 0
            )
            output_tokens = (
                int(usage.get("outputTokens", 0)) if isinstance(usage, dict) else 0
            )

            return (
                output_text,
                function_calls_arguments,
                input_tokens,
                output_tokens,
            )

    @classmethod
    def _recover_parsed_response_error(
        cls,
        exc: Exception,
        output_format: type[T],
        retry_exception_type: type[Exception],
    ) -> T | None:
        if isinstance(exc, retry_exception_type):
            parsed = cls._try_parse_bedrock_completion(
                completion=getattr(exc, "last_completion", None),
                output_format=output_format,
            )
            if parsed is not None:
                return parsed
        cls._raise_if_context_length_error(exc)
        return None

    @staticmethod
    def _raise_if_context_length_error(
        exc: Exception,
        *,
        call_uuid: object | None = None,
        attempt: int | None = None,
    ) -> None:
        if not is_bedrock_context_length_error(exc):
            return
        if call_uuid is not None and attempt is not None:
            error_message = (
                f"[call uuid: {call_uuid}] "
                "Giving up generating response "
                f"after failed attempt {attempt} "
                f"due to non-retryable {type(exc).__name__}: {exc}"
            )
        else:
            error_message = (
                "Giving up generating parsed response "
                f"due to non-retryable {type(exc).__name__}: {exc}"
            )
        logger.error(error_message, exc_info=exc)
        raise ContextLengthExceededError(error_message) from exc

    @staticmethod
    def _object_output_content_blocks(
        completion: Any,  # noqa: ANN401
    ) -> list[Any]:
        output = getattr(completion, "output", None)
        if output is not None:
            message = (
                output.get("message")
                if isinstance(output, dict)
                else getattr(output, "message", None)
            )
            if message is not None:
                if isinstance(message, dict):
                    content_blocks = message.get("content", [])
                else:
                    content_blocks = getattr(message, "content", []) or []

        return content_blocks

    @staticmethod
    def _try_parse_bedrock_completion(
        completion: Any,  # noqa: ANN401
        output_format: type[T],
    ) -> T | None:
        if completion is None:
            return None

        try:
            return TypeAdapter(output_format).validate_python(completion)
        except Exception:
            pass

        content_blocks: list[Any] = []
        if isinstance(completion, dict):
            content_blocks = (
                completion.get("output", {}).get("message", {}).get("content", [])
            )
        else:
            content_blocks = AmazonBedrockLanguageModel._object_output_content_blocks(
                completion
            )

        if not content_blocks:
            return None

        text_blocks = [
            block["text"]
            for block in content_blocks
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]

        if not text_blocks:
            return None

        raw_text = "\n".join(text_blocks)
        cleaned_text = re.sub(
            pattern=r"<think>.*?</think>\s*",
            repl="",
            string=raw_text,
            flags=re.DOTALL,
        ).strip()

        json_match = re.search(r"\{.*\}", cleaned_text, re.DOTALL)
        if json_match is None:
            return None

        try:
            parsed_json = json_repair.loads(json_match.group(0))
            return TypeAdapter(output_format).validate_python(parsed_json)
        except Exception:
            return None

    def _collect_usage_metrics(self, response: dict[str, Any]) -> None:
        if not self._should_collect_metrics:
            return

        if not isinstance(response, dict):
            logger.warning(
                "Unable to collect usage metrics: response is not a dictionary: %s",
                str(response),
            )
            return

        response_usage = response.get("usage")

        if not isinstance(response_usage, dict):
            logger.warning(
                "Unable to collect usage metrics: response usage is not a dictionary: %s",
                str(response_usage),
            )
            return

        try:
            self._input_tokens_usage_counter.increment(
                value=response_usage.get("inputTokens", 0),
            )
            self._output_tokens_usage_counter.increment(
                value=response_usage.get("outputTokens", 0),
            )
            self._total_tokens_usage_counter.increment(
                value=response_usage.get("totalTokens", 0),
            )
            self._cache_read_input_tokens_usage_counter.increment(
                value=response_usage.get("cacheReadInputTokens", 0),
            )
            self._cache_write_input_tokens_usage_counter.increment(
                value=response_usage.get("cacheWriteInputTokens", 0),
            )
        except Exception:
            logger.exception("Failed to collect usage metrics")

    @staticmethod
    def _format_tools(tools: list[dict[str, Any]]) -> list[dict[str, dict[str, Any]]]:
        bedrock_tools = []
        for tool in tools:
            if "toolSpec" in tool:
                # Assume tool already in correct format.
                bedrock_tools.append(tool)
            else:
                # Convert from OpenAI format.
                bedrock_tools.append(
                    {
                        "toolSpec": {
                            "name": tool["name"],
                            "description": tool.get("description") or tool["name"],
                            "inputSchema": {"json": tool["parameters"]}
                            if "parameters" in tool
                            else {},
                        },
                    },
                )

        return bedrock_tools

    @staticmethod
    def _format_tool_choice(
        tool_choice: str | dict[str, str],
    ) -> dict[str, dict[str, str]]:
        if isinstance(tool_choice, dict):
            # Convert from OpenAI format.
            if tool_choice.get("type") == "function" and "name" in tool_choice:
                return {"tool": {"name": tool_choice["name"]}}
            raise ValueError(
                "Tool choice must be in OpenAI format "
                "with 'type' field equal to 'function' and 'name' specified",
            )

        # tool_choice should be a string here.
        match tool_choice:
            case "any" | "required":
                return {"any": {}}
            case "auto":
                return {"auto": {}}
            case _:
                return {"tool": {"name": tool_choice}}
