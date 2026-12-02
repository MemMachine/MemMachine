"""Inference configuration for the Amazon Bedrock Converse API.

Kept apart from the Bedrock language model so the configuration can load
without the optional `bedrock` extra installed.
"""

from pydantic import BaseModel, Field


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
