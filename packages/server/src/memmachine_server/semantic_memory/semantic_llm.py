"""LLM helpers for extracting and consolidating semantic features."""

import json
import logging

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    TypeAdapter,
    field_validator,
    validate_call,
)

from memmachine_server.common.language_model import LanguageModel
from memmachine_server.semantic_memory.semantic_model import (
    FeatureIdT,
    SemanticCommand,
    SemanticFeature,
)

logger = logging.getLogger(__name__)


def features_to_llm_format(
    features: list[SemanticFeature],
) -> dict[str, dict[str, str]]:
    """Serialize features for the update LLM as ``{tag: {feature_name: value}}``."""
    structured_features: dict[str, dict[str, str]] = {}

    for feature in features:
        if feature.tag not in structured_features:
            structured_features[feature.tag] = {}

        structured_features.setdefault(feature.tag, {})[feature.feature_name] = (
            feature.value
        )

    return structured_features


def features_to_consolidation_format(
    features: list[SemanticFeature],
) -> list[dict[str, str | dict[str, str | None]]]:
    """Serialize features for the consolidation LLM, preserving metadata IDs.

    Unlike ``features_to_llm_format`` (used for updates), this format
    matches the schema described in the consolidation prompt — each memory
    is a flat object with ``tag``, ``feature``, ``value``, and
    ``metadata.id`` so the LLM can reference IDs in ``keep_memories``.
    """
    return [
        {
            "tag": f.tag,
            "feature": f.feature_name,
            "value": f.value,
            "metadata": {"id": f.metadata.id},
        }
        for f in features
    ]


class _SemanticFeatureUpdateRes(BaseModel):
    """Schema used to validate parsed feature-update commands returned by the LLM."""

    commands: list[SemanticCommand] = Field(default_factory=list)


@validate_call
async def llm_feature_update(
    features: list[SemanticFeature],
    message_content: str,
    model: InstanceOf[LanguageModel],
    update_prompt: str,
) -> list[SemanticCommand]:
    """Generate feature update commands from an incoming message using the LLM."""
    user_prompt = (
        "The old feature set is provided below:\n"
        "<OLD_PROFILE>\n"
        f"{json.dumps(features_to_llm_format(features), ensure_ascii=False)}\n"
        "</OLD_PROFILE>\n"
        "\n"
        "The history is provided below:\n"
        "<HISTORY>\n"
        f"{message_content}\n"
        "</HISTORY>\n"
    )

    parsed_output = await model.generate_parsed_response(
        system_prompt=update_prompt,
        user_prompt=user_prompt,
        output_format=_SemanticFeatureUpdateRes,
    )

    if parsed_output is None:
        return []

    validated_output = TypeAdapter(_SemanticFeatureUpdateRes).validate_python(
        parsed_output,
    )
    return validated_output.commands


class LLMReducedFeature(BaseModel):
    """Minimal feature payload emitted by the consolidation prompt for reinsertion."""

    tag: str
    feature: str
    value: str

    @field_validator("tag", "feature", "value", mode="after")
    @classmethod
    def strip_null_bytes(cls, v: str) -> str:
        if "\x00" in v:
            return v.replace("\x00", "")
        return v


class SemanticConsolidateMemoryRes(BaseModel):
    """LLM response describing merged features and ids of features to retain."""

    consolidated_memories: list[LLMReducedFeature] = Field(default_factory=list)
    keep_memories: list[FeatureIdT] | None
    model_config = ConfigDict(coerce_numbers_to_str=True)


@validate_call
async def llm_consolidate_features(
    features: list[SemanticFeature],
    model: InstanceOf[LanguageModel],
    consolidate_prompt: str,
) -> SemanticConsolidateMemoryRes | None:
    """Merge overlapping features and return consolidation commands from the LLM."""
    parsed_output = await model.generate_parsed_response(
        system_prompt=consolidate_prompt,
        user_prompt=json.dumps(
            features_to_consolidation_format(features), ensure_ascii=False
        ),
        output_format=SemanticConsolidateMemoryRes,
    )

    if parsed_output is None:
        return None

    validated_output = TypeAdapter(SemanticConsolidateMemoryRes).validate_python(
        parsed_output,
    )
    return validated_output
