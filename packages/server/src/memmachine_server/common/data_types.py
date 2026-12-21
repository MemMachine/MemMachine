"""Common data types for MemMachine."""

from collections.abc import Iterable
from datetime import datetime
from enum import Enum
from typing import Final

PropertyValue = bool | int | float | str | datetime
"""Type for stored property values."""

# Also sets SQL catalog column widths; changing it alters declared DDL and
# causes exact table validation to refuse existing prepared SQLite databases.
PROPERTY_TYPE_NAME_MAX_LENGTH: Final[int] = 16
"""Maximum length of a property type name (ASCII characters, equal to UTF-8 bytes)."""

PROPERTY_TYPE_TO_PROPERTY_TYPE_NAME: Final[dict[type[PropertyValue], str]] = {
    bool: "bool",
    int: "int",
    float: "float",
    str: "str",
    datetime: "datetime",
}

PROPERTY_TYPE_NAME_TO_PROPERTY_TYPE: Final[dict[str, type[PropertyValue]]] = {
    v: k for k, v in PROPERTY_TYPE_TO_PROPERTY_TYPE_NAME.items()
}

PropertyType = type[PropertyValue]
"""The type of a property value: one of the scalar set."""

FilterValue = bool | int | float | str | datetime | list[int] | list[str]
"""Type for filter expression values (includes list types for IN clauses)."""

OrderedValue = int | float | datetime
"""Type for values that can be ordered/sorted."""


# Also sets SQL catalog column widths; changing it alters declared DDL and
# causes exact table validation to refuse existing prepared SQLite databases.
SIMILARITY_METRIC_NAME_MAX_LENGTH: Final[int] = 16
"""Maximum length of a similarity metric name (ASCII characters, equal to UTF-8 bytes)."""


class SimilarityMetric(Enum):
    """Similarity metrics supported by embedding operations."""

    COSINE = "cosine"
    DOT = "dot"
    EUCLIDEAN = "euclidean"
    MANHATTAN = "manhattan"

    @property
    def higher_is_better(self) -> bool:
        """Whether a higher score indicates a better match."""
        return self in (SimilarityMetric.COSINE, SimilarityMetric.DOT)


def _validate_ascii_max_length(
    names: Iterable[str], *, max_length: int, label: str
) -> None:
    for name in names:
        if not name.isascii() or len(name) > max_length:
            raise ValueError(
                f"{label} {name!r} must be ASCII and at most {max_length} characters."
            )


_validate_ascii_max_length(
    PROPERTY_TYPE_TO_PROPERTY_TYPE_NAME.values(),
    max_length=PROPERTY_TYPE_NAME_MAX_LENGTH,
    label="Property type name",
)
_validate_ascii_max_length(
    (metric.value for metric in SimilarityMetric),
    max_length=SIMILARITY_METRIC_NAME_MAX_LENGTH,
    label="Similarity metric name",
)


class ExternalServiceAPIError(Exception):
    """Raised when an API error occurs for an external service."""
