"""Common helpers for working with Neo4j values."""

from __future__ import annotations

import datetime as _dt

from neo4j.time import DateTime as _Neo4jDateTime

from memmachine_server.common.data_types import FilterValue, PropertyValue
from memmachine_server.common.utils import ensure_tz_aware


def value_from_neo4j(value: PropertyValue | None) -> PropertyValue | None:
    """Convert Neo4j driver values into native Python equivalents."""
    if isinstance(value, _Neo4jDateTime):
        return value.to_native()
    return value


def coerce_datetime_to_timestamp(
    value: FilterValue,
) -> FilterValue:
    """Convert filter values into epoch timestamps when appropriate."""
    # Both branches yield the instant's epoch, never a naive value read
    # in the server's local zone: filter nodes deliver UTC-aware
    # datetimes (FilterExpr normalizes at construction; naive means
    # UTC), and ISO strings become instants here under the same rule.
    if isinstance(value, _dt.datetime):
        return value.timestamp()
    if isinstance(value, str):
        try:
            parsed = _dt.datetime.fromisoformat(value)
        except ValueError:
            return value
        return ensure_tz_aware(parsed).astimezone(_dt.UTC).timestamp()
    return value


__all__ = [
    "coerce_datetime_to_timestamp",
    "value_from_neo4j",
]
