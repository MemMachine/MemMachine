"""
Unified SQLAlchemy filter compiler for FilterExpr trees.

Supports different field encodings via `FieldEncoding`:
- `"column"`: direct column comparison, no casting.
- `"json"`: raw JSON value, cast based on the Python value type.
- `"properties_json"`: type-tagged JSON (`{"t": …, "v": …}`) supporting PropertyValue.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from sqlalchemy import (
    Boolean,
    ColumnElement,
    DateTime,
    Integer,
    Numeric,
    String,
    TypeDecorator,
    and_,
    false,
    func,
    or_,
)
from sqlalchemy.types import TypeEngine

from memmachine_server.common.data_types import (
    PROPERTY_TYPE_TO_PROPERTY_TYPE_NAME,
    PropertyValue,
)
from memmachine_server.common.filter.filter_parser import (
    And,
    Comparison,
    FilterExpr,
    In,
    IsNull,
    Not,
    Or,
)
from memmachine_server.common.properties_json import (
    PROPERTY_TYPE_KEY,
    PROPERTY_VALUE_KEY,
)
from memmachine_server.common.utils import ensure_tz_aware

FieldEncoding = Literal["column", "json", "properties_json", "uuid"]

FieldResolver = Callable[[str], tuple[ColumnElement, FieldEncoding]]
"""
Maps a filter field name to a ``(column, kind)`` pair.

Resolvers should call ``.expression`` on ORM ``InstrumentedAttribute``
values to obtain a ``ColumnElement``.

Raises `ValueError` for unrecognised fields.
"""


_COMPARISON_OPS: dict[str, Callable[[ColumnElement, object], ColumnElement[bool]]] = {
    "=": lambda col, val: col == val,
    "!=": lambda col, val: col != val,
    ">": lambda col, val: col > val,
    "<": lambda col, val: col < val,
    ">=": lambda col, val: col >= val,
    "<=": lambda col, val: col <= val,
}


def _get_op(op: str) -> Callable[[ColumnElement, object], ColumnElement[bool]]:
    op_fn = _COMPARISON_OPS.get(op)
    if op_fn is None:
        raise ValueError(f"Unsupported operator: {op!r}")
    return op_fn


_COLUMN_LITERALS: list[
    tuple[tuple[type[TypeEngine], ...], tuple[type[PropertyValue], ...], str]
] = [
    ((DateTime,), (datetime,), "date('...')"),
    ((String,), (str,), "a quoted string"),
    ((Boolean,), (bool,), "true or false"),
    ((Integer, Numeric), (int, float), "a number"),
]
"""The value types a column of each SQL type is compared with, and how a filter writes them."""


def _validate_column_value(column: ColumnElement, value: PropertyValue) -> None:
    """Raise ValueError unless the value is of the type the column holds."""
    # A bind takes the type of its Python value, not of the column, so a
    # mismatched pair reaches the database as a comparison it cannot type
    # (PostgreSQL) or answers as text (SQLite).
    column_type = column.type
    if isinstance(column_type, TypeDecorator):
        column_type = column_type.impl_instance
    for sql_types, value_types, literal in _COLUMN_LITERALS:
        if isinstance(column_type, sql_types):
            # `bool` is an `int` at runtime and is its own type here.
            if type(value) not in value_types:
                raise ValueError(f"expected {literal}, got {type(value).__name__}")
            return
    raise ValueError("not comparable with a filter value")


def _compile_column_leaf(
    expr: IsNull | In | Comparison,
    column: ColumnElement,
) -> ColumnElement[bool]:
    if isinstance(expr, IsNull):
        return column.is_(None)
    for value in expr.values if isinstance(expr, In) else [expr.value]:
        _validate_column_value(column, value)
    if isinstance(expr, In):
        return column.in_(expr.values) if expr.values else false()
    return _get_op(expr.op)(column, expr.value)


def _compile_uuid_leaf(
    expr: IsNull | In | Comparison,
    column: ColumnElement,
) -> ColumnElement[bool]:
    if isinstance(expr, IsNull):
        return column.is_(None)
    if isinstance(expr, In):
        if not expr.values:
            return false()
        return column.in_([UUID(str(value)) for value in expr.values])
    return _get_op(expr.op)(column, UUID(str(expr.value)))


def _cast_json_value(
    column: ColumnElement,
    value: PropertyValue,
) -> ColumnElement:
    """
    Cast a raw JSON path element based on the Python value type.

    Raises ValueError for a datetime, which raw JSON has no type for.
    """
    if isinstance(value, bool):
        return column.as_boolean()
    if isinstance(value, int):
        return column.as_integer()
    if isinstance(value, float):
        return column.as_float()
    if isinstance(value, str):
        return column.as_string()
    raise ValueError(
        f"expected a quoted string, number, or boolean, got {type(value).__name__}"
    )


def _compile_json_leaf(
    expr: IsNull | In | Comparison,
    column: ColumnElement,
    dialect_name: str | None = None,
) -> ColumnElement[bool]:
    if isinstance(expr, IsNull):
        # .as_string() emits ->> instead of JSON_QUOTE(JSON_EXTRACT(...)),
        # which preserves SQL NULL for missing keys on SQLite.
        return column.as_string().is_(None)
    if isinstance(expr, In):
        if not expr.values:
            return false()
        casts = [_cast_json_value(column, value) for value in expr.values]
        gate = _json_numeric_gate(column, expr.values[0], dialect_name)
        if gate is not None:
            return and_(gate, casts[0].in_(expr.values))
        return casts[0].in_(expr.values)
    casted = _cast_json_value(column, expr.value)
    gate = _json_numeric_gate(column, expr.value, dialect_name)
    if gate is not None:
        return and_(gate, _get_op(expr.op)(casted, expr.value))
    return _get_op(expr.op)(casted, expr.value)


def _json_numeric_gate(
    column: ColumnElement,
    value: PropertyValue,
    dialect_name: str | None,
) -> ColumnElement[bool] | None:
    """Gate a numeric JSON cast on the stored value actually being a number.

    PostgreSQL raises for the whole query when a CAST over a text value does
    not parse, so one episode holding e.g. ``"large"`` for the filtered key
    turns the comparison into a 500. SQLite instead casts non-numeric text
    to 0. Gating on the backend's JSON type function excludes rows whose
    stored value is not a number, keeping both backends in agreement and
    answering instead of erroring. Unknown dialects keep the ungated
    behavior.
    """
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    if dialect_name == "postgresql":
        return func.jsonb_typeof(column) == "number"
    if dialect_name == "sqlite":
        # `column` renders as JSON_QUOTE(JSON_EXTRACT(...)), so json_type
        # sees valid JSON text: 'integer' for numbers, 'text' for strings.
        return func.json_type(column).in_(("integer", "real"))
    return None


def _cast_properties_json_value(
    value_path: ColumnElement,
    value: PropertyValue,
) -> tuple[ColumnElement, object]:
    """Cast a typed-JSON value path and normalize the comparison value."""
    if isinstance(value, bool):
        return value_path.as_boolean(), value
    if isinstance(value, int):
        return value_path.as_integer(), value
    if isinstance(value, float):
        return value_path.as_float(), value
    if isinstance(value, datetime):
        return (
            value_path.as_string(),
            ensure_tz_aware(value).astimezone(UTC).isoformat(),
        )
    if isinstance(value, str):
        return value_path.as_string(), value
    raise TypeError(f"Unsupported property value type: {type(value)!r}")


def _compile_properties_json_leaf(
    expr: IsNull | In | Comparison,
    column: ColumnElement,
) -> ColumnElement[bool]:
    if isinstance(expr, IsNull):
        return column.as_string().is_(None)

    if isinstance(expr, In):
        if not expr.values:
            return false()
        first_value = expr.values[0]
        type_name = PROPERTY_TYPE_TO_PROPERTY_TYPE_NAME[type(first_value)]
        value_path = column[PROPERTY_VALUE_KEY]
        type_check = column[PROPERTY_TYPE_KEY].as_string() == type_name
        # One cast-and-normalize rule for both leaf shapes: every member
        # is cast and normalized the way a Comparison value would be, and
        # the column takes the first member's cast.
        casts = [
            _cast_properties_json_value(value_path, value) for value in expr.values
        ]
        casted_column = casts[0][0]
        normalized_values = [normalized for _, normalized in casts]
        return and_(type_check, casted_column.in_(normalized_values))

    # Comparison
    type_name = PROPERTY_TYPE_TO_PROPERTY_TYPE_NAME[type(expr.value)]
    value_path = column[PROPERTY_VALUE_KEY]
    type_check = column[PROPERTY_TYPE_KEY].as_string() == type_name
    casted_column, normalized_value = _cast_properties_json_value(
        value_path, expr.value
    )
    return and_(type_check, _get_op(expr.op)(casted_column, normalized_value))


def _compile_leaf(
    expr: IsNull | In | Comparison,
    column: ColumnElement,
    kind: FieldEncoding,
    dialect_name: str | None,
) -> ColumnElement[bool]:
    if kind == "column":
        return _compile_column_leaf(expr, column)
    if kind == "uuid":
        return _compile_uuid_leaf(expr, column)
    if kind == "json":
        return _compile_json_leaf(expr, column, dialect_name)
    if kind == "properties_json":
        return _compile_properties_json_leaf(expr, column)
    raise ValueError(f"Unknown field kind: {kind!r}")


def compile_sql_filter(
    expr: FilterExpr,
    resolve_field: FieldResolver,
    dialect_name: str | None = None,
) -> ColumnElement[bool]:
    """
    Compile a FilterExpr tree into a SQLAlchemy boolean expression.

    The `resolve_field` callback maps each field name to a
    `(column, FieldEncoding)` pair and raises `ValueError` for unknown fields.

    `dialect_name` (e.g. "postgresql", "sqlite") enables dialect-specific
    guards for raw JSON ("json") fields; when it is None those fields keep
    the ungated behavior.

    Datetime values arrive already normalized -- `Comparison`/`In` nodes
    convert them to UTC-aware instants at construction -- so
    column-encoded leaves bind them as-is, and the JSON-text encodings
    only choose a representation. A column-encoded leaf takes a value of
    the type its column holds, an int and a float counting as one type; a
    raw JSON leaf takes no datetime value. Breaking either rule raises
    `ValueError` before a statement is built.
    """
    if isinstance(expr, Comparison | In | IsNull):
        column, kind = resolve_field(expr.field)
        try:
            return _compile_leaf(expr, column, kind, dialect_name)
        except ValueError as err:
            raise ValueError(f"Field {expr.field!r}: {err}") from err

    if isinstance(expr, And):
        return and_(
            compile_sql_filter(expr.left, resolve_field, dialect_name),
            compile_sql_filter(expr.right, resolve_field, dialect_name),
        )

    if isinstance(expr, Or):
        return or_(
            compile_sql_filter(expr.left, resolve_field, dialect_name),
            compile_sql_filter(expr.right, resolve_field, dialect_name),
        )

    if isinstance(expr, Not):
        return ~compile_sql_filter(expr.expr, resolve_field, dialect_name)

    raise TypeError(f"Unsupported filter expression type: {type(expr)!r}")
