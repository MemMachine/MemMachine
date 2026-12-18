"""
Unified SQLAlchemy filter compiler for FilterExpr trees.

Supports different field encodings via `FieldEncoding`:
- `"column"`: direct column comparison, no casting.
- `"json"`: raw JSON value, compared as the Python value's type; a number or
  boolean value matches only a JSON value that is one, on every dialect.
- `"properties_json"`: type-tagged JSON (`{"t": …, "v": …}`) supporting PropertyValue.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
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
    case,
    cast,
    false,
    func,
    or_,
    true,
)
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.compiler import SQLCompiler
from sqlalchemy.sql.elements import BinaryExpression
from sqlalchemy.sql.functions import FunctionElement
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


class _JsonText(FunctionElement[str]):
    """
    A raw JSON value as text.

    A JSON string gives its own text, a number its digits, `true` and
    `false` those words, and JSON null or a missing key gives NULL. The
    dialects can spell a large number differently (1e20 is `1.0e+20` on
    SQLite and `100000000000000000000` on PostgreSQL), but both spellings
    cast to the same number.
    """

    type = String()
    inherit_cache = True
    name = "json_text"


@compiles(_JsonText)
def _compile_json_text(element: _JsonText, compiler: SQLCompiler, **kw: object) -> str:
    # PostgreSQL's ->> already gives every JSON value as this text.
    (value,) = element.clauses
    return compiler.process(value.as_string(), **kw)


@compiles(_JsonText, "sqlite")
def _compile_json_text_sqlite(
    element: _JsonText,
    compiler: SQLCompiler,
    **kw: object,
) -> str:
    # JSON_EXTRACT gives a JSON number as a number, and `true` and `false`
    # as 1 and 0, so JSON_TYPE tells the booleans from the numbers, and
    # CAST turns a number into its digits.
    (value,) = element.clauses
    if not isinstance(value, BinaryExpression):
        raise TypeError(f"Expected a JSON element such as column[key], got {value!r}")
    json_type = func.json_type(value.left, value.right)
    text = case(
        (json_type == "true", "true"),
        (json_type == "false", "false"),
        else_=cast(value.as_string(), String),
    )
    return compiler.process(text, **kw)


# Text that is a decimal number: an optional sign, digits with an optional
# decimal point, and an optional exponent of at most two digits.
# \A and \Z mean the same in PostgreSQL's and Python's regular expressions
# (SQLite's REGEXP is Python's re.search), where $ would also match before
# a final newline in Python.
_NUMBER_PATTERN = r"\A[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]{1,2})?\Z"

# Within this length and a two-digit exponent, every text the pattern
# passes is within NUMERIC's limits, so the cast cannot raise, and within a
# double's, so SQLite reads it as the same number instead of as 0 or
# infinity (a three-digit exponent such as 1e-999 would underflow).
_NUMBER_MAX_LENGTH = 100


def _json_number(column: ColumnElement) -> ColumnElement:
    """
    Return the raw JSON value as a number, or NULL when it is not one.

    A JSON number is one, and so is a string such as "5" or "3.5": the REST
    API stores every metadata value as a string. Any other value is NULL,
    so it matches no comparison, negated or not, and never reaches the
    cast, where PostgreSQL would fail the whole query.
    """
    text = _JsonText(column)
    is_number = and_(
        func.length(text) <= _NUMBER_MAX_LENGTH,
        text.regexp_match(_NUMBER_PATTERN),
    )
    return case((is_number, cast(text, Numeric)))


def _json_boolean(column: ColumnElement) -> ColumnElement:
    """
    Return the raw JSON value as a boolean, or NULL when it is not one.

    JSON `true` and `false` are booleans, and so are the strings "true" and
    "false" in any case. Any other value is NULL.
    """
    text = func.lower(_JsonText(column))
    return case((text == "true", true()), (text == "false", false()))


def _cast_json_value(
    column: ColumnElement,
    value: PropertyValue,
) -> ColumnElement:
    """
    Give a raw JSON path element the form of the Python value's type.

    Raises ValueError for a datetime, which raw JSON has no type for.
    """
    if isinstance(value, bool):
        return _json_boolean(column)
    if isinstance(value, int | float):
        return _json_number(column)
    if isinstance(value, str):
        return column.as_string()
    raise ValueError(
        f"expected a quoted string, number, or boolean, got {type(value).__name__}"
    )


def _json_bind_value(value: PropertyValue) -> PropertyValue | Decimal:
    """
    Return the filter value as it is compared with a raw JSON value.

    A number is compared as NUMERIC, and a float sent as NUMERIC arrives as
    its exact binary value (19.99 as 19.98999...), which no stored 19.99
    equals. Its shortest decimal form, `repr`, is the number the filter wrote.
    """
    if isinstance(value, float):
        return Decimal(repr(value))
    return value


def _compile_json_leaf(
    expr: IsNull | In | Comparison,
    column: ColumnElement,
) -> ColumnElement[bool]:
    if isinstance(expr, IsNull):
        # .as_string() emits ->> instead of JSON_QUOTE(JSON_EXTRACT(...)),
        # which preserves SQL NULL for missing keys on SQLite.
        return column.as_string().is_(None)
    if isinstance(expr, In):
        if not expr.values:
            return false()
        casts = [_cast_json_value(column, value) for value in expr.values]
        return casts[0].in_([_json_bind_value(value) for value in expr.values])
    return _get_op(expr.op)(
        _cast_json_value(column, expr.value), _json_bind_value(expr.value)
    )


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
) -> ColumnElement[bool]:
    if kind == "column":
        return _compile_column_leaf(expr, column)
    if kind == "uuid":
        return _compile_uuid_leaf(expr, column)
    if kind == "json":
        return _compile_json_leaf(expr, column)
    if kind == "properties_json":
        return _compile_properties_json_leaf(expr, column)
    raise ValueError(f"Unknown field kind: {kind!r}")


def compile_sql_filter(
    expr: FilterExpr,
    resolve_field: FieldResolver,
) -> ColumnElement[bool]:
    """
    Compile a FilterExpr tree into a SQLAlchemy boolean expression.

    The `resolve_field` callback maps each field name to a
    `(column, FieldEncoding)` pair and raises `ValueError` for unknown fields.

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
            return _compile_leaf(expr, column, kind)
        except ValueError as err:
            raise ValueError(f"Field {expr.field!r}: {err}") from err

    if isinstance(expr, And):
        return and_(
            compile_sql_filter(expr.left, resolve_field),
            compile_sql_filter(expr.right, resolve_field),
        )

    if isinstance(expr, Or):
        return or_(
            compile_sql_filter(expr.left, resolve_field),
            compile_sql_filter(expr.right, resolve_field),
        )

    if isinstance(expr, Not):
        return ~compile_sql_filter(expr.expr, resolve_field)

    raise TypeError(f"Unsupported filter expression type: {type(expr)!r}")
