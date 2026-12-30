import datetime
import itertools
import random
from collections.abc import Iterator

import pytest

from memmachine_server.common.data_types import PropertyValue
from memmachine_server.common.filter.filter_parser import (
    And,
    Comparison,
    FilterExpr,
    FilterParseError,
    In,
    IsNull,
    Not,
    Or,
    extract_filter,
    filter_fields,
    map_filter_fields,
    normalize_filter_field,
    parse_filter,
    to_property_filter,
)
from server_tests.memmachine_server.common.vector_store.in_memory_vector_store_partition import (
    evaluate_filter,
)

from .random_filters import VALUES, random_filter, random_properties


def _flatten_and(expr: And) -> list[Comparison]:
    result: list[Comparison] = []

    def _walk(node):
        if isinstance(node, And):
            _walk(node.left)
            _walk(node.right)
        else:
            assert isinstance(node, Comparison)
            result.append(node)

    _walk(expr)
    return result


def test_parse_filter_empty_string() -> None:
    assert parse_filter("") is None
    assert parse_filter(None) is None


@pytest.mark.parametrize(
    ("literal", "value"),
    [("-2", -2), ("-5", -5), ("-2.5", -2.5), ("+3", 3), ("+0.5", 0.5), ("-0", 0)],
)
def test_signed_numbers(literal: str, value: float) -> None:
    assert parse_filter(f"m.x < {literal}") == Comparison("m.x", "<", value)


def test_signed_membership() -> None:
    assert parse_filter("m.x IN (-1, 2, +3)") == In("m.x", [-1, 2, 3])
    with pytest.raises(FilterParseError, match="got float"):
        parse_filter("m.x IN (-1, -2.5, +3)")


@pytest.mark.parametrize(
    "literal",
    ["-abc", "+true", "- 5", "--5", "-.5", "-", "1-2", "-1e3", "foo-bar", "2025-01-01"],
)
def test_invalid_signs(literal: str) -> None:
    with pytest.raises(FilterParseError):
        parse_filter(f"m.x = {literal}")


@pytest.mark.parametrize(
    ("spec", "position"),
    [
        ('m.x = "5"', 6),
        ("m.city = café", 12),
        ("m.x = 5;", 7),
        ("  m.x = 5 @", 10),
        ("m.x = 'abc", 6),
    ],
)
def test_unexpected_character(spec: str, position: int) -> None:
    with pytest.raises(FilterParseError) as exc:
        parse_filter(spec)
    assert (
        str(exc.value)
        == f"Unexpected character {spec[position]!r} at position {position}"
    )


def test_quoted_characters() -> None:
    expr = parse_filter("m.x = 'O''Brien café -+\";@'")
    assert expr == Comparison("m.x", "=", "O'Brien café -+\";@")


def test_parse_filter_simple_equality() -> None:
    expr = parse_filter("owner = 'alice'")
    assert expr == Comparison(field="owner", op="=", value="alice")


def test_parse_filter_in_clause() -> None:
    expr = parse_filter("priority in (HIGH,LOW)")
    assert expr == In(field="priority", values=["HIGH", "LOW"])


def test_parse_filter_boolean_and_numeric_values() -> None:
    expr = parse_filter("count = 10 AND pi = 3.14 AND done = true AND flag = FALSE")
    assert isinstance(expr, And)
    children = _flatten_and(expr)
    assert children[0] == Comparison(field="count", op="=", value=10)
    assert children[1] == Comparison(field="pi", op="=", value=3.14)
    assert children[2] == Comparison(field="done", op="=", value=True)
    assert children[3] == Comparison(field="flag", op="=", value=False)


def test_parse_filter_greater_and_less_than() -> None:
    expr = parse_filter("count > 10 AND pi < 3.14")
    assert isinstance(expr, And)
    children = _flatten_and(expr)
    assert children[0] == Comparison(field="count", op=">", value=10)
    assert children[1] == Comparison(field="pi", op="<", value=3.14)


def test_parse_filter_greater_equal_and_less_equal() -> None:
    expr = parse_filter("count >= 10 AND pi <= 3.14")
    assert isinstance(expr, And)
    children = _flatten_and(expr)
    assert children[0] == Comparison(field="count", op=">=", value=10)
    assert children[1] == Comparison(field="pi", op="<=", value=3.14)


def test_parse_filter_and_or_precedence() -> None:
    expr = parse_filter("owner = alice OR priority = HIGH AND status = OPEN")
    assert isinstance(expr, Or)
    left = expr.left
    right = expr.right
    assert left == Comparison(field="owner", op="=", value="alice")
    assert isinstance(right, And)
    assert _flatten_and(right) == [
        Comparison(field="priority", op="=", value="HIGH"),
        Comparison(field="status", op="=", value="OPEN"),
    ]


def test_parse_filter_grouping_changes_precedence() -> None:
    expr = parse_filter("(owner = alice OR priority = HIGH) AND status = OPEN")
    assert isinstance(expr, And)
    left = expr.left
    right = expr.right
    assert isinstance(left, Or)
    assert left.left == Comparison(field="owner", op="=", value="alice")
    assert left.right == Comparison(field="priority", op="=", value="HIGH")
    assert right == Comparison(field="status", op="=", value="OPEN")


def test_parse_filter_complex_parentheses_precedence() -> None:
    expr = parse_filter(
        "status = OPEN AND (project = memmachine OR project = memguard) OR owner = bob"
    )
    assert isinstance(expr, Or)
    assert isinstance(expr.left, And)
    assert isinstance(expr.left.right, Or)
    assert expr.left.left == Comparison(field="status", op="=", value="OPEN")
    assert expr.left.right.left == Comparison(
        field="project", op="=", value="memmachine"
    )
    assert expr.left.right.right == Comparison(
        field="project", op="=", value="memguard"
    )
    assert expr.right == Comparison(field="owner", op="=", value="bob")


def test_parse_filter_deeply_nested_groups() -> None:
    expr = parse_filter(
        "((project = 'memmachine' AND owner = 'alice') OR (priority = 'HIGH' AND (status = 'OPEN' OR status = 'NEW'))) AND flag = TRUE"
    )
    assert isinstance(expr, And)
    assert expr.right == Comparison(field="flag", op="=", value=True)

    left = expr.left
    assert isinstance(left, Or)

    assert isinstance(left.left, And)
    assert left.left.left == Comparison(field="project", op="=", value="memmachine")
    assert left.left.right == Comparison(field="owner", op="=", value="alice")

    assert isinstance(left.right, And)
    assert left.right.left == Comparison(field="priority", op="=", value="HIGH")
    assert isinstance(left.right.right, Or)
    assert left.right.right.left == Comparison(field="status", op="=", value="OPEN")
    assert left.right.right.right == Comparison(field="status", op="=", value="NEW")


def test_parse_filter_is_null_operator() -> None:
    expr = parse_filter("metadata.note IS NULL")
    assert expr == IsNull(field="metadata.note")


def test_parse_filter_is_not_null_and_or_combination() -> None:
    expr = parse_filter(
        "(metadata.note IS NOT NULL AND status = 'OPEN') OR owner IS NULL"
    )
    assert isinstance(expr, Or)
    assert isinstance(expr.left, And)
    assert expr.left.left == Not(expr=IsNull(field="metadata.note"))
    assert expr.left.right == Comparison(field="status", op="=", value="OPEN")
    assert expr.right == IsNull(field="owner")


def test_keywords_case_insensitive() -> None:
    expr = parse_filter("Owner In ('Alice', 'Bob') or PRIORITY = high")
    assert isinstance(expr, Or)
    assert expr.left == In(field="Owner", values=["Alice", "Bob"])
    assert expr.right == Comparison(field="PRIORITY", op="=", value="high")


def test_legacy_mapping_generation() -> None:
    expr = parse_filter("owner = alice AND project = memmachine")
    assert to_property_filter(expr) == {
        "owner": "alice",
        "project": "memmachine",
    }


def test_legacy_mapping_rejects_or_and_in() -> None:
    error_msg = "Legacy property filters"
    with pytest.raises(TypeError, match=error_msg):
        to_property_filter(parse_filter("owner = alice OR owner = bob"))
    with pytest.raises(TypeError, match=error_msg):
        to_property_filter(parse_filter("owner IN ('alice', 'bob')"))


def test_to_property_filter_returns_none_for_empty_expr() -> None:
    assert to_property_filter(None) is None


def test_parse_filter_raises_custom_error() -> None:
    with pytest.raises(FilterParseError):
        parse_filter("owner =")


@pytest.fixture(
    params=[
        "set_id in ('user-88') AND tag in ('writing_style')",
        "set_id in ('user-88')",
        "created_at<date('2026-01-19T01:56:41.513342Z')",
        "created_at < date('2026-01-19T01:56:41.513342Z')",
    ]
)
def valid_filters(request) -> str:
    return request.param


def test_datetime_parsing() -> None:
    expr = parse_filter("created_at < date('2026-01-19T01:56:41.513342Z')")
    assert expr is not None
    assert expr == Comparison(
        field="created_at",
        op="<",
        value=datetime.datetime.fromisoformat("2026-01-19T01:56:41.513342Z"),
    )


def test_datetime_parsing_with_and_expression() -> None:
    expr = parse_filter("name='test' AND created_at >= date('2025-01-01T00:00:00')")
    assert isinstance(expr, And)
    children = _flatten_and(expr)
    assert children[0] == Comparison(field="name", op="=", value="test")
    assert children[1] == Comparison(
        field="created_at",
        op=">=",
        value=datetime.datetime.fromisoformat("2025-01-01T00:00:00"),
    )


def test_datetime_parsing_with_equality() -> None:
    expr = parse_filter("created_at = date('2026-01-19T01:56:41Z')")
    assert expr == Comparison(
        field="created_at",
        op="=",
        value=datetime.datetime.fromisoformat("2026-01-19T01:56:41Z"),
    )


def test_comparison_normalizes_datetime_values_at_construction() -> None:
    """The language owns datetime semantics: instants, naive means UTC."""
    offset_aware = Comparison(
        field="created_at",
        op=">=",
        value=datetime.datetime.fromisoformat("2024-01-01T13:30:45-08:00"),
    )
    assert isinstance(offset_aware.value, datetime.datetime)
    assert offset_aware.value == datetime.datetime(
        2024, 1, 1, 21, 30, 45, tzinfo=datetime.UTC
    )
    assert offset_aware.value.tzinfo == datetime.UTC

    naive = Comparison(
        field="created_at",
        op=">=",
        value=datetime.datetime.fromisoformat("2024-01-01T13:30:45"),
    )
    assert isinstance(naive.value, datetime.datetime)
    assert naive.value == datetime.datetime(2024, 1, 1, 13, 30, 45, tzinfo=datetime.UTC)


def test_parsed_date_literals_carry_utc_instants() -> None:
    """A date() literal's offset is consumed into a UTC instant."""
    expr = parse_filter("created_at >= date('2024-01-01T13:30:45-08:00')")
    assert isinstance(expr, Comparison)
    assert isinstance(expr.value, datetime.datetime)
    assert expr.value == datetime.datetime(2024, 1, 1, 21, 30, 45, tzinfo=datetime.UTC)
    assert expr.value.tzinfo == datetime.UTC


def test_datetime_parsing_invalid_format() -> None:
    with pytest.raises(FilterParseError, match="Invalid ISO format date string"):
        parse_filter("created_at<date('invalid-date')")


def test_valid_fixtures_return(valid_filters) -> None:
    expr = parse_filter(valid_filters)
    assert expr is not None


# --- != / <> (Comparison with op="!=") ---


def test_parse_filter_ne_bang_equal() -> None:
    expr = parse_filter("status != 'CLOSED'")
    assert expr == Comparison(field="status", op="!=", value="CLOSED")


def test_parse_filter_ne_diamond() -> None:
    expr = parse_filter("status <> 'CLOSED'")
    assert expr == Comparison(field="status", op="!=", value="CLOSED")


def test_parse_filter_ne_numeric() -> None:
    expr = parse_filter("count != 0")
    assert expr == Comparison(field="count", op="!=", value=0)


def test_parse_filter_ne_boolean() -> None:
    expr = parse_filter("active <> false")
    assert expr == Comparison(field="active", op="!=", value=False)


def test_parse_filter_ne_in_conjunction() -> None:
    expr = parse_filter("owner = 'alice' AND status != 'CLOSED'")
    assert isinstance(expr, And)
    assert expr.left == Comparison(field="owner", op="=", value="alice")
    assert expr.right == Comparison(field="status", op="!=", value="CLOSED")


def test_parse_filter_ne_in_disjunction() -> None:
    expr = parse_filter("status <> 'CLOSED' OR priority != 'LOW'")
    assert isinstance(expr, Or)
    assert expr.left == Comparison(field="status", op="!=", value="CLOSED")
    assert expr.right == Comparison(field="priority", op="!=", value="LOW")


def test_legacy_mapping_rejects_ne() -> None:
    with pytest.raises(TypeError, match="Legacy property filters"):
        to_property_filter(parse_filter("status != 'CLOSED'"))


# --- NOT (unary logical negation) tests ---


def test_parse_filter_not_simple() -> None:
    expr = parse_filter("NOT status = 'CLOSED'")
    assert isinstance(expr, Not)
    assert expr.expr == Comparison(field="status", op="=", value="CLOSED")


def test_parse_filter_not_with_parenthesized_or() -> None:
    expr = parse_filter("NOT (status = 'CLOSED' OR status = 'ARCHIVED')")
    assert isinstance(expr, Not)
    inner = expr.expr
    assert isinstance(inner, Or)
    assert inner.left == Comparison(field="status", op="=", value="CLOSED")
    assert inner.right == Comparison(field="status", op="=", value="ARCHIVED")


def test_parse_filter_not_binds_tighter_than_and() -> None:
    # NOT x = 1 AND y = 2  =>  (NOT (x = 1)) AND (y = 2)
    expr = parse_filter("NOT x = 1 AND y = 2")
    assert isinstance(expr, And)
    assert isinstance(expr.left, Not)
    assert expr.left.expr == Comparison(field="x", op="=", value=1)
    assert expr.right == Comparison(field="y", op="=", value=2)


def test_parse_filter_not_binds_tighter_than_or() -> None:
    # NOT x = 1 OR y = 2  =>  (NOT (x = 1)) OR (y = 2)
    expr = parse_filter("NOT x = 1 OR y = 2")
    assert isinstance(expr, Or)
    assert isinstance(expr.left, Not)
    assert expr.left.expr == Comparison(field="x", op="=", value=1)
    assert expr.right == Comparison(field="y", op="=", value=2)


def test_parse_filter_double_not() -> None:
    expr = parse_filter("NOT NOT status = 'OPEN'")
    assert isinstance(expr, Not)
    assert isinstance(expr.expr, Not)
    assert expr.expr.expr == Comparison(field="status", op="=", value="OPEN")


def test_parse_filter_not_with_in() -> None:
    expr = parse_filter("NOT priority IN ('LOW', 'MEDIUM')")
    assert isinstance(expr, Not)
    assert expr.expr == In(field="priority", values=["LOW", "MEDIUM"])


def test_parse_filter_not_with_is_null() -> None:
    expr = parse_filter("NOT owner IS NULL")
    assert isinstance(expr, Not)
    assert expr.expr == IsNull(field="owner")


def test_parse_filter_not_with_ne() -> None:
    # NOT status != 'OPEN'  =>  NOT(status != 'OPEN')
    expr = parse_filter("NOT status != 'OPEN'")
    assert isinstance(expr, Not)
    assert expr.expr == Comparison(field="status", op="!=", value="OPEN")


def test_parse_filter_not_case_insensitive() -> None:
    expr = parse_filter("not status = 'CLOSED'")
    assert isinstance(expr, Not)
    assert expr.expr == Comparison(field="status", op="=", value="CLOSED")


def test_parse_filter_not_and_or_full_precedence() -> None:
    # NOT a = 1 OR b = 2 AND c = 3  =>  (NOT (a = 1)) OR ((b = 2) AND (c = 3))
    expr = parse_filter("NOT a = 1 OR b = 2 AND c = 3")
    assert isinstance(expr, Or)
    assert isinstance(expr.left, Not)
    assert expr.left.expr == Comparison(field="a", op="=", value=1)
    assert isinstance(expr.right, And)
    assert expr.right.left == Comparison(field="b", op="=", value=2)
    assert expr.right.right == Comparison(field="c", op="=", value=3)


def test_parse_filter_not_inside_and_or_chain() -> None:
    # a = 1 AND NOT b = 2 OR c = 3  =>  ((a = 1) AND (NOT (b = 2))) OR (c = 3)
    expr = parse_filter("a = 1 AND NOT b = 2 OR c = 3")
    assert isinstance(expr, Or)
    assert isinstance(expr.left, And)
    assert expr.left.left == Comparison(field="a", op="=", value=1)
    assert isinstance(expr.left.right, Not)
    assert expr.left.right.expr == Comparison(field="b", op="=", value=2)
    assert expr.right == Comparison(field="c", op="=", value=3)


def test_parse_filter_multiple_nots_in_expression() -> None:
    # NOT a = 1 AND NOT b = 2  =>  (NOT (a = 1)) AND (NOT (b = 2))
    expr = parse_filter("NOT a = 1 AND NOT b = 2")
    assert isinstance(expr, And)
    assert isinstance(expr.left, Not)
    assert expr.left.expr == Comparison(field="a", op="=", value=1)
    assert isinstance(expr.right, Not)
    assert expr.right.expr == Comparison(field="b", op="=", value=2)


def test_legacy_mapping_rejects_not() -> None:
    with pytest.raises(TypeError, match="Legacy property filters"):
        to_property_filter(parse_filter("NOT status = 'CLOSED'"))


# --- NOT IN (field NOT IN (...)) tests ---


def test_parse_filter_not_in_simple() -> None:
    expr = parse_filter("priority NOT IN ('LOW', 'MEDIUM')")
    assert expr == Not(expr=In(field="priority", values=["LOW", "MEDIUM"]))


def test_parse_filter_not_in_single_value() -> None:
    expr = parse_filter("status NOT IN ('CLOSED')")
    assert expr == Not(expr=In(field="status", values=["CLOSED"]))


def test_parse_filter_not_in_numeric_values() -> None:
    expr = parse_filter("code NOT IN (1, 2, 3)")
    assert expr == Not(expr=In(field="code", values=[1, 2, 3]))


def test_parse_filter_not_in_with_and() -> None:
    expr = parse_filter("owner = 'alice' AND status NOT IN ('CLOSED', 'ARCHIVED')")
    assert isinstance(expr, And)
    assert expr.left == Comparison(field="owner", op="=", value="alice")
    assert expr.right == Not(expr=In(field="status", values=["CLOSED", "ARCHIVED"]))


def test_parse_filter_not_in_with_or() -> None:
    expr = parse_filter("priority NOT IN ('LOW') OR owner = 'bob'")
    assert isinstance(expr, Or)
    assert expr.left == Not(expr=In(field="priority", values=["LOW"]))
    assert expr.right == Comparison(field="owner", op="=", value="bob")


def test_parse_filter_not_in_case_insensitive() -> None:
    expr = parse_filter("status not in ('CLOSED', 'ARCHIVED')")
    assert expr == Not(expr=In(field="status", values=["CLOSED", "ARCHIVED"]))


def test_parse_filter_not_without_in_raises() -> None:
    with pytest.raises(FilterParseError, match="Expected IN after NOT"):
        parse_filter("status NOT 'CLOSED'")


# --- normalize_filter_field tests ---


def test_normalize_filter_field_user_property_m_prefix() -> None:
    internal_name, is_user_property = normalize_filter_field("m.foo")
    assert internal_name == "metadata.foo"
    assert is_user_property is True


def test_normalize_filter_field_user_property_metadata_prefix() -> None:
    internal_name, is_user_property = normalize_filter_field("metadata.bar")
    assert internal_name == "metadata.bar"
    assert is_user_property is True


def test_normalize_filter_field_system_field() -> None:
    internal_name, is_user_property = normalize_filter_field("producer_id")
    assert internal_name == "producer_id"
    assert is_user_property is False


def test_normalize_filter_field_system_field_with_underscore() -> None:
    internal_name, is_user_property = normalize_filter_field("producer_role")
    assert internal_name == "producer_role"
    assert is_user_property is False


def test_normalize_filter_field_preserves_case() -> None:
    # User property keys should preserve their original case
    internal_name, is_user_property = normalize_filter_field("m.MyKey")
    assert internal_name == "metadata.MyKey"
    assert is_user_property is True


# --- map_filter_fields tests ---


def test_map_filter_fields_comparison() -> None:
    expr = Comparison(field="m.foo", op="=", value="bar")
    result = map_filter_fields(expr, lambda f: f.upper())
    assert result == Comparison(field="M.FOO", op="=", value="bar")


def test_map_filter_fields_in() -> None:
    expr = In(field="m.tag", values=["a", "b"])
    result = map_filter_fields(expr, lambda f: f.upper())
    assert result == In(field="M.TAG", values=["a", "b"])


def test_map_filter_fields_is_null() -> None:
    expr = IsNull(field="m.note")
    result = map_filter_fields(expr, lambda f: f.upper())
    assert result == IsNull(field="M.NOTE")


def test_map_filter_fields_and() -> None:
    expr = And(
        left=Comparison(field="a", op="=", value=1),
        right=Comparison(field="b", op="=", value=2),
    )
    result = map_filter_fields(expr, lambda f: f.upper())
    assert isinstance(result, And)
    assert result.left == Comparison(field="A", op="=", value=1)
    assert result.right == Comparison(field="B", op="=", value=2)


def test_map_filter_fields_or() -> None:
    expr = Or(
        left=Comparison(field="x", op="=", value=1),
        right=Comparison(field="y", op="=", value=2),
    )
    result = map_filter_fields(expr, lambda f: f.upper())
    assert isinstance(result, Or)
    assert result.left == Comparison(field="X", op="=", value=1)
    assert result.right == Comparison(field="Y", op="=", value=2)


def test_map_filter_fields_not() -> None:
    expr = Not(expr=Comparison(field="status", op="=", value="CLOSED"))
    result = map_filter_fields(expr, lambda f: f.upper())
    assert isinstance(result, Not)
    assert result.expr == Comparison(field="STATUS", op="=", value="CLOSED")


def test_map_filter_fields_nested() -> None:
    # NOT (a = 1 AND b = 2)
    expr = Not(
        expr=And(
            left=Comparison(field="a", op="=", value=1),
            right=Comparison(field="b", op="=", value=2),
        )
    )
    result = map_filter_fields(expr, lambda f: f"prefix_{f}")
    assert isinstance(result, Not)
    assert isinstance(result.expr, And)
    assert result.expr.left == Comparison(field="prefix_a", op="=", value=1)
    assert result.expr.right == Comparison(field="prefix_b", op="=", value=2)


def test_parse_filter_in_rejects_bool() -> None:
    with pytest.raises(FilterParseError, match="IN lists only support int and str"):
        parse_filter("flag IN (true, false)")


def test_parse_filter_in_rejects_float() -> None:
    with pytest.raises(FilterParseError, match="IN lists only support int and str"):
        parse_filter("x IN (1.5, 2.5)")


def test_parse_filter_in_rejects_mixed_types() -> None:
    with pytest.raises(FilterParseError, match="Mixed types in IN list"):
        parse_filter("x IN (1, 'two')")


def test_map_filter_fields_with_normalize() -> None:
    """Test map_filter_fields combined with normalize_filter_field."""
    expr = And(
        left=Comparison(field="m.foo", op="=", value="bar"),
        right=Comparison(field="producer_id", op="=", value="alice"),
    )
    result = map_filter_fields(expr, lambda f: normalize_filter_field(f)[0])
    assert isinstance(result, And)
    assert result.left == Comparison(field="metadata.foo", op="=", value="bar")
    assert result.right == Comparison(field="producer_id", op="=", value="alice")


def test_filter_fields_names_every_field_under_every_node() -> None:
    expr = parse_filter(
        "m.color = 'red' AND (age > 3 OR NOT tag IN ('a')) AND name IS NULL"
    )
    assert expr is not None
    assert filter_fields(expr) == frozenset({"m.color", "age", "tag", "name"})


# --- extract_filter tests ---

_ALLOWED = frozenset({"d1", "d2", "d3"})
_OTHER = ("u1", "u2")
_FIELDS = (*sorted(_ALLOWED), *_OTHER)

_D1 = Comparison(field="d1", op="=", value=1)
_D2 = Comparison(field="d2", op="<", value=2)
_D3 = In(field="d3", values=[1, 2])
_U1 = Comparison(field="u1", op="=", value=1)
_U2 = IsNull(field="u2")


@pytest.mark.parametrize(
    ("expr", "part"),
    [
        pytest.param(_D1, _D1, id="an allowed leaf"),
        pytest.param(_U1, None, id="another leaf"),
        pytest.param(
            And(left=_D1, right=_D2), And(left=_D1, right=_D2), id="and, both allowed"
        ),
        pytest.param(And(left=_D1, right=_U1), _D1, id="and, right other"),
        pytest.param(And(left=_U1, right=_D1), _D1, id="and, left other"),
        pytest.param(And(left=_U1, right=_U2), None, id="and, both other"),
        pytest.param(
            Or(left=_D1, right=_D2), Or(left=_D1, right=_D2), id="or, both allowed"
        ),
        pytest.param(Or(left=_D1, right=_U1), None, id="or, right other"),
        pytest.param(Or(left=_U1, right=_D1), None, id="or, left other"),
        pytest.param(
            Or(left=And(left=_D1, right=_U1), right=And(left=_U2, right=_D2)),
            Or(left=_D1, right=_D2),
            id="or of ands",
        ),
        pytest.param(Not(expr=_D1), Not(expr=_D1), id="not, allowed"),
        pytest.param(Not(expr=_U1), None, id="not, other"),
        pytest.param(
            Not(expr=And(left=_D1, right=_D2)),
            Not(expr=And(left=_D1, right=_D2)),
            id="negated and, both allowed",
        ),
        pytest.param(
            Not(expr=And(left=_D1, right=_U1)), None, id="negated and, right other"
        ),
        pytest.param(
            Not(expr=And(left=_U1, right=_D1)), None, id="negated and, left other"
        ),
        pytest.param(
            Not(expr=Or(left=_D1, right=_U1)),
            Not(expr=_D1),
            id="negated or, right other",
        ),
        pytest.param(
            Not(expr=Or(left=_U1, right=_D1)),
            Not(expr=_D1),
            id="negated or, left other",
        ),
        pytest.param(
            Not(expr=Or(left=_U1, right=_U2)), None, id="negated or, both other"
        ),
        pytest.param(
            Not(expr=Not(expr=And(left=_D1, right=_U1))),
            Not(expr=Not(expr=_D1)),
            id="double negation",
        ),
        pytest.param(
            Not(expr=Or(left=_U1, right=Not(expr=_D1))),
            Not(expr=Not(expr=_D1)),
            id="negation under a negated or",
        ),
        pytest.param(
            And(
                left=_D1,
                right=Or(
                    left=And(left=_D2, right=_U1),
                    right=Not(expr=Or(left=_U2, right=_D3)),
                ),
            ),
            And(left=_D1, right=Or(left=_D2, right=Not(expr=_D3))),
            id="deep, with every node",
        ),
        pytest.param(
            Or(left=_D1, right=And(left=_U1, right=Or(left=_U2, right=_D2))),
            None,
            id="deep, an or arm with no allowed part",
        ),
        pytest.param(
            Not(expr=And(left=_D1, right=Or(left=_U1, right=_D2))),
            Not(expr=And(left=_D1, right=_D2)),
            id="deep, negated",
        ),
    ],
)
def test_extract_filter(expr: FilterExpr, part: FilterExpr | None) -> None:
    """Each node keeps what it can of its operands, by its kind and its parity of negations."""
    assert extract_filter(expr, allowed_fields=_ALLOWED) == part


def test_extract_filter_keeps_every_record_the_filter_matches() -> None:
    """The part names only allowed fields, and only ever widens the filter."""
    rng = random.Random(1702)
    for _ in range(2_000):
        expr = random_filter(rng, _FIELDS, depth=4)
        part = extract_filter(expr, allowed_fields=_ALLOWED)
        assert part is None or filter_fields(part) <= _ALLOWED, (expr, part)
        for _ in range(32):
            properties = random_properties(rng, _FIELDS)
            if evaluate_filter(expr, properties):
                assert _matches(part, properties), (expr, part, properties)


def test_extract_filter_returns_a_filter_on_allowed_fields_alone_unchanged() -> None:
    rng = random.Random(1703)
    for _ in range(500):
        expr = random_filter(rng, sorted(_ALLOWED), depth=4)
        assert extract_filter(expr, allowed_fields=_ALLOWED) == expr


def test_extract_filter_is_the_tightest_when_each_other_field_appears_once() -> None:
    """A record matches the part exactly when some values of the other fields make it match the filter."""
    rng = random.Random(1704)
    # Missing, and values on both sides of every compared value, so each leaf
    # on another field can go either way.
    other_values = (None, -1, *VALUES, 4)
    checked = 0
    while checked < 500:
        expr = random_filter(rng, _FIELDS, depth=4)
        leaf_fields = list(_leaf_fields(expr))
        if any(leaf_fields.count(field) > 1 for field in _OTHER):
            continue
        part = extract_filter(expr, allowed_fields=_ALLOWED)
        for _ in range(16):
            allowed = random_properties(rng, sorted(_ALLOWED))
            completions = (
                allowed
                | {
                    field: value
                    for field, value in zip(_OTHER, values, strict=True)
                    if value is not None
                }
                for values in itertools.product(other_values, repeat=len(_OTHER))
            )
            assert _matches(part, allowed) == any(
                evaluate_filter(expr, completion) for completion in completions
            ), (expr, part, allowed)
        checked += 1


def _leaf_fields(expr: FilterExpr) -> Iterator[str]:
    """The field of every leaf, once per leaf."""
    if isinstance(expr, (And, Or)):
        yield from _leaf_fields(expr.left)
        yield from _leaf_fields(expr.right)
    elif isinstance(expr, Not):
        yield from _leaf_fields(expr.expr)
    else:
        yield from filter_fields(expr)


def _matches(part: FilterExpr | None, properties: dict[str, PropertyValue]) -> bool:
    """Whether a record matches a part; no part places no condition."""
    return part is None or evaluate_filter(part, properties)
