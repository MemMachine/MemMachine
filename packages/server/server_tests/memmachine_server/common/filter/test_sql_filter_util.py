"""Integration tests for compile_sql_filter with an in-memory SQLite database.

These tests verify that JSON metadata filtering handles numeric types correctly
(integer ordering, float ordering, boolean equality) rather than falling back
to string/lexicographic comparison.

Properties-JSON tests additionally verify the type-tagged {"t": …, "v": …} format
against both SQLite and PostgreSQL (via testcontainers).
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, cast

import pytest
import pytest_asyncio
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    Integer,
    Numeric,
    String,
    Uuid,
    column,
    create_engine,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.types import TypeDecorator, TypeEngine

from memmachine_server.common.filter.filter_parser import (
    And,
    Comparison,
    In,
    IsNull,
    Not,
    Or,
    parse_filter,
)
from memmachine_server.common.filter.sql_filter_util import compile_sql_filter
from memmachine_server.common.properties_json import encode_properties

# ============================================================================
# Raw JSON ("json" kind) + direct column ("column" kind) tests — sync SQLite
# ============================================================================


class _JsonBase(DeclarativeBase):
    pass


class _Item(_JsonBase):
    __tablename__ = "items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=True)
    json_metadata = Column(JSON, nullable=True)


def _resolve_json_field(field: str):
    """Field resolver for the Item model: column + json kinds."""
    normalized = field.lower()
    field_mapping = {
        "id": _Item.id.expression,
        "name": _Item.name.expression,
        "created_at": _Item.created_at.expression,
    }
    if normalized in field_mapping:
        return field_mapping[normalized], "column"

    if normalized.startswith(("m.", "metadata.")):
        key = normalized.split(".", 1)[1]
        return _Item.json_metadata[key], "json"

    raise ValueError(f"Unknown filter field: {field!r}")


@pytest.fixture
def json_session():
    """Create an in-memory SQLite database with seeded rows."""
    engine = create_engine("sqlite:///:memory:")
    _JsonBase.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all(
            [
                _Item(
                    name="alpha",
                    created_at=datetime(2026, 1, 1, tzinfo=UTC),
                    json_metadata={
                        "count": 5,
                        "score": 1.5,
                        "active": True,
                        "tag": "a",
                    },
                ),
                _Item(
                    name="beta",
                    created_at=datetime(2026, 1, 1, 12, tzinfo=UTC),
                    json_metadata={
                        "count": 10,
                        "score": 2.5,
                        "active": False,
                        "tag": "b",
                    },
                ),
                _Item(
                    name="gamma",
                    json_metadata={
                        "count": 15,
                        "score": 3.5,
                        "active": True,
                        "tag": "c",
                    },
                ),
                _Item(
                    name="delta",
                    json_metadata={
                        "count": 20,
                        "score": 4.5,
                        "active": False,
                        "tag": "d",
                    },
                ),
                _Item(name="epsilon", json_metadata=None),
            ]
        )
        s.commit()
        yield s


def _query_json_names(session: Session, filter_str: str) -> set[str]:
    """Parse filter, compile to SQL, execute, and return set of matching names."""
    expr = parse_filter(filter_str)
    clause = compile_sql_filter(expr, _resolve_json_field)
    stmt = select(_Item.name).where(clause)
    return {row[0] for row in session.execute(stmt)}


# --- Integer ordering ---


def test_json_int_greater_than(json_session):
    assert _query_json_names(json_session, "m.count > 10") == {"gamma", "delta"}


def test_json_int_greater_equal(json_session):
    assert _query_json_names(json_session, "m.count >= 10") == {
        "beta",
        "gamma",
        "delta",
    }


def test_json_int_less_than(json_session):
    assert _query_json_names(json_session, "m.count < 10") == {"alpha"}


def test_json_int_less_equal(json_session):
    assert _query_json_names(json_session, "m.count <= 10") == {"alpha", "beta"}


# --- Integer equality ---


def test_json_int_equality(json_session):
    assert _query_json_names(json_session, "m.count = 10") == {"beta"}


def test_json_int_not_equal(json_session):
    assert _query_json_names(json_session, "m.count != 10") == {
        "alpha",
        "gamma",
        "delta",
    }


# --- Float ordering ---


def test_json_float_greater_than(json_session):
    assert _query_json_names(json_session, "m.score > 2.0") == {
        "beta",
        "gamma",
        "delta",
    }


def test_json_float_less_than(json_session):
    assert _query_json_names(json_session, "m.score < 3.0") == {"alpha", "beta"}


def test_json_float_less_equal(json_session):
    assert _query_json_names(json_session, "m.score <= 2.5") == {"alpha", "beta"}


# --- Boolean equality ---


def test_json_bool_true(json_session):
    assert _query_json_names(json_session, "m.active = true") == {"alpha", "gamma"}


def test_json_bool_false(json_session):
    assert _query_json_names(json_session, "m.active = false") == {"beta", "delta"}


# --- String equality ---


def test_json_string_equality(json_session):
    assert _query_json_names(json_session, "m.tag = 'a'") == {"alpha"}


def test_json_string_not_equal(json_session):
    assert _query_json_names(json_session, "m.tag != 'a'") == {
        "beta",
        "gamma",
        "delta",
    }


# --- IN ---


def test_json_int_in(json_session):
    assert _query_json_names(json_session, "m.count IN (5, 15)") == {"alpha", "gamma"}


def test_json_string_in(json_session):
    assert _query_json_names(json_session, "m.tag IN ('a', 'b')") == {"alpha", "beta"}


# --- IS NULL ---


def test_json_is_null(json_session):
    assert _query_json_names(json_session, "m.tag IS NULL") == {"epsilon"}


# --- NOT / NOT IN ---


def test_json_not_comparison(json_session):
    assert _query_json_names(json_session, "NOT m.count > 10") == {"alpha", "beta"}


def test_json_not_in(json_session):
    assert _query_json_names(json_session, "m.tag NOT IN ('a', 'b')") == {
        "gamma",
        "delta",
    }


# --- Non-metadata column ---


def test_column_equality(json_session):
    assert _query_json_names(json_session, "name = 'alpha'") == {"alpha"}


def test_column_in(json_session):
    assert _query_json_names(json_session, "name IN ('alpha', 'beta')") == {
        "alpha",
        "beta",
    }


def test_column_datetime_ordering(json_session):
    assert _query_json_names(
        json_session, "created_at > date('2026-01-01T00:00:00Z')"
    ) == {"beta"}
    assert _query_json_names(
        json_session, "created_at >= date('2026-01-01T00:00:00Z')"
    ) == {"alpha", "beta"}


@pytest.mark.parametrize(
    "filter_str",
    [
        "created_at > '2026-01-01T00:00:00Z'",
        "created_at = '2026-01-01T00:00:00Z'",
        "created_at > 5",
        "created_at IN (1, 2)",
    ],
)
def test_column_datetime_rejects_non_datetime_value(json_session, filter_str):
    """A datetime column takes a date() literal; any other value type is
    rejected at compile time rather than handed to the database."""
    with pytest.raises(ValueError, match="expected date"):
        _query_json_names(json_session, filter_str)


def test_column_non_datetime_rejects_datetime_value(json_session):
    with pytest.raises(ValueError, match="expected a quoted string"):
        _query_json_names(json_session, "name > date('2026-01-01T00:00:00Z')")


@pytest.mark.parametrize(
    "filter_str",
    [
        "name = 5",
        "name > 1.5",
        "name = true",
        "name IN (1, 2)",
    ],
)
def test_column_string_rejects_non_string_value(json_session, filter_str):
    """A string column takes a quoted value; a number or a boolean is
    rejected at compile time rather than handed to the database."""
    with pytest.raises(ValueError, match="expected a quoted string"):
        _query_json_names(json_session, filter_str)


class _WrappedDateTime(TypeDecorator[datetime]):
    impl = DateTime(timezone=True)
    cache_ok = True


_LITERALS = {
    "bool": "true",
    "int": "5",
    "float": "1.5",
    "str": "'a'",
    "datetime": "date('2026-01-01T00:00:00Z')",
}


@pytest.mark.parametrize(
    ("column_type", "accepted"),
    [
        (DateTime(timezone=True), {"datetime"}),
        (_WrappedDateTime(), {"datetime"}),
        (String(), {"str"}),
        (Enum("a", "b"), {"str"}),
        (Boolean(), {"bool"}),
        (Integer(), {"int", "float"}),
        (BigInteger(), {"int", "float"}),
        (Float(), {"int", "float"}),
        (Numeric(), {"int", "float"}),
        (Uuid(), set()),
    ],
    ids=lambda param: type(param).__name__ if isinstance(param, TypeEngine) else "",
)
@pytest.mark.parametrize("value_type", _LITERALS)
def test_column_takes_only_values_of_its_type(column_type, accepted, value_type):
    """A column takes the values of the type it holds, an int and a float
    counting as one type, and a type that wraps another takes what the
    wrapped type does."""
    expr = parse_filter(f"field = {_LITERALS[value_type]}")
    assert expr is not None

    def resolve_field(_: str):
        return column("field", column_type), "column"

    if value_type in accepted:
        compile_sql_filter(expr, resolve_field)
    else:
        with pytest.raises(ValueError, match="Field 'field'"):
            compile_sql_filter(expr, resolve_field)


@pytest.mark.parametrize(
    ("field", "values", "message"),
    [
        ("name", ["alpha", 5], "expected a quoted string, got int"),
        ("id", [1, "2"], "expected a number, got str"),
        (
            "m.count",
            [5, datetime(2026, 1, 1, tzinfo=UTC)],
            "expected a quoted string, number, or boolean, got datetime",
        ),
    ],
)
def test_in_rejects_a_wrong_value_after_the_first(field, values, message):
    expr = In(field=field, values=cast(Any, values))
    with pytest.raises(ValueError, match=message):
        compile_sql_filter(expr, _resolve_json_field)


def test_column_compares_int_and_float_by_value(json_session):
    assert _query_json_names(json_session, "id = 2.0") == {"beta"}
    assert _query_json_names(json_session, "id < 2.5") == {"alpha", "beta"}
    assert _query_json_names(json_session, "id = 2.5") == set()


def test_json_rejects_datetime_value(json_session):
    """A raw JSON field has no datetime type, so a date() literal there is
    an invalid argument."""
    with pytest.raises(
        ValueError,
        match=r"Field 'm\.count': expected a quoted string, number, or boolean, got datetime",
    ):
        _query_json_names(json_session, "m.count > date('2026-01-01T00:00:00Z')")


# --- Compound ---


def test_json_not_and_compound(json_session):
    result = _query_json_names(json_session, "NOT (m.count > 10 AND m.active = true)")
    assert result == {"alpha", "beta", "delta"}


def test_json_or(json_session):
    assert _query_json_names(json_session, "m.tag = 'a' OR m.tag = 'c'") == {
        "alpha",
        "gamma",
    }


def test_json_not_or_compound(json_session):
    assert _query_json_names(json_session, "NOT (m.tag = 'a' OR m.tag = 'b')") == {
        "gamma",
        "delta",
    }


# --- Error paths ---


def test_unknown_field_raises(json_session):
    with pytest.raises(ValueError, match="Unknown filter field"):
        _query_json_names(json_session, "nonexistent = 1")


def test_unsupported_expr_type():
    with pytest.raises(TypeError, match="Unsupported filter expression type"):
        compile_sql_filter("bad", _resolve_json_field)


# ============================================================================
# Properties JSON ("properties_json" kind) tests — async, SQLite + PostgreSQL
# ============================================================================

_JSON_AUTO = JSON().with_variant(JSONB, "postgresql")


class _PropsBase(DeclarativeBase):
    pass


class _PropsRow(_PropsBase):
    __tablename__ = "test_properties_json_filters"
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    properties = Column(_JSON_AUTO, nullable=False)


def _resolve_properties_json_field(field: str):
    return _PropsRow.properties[field], "properties_json"


@pytest_asyncio.fixture
async def properties_session(sqlalchemy_engine: AsyncEngine):
    """Create tables, seed properties-JSON rows, yield session, then drop tables."""
    async with sqlalchemy_engine.begin() as conn:
        await conn.run_sync(_PropsBase.metadata.create_all)

    est = timezone(timedelta(hours=-5))
    jst = timezone(timedelta(hours=9))

    async with AsyncSession(sqlalchemy_engine) as s:
        s.add_all(
            [
                _PropsRow(
                    name="alpha",
                    properties=encode_properties(
                        {
                            "count": 5,
                            "score": 1.5,
                            "active": True,
                            "tag": "a",
                            "ts": datetime(2024, 1, 10, 12, 0, 0, tzinfo=UTC),
                        }
                    ),
                ),
                _PropsRow(
                    name="beta",
                    properties=encode_properties(
                        {
                            "count": 10,
                            "score": 2.5,
                            "active": False,
                            "tag": "b",
                            "ts": datetime(2024, 3, 15, 8, 0, 0, tzinfo=est),
                        }
                    ),
                ),
                _PropsRow(
                    name="gamma",
                    properties=encode_properties(
                        {
                            "count": 15,
                            "score": 3.5,
                            "active": True,
                            "tag": "c",
                            "ts": datetime(2024, 6, 20, 21, 0, 0, tzinfo=jst),
                        }
                    ),
                ),
                _PropsRow(
                    name="delta",
                    properties=encode_properties(
                        {
                            "count": 20,
                            "score": 4.5,
                            "active": False,
                            "tag": "d",
                            "ts": datetime(2024, 9, 1, 0, 0, 0, tzinfo=UTC),
                        }
                    ),
                ),
                _PropsRow(
                    name="epsilon",
                    properties=encode_properties({"count": 0, "active": True}),
                ),
            ]
        )
        await s.commit()
        yield s

    async with sqlalchemy_engine.begin() as conn:
        await conn.run_sync(_PropsBase.metadata.drop_all)


async def _query_props_names(session: AsyncSession, expr) -> set[str]:
    clause = compile_sql_filter(expr, _resolve_properties_json_field)
    result = await session.execute(select(_PropsRow.name).where(clause))
    return {row[0] for row in result}


class TestPropsJsonIntFilters:
    @pytest.mark.asyncio
    async def test_eq(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("count", "=", 10)
        ) == {"beta"}

    @pytest.mark.asyncio
    async def test_neq(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("count", "!=", 10)
        ) == {
            "alpha",
            "gamma",
            "delta",
            "epsilon",
        }

    @pytest.mark.asyncio
    async def test_gt(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("count", ">", 10)
        ) == {
            "gamma",
            "delta",
        }

    @pytest.mark.asyncio
    async def test_gte(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("count", ">=", 10)
        ) == {
            "beta",
            "gamma",
            "delta",
        }

    @pytest.mark.asyncio
    async def test_lt(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("count", "<", 10)
        ) == {
            "alpha",
            "epsilon",
        }

    @pytest.mark.asyncio
    async def test_lte(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("count", "<=", 10)
        ) == {
            "alpha",
            "beta",
            "epsilon",
        }


class TestPropsJsonFloatFilters:
    @pytest.mark.asyncio
    async def test_gt(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("score", ">", 2.0)
        ) == {
            "beta",
            "gamma",
            "delta",
        }

    @pytest.mark.asyncio
    async def test_lt(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("score", "<", 3.0)
        ) == {
            "alpha",
            "beta",
        }


class TestPropsJsonBoolFilters:
    @pytest.mark.asyncio
    async def test_true(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("active", "=", True)
        ) == {
            "alpha",
            "gamma",
            "epsilon",
        }

    @pytest.mark.asyncio
    async def test_false(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("active", "=", False)
        ) == {
            "beta",
            "delta",
        }


class TestPropsJsonStringFilters:
    @pytest.mark.asyncio
    async def test_eq(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("tag", "=", "a")
        ) == {"alpha"}

    @pytest.mark.asyncio
    async def test_neq(self, properties_session):
        assert await _query_props_names(
            properties_session, Comparison("tag", "!=", "a")
        ) == {
            "beta",
            "gamma",
            "delta",
        }


class TestPropsJsonDatetimeFilters:
    @pytest.mark.asyncio
    async def test_gt(self, properties_session):
        cutoff = datetime(2024, 6, 1, 0, 0, 0, tzinfo=UTC)
        assert await _query_props_names(
            properties_session, Comparison("ts", ">", cutoff)
        ) == {
            "gamma",
            "delta",
        }

    @pytest.mark.asyncio
    async def test_lt(self, properties_session):
        cutoff = datetime(2024, 6, 1, 0, 0, 0, tzinfo=UTC)
        assert await _query_props_names(
            properties_session, Comparison("ts", "<", cutoff)
        ) == {
            "alpha",
            "beta",
        }

    @pytest.mark.asyncio
    async def test_cross_timezone(self, properties_session):
        jst = timezone(timedelta(hours=9))
        cutoff = datetime(2024, 3, 15, 22, 0, 0, tzinfo=jst)  # = 13:00 UTC
        assert await _query_props_names(
            properties_session, Comparison("ts", ">=", cutoff)
        ) == {
            "beta",
            "gamma",
            "delta",
        }


class TestPropsJsonInFilters:
    @pytest.mark.asyncio
    async def test_int_in(self, properties_session):
        assert await _query_props_names(properties_session, In("count", [5, 15])) == {
            "alpha",
            "gamma",
        }

    @pytest.mark.asyncio
    async def test_string_in(self, properties_session):
        assert await _query_props_names(properties_session, In("tag", ["a", "b"])) == {
            "alpha",
            "beta",
        }

    @pytest.mark.asyncio
    async def test_empty_in(self, properties_session):
        assert await _query_props_names(properties_session, In("tag", [])) == set()


class TestPropsJsonIsNullFilter:
    @pytest.mark.asyncio
    async def test_is_null(self, properties_session):
        assert await _query_props_names(properties_session, IsNull("tag")) == {
            "epsilon"
        }


class TestPropsJsonLogicalFilters:
    @pytest.mark.asyncio
    async def test_and(self, properties_session):
        expr = And(Comparison("count", ">", 10), Comparison("active", "=", True))
        assert await _query_props_names(properties_session, expr) == {"gamma"}

    @pytest.mark.asyncio
    async def test_or(self, properties_session):
        expr = Or(Comparison("tag", "=", "a"), Comparison("tag", "=", "c"))
        assert await _query_props_names(properties_session, expr) == {"alpha", "gamma"}

    @pytest.mark.asyncio
    async def test_not(self, properties_session):
        expr = Not(Comparison("count", ">", 10))
        assert await _query_props_names(properties_session, expr) == {
            "alpha",
            "beta",
            "epsilon",
        }

    @pytest.mark.asyncio
    async def test_not_in(self, properties_session):
        expr = Not(In("tag", ["a", "b"]))
        assert await _query_props_names(properties_session, expr) == {"gamma", "delta"}

    @pytest.mark.asyncio
    async def test_compound_not_and(self, properties_session):
        inner = And(Comparison("count", ">", 10), Comparison("active", "=", True))
        assert await _query_props_names(properties_session, Not(inner)) == {
            "alpha",
            "beta",
            "delta",
            "epsilon",
        }


class TestPropsJsonCompileErrors:
    @pytest.mark.asyncio
    async def test_unsupported_operator(self, properties_session):
        with pytest.raises(ValueError, match="Unsupported operator"):
            await _query_props_names(
                properties_session, Comparison("count", cast(Any, "LIKE"), 10)
            )


class TestColumnDatetimeNormalization:
    """Datetime bounds against columns are always normalized to UTC."""

    def test_bounds_are_normalized_to_utc(self):
        bound = datetime(2024, 1, 1, 8, 0, tzinfo=timezone(timedelta(hours=8)))
        column = Column("ts", DateTime(timezone=True))

        def resolve(field: str):
            return column, "column"

        clause = compile_sql_filter(Comparison("ts", "<=", bound), resolve)
        value = clause.right.value
        assert value.hour == 0
        assert value.utcoffset() == timedelta(0)


# ============================================================================
# Raw JSON numbers and booleans over values of every type (#1917)
# ============================================================================


class _MixedBase(DeclarativeBase):
    pass


class _MixedRow(_MixedBase):
    __tablename__ = "test_mixed_type_metadata_filters"
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    json_metadata = Column(_JSON_AUTO, nullable=False)


def _resolve_mixed_field(field: str):
    normalized = field.lower()
    if normalized.startswith("m."):
        return _MixedRow.json_metadata[normalized.split(".", 1)[1]], "json"
    raise ValueError(f"Unknown filter field: {field!r}")


# Every kind of value a row can hold for one key: JSON numbers, booleans,
# null and objects, and strings like the ones the REST API writes.
_MIXED_SIZES: dict[str, Any] = {
    "num_5": 5,
    "num_2": 2,
    "num_1": 1,
    "num_3.5": 3.5,
    "num_neg_2": -2,
    # Decimals that binary floats can't hold exactly: a filter's 0.1 must
    # still equal them where the comparison is NUMERIC (PostgreSQL).
    "num_0.1": 0.1,
    "num_19.99": 19.99,
    "str_5": "5",
    "str_3.5": "3.5",
    "str_neg_2": "-2",
    "str_0.1": "0.1",
    "str_19.99": "19.99",
    "str_point_5": ".5",
    "str_5_point": "5.",
    "str_1e3": "1e3",
    "str_large": "large",
    "str_3abc": "3abc",
    "str_empty": "",
    "str_space_5": " 5",
    "str_newline_5": "5\n",
    "str_overflow": "1e999999",
    # SQLite reads a three-digit exponent like this as 0 and PostgreSQL as
    # a tiny number, so it isn't a number to either.
    "str_tiny": "1e-999",
    "str_too_long": "1" * 101,
    "str_longest": "9" * 97 + "e99",
    # A space and digits from outside ASCII, which a CJK input method can
    # type: the numeric cast accepts only ASCII ones.
    "str_ideographic_space": "5\u3000",
    "str_fullwidth": "\uff11\uff12\uff13",
    "bool_true": True,
    "bool_false": False,
    "str_true": "true",
    "str_FALSE": "FALSE",
    "null": None,
    "object": {"size": 5},
}


@pytest_asyncio.fixture
async def mixed_session(sqlalchemy_engine):
    """Rows whose `size` holds a value of every type; `rank` is 1 but once."""
    async with sqlalchemy_engine.begin() as conn:
        await conn.run_sync(_MixedBase.metadata.create_all)

    async with AsyncSession(sqlalchemy_engine) as s:
        s.add_all(
            [
                _MixedRow(
                    name=name,
                    json_metadata={"size": size, "rank": 2 if name == "num_5" else 1},
                )
                for name, size in _MIXED_SIZES.items()
            ]
        )
        s.add(_MixedRow(name="missing", json_metadata={"rank": 1}))
        await s.commit()
        yield s


async def _query_mixed_names(session: AsyncSession, filter_str: str) -> set[str]:
    expr = parse_filter(filter_str)
    clause = compile_sql_filter(expr, _resolve_mixed_field)
    stmt = select(_MixedRow.name).where(clause)
    return {row[0] for row in (await session.execute(stmt))}


# The rows that hold a number, as a JSON number or as numeric text, and
# that number. Every other row matches no number filter, negated or not.
_NUMBERS: dict[str, float] = {
    "num_5": 5,
    "num_2": 2,
    "num_1": 1,
    "num_3.5": 3.5,
    "num_neg_2": -2,
    "num_0.1": 0.1,
    "num_19.99": 19.99,
    "str_5": 5,
    "str_3.5": 3.5,
    "str_neg_2": -2,
    "str_0.1": 0.1,
    "str_19.99": 19.99,
    "str_point_5": 0.5,
    "str_5_point": 5,
    "str_1e3": 1000,
    "str_longest": 1e196,
}


def _numbers(test: Callable[[float], bool]) -> set[str]:
    return {name for name, number in _NUMBERS.items() if test(number)}


# Each filter has one expected answer, and runs on SQLite and on
# PostgreSQL, so the two databases must agree on every value.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filter_str", "expected"),
    [
        ("m.size > 3", _numbers(lambda n: n > 3)),
        ("m.size > 3.0", _numbers(lambda n: n > 3)),
        ("m.size >= 5", _numbers(lambda n: n >= 5)),
        ("m.size < 3", _numbers(lambda n: n < 3)),
        ("m.size <= 2", _numbers(lambda n: n <= 2)),
        ("m.size = 5", _numbers(lambda n: n == 5)),
        ("m.size = 1", _numbers(lambda n: n == 1)),
        ("m.size = 0", set()),
        ("m.size != 5", _numbers(lambda n: n != 5)),
        ("NOT m.size > 3", _numbers(lambda n: not n > 3)),
        ("m.size IN (2, 5)", _numbers(lambda n: n in (2, 5))),
        ("m.size NOT IN (2, 5)", _numbers(lambda n: n not in (2, 5))),
        ("m.size > 3 AND m.rank = 1", _numbers(lambda n: n > 3) - {"num_5"}),
        ("m.size = 0.1", {"num_0.1", "str_0.1"}),
        ("m.size != 0.1", _numbers(lambda n: n != 0.1)),
        ("m.size >= 0.1", _numbers(lambda n: n >= 0.1)),
        ("m.size <= 0.1", _numbers(lambda n: n <= 0.1)),
        ("m.size = 19.99", {"num_19.99", "str_19.99"}),
        ("m.size != 19.99", _numbers(lambda n: n != 19.99)),
        ("m.size >= 19.99", _numbers(lambda n: n >= 19.99)),
        ("m.size <= 19.99", _numbers(lambda n: n <= 19.99)),
        ("m.size = true", {"bool_true", "str_true"}),
        ("m.size = false", {"bool_false", "str_FALSE"}),
        ("m.size != true", {"bool_false", "str_FALSE"}),
        ("NOT m.size = false", {"bool_true", "str_true"}),
        ("m.size = 'large'", {"str_large"}),
        ("m.size IS NULL", {"null", "missing"}),
    ],
)
async def test_raw_json_literal_matches_only_values_of_its_type(
    mixed_session, filter_str, expected
):
    assert await _query_mixed_names(mixed_session, filter_str) == expected


@pytest_asyncio.fixture
async def rest_session(sqlalchemy_engine):
    """Rows shaped like REST-written metadata: every value a string (#1932)."""
    async with sqlalchemy_engine.begin() as conn:
        await conn.run_sync(_MixedBase.metadata.create_all)

    async with AsyncSession(sqlalchemy_engine) as s:
        s.add_all(
            [
                _MixedRow(name="str_123", json_metadata={"user_id": "123"}),
                _MixedRow(name="str_45", json_metadata={"user_id": "45"}),
                _MixedRow(name="str_text", json_metadata={"user_id": "abc"}),
            ]
        )
        await s.commit()
        yield s


class TestNumericLiteralOverStringMetadata:
    @pytest.mark.asyncio
    async def test_documented_example_finds_numeric_string(self, rest_session):
        # The API documents `metadata.user_id=123` (Examples.FILTER_MEM) while
        # the REST API stores metadata values as strings; the numeric literal
        # must still find the stored "123".
        assert await _query_mixed_names(rest_session, "m.user_id = 123") == {"str_123"}

    @pytest.mark.asyncio
    async def test_ordering_compares_numeric_strings_numerically(self, rest_session):
        assert await _query_mixed_names(rest_session, "m.user_id > 100") == {"str_123"}

    @pytest.mark.asyncio
    async def test_non_numeric_string_excluded_without_error(self, rest_session):
        # A cast would read "abc" as 0 on SQLite and match it here.
        assert await _query_mixed_names(rest_session, "m.user_id < 100") == {"str_45"}
