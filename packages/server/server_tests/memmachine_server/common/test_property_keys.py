"""Tests for the reserved property key namespace."""

import pytest

from memmachine_server.common.property_keys import (
    PROPERTY_KEY_MAX_BYTES,
    RESERVED_PROPERTY_KEY_PREFIX,
    is_reserved_property_key,
    is_valid_property_key,
    reserved_property_key,
    validate_property_key,
    validate_user_property_key,
)
from memmachine_server.common.vector_store.data_types import (
    IDENTIFIER_MAX_BYTES,
    is_valid_identifier,
)


def test_reserved_key_is_prefix_system_field():
    assert reserved_property_key("em", "timestamp") == "memmachine_em_timestamp"
    assert is_reserved_property_key("memmachine_em_timestamp")
    assert not is_reserved_property_key("timestamp")


def test_a_system_s_reserved_keys_are_those_it_builds():
    key = reserved_property_key("em", "timestamp")
    assert is_reserved_property_key(key, system="em")
    assert not is_reserved_property_key(key, system="e")
    assert not is_reserved_property_key(key, system="ltm")
    assert not is_reserved_property_key("timestamp", system="em")


def test_reserved_key_overrunning_the_budget_fails_at_build_time():
    with pytest.raises(ValueError, match="naming contract"):
        reserved_property_key("event", "a_field_name_far_too_long_for_it")


def test_user_key_in_the_reserved_namespace_is_rejected():
    with pytest.raises(ValueError, match="reserved"):
        validate_user_property_key(f"{RESERVED_PROPERTY_KEY_PREFIX}mine")


@pytest.mark.parametrize("key", ["Color", "m.color", "a" * 33, ""])
def test_user_key_outside_the_naming_contract_is_rejected(key):
    with pytest.raises(ValueError, match=r"\[a-z0-9_\]"):
        validate_user_property_key(key)


@pytest.mark.parametrize("key", ["color", "_episode_uid", "a" * PROPERTY_KEY_MAX_BYTES])
def test_legal_user_key_passes(key):
    assert is_valid_property_key(key)
    validate_property_key(key)
    validate_user_property_key(key)


@pytest.mark.parametrize(
    "key",
    ["Color", "m.color", "trailing_newline\n", "a" * (PROPERTY_KEY_MAX_BYTES + 1), ""],
)
def test_invalid_property_key_is_rejected(key):
    assert not is_valid_property_key(key)
    with pytest.raises(ValueError, match=r"\[a-z0-9_\]"):
        validate_property_key(key)


def test_property_key_contract_fits_vector_store_identifier_contract():
    """
    Unmapped property keys pass straight into vector stores.

    Keep `property_keys.py` free of any implementation dependency on
    `vector_store`, while verifying here that legal property keys stay within
    what vector stores accept (unless a mapping layer is added when widening).
    """
    assert PROPERTY_KEY_MAX_BYTES <= IDENTIFIER_MAX_BYTES
    for key in (
        "abcdefghijklmnopqrstuvwxyz",
        "0123456789_",
        "a" * PROPERTY_KEY_MAX_BYTES,
    ):
        assert is_valid_property_key(key)
        assert is_valid_identifier(key)
