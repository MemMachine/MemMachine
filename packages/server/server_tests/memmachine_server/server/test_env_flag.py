"""Tests for the MEMMACHINE_CONFIG_API environment flag parsing.

pydantic parses the value, so the accepted spellings are pydantic's boolean
words and anything unrecognized raises pydantic.ValidationError, which stops
the server from starting rather than silently mounting the configuration API.
"""

import pydantic
import pytest

from memmachine_server.server.app import _env_flag

ENV_VAR = "MEMMACHINE_CONFIG_API"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("False", False),
        ("FALSE", False),
        ("no", False),
        ("No", False),
        ("off", False),
        ("OFF", False),
        ("1", True),
        ("true", True),
        ("True", True),
        ("yes", True),
        ("on", True),
    ],
)
def test_env_flag(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv(ENV_VAR, value)
    assert _env_flag(ENV_VAR) is expected


@pytest.mark.parametrize(
    "value",
    [
        " 0 ",  # pydantic does not strip whitespace
        "disabled",
        "flase",
    ],
)
def test_env_flag_unrecognized_value_is_an_error(monkeypatch, value):
    monkeypatch.setenv(ENV_VAR, value)
    with pytest.raises(pydantic.ValidationError):
        _env_flag(ENV_VAR)
