import tomllib
from pathlib import Path

import pytest

from memmachine_server.common.optional_dependencies import (
    EXTRA_MODULES,
    MissingExtraError,
    requires_extra,
)

_SERVER_PYPROJECT = Path(__file__).parents[3] / "pyproject.toml"


def test_missing_module_of_the_extra_names_the_extra():
    with (
        pytest.raises(MissingExtraError) as exc_info,
        requires_extra("bedrock", "Amazon Bedrock reranker 'r'"),
    ):
        raise ModuleNotFoundError("No module named 'boto3'", name="boto3")

    error = exc_info.value
    assert isinstance(error, ImportError)
    assert error.extra == "bedrock"
    assert error.name == "boto3"
    assert str(error) == (
        "boto3 is required for Amazon Bedrock reranker 'r'. "
        'Install it with: pip install "memmachine-server[bedrock]"'
    )
    assert isinstance(error.__cause__, ModuleNotFoundError)


def test_missing_submodule_of_the_extra_names_the_extra():
    with (
        pytest.raises(MissingExtraError) as exc_info,
        requires_extra("bedrock", "Amazon Bedrock embedder 'e'"),
    ):
        raise ModuleNotFoundError(
            "No module named 'botocore.config'", name="botocore.config"
        )

    assert exc_info.value.name == "botocore"


def test_missing_module_outside_the_extra_is_reraised_unchanged():
    original = ModuleNotFoundError("No module named 'aiomysql'", name="aiomysql")
    with (
        pytest.raises(ModuleNotFoundError) as exc_info,
        requires_extra("postgres", "SQL database 'db'"),
    ):
        raise original

    assert exc_info.value is original
    assert not isinstance(exc_info.value, MissingExtraError)


def test_other_errors_pass_through():
    with (
        pytest.raises(ValueError, match="boom"),
        requires_extra("cohere", "Cohere reranker 'c'"),
    ):
        raise ValueError("boom")


def test_every_extra_of_the_server_has_its_modules_listed():
    pyproject = tomllib.loads(_SERVER_PYPROJECT.read_text(encoding="utf-8"))
    extras = set(pyproject["project"]["optional-dependencies"])

    assert set(EXTRA_MODULES) == extras
