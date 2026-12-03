import copy
import pickle
import re
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from memmachine_server.common import optional_dependencies
from memmachine_server.common.optional_dependencies import (
    MissingExtraError,
    missing_distributions,
    requires_extra,
)

_SERVER = Path(__file__).parents[3]
_SERVER_PYPROJECT = _SERVER / "pyproject.toml"
_SERVER_SOURCE = _SERVER / "src" / "memmachine_server"
_META_PYPROJECT = _SERVER.parent / "meta" / "pyproject.toml"

_REQUIRES = [
    "openai>=2.21.0",
    "tzdata>=2024.1; sys_platform == 'win32' or sys_platform != 'win32'",
    'boto3>=1.40.40; extra == "bedrock"',
    'langchain-aws>=0.2.33; extra == "bedrock"',
    'asyncpg>=0.31.0; extra == "postgres"',
    'pgvector>=0.4.2; extra == "pgvector"',
    'memmachine-server[postgres]; extra == "pgvector"',
    'cohere>=5.20.0; extra == "cohere"',
]


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Fake metadata for memmachine-server; add a name to mark it installed."""
    names = {"openai", "tzdata"}

    def requires(distribution_name: str) -> list[str]:
        assert distribution_name == "memmachine-server"
        return _REQUIRES

    def distribution(distribution_name: str) -> object:
        if distribution_name not in names:
            raise metadata.PackageNotFoundError(distribution_name)
        return object()

    monkeypatch.setattr(optional_dependencies.metadata, "requires", requires)
    monkeypatch.setattr(optional_dependencies.metadata, "distribution", distribution)
    return names


def test_missing_module_of_the_extra_names_the_extra(installed: set[str]):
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


@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, lambda error: pickle.loads(pickle.dumps(error))],
    ids=["copy", "pickle"],
)
def test_error_survives_copy_and_pickle(duplicate):
    error = MissingExtraError(
        extra="cohere", provider="Cohere reranker 'c'", module="cohere"
    )
    error.add_note("while building resources")

    duplicated = duplicate(error)

    assert type(duplicated) is MissingExtraError
    assert str(duplicated) == str(error)
    assert (duplicated.extra, duplicated.provider, duplicated.name) == (
        "cohere",
        "Cohere reranker 'c'",
        "cohere",
    )
    assert duplicated.__notes__ == ["while building resources"]


def test_missing_submodule_of_the_extra_names_the_extra(installed: set[str]):
    with (
        pytest.raises(MissingExtraError) as exc_info,
        requires_extra("bedrock", "Amazon Bedrock embedder 'e'"),
    ):
        raise ModuleNotFoundError(
            "No module named 'botocore.config'", name="botocore.config"
        )

    assert exc_info.value.name == "botocore"


def test_missing_module_with_the_extra_installed_is_reraised_unchanged(
    installed: set[str],
):
    installed.update({"asyncpg"})
    original = ModuleNotFoundError("No module named 'aiomysql'", name="aiomysql")
    with (
        pytest.raises(ModuleNotFoundError) as exc_info,
        requires_extra("postgres", "SQL database 'db'"),
    ):
        raise original

    assert exc_info.value is original
    assert not isinstance(exc_info.value, MissingExtraError)


def test_missing_module_without_package_metadata_is_reraised_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    def requires(distribution_name: str) -> list[str]:
        raise metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(optional_dependencies.metadata, "requires", requires)
    original = ModuleNotFoundError("No module named 'cohere'", name="cohere")
    with (
        pytest.raises(ModuleNotFoundError) as exc_info,
        requires_extra("cohere", "Cohere reranker 'c'"),
    ):
        raise original

    assert exc_info.value is original


def test_other_errors_pass_through(installed: set[str]):
    with (
        pytest.raises(ValueError, match="boom"),
        requires_extra("cohere", "Cohere reranker 'c'"),
    ):
        raise ValueError("boom")


def test_missing_distributions_lists_only_the_extras_libraries(installed: set[str]):
    assert missing_distributions("bedrock") == ["boto3", "langchain-aws"]

    installed.add("boto3")
    assert missing_distributions("bedrock") == ["langchain-aws"]

    installed.add("langchain-aws")
    assert missing_distributions("bedrock") == []


def test_missing_distributions_follows_an_extra_that_includes_another(
    installed: set[str],
):
    assert sorted(missing_distributions("pgvector")) == ["asyncpg", "pgvector"]


def test_every_extra_named_in_the_source_is_declared():
    extras = set(
        tomllib.loads(_SERVER_PYPROJECT.read_text(encoding="utf-8"))["project"][
            "optional-dependencies"
        ]
    )
    named = {
        match
        for path in _SERVER_SOURCE.rglob("*.py")
        for match in re.findall(
            r'requires_extra\(\s*"([^"]+)"', path.read_text(encoding="utf-8")
        )
    }

    assert named, "no requires_extra call found"
    assert named <= extras, f"undeclared extras: {sorted(named - extras)}"


def test_installed_metadata_lists_each_extras_libraries():
    try:
        metadata.distribution("memmachine-server")
    except metadata.PackageNotFoundError:
        pytest.skip("memmachine-server is not installed")

    declared = tomllib.loads(_SERVER_PYPROJECT.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    for extra, requirements in declared.items():
        expected = {Requirement(line).name for line in requirements}
        found = {
            requirement.name
            for requirement in optional_dependencies._extra_requirements(extra)
        }
        assert found == expected, (
            f"installed metadata for [{extra}] is out of date; reinstall memmachine-server"
        )


def test_meta_package_mirrors_every_extra_of_the_server():
    server_extras = tomllib.loads(_SERVER_PYPROJECT.read_text(encoding="utf-8"))[
        "project"
    ]["optional-dependencies"]
    meta_extras = tomllib.loads(_META_PYPROJECT.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]

    assert meta_extras == {
        extra: [f"memmachine-server[{extra}]"] for extra in server_extras
    }
