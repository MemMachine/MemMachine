"""Tests for the MemMachine command line client."""

import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests
from pydantic import BaseModel

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from memmachine_client import cli


class CliResult(BaseModel):
    """Small Pydantic test result."""

    uid: str


def test_pyproject_installs_command_name():
    """Editable installs should expose the documented mem-cli command."""
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )

    assert pyproject["project"]["scripts"]["mem-cli"] == ("memmachine_client.cli:main")


def test_build_client_uses_args_over_environment(monkeypatch):
    """Command arguments should override environment variables."""
    monkeypatch.setenv("MEMORY_BACKEND_URL", "http://env:8080")
    monkeypatch.setenv("MEMMACHINE_API_KEY", "env-key")
    monkeypatch.setenv("MEMMACHINE_TIMEOUT", "10")
    monkeypatch.setenv("MEMMACHINE_MAX_RETRIES", "2")

    args = cli.build_parser().parse_args(
        [
            "--base-url",
            "http://arg:8080",
            "--api-key",
            "arg-key",
            "--timeout",
            "20",
            "--max-retries",
            "4",
            "health",
        ]
    )

    client = cli.build_client(args)

    assert client.base_url == "http://arg:8080"
    assert client.api_key == "arg-key"
    assert client.timeout == 20
    assert client.max_retries == 4


def test_build_client_requires_base_url(monkeypatch):
    """The CLI should fail clearly when base_url is unavailable."""
    monkeypatch.delenv("MEMORY_BACKEND_URL", raising=False)

    args = cli.build_parser().parse_args(["health"])

    with pytest.raises(SystemExit) as exc:
        cli.build_client(args)

    assert exc.value.code == 2


def test_parser_help_uses_installed_command_name(capsys):
    """Help output should match the documented console script."""
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--help"])

    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("usage: mem-cli ")


def test_custom_errors_use_parser_program_name(monkeypatch, capsys):
    """Custom errors should use the same program name as argparse."""
    monkeypatch.delenv("MEMORY_BACKEND_URL", raising=False)

    args = cli.build_parser().parse_args(["health"])

    with pytest.raises(SystemExit) as exc:
        cli.build_client(args)

    assert exc.value.code == 2
    assert capsys.readouterr().err == (
        "mem-cli: error: --base-url or MEMORY_BACKEND_URL is required\n"
    )


def test_health_command_prints_json(capsys):
    """The health command should call the underlying client."""
    client = Mock()
    client.health_check.return_value = {"status": "healthy"}

    result = cli.run_command(client, cli.build_parser().parse_args(["health"]))

    assert result == 0
    client.health_check.assert_called_once_with(timeout=None)
    assert capsys.readouterr() == ('{\n  "status": "healthy"\n}\n', "")


def _http_error(status_code: int, body: bytes) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    response.raw = io.BytesIO(body)
    return requests.HTTPError(f"{status_code} Server Error", response=response)


def test_health_command_prints_503_body_on_stdout(capsys):
    """A 503 readiness body is the command's answer, with a failing exit code."""
    client = Mock()
    client.health_check.side_effect = _http_error(
        503, b'{"status": "unhealthy", "stores": []}'
    )

    result = cli.run_command(client, cli.build_parser().parse_args(["health"]))

    assert result == 1
    assert capsys.readouterr() == (
        '{\n  "status": "unhealthy",\n  "stores": []\n}\n',
        "",
    )


@pytest.mark.parametrize(
    "error",
    [
        requests.ConnectionError("Connection refused"),
        _http_error(500, b'{"detail": "boom"}'),
        _http_error(503, b"<html>Service Unavailable</html>"),
        _http_error(503, b'{"message": "Service Unavailable"}'),
    ],
    ids=["unreachable", "other-status", "503-not-json", "503-not-readiness"],
)
def test_health_command_reports_failure_without_body_on_stderr(error, capsys):
    """A failure with no readiness body is one line on stderr, not a traceback."""
    client = Mock()
    client.health_check.side_effect = error

    result = cli.run_command(client, cli.build_parser().parse_args(["health"]))

    assert result == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err == f"mem-cli: error: health check failed: {error}\n"


@patch("memmachine_client.cli.MemMachineClient")
def test_main_returns_1_and_closes_client_when_health_check_fails(
    mock_client_class, monkeypatch
):
    monkeypatch.setenv("MEMORY_BACKEND_URL", "http://localhost:8080")
    client = Mock()
    client.health_check.side_effect = _http_error(503, b'{"status": "unhealthy"}')
    mock_client_class.return_value = client

    assert cli.main(["health"]) == 1
    client.close.assert_called_once_with()


def test_memory_add_uses_env_project_context(monkeypatch, capsys):
    """Memory commands should accept project context from the environment."""
    monkeypatch.setenv("MEMMACHINE_ORG_ID", "env-org")
    monkeypatch.setenv("MEMMACHINE_PROJECT_ID", "env-project")
    client = Mock()
    project = Mock()
    memory = Mock()
    memory.add.return_value = [CliResult(uid="mem-1")]
    project.memory.return_value = memory
    client.get_project.return_value = project

    args = cli.build_parser().parse_args(
        ["memory", "add", "hello", "--metadata", "user_id=user-1"]
    )

    exit_code = cli.run_command(client, args)

    assert exit_code == 0
    client.get_project.assert_called_once_with(
        org_id="env-org",
        project_id="env-project",
        timeout=None,
    )
    project.memory.assert_called_once_with(metadata={"user_id": "user-1"})
    memory.add.assert_called_once_with(
        "hello",
        role="",
        producer=None,
        produced_for=None,
        metadata=None,
        timeout=None,
    )
    assert capsys.readouterr().out == '[\n  {\n    "uid": "mem-1"\n  }\n]\n'


@pytest.mark.parametrize(
    ("argv", "memory_method"),
    [
        (["memory", "search", "hello"], "search"),
        (["memory", "list"], "list"),
        (["memory", "delete-episodic", "--id", "episode-1"], "delete_episodic"),
        (["memory", "delete-semantic", "--id", "semantic-1"], "delete_semantic"),
    ],
)
def test_memory_subcommands_use_env_project_context(
    argv, memory_method, monkeypatch, capsys
):
    """Memory subcommands should resolve project context through the shared helper."""
    monkeypatch.setenv("MEMMACHINE_ORG_ID", "env-org")
    monkeypatch.setenv("MEMMACHINE_PROJECT_ID", "env-project")
    client = Mock()
    project = Mock()
    memory = Mock()
    getattr(memory, memory_method).return_value = (
        True if memory_method.startswith("delete_") else []
    )
    project.memory.return_value = memory
    client.get_project.return_value = project

    args = cli.build_parser().parse_args(argv)

    assert cli.run_command(client, args) == 0
    client.get_project.assert_called_once_with(
        org_id="env-org",
        project_id="env-project",
        timeout=None,
    )
    project.memory.assert_called_once_with(metadata={})
    assert capsys.readouterr().out


def test_delete_episodic_cli_with_ids_only(monkeypatch, capsys):
    """Batch-only CLI deletion should omit the single episodic ID."""
    monkeypatch.setenv("MEMMACHINE_ORG_ID", "env-org")
    monkeypatch.setenv("MEMMACHINE_PROJECT_ID", "env-project")
    client = Mock()
    memory = client.get_project.return_value.memory.return_value
    memory.delete_episodic.return_value = True
    episode_id = "550e8400-e29b-41d4-a716-446655440001"
    args = cli.build_parser().parse_args(
        ["memory", "delete-episodic", "--ids", episode_id]
    )

    assert cli.run_command(client, args) == 0
    memory.delete_episodic.assert_called_once_with(
        episodic_id=None, episodic_ids=[episode_id], timeout=None
    )
    assert capsys.readouterr().out


def test_delete_semantic_cli_with_ids_only(monkeypatch, capsys):
    """The semantic command should retain its empty single-ID default."""
    monkeypatch.setenv("MEMMACHINE_ORG_ID", "env-org")
    monkeypatch.setenv("MEMMACHINE_PROJECT_ID", "env-project")
    client = Mock()
    memory = client.get_project.return_value.memory.return_value
    memory.delete_semantic.return_value = True
    args = cli.build_parser().parse_args(
        ["memory", "delete-semantic", "--ids", "semantic-1"]
    )

    assert cli.run_command(client, args) == 0
    memory.delete_semantic.assert_called_once_with(
        semantic_id="", semantic_ids=["semantic-1"], timeout=None
    )
    assert capsys.readouterr().out


def test_projects_create_uses_env_project_context(monkeypatch, capsys):
    """Project create should accept project context from the environment."""
    monkeypatch.setenv("MEMMACHINE_ORG_ID", "env-org")
    monkeypatch.setenv("MEMMACHINE_PROJECT_ID", "env-project")
    client = Mock()
    project = Mock(
        org_id="env-org",
        project_id="env-project",
        description="",
        config={},
    )
    client.create_project.return_value = project

    args = cli.build_parser().parse_args(["projects", "create"])

    exit_code = cli.run_command(client, args)

    assert exit_code == 0
    client.create_project.assert_called_once_with(
        org_id="env-org",
        project_id="env-project",
        description="",
        embedder="",
        reranker="",
        timeout=None,
    )
    assert capsys.readouterr().out == (
        "{\n"
        '  "config": {},\n'
        '  "description": "",\n'
        '  "org_id": "env-org",\n'
        '  "project_id": "env-project"\n'
        "}\n"
    )


def test_projects_list_passes_organization_to_client(capsys):
    client = Mock()
    client.list_projects.return_value = []
    args = cli.build_parser().parse_args(["projects", "list", "--org-id", "org1"])

    assert cli.run_command(client, args) == 0
    client.list_projects.assert_called_once_with("org1", timeout=None)
    assert capsys.readouterr().out == "[]\n"


def test_projects_list_prints_whether_each_project_is_live(capsys):
    client = Mock()
    client.list_projects.return_value = [
        Mock(org_id="org1", project_id="pending", description="", live=False)
    ]
    args = cli.build_parser().parse_args(["projects", "list", "--org-id", "org1"])

    assert cli.run_command(client, args) == 0
    assert json.loads(capsys.readouterr().out) == [
        {
            "org_id": "org1",
            "project_id": "pending",
            "description": "",
            "live": False,
        }
    ]


@patch("memmachine_client.cli.MemMachineClient")
def test_main_closes_client(mock_client_class, monkeypatch):
    """The top-level entry point should close the client after command execution."""
    monkeypatch.setenv("MEMORY_BACKEND_URL", "http://localhost:8080")
    client = Mock()
    client.health_check.return_value = {"status": "healthy"}
    mock_client_class.return_value = client

    exit_code = cli.main(["health"])

    assert exit_code == 0
    client.close.assert_called_once_with()
