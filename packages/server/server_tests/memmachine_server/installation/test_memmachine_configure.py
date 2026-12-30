from pathlib import Path
from unittest.mock import patch

import pytest

from memmachine_server.common.configuration import Configuration
from memmachine_server.installation import memmachine_configure


@pytest.fixture(autouse=True)
def home_directory(tmp_path, monkeypatch) -> Path:
    """Keep the written configuration inside tmp_path."""
    home = tmp_path / "home"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


@patch.object(memmachine_configure, "setup_nltk")
@patch(
    "builtins.input",
    side_effect=lambda question: "key" if "API key" in question else "",
)
def test_main_writes_a_configuration_that_loads(
    mock_input, mock_setup_nltk, home_directory
):
    memmachine_configure.main()

    configuration_path = home_directory / ".config" / "memmachine" / "cfg.yml"
    assert Configuration.load_yml_file(str(configuration_path))
    mock_setup_nltk.assert_called_once()


@patch("builtins.input", side_effect=KeyboardInterrupt)
def test_main_exits_with_130_when_interrupted(mock_input):
    with pytest.raises(SystemExit) as exit_info:
        memmachine_configure.main()

    assert exit_info.value.code == 130
