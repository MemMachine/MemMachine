"""MemMachine configuration script."""

import logging
import sys
from pathlib import Path

from memmachine_server import setup_nltk
from memmachine_server.installation.configuration_wizard import (
    ConfigurationWizard,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Execute the MemMachine installation and configuration script."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )
    try:
        configure_memmachine()
        setup_nltk()
        logger.info("MemMachine setup complete.")
        logger.info(
            "Once the configured databases are running, use 'memmachine-server "
            "prepare' to create their schema, then 'memmachine-server' to start "
            "the API server."
        )
    except KeyboardInterrupt:
        logger.warning("Configuration cancelled by user.")
        sys.exit(130)  # Standard exit code for Ctrl+C
    except RuntimeError:
        logger.exception("Configuration failed")
        sys.exit(1)


def configure_memmachine() -> None:
    """Ask for the configuration and write it to the MemMachine configuration directory."""
    ConfigurationWizard(
        ConfigurationWizard.Params(
            destination=get_memmachine_config_dir(),
            prompt=True,
        )
    ).run_wizard()


def get_memmachine_config_dir() -> str:
    """Get the MemMachine configuration directory path."""
    return str(Path("~/.config/memmachine").expanduser())


if __name__ == "__main__":
    main()
