"""Tests for the HTTP app's lifespan."""

import asyncio
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI

from memmachine_server.common.configuration import ServerConf
from memmachine_server.common.metrics_factory import MetricsFactory
from memmachine_server.server.api_v2 import mcp


def _keep_the_loop_busy(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pass


@asynccontextmanager
async def _blocking_startup() -> AsyncGenerator[None, None]:
    # Startup awaits I/O, letting other tasks run, before it blocks the loop.
    await asyncio.sleep(0.05)
    _keep_the_loop_busy(0.3)
    yield


@asynccontextmanager
async def _no_op_lifespan(_application: FastAPI) -> AsyncGenerator[None, None]:
    yield


@pytest.fixture
def lag(monkeypatch) -> MagicMock:
    """The lag histogram of a lifespan that starts no resources of its own."""
    lag = MagicMock()
    metrics_factory = MagicMock(spec=MetricsFactory)
    metrics_factory.get_histogram.return_value = lag

    async def get_metrics_factory(_name: str) -> MetricsFactory:
        return metrics_factory

    monkeypatch.setattr(
        mcp.ResourceManagerImpl, "get_metrics_factory", get_metrics_factory
    )
    monkeypatch.setattr(mcp, "mcp_app", MagicMock(lifespan=_no_op_lifespan))
    monkeypatch.setattr(mcp, "install_sigusr1_handler", lambda: None)
    monkeypatch.setattr(mcp, "dump_traceback", lambda: None)
    return lag


@pytest.mark.asyncio
async def test_blocking_startup_work_is_not_reported_as_lag(monkeypatch, lag):
    monkeypatch.setattr(mcp, "global_memory_lifespan", _blocking_startup)

    async with mcp.mcp_http_lifespan(FastAPI()):
        await asyncio.sleep(0.25)

    observed = [observation.args[0] for observation in lag.observe.call_args_list]
    assert observed
    assert max(observed) < 0.1


@pytest.mark.asyncio
@pytest.mark.usefixtures("lag")
@pytest.mark.parametrize("include_traceback", [False, True])
async def test_app_includes_tracebacks_in_errors_as_configured(
    monkeypatch, include_traceback
):
    mem_machine = AsyncMock()
    mem_machine.resource_manager.config.server = ServerConf(
        include_traceback_in_errors=include_traceback
    )
    monkeypatch.setattr(mcp, "mem_machine", None)
    monkeypatch.setattr(mcp, "initialize_resource", AsyncMock(return_value=mem_machine))
    app = FastAPI()

    async with mcp.mcp_http_lifespan(app):
        assert app.state.include_traceback_in_errors is include_traceback
