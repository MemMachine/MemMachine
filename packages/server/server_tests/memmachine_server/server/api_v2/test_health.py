import asyncio
import gc
import logging
import sys
import time
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from memmachine_common.api.doc import RouterDoc
from memmachine_common.api.spec import StoreHealth, StoreKind, StoreStatus
from sqlalchemy.ext.asyncio import create_async_engine

from memmachine_server.common.configuration.database_conf import (
    DatabasesConf,
    Neo4jConf,
    QdrantConf,
    SqlAlchemyConf,
    SQLiteVectorStoreConf,
)
from memmachine_server.common.resource_manager.database_manager import DatabaseManager
from memmachine_server.server.api_v2.health import (
    STORE_CHECK_DEADLINE_SECONDS,
    STORE_CHECK_REUSE_SECONDS,
    StoreHealthChecker,
)
from server_tests.memmachine_server.common.configuration.helm_default_configuration import (
    helm_default_configuration,
)


def _empty_manager() -> DatabaseManager:
    return DatabaseManager(DatabasesConf())


def _checker(
    manager: DatabaseManager,
    *,
    deadline_seconds: float = STORE_CHECK_DEADLINE_SECONDS,
    reuse_seconds: float = STORE_CHECK_REUSE_SECONDS,
) -> StoreHealthChecker:
    """A checker for which every database the manager is configured with is required."""
    conf = manager.conf
    in_use = {
        *conf.relational_db_confs,
        *conf.neo4j_confs,
        *conf.nebula_graph_confs,
        *conf.qdrant_confs,
        *conf.milvus_confs,
    }
    return StoreHealthChecker(
        manager,
        required_database_ids=lambda: in_use,
        optional_database_ids=frozenset,
        deadline_seconds=deadline_seconds,
        reuse_seconds=reuse_seconds,
    )


def _qdrant_client(get_collections: AsyncMock | None = None) -> AsyncMock:
    client = AsyncMock()
    client.get_collections = get_collections or AsyncMock(return_value=[])
    return client


def _neo4j_driver(run: AsyncMock) -> MagicMock:
    driver = MagicMock()
    driver.close = AsyncMock()
    session = AsyncMock()
    session.run = run
    driver.session.return_value.__aenter__ = AsyncMock(return_value=session)
    driver.session.return_value.__aexit__ = AsyncMock(return_value=None)
    return driver


def _answering_neo4j_driver() -> MagicMock:
    result = AsyncMock()
    result.single.return_value = {"ok": 1}
    return _neo4j_driver(AsyncMock(return_value=result))


# Bounds every check a test expects to end by its short deadline, so a check
# that waits past the deadline fails the test instead of hanging it.
_TEST_LIMIT_SECONDS = 2


async def _never_answer() -> None:
    await asyncio.Event().wait()


async def _until(condition: Callable[[], bool]) -> None:
    """Wait, for at most the test limit, until `condition` holds."""
    for _ in range(int(_TEST_LIMIT_SECONDS / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the condition did not hold in time")


class _PausedQdrant:
    """A Qdrant client whose requests wait until the test lets them end."""

    def __init__(self) -> None:
        self.cancelled = False
        self._released = asyncio.Event()
        self._error: Exception | None = None
        self.client = _qdrant_client(AsyncMock(side_effect=self._answer))

    def release(self, error: Exception | None = None) -> None:
        """Let every waiting and later request answer, or fail with `error`."""
        self._error = error
        self._released.set()

    async def _answer(self) -> list[str]:
        try:
            await self._released.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self._error is not None:
            raise self._error
        return []


@pytest.mark.asyncio
async def test_every_store_that_answers_is_ok(tmp_path):
    manager = _empty_manager()
    sql_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'sql.db'}")
    vector_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'vector.db'}")
    manager.sql_engines = {"db_sql": sql_engine}
    manager.vector_store_sql_engines = {"db_vector": vector_engine}
    manager.neo4j_drivers = {"db_neo4j": _answering_neo4j_driver()}
    nebula_client = AsyncMock()
    nebula_client.execute = AsyncMock(return_value=[{"ok": 1}])
    manager.nebula_clients = {"db_nebula": nebula_client}
    manager.qdrant_clients = {"db_qdrant": _qdrant_client()}
    milvus_client = AsyncMock()
    milvus_client.list_collections = AsyncMock(return_value=[])
    manager.milvus_clients = {"db_milvus": milvus_client}

    try:
        stores = await _checker(manager).check()
    finally:
        await sql_engine.dispose()
        await vector_engine.dispose()

    assert sorted(stores, key=lambda store: store.name) == [
        StoreHealth(
            name="db_milvus",
            kind=StoreKind.MILVUS,
            status=StoreStatus.OK,
            required=False,
        ),
        StoreHealth(
            name="db_nebula",
            kind=StoreKind.NEBULA,
            status=StoreStatus.OK,
            required=False,
        ),
        StoreHealth(
            name="db_neo4j", kind=StoreKind.NEO4J, status=StoreStatus.OK, required=False
        ),
        StoreHealth(
            name="db_qdrant",
            kind=StoreKind.QDRANT,
            status=StoreStatus.OK,
            required=False,
        ),
        StoreHealth(
            name="db_sql", kind=StoreKind.SQL, status=StoreStatus.OK, required=False
        ),
        StoreHealth(
            name="db_vector",
            kind=StoreKind.SQLITE_VECTOR_STORE,
            status=StoreStatus.OK,
            required=False,
        ),
    ]


@pytest.mark.asyncio
async def test_a_store_that_raises_is_unreachable():
    manager = _empty_manager()
    manager.qdrant_clients = {
        "db_down": _qdrant_client(AsyncMock(side_effect=ConnectionError("refused"))),
        "db_up": _qdrant_client(),
    }

    stores = await _checker(manager).check()

    assert {store.name: store.status for store in stores} == {
        "db_down": StoreStatus.UNREACHABLE,
        "db_up": StoreStatus.OK,
    }


@pytest.mark.asyncio
async def test_a_failed_check_closes_no_client():
    manager = _empty_manager()
    neo4j_driver = _neo4j_driver(AsyncMock(side_effect=ConnectionError("refused")))
    nebula_client = AsyncMock()
    nebula_client.execute = AsyncMock(side_effect=ConnectionError("refused"))
    qdrant_client = _qdrant_client(AsyncMock(side_effect=ConnectionError("refused")))
    milvus_client = AsyncMock()
    milvus_client.list_collections = AsyncMock(side_effect=ConnectionError("refused"))
    manager.neo4j_drivers = {"db_neo4j": neo4j_driver}
    manager.nebula_clients = {"db_nebula": nebula_client}
    manager.qdrant_clients = {"db_qdrant": qdrant_client}
    manager.milvus_clients = {"db_milvus": milvus_client}

    stores = await _checker(manager).check()

    assert len(stores) == 4
    assert all(store.status is StoreStatus.UNREACHABLE for store in stores)
    neo4j_driver.close.assert_not_awaited()
    nebula_client.close.assert_not_awaited()
    qdrant_client.close.assert_not_awaited()
    milvus_client.close.assert_not_awaited()
    assert manager.qdrant_clients["db_qdrant"] is qdrant_client


@pytest.mark.asyncio
async def test_a_store_that_never_answers_times_out_by_the_deadline():
    paused = _PausedQdrant()
    manager = _empty_manager()
    manager.qdrant_clients = {
        "db_paused": paused.client,
        "db_up": _qdrant_client(),
    }

    started = time.monotonic()
    async with asyncio.timeout(_TEST_LIMIT_SECONDS):
        stores = await _checker(manager, deadline_seconds=0.05).check()
    elapsed = time.monotonic() - started

    assert {store.name: store.status for store in stores} == {
        "db_paused": StoreStatus.TIMEOUT,
        "db_up": StoreStatus.OK,
    }
    assert elapsed < 1
    await _until(lambda: paused.cancelled)
    paused.client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_store_that_ignores_cancellation_still_times_out_by_the_deadline():
    release = asyncio.Event()

    async def ignore_cancellation() -> None:
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue

    manager = _empty_manager()
    manager.qdrant_clients = {
        "db_stuck": _qdrant_client(AsyncMock(side_effect=ignore_cancellation)),
    }

    started = time.monotonic()
    try:
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            stores = await _checker(manager, deadline_seconds=0.05).check()
        elapsed = time.monotonic() - started
    finally:
        release.set()
        await asyncio.sleep(0.01)

    assert stores == [
        StoreHealth(
            name="db_stuck",
            kind=StoreKind.QDRANT,
            status=StoreStatus.TIMEOUT,
            required=False,
        )
    ]
    assert elapsed < 1


@pytest.mark.asyncio
async def test_concurrent_callers_share_one_round():
    answer = asyncio.Event()

    async def answer_when_released() -> list[str]:
        await answer.wait()
        return []

    get_collections = AsyncMock(side_effect=answer_when_released)
    manager = _empty_manager()
    manager.qdrant_clients = {"db_qdrant": _qdrant_client(get_collections)}
    checker = _checker(manager)

    callers = [asyncio.create_task(checker.check()) for _ in range(5)]
    await asyncio.sleep(0.01)
    answer.set()
    results = await asyncio.gather(*callers)

    assert get_collections.await_count == 1
    assert all(
        result
        == [
            StoreHealth(
                name="db_qdrant",
                kind=StoreKind.QDRANT,
                status=StoreStatus.OK,
                required=False,
            )
        ]
        for result in results
    )


@pytest.mark.asyncio
async def test_a_result_is_reused_within_the_window_and_rechecked_after_it():
    get_collections = AsyncMock(return_value=[])
    manager = _empty_manager()
    manager.qdrant_clients = {"db_qdrant": _qdrant_client(get_collections)}
    checker = _checker(manager, reuse_seconds=0.2)

    await checker.check()
    await checker.check()
    assert get_collections.await_count == 1

    await asyncio.sleep(0.3)
    await checker.check()
    assert get_collections.await_count == 2


@pytest.mark.asyncio
async def test_a_cancelled_caller_does_not_cancel_the_shared_round():
    answer = asyncio.Event()
    finished = asyncio.Event()

    async def answer_when_released() -> list[str]:
        await answer.wait()
        finished.set()
        return []

    get_collections = AsyncMock(side_effect=answer_when_released)
    manager = _empty_manager()
    manager.qdrant_clients = {"db_qdrant": _qdrant_client(get_collections)}
    checker = _checker(manager)

    leaving = asyncio.create_task(checker.check())
    staying = asyncio.create_task(checker.check())
    await asyncio.sleep(0.01)
    leaving.cancel()
    await asyncio.sleep(0.01)
    answer.set()

    assert await staying == [
        StoreHealth(
            name="db_qdrant",
            kind=StoreKind.QDRANT,
            status=StoreStatus.OK,
            required=False,
        )
    ]
    assert finished.is_set()
    assert leaving.cancelled()
    assert get_collections.await_count == 1


@pytest.mark.asyncio
async def test_a_manager_without_clients_reports_no_stores():
    assert await _checker(_empty_manager()).check() == []


@pytest.mark.asyncio
async def test_kinds_without_clients_are_skipped():
    manager = _empty_manager()
    milvus_client = AsyncMock()
    milvus_client.list_collections = AsyncMock(return_value=[])
    manager.milvus_clients = {"db_milvus": milvus_client}

    assert await _checker(manager).check() == [
        StoreHealth(
            name="db_milvus",
            kind=StoreKind.MILVUS,
            status=StoreStatus.OK,
            required=False,
        )
    ]


@pytest.mark.asyncio
async def test_an_outage_is_logged_as_a_warning_once_and_its_recovery_once(caplog):
    get_collections = AsyncMock(side_effect=ConnectionError("refused"))
    manager = _empty_manager()
    manager.qdrant_clients = {"db_qdrant": _qdrant_client(get_collections)}
    checker = _checker(manager, reuse_seconds=0)
    logger_name = "memmachine_server.server.api_v2.health"

    with caplog.at_level(logging.DEBUG, logger=logger_name):
        await checker.check()
        await checker.check()
        get_collections.side_effect = None
        await checker.check()
        await checker.check()

    records = [record for record in caplog.records if record.name == logger_name]
    assert [record.levelno for record in records] == [
        logging.WARNING,
        logging.DEBUG,
        logging.INFO,
    ]
    assert records[0].exc_info is not None


def _manager_with_qdrant_configured() -> DatabaseManager:
    return DatabaseManager(DatabasesConf(qdrant_confs={"db_qdrant": QdrantConf()}))


@pytest.mark.asyncio
async def test_a_configured_store_without_a_client_is_connected_by_the_check():
    manager = _manager_with_qdrant_configured()
    created = _qdrant_client()

    with patch("qdrant_client.AsyncQdrantClient", return_value=created) as client_cls:
        stores = await _checker(manager).check()
        served = await manager.async_get_qdrant_client("db_qdrant", validate=True)

    assert stores == [
        StoreHealth(
            name="db_qdrant",
            kind=StoreKind.QDRANT,
            status=StoreStatus.OK,
            required=True,
        )
    ]
    assert served is created
    assert manager.qdrant_clients["db_qdrant"] is created
    client_cls.assert_called_once()


@pytest.mark.asyncio
async def test_a_configured_store_that_cannot_connect_is_unreachable_and_retried():
    manager = _manager_with_qdrant_configured()
    refused = _qdrant_client(AsyncMock(side_effect=ConnectionError("refused")))
    checker = _checker(manager, reuse_seconds=0)

    with patch("qdrant_client.AsyncQdrantClient", return_value=refused) as client_cls:
        first = await checker.check()
        assert "db_qdrant" not in manager.qdrant_clients
        second = await checker.check()

    for stores in (first, second):
        assert stores == [
            StoreHealth(
                name="db_qdrant",
                kind=StoreKind.QDRANT,
                status=StoreStatus.UNREACHABLE,
                required=True,
            )
        ]
    assert client_cls.call_count == 2
    assert "db_qdrant" not in manager.qdrant_clients


@pytest.mark.asyncio
async def test_a_configured_store_that_never_answers_times_out_and_frees_its_name():
    manager = _manager_with_qdrant_configured()
    paused = _PausedQdrant()
    answering = _qdrant_client()

    with patch("qdrant_client.AsyncQdrantClient", return_value=paused.client):
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            stores = await _checker(manager, deadline_seconds=0.05).check()

    assert stores == [
        StoreHealth(
            name="db_qdrant",
            kind=StoreKind.QDRANT,
            status=StoreStatus.TIMEOUT,
            required=True,
        )
    ]
    # The client's own timeout ends the attempt, and the failed validation
    # closes the client it made.
    paused.release(ConnectionError("timed out"))
    await _until(lambda: paused.client.close.await_count == 1)
    assert "db_qdrant" not in manager.qdrant_clients
    with patch("qdrant_client.AsyncQdrantClient", return_value=answering):
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            served = await manager.async_get_qdrant_client("db_qdrant", validate=True)
    assert served is answering


@pytest.mark.asyncio
async def test_concurrent_callers_cause_one_connection_attempt():
    answer = asyncio.Event()

    async def answer_when_released() -> list[str]:
        await answer.wait()
        return []

    manager = _manager_with_qdrant_configured()
    created = _qdrant_client(AsyncMock(side_effect=answer_when_released))
    checker = _checker(manager)

    with patch("qdrant_client.AsyncQdrantClient", return_value=created) as client_cls:
        callers = [asyncio.create_task(checker.check()) for _ in range(5)]
        await asyncio.sleep(0.01)
        answer.set()
        results = await asyncio.gather(*callers)

    client_cls.assert_called_once()
    assert all(result[0].status is StoreStatus.OK for result in results)


@pytest.mark.asyncio
async def test_a_held_client_is_only_pinged():
    manager = _manager_with_qdrant_configured()
    held = _qdrant_client(AsyncMock(side_effect=ConnectionError("refused")))
    manager.qdrant_clients = {"db_qdrant": held}

    with patch("qdrant_client.AsyncQdrantClient") as client_cls:
        stores = await _checker(manager).check()

    assert stores[0].status is StoreStatus.UNREACHABLE
    client_cls.assert_not_called()
    held.get_collections.assert_awaited_once()
    held.close.assert_not_awaited()
    assert manager.qdrant_clients["db_qdrant"] is held


@pytest.mark.asyncio
async def test_each_kind_without_a_client_is_obtained_through_its_getter():
    postgres = SqlAlchemyConf(
        dialect="postgresql", driver="asyncpg", host="db.example", db_name="db"
    )
    manager = DatabaseManager(
        DatabasesConf.model_construct(
            relational_db_confs={"db_sql": postgres},
            neo4j_confs={"db_neo4j": MagicMock()},
            nebula_graph_confs={"db_nebula": MagicMock()},
            qdrant_confs={"db_qdrant": MagicMock()},
            milvus_confs={"db_milvus": MagicMock()},
        )
    )
    getters = {
        "async_get_sql_engine": AsyncMock(),
        "async_get_neo4j_driver": AsyncMock(),
        "async_get_nebula_client": AsyncMock(),
        "async_get_qdrant_client": AsyncMock(),
        "async_get_milvus_client": AsyncMock(),
    }

    with patch.multiple(manager, **getters):
        stores = await _checker(manager).check()

    assert {(store.kind, store.status) for store in stores} == {
        (kind, StoreStatus.OK)
        for kind in (
            StoreKind.SQL,
            StoreKind.NEO4J,
            StoreKind.NEBULA,
            StoreKind.QDRANT,
            StoreKind.MILVUS,
        )
    }
    for name, getter in zip(
        ("db_sql", "db_neo4j", "db_nebula", "db_qdrant", "db_milvus"),
        getters.values(),
        strict=True,
    ):
        getter.assert_awaited_once_with(name, validate=True)


@pytest.mark.asyncio
async def test_a_sqlite_database_without_an_engine_is_not_created_by_the_check(
    tmp_path,
):
    path = tmp_path / "relational.db"
    manager = DatabaseManager(
        DatabasesConf(
            relational_db_confs={
                "db_sqlite": SqlAlchemyConf(
                    dialect="sqlite", driver="aiosqlite", path=str(path)
                )
            }
        )
    )

    assert await _checker(manager).check() == []
    assert not path.exists()
    assert "db_sqlite" not in manager.sql_engines


@pytest.mark.asyncio
async def test_a_configured_store_whose_client_library_is_missing_is_unreachable():
    manager = _manager_with_qdrant_configured()

    with patch.dict(sys.modules, {"qdrant_client": None}):
        stores = await _checker(manager).check()

    assert stores == [
        StoreHealth(
            name="db_qdrant",
            kind=StoreKind.QDRANT,
            status=StoreStatus.UNREACHABLE,
            required=True,
        )
    ]


@pytest.mark.asyncio
async def test_an_unfinished_connection_attempt_times_out_without_being_cancelled():
    manager = _manager_with_qdrant_configured()
    paused = _PausedQdrant()

    with patch("qdrant_client.AsyncQdrantClient", return_value=paused.client):
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            stores = await _checker(manager, deadline_seconds=0.05).check()
        await asyncio.sleep(0.05)

        assert stores[0].status is StoreStatus.TIMEOUT
        assert not paused.cancelled
        paused.release(ConnectionError("timed out"))
        await _until(lambda: paused.client.close.await_count == 1)


@pytest.mark.asyncio
async def test_a_later_round_waits_on_the_running_attempt_instead_of_starting_one():
    manager = _manager_with_qdrant_configured()
    paused = _PausedQdrant()
    checker = _checker(manager, deadline_seconds=0.05, reuse_seconds=0)

    with (
        patch("qdrant_client.AsyncQdrantClient", return_value=paused.client),
        patch.object(
            manager,
            "async_get_qdrant_client",
            wraps=manager.async_get_qdrant_client,
        ) as getter,
    ):
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            first = await checker.check()
            second = await checker.check()

        assert [first[0].status, second[0].status] == [
            StoreStatus.TIMEOUT,
            StoreStatus.TIMEOUT,
        ]
        getter.assert_called_once_with("db_qdrant", validate=True)
        paused.release(ConnectionError("timed out"))
        await _until(lambda: paused.client.close.await_count == 1)


@pytest.mark.asyncio
async def test_an_attempt_that_fails_on_its_own_is_followed_by_a_fresh_one():
    manager = _manager_with_qdrant_configured()
    paused = _PausedQdrant()
    answering = _qdrant_client()
    checker = _checker(manager, deadline_seconds=0.05, reuse_seconds=0)

    with patch(
        "qdrant_client.AsyncQdrantClient", side_effect=[paused.client, answering]
    ) as client_cls:
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            first = await checker.check()
        paused.release(ConnectionError("timed out"))
        await _until(lambda: paused.client.close.await_count == 1)
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            second = await checker.check()

    assert [first[0].status, second[0].status] == [StoreStatus.TIMEOUT, StoreStatus.OK]
    assert client_cls.call_count == 2
    assert manager.qdrant_clients["db_qdrant"] is answering


@pytest.mark.asyncio
async def test_an_attempt_that_succeeds_after_its_round_is_pinged_next_round():
    manager = _manager_with_qdrant_configured()
    paused = _PausedQdrant()
    checker = _checker(manager, deadline_seconds=0.05, reuse_seconds=0)

    with patch(
        "qdrant_client.AsyncQdrantClient", return_value=paused.client
    ) as client_cls:
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            first = await checker.check()
        paused.release()
        await _until(lambda: "db_qdrant" in manager.qdrant_clients)
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            second = await checker.check()

    assert [first[0].status, second[0].status] == [StoreStatus.TIMEOUT, StoreStatus.OK]
    client_cls.assert_called_once()
    # Once for the getter's validation, once for the second round's ping.
    assert paused.client.get_collections.await_count == 2
    assert manager.qdrant_clients["db_qdrant"] is paused.client


@pytest.mark.asyncio
async def test_an_attempt_that_fails_after_its_round_leaves_no_unretrieved_error(
    caplog,
):
    manager = _manager_with_qdrant_configured()
    paused = _PausedQdrant()

    with (
        caplog.at_level(logging.ERROR, logger="asyncio"),
        patch("qdrant_client.AsyncQdrantClient", return_value=paused.client),
    ):
        async with asyncio.timeout(_TEST_LIMIT_SECONDS):
            await _checker(manager, deadline_seconds=0.05).check()
        paused.release(ConnectionError("timed out"))
        await _until(lambda: paused.client.close.await_count == 1)
        await asyncio.sleep(0.01)
        gc.collect()
        await asyncio.sleep(0.01)

    assert not [
        record
        for record in caplog.records
        if "exception was never retrieved" in record.getMessage()
    ]


@pytest.mark.asyncio
async def test_a_listed_database_nothing_references_is_not_checked():
    manager = _manager_with_qdrant_configured()
    checker = StoreHealthChecker(
        manager, required_database_ids=frozenset, optional_database_ids=frozenset
    )

    with patch("qdrant_client.AsyncQdrantClient") as client_cls:
        stores = await checker.check()

    assert stores == []
    client_cls.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "checked", "unchecked_getter"),
    [
        (
            "event",
            {
                ("db_postgres", StoreKind.SQL),
                ("event_vector_store", StoreKind.QDRANT),
            },
            "async_get_neo4j_driver",
        ),
        (
            "declarative",
            {("db_postgres", StoreKind.SQL), ("db_neo4j", StoreKind.NEO4J)},
            "async_get_qdrant_client",
        ),
    ],
)
async def test_the_helm_default_checks_only_the_stores_its_backend_uses(
    backend, checked, unchecked_getter
):
    manager = DatabaseManager(
        DatabasesConf(
            relational_db_confs={
                "db_postgres": SqlAlchemyConf(
                    dialect="postgresql",
                    driver="asyncpg",
                    host="postgres",
                    db_name="memmachine",
                )
            },
            neo4j_confs={"db_neo4j": Neo4jConf(host="neo4j")},
            qdrant_confs={"event_vector_store": QdrantConf(host="qdrant")},
        )
    )
    configuration = helm_default_configuration(backend)
    checker = StoreHealthChecker(
        manager,
        required_database_ids=configuration.required_database_ids,
        optional_database_ids=configuration.optional_database_ids,
    )
    getters = {
        "async_get_sql_engine": AsyncMock(),
        "async_get_neo4j_driver": AsyncMock(),
        "async_get_qdrant_client": AsyncMock(),
    }

    with patch.multiple(manager, **getters):
        stores = await checker.check()

    assert {(store.name, store.kind) for store in stores} == checked
    # Every store the chart's default configuration names is one a default
    # request reaches.
    assert all(store.required for store in stores)
    getters[unchecked_getter].assert_not_called()


@pytest.mark.asyncio
async def test_a_held_client_nothing_references_is_still_pinged():
    manager = _empty_manager()
    held = _qdrant_client()
    manager.qdrant_clients = {"db_chosen_at_run_time": held}

    stores = await StoreHealthChecker(
        manager, required_database_ids=frozenset, optional_database_ids=frozenset
    ).check()

    assert stores == [
        StoreHealth(
            name="db_chosen_at_run_time",
            kind=StoreKind.QDRANT,
            status=StoreStatus.OK,
            required=False,
        )
    ]
    held.get_collections.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_check_cancelled_outside_the_round_is_unreachable():
    manager = _empty_manager()
    manager.qdrant_clients = {
        "db_cancelled": _qdrant_client(AsyncMock(side_effect=asyncio.CancelledError)),
        "db_up": _qdrant_client(),
    }

    async with asyncio.timeout(_TEST_LIMIT_SECONDS):
        stores = await _checker(manager).check()

    assert {store.name: store.status for store in stores} == {
        "db_cancelled": StoreStatus.UNREACHABLE,
        "db_up": StoreStatus.OK,
    }


async def _milvus_ping_timeout(deadline_seconds: float) -> float:
    manager = _empty_manager()
    milvus_client = AsyncMock()
    milvus_client.list_collections = AsyncMock(return_value=[])
    manager.milvus_clients = {"db_milvus": milvus_client}

    await _checker(manager, deadline_seconds=deadline_seconds).check()

    (ping,) = milvus_client.list_collections.await_args_list
    assert ping.args == ()
    assert set(ping.kwargs) == {"timeout"}
    return ping.kwargs["timeout"]


@pytest.mark.asyncio
async def test_a_milvus_ping_outlasts_the_deadline():
    # The default deadline and a longer one, so a timeout that ignores the
    # checker's own deadline fails.
    deadline = STORE_CHECK_DEADLINE_SECONDS
    short = await _milvus_ping_timeout(deadline)
    long = await _milvus_ping_timeout(deadline + 10.0)

    assert short > deadline
    assert long > deadline + 10.0
    assert long - short == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_a_held_sqlite_engine_with_a_configuration_entry_is_pinged(tmp_path):
    path = tmp_path / "relational.db"
    manager = DatabaseManager(
        DatabasesConf(
            relational_db_confs={
                "db_sqlite": SqlAlchemyConf(
                    dialect="sqlite", driver="aiosqlite", path=str(path)
                )
            }
        )
    )
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    manager.sql_engines = {"db_sqlite": engine}

    try:
        stores = await _checker(manager).check()
    finally:
        await engine.dispose()

    assert stores == [
        StoreHealth(
            name="db_sqlite", kind=StoreKind.SQL, status=StoreStatus.OK, required=True
        )
    ]


@pytest.mark.asyncio
async def test_a_referenced_database_that_is_not_configured_is_skipped_with_one_warning(
    caplog, tmp_path
):
    manager = DatabaseManager(
        DatabasesConf(
            sqlite_vector_store_confs={
                "db_sqlite_vectors": SQLiteVectorStoreConf(
                    path=str(tmp_path / "vectors.db")
                )
            }
        )
    )
    checker = StoreHealthChecker(
        manager,
        # A required id that names no configured database is warned of and
        # not checked, as an optional one would be.
        required_database_ids=lambda: {"db_missing"},
        optional_database_ids=lambda: {"db_sqlite_vectors"},
        reuse_seconds=0,
    )
    getters = {
        "async_get_sql_engine": AsyncMock(),
        "async_get_neo4j_driver": AsyncMock(),
        "async_get_nebula_client": AsyncMock(),
        "async_get_qdrant_client": AsyncMock(),
        "async_get_milvus_client": AsyncMock(),
    }

    with (
        caplog.at_level(
            logging.WARNING, logger="memmachine_server.server.api_v2.health"
        ),
        patch.multiple(manager, **getters),
    ):
        rounds = [await checker.check() for _ in range(3)]

    assert rounds == [[], [], []]
    for getter in getters.values():
        getter.assert_not_called()
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "db_missing" in warnings[0]
    assert "no database of that name is configured" in warnings[0]


def test_the_route_description_states_the_deadline_and_the_reuse_window():
    description = " ".join(RouterDoc.READINESS_CHECK.split())

    assert f"within {STORE_CHECK_DEADLINE_SECONDS:g} seconds" in description
    assert f"reused for about {STORE_CHECK_REUSE_SECONDS:g} seconds" in description


@pytest.mark.asyncio
async def test_each_store_is_required_only_when_the_required_ids_name_it():
    manager = DatabaseManager(
        DatabasesConf(
            qdrant_confs={
                "db_required": QdrantConf(),
                "db_optional": QdrantConf(),
                "db_both": QdrantConf(),
            }
        )
    )
    manager.qdrant_clients = {
        "db_required": _qdrant_client(),
        "db_optional": _qdrant_client(),
        "db_both": _qdrant_client(),
        "db_unnamed": _qdrant_client(),
    }
    checker = StoreHealthChecker(
        manager,
        required_database_ids=lambda: {"db_required", "db_both"},
        optional_database_ids=lambda: {"db_optional", "db_both"},
    )

    stores = await checker.check()

    assert {store.name: store.required for store in stores} == {
        "db_required": True,
        "db_optional": False,
        "db_both": True,
        "db_unnamed": False,
    }


@pytest.mark.asyncio
async def test_a_round_keeps_the_classification_it_read_when_it_started():
    paused = _PausedQdrant()
    manager = DatabaseManager(DatabasesConf(qdrant_confs={"db_qdrant": QdrantConf()}))
    manager.qdrant_clients = {"db_qdrant": paused.client}
    required = {"db_qdrant"}
    checker = StoreHealthChecker(
        manager,
        required_database_ids=lambda: set(required),
        optional_database_ids=lambda: {"db_qdrant"},
        reuse_seconds=0,
    )

    in_flight = asyncio.create_task(checker.check())
    await _until(lambda: paused.client.get_collections.await_count == 1)
    # The configuration changes while the round waits on its check.
    required.clear()
    paused.release()
    async with asyncio.timeout(_TEST_LIMIT_SECONDS):
        stores = await in_flight
    next_round = await checker.check()

    assert [stores[0].required, next_round[0].required] == [True, False]


@pytest.mark.asyncio
async def test_a_status_change_is_logged_with_whether_the_store_is_required(caplog):
    manager = DatabaseManager(
        DatabasesConf(
            qdrant_confs={"db_required": QdrantConf(), "db_optional": QdrantConf()}
        )
    )
    manager.qdrant_clients = {
        "db_required": _qdrant_client(AsyncMock(side_effect=ConnectionError("down"))),
        "db_optional": _qdrant_client(AsyncMock(side_effect=ConnectionError("down"))),
    }
    checker = StoreHealthChecker(
        manager,
        required_database_ids=lambda: {"db_required"},
        optional_database_ids=lambda: {"db_optional"},
    )

    logger_name = "memmachine_server.server.api_v2.health"

    with caplog.at_level(logging.WARNING, logger=logger_name):
        await checker.check()

    assert sorted(
        record.getMessage() for record in caplog.records if record.name == logger_name
    ) == [
        "Optional store qdrant 'db_optional' is unreachable",
        "Required store qdrant 'db_required' is unreachable",
    ]


@pytest.mark.asyncio
async def test_a_failing_store_that_turns_required_is_logged_as_a_change(caplog):
    manager = DatabaseManager(DatabasesConf(qdrant_confs={"db_qdrant": QdrantConf()}))
    manager.qdrant_clients = {
        "db_qdrant": _qdrant_client(AsyncMock(side_effect=ConnectionError("down")))
    }
    required: set[str] = set()
    checker = StoreHealthChecker(
        manager,
        required_database_ids=lambda: set(required),
        optional_database_ids=lambda: {"db_qdrant"},
        reuse_seconds=0,
    )
    logger_name = "memmachine_server.server.api_v2.health"

    with caplog.at_level(logging.DEBUG, logger=logger_name):
        await checker.check()
        await checker.check()
        required.add("db_qdrant")
        await checker.check()

    records = [record for record in caplog.records if record.name == logger_name]
    assert [(record.levelno, record.getMessage()) for record in records] == [
        (logging.WARNING, "Optional store qdrant 'db_qdrant' is unreachable"),
        (logging.DEBUG, "Optional store qdrant 'db_qdrant' is unreachable"),
        (logging.WARNING, "Required store qdrant 'db_qdrant' is unreachable"),
    ]


@pytest.mark.asyncio
async def test_a_failing_store_that_returns_to_the_checks_is_logged_as_a_change(
    caplog,
):
    manager = _empty_manager()
    failing = _qdrant_client(AsyncMock(side_effect=ConnectionError("down")))
    manager.qdrant_clients = {"db_qdrant": failing}
    checker = StoreHealthChecker(
        manager,
        required_database_ids=frozenset,
        optional_database_ids=frozenset,
        reuse_seconds=0,
    )
    logger_name = "memmachine_server.server.api_v2.health"

    with caplog.at_level(logging.DEBUG, logger=logger_name):
        await checker.check()
        # The client is dropped, so the next round checks nothing, then held
        # again, still failing.
        manager.qdrant_clients = {}
        assert await checker.check() == []
        manager.qdrant_clients = {"db_qdrant": failing}
        await checker.check()

    records = [record for record in caplog.records if record.name == logger_name]
    assert [record.levelno for record in records] == [
        logging.WARNING,
        logging.WARNING,
    ]
