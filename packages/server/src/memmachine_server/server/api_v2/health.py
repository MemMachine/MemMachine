"""Check that the databases the memory configuration uses answer."""

import asyncio
import functools
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from typing import Annotated, NamedTuple

from fastapi import Depends, Request
from memmachine_common.api.spec import StoreHealth, StoreKind, StoreStatus

from memmachine_server import MemMachine
from memmachine_server.common.resource_manager.database_manager import DatabaseManager
from memmachine_server.server.api_v2.service import get_memmachine

logger = logging.getLogger(__name__)

# A probe gives up sooner than a store client's own timeout does, so a round
# reports a store that has not answered by this deadline as timed out instead
# of waiting for the client to give up.
STORE_CHECK_DEADLINE_SECONDS = 5.0

# The readiness endpoint is unauthenticated and may be polled often; reusing a
# finished round for this long keeps callers from multiplying pings onto a
# store that may already be struggling.
STORE_CHECK_REUSE_SECONDS = 2.0

# A Milvus ping carries its own timeout. Ending it this long after the round's
# deadline lets the deadline always decide, so a hung Milvus reads as timed
# out every round instead of flipping between timed out and unreachable as
# the two timers race.
_MILVUS_PING_MARGIN_SECONDS = 1.0


class _Check(NamedTuple):
    kind: StoreKind
    name: str
    task: asyncio.Task[None]
    # A connection attempt is left running at the deadline; a ping of a held
    # client is cancelled.
    connecting: bool
    # Decided once when the round starts, so one round's flags all come from
    # one reading of the configuration, even if it changes while the round
    # waits on its checks.
    required: bool


async def _completion[ResultT](awaitable: Awaitable[ResultT]) -> None:
    """Await `awaitable` and drop its result."""
    await awaitable


class StoreHealthChecker:
    """Check the databases in use and the clients a DatabaseManager holds, sharing each round."""

    def __init__(
        self,
        database_manager: DatabaseManager,
        *,
        required_database_ids: Callable[[], Collection[str]],
        optional_database_ids: Callable[[], Collection[str]],
        deadline_seconds: float = STORE_CHECK_DEADLINE_SECONDS,
        reuse_seconds: float = STORE_CHECK_REUSE_SECONDS,
    ) -> None:
        """
        Check, each round, the databases the two callables return and every held client.

        A store `required_database_ids` names is required; every other
        checked store is optional, including a held client neither names.
        Both are asked again when each round starts, so a change of
        configuration applies to the next round.
        """
        self._database_manager = database_manager
        self._required_database_ids = required_database_ids
        self._optional_database_ids = optional_database_ids
        self._deadline_seconds = deadline_seconds
        self._reuse_seconds = reuse_seconds
        self._round: asyncio.Task[list[StoreHealth]] | None = None
        self._round_finished_at = 0.0
        # The status each store checked in the last round settled with, and
        # whether it was required then.
        self._last_outcomes: dict[tuple[StoreKind, str], tuple[StoreStatus, bool]] = {}
        # The event loop holds only weak references to tasks, so a check that
        # is still finishing its cancellation after its round gave up on it
        # is held here until it ends.
        self._abandoned_checks: set[asyncio.Task[None]] = set()
        # At most one connection attempt per store runs at a time, so an
        # outage does not pile up attempts; each is held here until it ends,
        # however many rounds wait on it.
        self._connect_attempts: dict[tuple[StoreKind, str], asyncio.Task[None]] = {}
        # Database ids already warned about as named but not configured; the
        # warning is given once, not every round.
        self._unconfigured_ids_warned: set[str] = set()

    async def check(self) -> list[StoreHealth]:
        """
        Return the outcome of checking every store in use.

        A store is in use when the memory configuration names it or the
        server holds a client for it. A held client is pinged. A named store
        the server has no client for yet is connected through the database
        manager, which keeps a client that connects for the requests that
        follow. A database only listed in the configuration is not checked.
        Each outcome says whether its store was required when its round
        started: the configuration is read once per round, so one round's
        flags never mix two readings of it.

        A connection attempt still running at the deadline is reported as
        timed out and left to finish; later rounds wait on that attempt
        instead of starting another.

        A caller that arrives while a round runs waits for that round, and a
        finished round's outcome is returned for `reuse_seconds` after it
        ends. A round never takes much longer than `deadline_seconds`.
        """
        round_task = self._round
        if round_task is None or (
            round_task.done()
            and time.monotonic() - self._round_finished_at >= self._reuse_seconds
        ):
            round_task = asyncio.create_task(self._run_round())
            self._round = round_task
        # Shielded so that a caller that disconnects or is cancelled does not
        # cancel the round other callers are waiting on.
        return await asyncio.shield(round_task)

    async def _run_round(self) -> list[StoreHealth]:
        checks = self._start_checks()
        if checks:
            await asyncio.wait(
                [check.task for check in checks], timeout=self._deadline_seconds
            )
        stores = [
            StoreHealth(
                name=check.name,
                kind=check.kind,
                status=self._settle(check),
                required=check.required,
            )
            for check in checks
        ]
        # A store this round did not check is forgotten, so one that returns
        # still failing is logged as a change again.
        checked = {(check.kind, check.name) for check in checks}
        self._last_outcomes = {
            key: outcome
            for key, outcome in self._last_outcomes.items()
            if key in checked
        }
        self._round_finished_at = time.monotonic()
        return stores

    def _start_checks(self) -> list[_Check]:
        manager = self._database_manager
        conf = manager.conf
        required = set(self._required_database_ids())
        referenced = required | set(self._optional_database_ids())
        self._warn_of_unconfigured(referenced)
        start = functools.partial(self._start_checks_of, required=required)
        return [
            *start(
                StoreKind.SQL,
                # Connecting to a SQLite database creates its file, so one is
                # checked only once the server has opened it.
                [
                    name
                    for name, sql_conf in conf.relational_db_confs.items()
                    if name in referenced and sql_conf.dialect != "sqlite"
                ],
                manager.sql_engines,
                manager.ping_sql_engine,
                lambda name: manager.async_get_sql_engine(name, validate=True),
            ),
            # The SQLite databases behind SQLite vector stores are local files
            # a store creates on its first use, so they are checked only once
            # opened.
            *start(
                StoreKind.SQLITE_VECTOR_STORE,
                (),
                manager.vector_store_sql_engines,
                manager.ping_sql_engine,
                None,
            ),
            *start(
                StoreKind.NEO4J,
                [name for name in conf.neo4j_confs if name in referenced],
                manager.neo4j_drivers,
                manager.ping_neo4j_driver,
                lambda name: manager.async_get_neo4j_driver(name, validate=True),
            ),
            *start(
                StoreKind.NEBULA,
                [name for name in conf.nebula_graph_confs if name in referenced],
                manager.nebula_clients,
                manager.ping_nebula_client,
                lambda name: manager.async_get_nebula_client(name, validate=True),
            ),
            *start(
                StoreKind.QDRANT,
                [name for name in conf.qdrant_confs if name in referenced],
                manager.qdrant_clients,
                manager.ping_qdrant_client,
                lambda name: manager.async_get_qdrant_client(name, validate=True),
            ),
            *start(
                StoreKind.MILVUS,
                [name for name in conf.milvus_confs if name in referenced],
                manager.milvus_clients,
                lambda client: manager.ping_milvus_client(
                    client,
                    timeout_seconds=self._deadline_seconds
                    + _MILVUS_PING_MARGIN_SECONDS,
                ),
                lambda name: manager.async_get_milvus_client(name, validate=True),
            ),
        ]

    def _warn_of_unconfigured(self, referenced: Collection[str]) -> None:
        """Warn once of each database id the memory configuration names but nothing configures."""
        conf = self._database_manager.conf
        configured = {
            *conf.relational_db_confs,
            *conf.neo4j_confs,
            *conf.nebula_graph_confs,
            *conf.qdrant_confs,
            *conf.milvus_confs,
            *conf.sqlite_vector_store_confs,
            *conf.sqlite_vec_vector_store_confs,
        }
        # Such an id is not checked and gets no entry in `stores`: with no
        # settings there is nothing to connect to, so a check could only
        # repeat on every round a configuration mistake this warning reports
        # once. The requests that need it fail whether or not it is checked.
        for database_id in sorted(
            set(referenced) - configured - self._unconfigured_ids_warned
        ):
            logger.warning(
                "The memory configuration names database '%s', but no database "
                "of that name is configured, so requests that need it will fail",
                database_id,
            )
            self._unconfigured_ids_warned.add(database_id)

    def _start_checks_of[ClientT](
        self,
        kind: StoreKind,
        configured: Iterable[str],
        held: Mapping[str, ClientT],
        ping: Callable[[ClientT], Awaitable[None]],
        connect: Callable[[str], Awaitable[ClientT]] | None,
        *,
        required: Collection[str],
    ) -> list[_Check]:
        """Start a check of each store of one kind, named in use or held."""
        checks: list[_Check] = []
        # A held client is checked whether or not the configuration names it:
        # something built it, so it is in use, as a store a project selected.
        # One the required ids do not name is optional.
        for name in dict.fromkeys([*configured, *held]):
            is_required = name in required
            if name in held:
                task = asyncio.create_task(_completion(ping(held[name])))
                checks.append(
                    _Check(kind, name, task, connecting=False, required=is_required)
                )
            elif connect is not None:
                task = self._connect_attempt(kind, name, connect)
                checks.append(
                    _Check(kind, name, task, connecting=True, required=is_required)
                )
        return checks

    def _connect_attempt[ClientT](
        self,
        kind: StoreKind,
        name: str,
        connect: Callable[[str], Awaitable[ClientT]],
    ) -> asyncio.Task[None]:
        """Return the running attempt to connect to a store, starting one if none runs."""
        key = (kind, name)
        attempt = self._connect_attempts.get(key)
        if attempt is None or attempt.done():
            # The getter stores the client it builds, so the client a passing
            # attempt creates is the one later requests use, and a failed
            # attempt stores nothing and is retried by a later round.
            attempt = asyncio.create_task(_completion(connect(name)))
            self._connect_attempts[key] = attempt
            attempt.add_done_callback(
                functools.partial(self._forget_connect_attempt, key)
            )
        return attempt

    def _forget_connect_attempt(
        self, key: tuple[StoreKind, str], attempt: asyncio.Task[None]
    ) -> None:
        if self._connect_attempts.get(key) is attempt:
            del self._connect_attempts[key]
        if not attempt.cancelled():
            # Retrieved only so asyncio does not log it as unhandled: an
            # attempt that fails after its rounds ended leaves the store
            # without a client, which the next round finds and tries again.
            attempt.exception()

    def _settle(self, check: _Check) -> StoreStatus:
        """Turn a check's outcome into a status, logging changes of status."""
        kind, name, task, connecting, required = check
        error: BaseException | None = None
        if not task.done():
            if not connecting:
                # Not awaited: a client that is slow to honor the cancellation
                # must not hold the answer past the deadline.
                task.cancel()
                self._abandoned_checks.add(task)
                task.add_done_callback(self._forget_abandoned_check)
            # A connection attempt is not cancelled: that would drop a
            # half-made client nothing closes. The client's own timeout ends
            # it instead, and the getter's failure path closes or disposes the
            # client.
            status = StoreStatus.TIMEOUT
        elif task.cancelled():
            # Only something outside the round, such as the event loop shutting
            # down, cancels a check before it is settled. The store gave no
            # answer, and asking the task for its error would raise and end
            # the round every caller shares.
            status = StoreStatus.UNREACHABLE
        elif (error := task.exception()) is not None:
            status = StoreStatus.UNREACHABLE
        else:
            status = StoreStatus.OK
        self._log_status(kind, name, status, error, required=required)
        return status

    def _forget_abandoned_check(self, task: asyncio.Task[None]) -> None:
        self._abandoned_checks.discard(task)
        if not task.cancelled():
            # Retrieved only so asyncio does not log it as unhandled: the
            # round already reported this store as timed out.
            task.exception()

    def _log_status(
        self,
        kind: StoreKind,
        name: str,
        status: StoreStatus,
        error: BaseException | None,
        *,
        required: bool,
    ) -> None:
        # A failing store is checked on every round while the endpoint is
        # polled, so only a change is logged above DEBUG: a change of status,
        # or a failing store turning required or optional, which changes
        # whether the endpoint answers 503.
        key = (kind, name)
        previous, was_required = self._last_outcomes.get(
            key, (StoreStatus.OK, required)
        )
        self._last_outcomes[key] = (status, required)
        role = "Required" if required else "Optional"
        if status is StoreStatus.OK:
            if previous is not StoreStatus.OK:
                logger.info("%s store %s '%s' answers again", role, kind.value, name)
            return
        unchanged = status is previous and required == was_required
        level = logging.DEBUG if unchanged else logging.WARNING
        if status is StoreStatus.TIMEOUT:
            logger.log(
                level,
                "%s store %s '%s' did not answer within %s seconds",
                role,
                kind.value,
                name,
                self._deadline_seconds,
            )
        else:
            logger.log(
                level,
                "%s store %s '%s' is unreachable",
                role,
                kind.value,
                name,
                exc_info=error,
            )


async def get_store_health_checker(
    request: Request,
    memmachine: Annotated[MemMachine, Depends(get_memmachine)],
) -> StoreHealthChecker:
    """Return the app's store health checker, creating it on first use."""
    # One checker per app gives every caller in this process the same shared
    # round and reuse window.
    checker = getattr(request.app.state, "store_health_checker", None)
    if not isinstance(checker, StoreHealthChecker):
        resource_manager = memmachine.resource_manager
        configuration = resource_manager.config
        checker = StoreHealthChecker(
            resource_manager.database_manager,
            required_database_ids=configuration.required_database_ids,
            optional_database_ids=configuration.optional_database_ids,
        )
        request.app.state.store_health_checker = checker
    return checker
