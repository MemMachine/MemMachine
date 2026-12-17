# Health probes

The server answers two probes. `GET /api/v2/live` says whether the process
answers requests; `GET /api/v2/ready` says whether the server's required
stores answer (see [Required and optional
stores](#required-and-optional-stores)). This document records what each probe
answers, how readiness checks stores, which stores can take a server out of
service, and what readiness does not show.

## Probe paths

Liveness and readiness are different questions with different consequences.
An orchestrator restarts a process that fails liveness and stops routing to
one that fails readiness. A store outage must not restart servers, which
would not fix the store and would drop the requests that still work, so
liveness checks nothing outside the process.

Each probe has its own path, and no bare `health` path is served. Common
conventions give the two separate paths and disagree on what a bare health
path means:

- Kubernetes serves `/livez` and `/readyz` on its API server and deprecated
  `/healthz` in their favor.
- MicroProfile Health serves `/health/live` and `/health/ready`, and `/health`
  combines every check.
- Prometheus serves `/-/healthy`, which always answers 200, and `/-/ready`.

A `health` path would repeat one of the two answers under a name that some
readers take for the other.

## Liveness

`/api/v2/live` answers 200 with `status: alive`, the service name, and the
server version whenever the process handles requests. It checks no store.

## Readiness

`/api/v2/ready` checks each database the memory configuration names (the
union of `Configuration.required_database_ids` and
`Configuration.optional_database_ids` in
`packages/server/src/memmachine_server/common/configuration/__init__.py`),
plus every store the server already holds a client for, such as a store one
project selected. A database only listed under `resources.databases` is not
checked. Embedders, rerankers, and language models are not checked.

A *round* checks each of these stores once
(`packages/server/src/memmachine_server/server/api_v2/health.py`):

- A held client is pinged. A named store the server has no client for yet is
  connected through the database manager's getter, the one requests use, so
  a server that starts during an outage reports it, and a connection that
  succeeds is kept for the requests that follow.
- Stores are checked concurrently with a 5 second deadline. A ping still
  running at the deadline is canceled and reported as `timeout`. A
  connection attempt still running is reported as `timeout` too but left to
  finish, since canceling it would leave a half-made client nothing closes;
  later rounds wait on that attempt rather than starting another, so an
  outage does not pile up attempts.
- Concurrent callers share one round, and a finished round is reused for
  2 seconds, so polling does not multiply pings onto a store that may
  already be struggling.
- The endpoint is unauthenticated, so the body carries no error text: for each
  store, it has the name, the kind, the status (`ok`, `unreachable`,
  `timeout`), and whether the store is required. The log carries the error, and
  says whether the store is required.
- A SQLite database, including one behind a SQLite vector store, is checked
  after the server has opened it, and not before, because connecting
  creates its file.

### Required and optional stores

A required store is a store that a default request on a new project reaches. A
default request is an add or a search that names no memory types. Under the
configuration as MemMachine resolved it at startup, with any change that the
configuration API has made to it since, the required stores are:

1. `session_manager.database` and `episode_store.database`;
2. the stores of the deployment's long-term memory backend
   (`episodic_memory.long_term_memory.backend`, `declarative` when unset):
   `vector_graph_store` for declarative; `vector_store`, `segment_store`, and
   `partition_registry` for event; while `episodic_memory.enabled` is true
   and `long_term_memory_enabled` is not false;
3. event memory's `vector_store`, `segment_store`, and `partition_registry`
   whenever the deployment configures event memory (sets those three and
   `embedder`), whatever the backend, and whether or not episodic memory and
   long-term memory are enabled: a default add on a new project runs the
   project's creation, even when the request is then refused, and creating a
   project creates its event memory partition (see [MemMachine
   partitions](memmachine_partitions.md#creation));
4. semantic memory's storage (`database`, or `feature_store` and
   `vector_collection` when `storage_backend` is `vector_store`) and its
   `config_database`, while `semantic_memory.enabled` is true.

Every other checked store is optional: the other backend's stores and a
disabled section's stores, apart from those item 3 makes required, and any
held client the configuration does not name. `Configuration.required_database_ids` and
`Configuration.optional_database_ids` return the two sets of ids. A round reads
them once, when it starts, so all of one round's flags come from one reading of
the configuration, even if it changes while the round waits on its checks.

The answer is 200 `healthy` when every checked store answers, 200 `degraded`
when only optional stores fail, and 503 `unhealthy` when a required store
fails. Probes and scripts act on the status code; the body says which store
failed.

Every replica shares the same stores. If readiness failed on a store only
part of the traffic uses, every replica would leave the Service at once, and
an outage that would have failed some requests would refuse all of them. So
a failed required store, one that default requests on new projects reach,
takes a server out of service, and a failed optional store is only reported.

`packages/server/server_tests/memmachine_server/main/test_default_request_stores.py`
tests that the required stores are those that default requests on new
projects reach. For each combination of backend, long-term memory on or
off, semantic memory on or off, and semantic storage backend, it runs a
default add and a default search on new projects through the real
`MemMachine` request path, records the database ids the database manager is
asked for, and checks that each request's ids are within the required set
and that the add's and the search's together equal it. (A search alone can
leave out the episode store, which only an add writes.) Further cases cover
an unset `long_term_memory_enabled` and backend, long-term memory that
resolution turns off, and `episodic_memory.enabled` set to `false` or
`null`, with semantic memory on and off. When resolution turns long-term
memory off, and when `episodic_memory.enabled` is `false` or `null`, the
default add and the default search are refused, and the ids they reach still
equal the required set.

### Why readiness answers 503 for a failed required store

A required store failing fails default requests on new projects on every
replica alike, so 503 removes every replica together. It is still the
answer:

- In a deployment with several replicas and a rolling update, a single pod
  that cannot reach a store, through its node's network or a connection pool
  it exhausted, leaves rotation while the others serve, and a rollout holds
  until the new pods' stores answer rather than replacing working pods with
  ones that cannot serve.
- The chart as shipped runs one replica with the `Recreate` strategy, so
  neither of those applies to it. What it gets is a pod kept out of the
  Service until its required stores answer. Its init containers wait only
  until PostgreSQL and the long-term memory store accept TCP connections,
  and `prepare` connects to most stores once. Readiness alone catches a store
  that `prepare` does not connect to, such as the declarative backend's Neo4j,
  if it accepts connections without answering, and any store that stops
  answering while the server runs. While a required store fails, the Service
  has no endpoint, so requests that would have worked are refused as well (see
  Limits).
- Compose healthchecks, `memmachine-compose.sh`, and any load balancer that
  probes `/api/v2/ready` get a true signal instead of a constant 200.

## Limits

- **The configuration cannot see existing projects.** A project can choose
  its backend and its own `vector_graph_store` when it is created
  (`_ltm_partial_from_project_config` in
  `packages/server/src/memmachine_server/server/api_v2/router.py`), and keeps
  them. The `vector_graph_store` of a project that uses the declarative backend
  can be an optional store, or one that the configuration does not name, so such
  a project can fail while readiness answers 200 `degraded`, or `healthy` if the
  configuration does not name the store and the server holds no client for it.
  Changing the deployment's backend through the configuration API
  (`_handle_backend_change` in
  `packages/server/src/memmachine_server/server/api_v2/config_service.py`)
  clears the old backend's store ids, apart from `partition_registry`. A store
  that existing projects use and that the configuration then does not name is
  checked, as an optional store, while the server holds a client for it, and is
  not checked otherwise. Existing event projects fail outright once event
  memory's store ids are cleared, unless the server still caches the project's
  instance, because event memory reads its stores from the deployment's
  configuration.
- **Some refused requests would have worked.** During an outage of a database
  that only the default backend uses, project, list, and count requests do not
  reach it and would succeed, apart from creating a project when the default
  backend is event: creating any project reaches event memory's stores. During
  an outage of a database that only semantic memory uses, adds and searches with
  `types: [episodic]` would succeed. During an outage of event memory's stores
  on a deployment whose default backend is declarative, default adds and
  searches on existing declarative projects would succeed.
- **200 does not promise requests succeed.** Embedders, rerankers, and
  language models are not checked. A deployment that sets
  `episodic_memory.enabled` to `false` or `null` (omitting the key leaves its
  default, true) refuses every default add and search whatever its stores do
  (`MemMachine._with_default_episodic_memory_conf`). So
  does a deployment for which MemMachine, resolving the configuration, turned
  long-term memory off for lack of an embedder, a declarative reranker, or an
  event store: a new project's long-term memory configuration cannot be
  built, and every default add and search fails with a configuration error.
- **A new pod can fail to start while running pods stay ready.** The chart's
  `prepare` init container runs `memmachine-server prepare`
  (`ResourceManagerImpl.prepare`), which connects to the session and episode
  databases; to event memory's stores whenever the configuration names them
  and an embedder, whichever backend is the default; to every NebulaGraph
  database listed under `resources.databases`; and to semantic memory's
  storage and config database whenever they are set, enabled or not. While
  such a store is down a new pod cannot start, even where readiness treats
  the store as optional or does not check it, and the chart's `Recreate`
  strategy stops the old pod before the new one starts. The chart's default
  configuration names no optional store.
- **The configuration API does not resolve the configuration again or
  rebuild what was built from it.** MemMachine resolves the configuration
  once, when it is constructed (`MemMachine._resolve_ltm_defaults`); the
  configuration API (`_apply_semantic_memory_updates`, `_apply_ltm_updates`,
  and `update_long_term_memory_config` in
  `packages/server/src/memmachine_server/server/api_v2/config_service.py`)
  assigns fields and re-runs only semantic memory's auto-disable check.
  Semantic storage is built once and kept
  (`SemanticResourceManager.get_semantic_storage`), so after a change of
  `semantic_memory.database` requests keep using the database it was built
  on. Readiness checks that database as a held client, which is required if
  another field makes it a required store and optional otherwise, and
  counts the new one as required. Long-term memory that resolution turned
  off at startup and the API turns back on is not resolved again: readiness
  counts its stores as required, while requests stay refused until every field
  the backend requires is set, including a field that resolution would have
  set from a default.
- **Some stores are checked loosely or not at all.** With `with_config_cache`
  on, semantic memory serves from a per-process cache the configuration it
  has already read, so requests can outlast an outage of `config_database`
  that readiness reports. A SQLite database that the server has not opened is
  not checked. A required id that names no configured database is warned of
  once and not checked; the requests that need it fail either way.

## What consumers change

- **Chart 0.2.0 or earlier, or your own manifests, with a newer image:** they
  probe `/api/v2/health`, a path this server does not serve. Point liveness
  at `/api/v2/live` and readiness at `/api/v2/ready`.
- **Released clients:** `health_check()` (Python) and `healthCheck()`
  (TypeScript) of earlier releases request `/api/v2/health` or `/health`,
  neither of which this server serves, so the call fails. The clients in this
  repository request `/api/v2/ready`: they raise when a required store fails,
  without retrying that 503, and their error carries the response body; they
  return the response that reports the failure when only optional stores fail.
- **Compose files and scripts** that curl `/api/v2/health` move to
  `/api/v2/ready`, or to `/api/v2/live` where they only wait for the process.
