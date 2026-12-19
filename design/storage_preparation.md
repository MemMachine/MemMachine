# Storage preparation

Every store's durable resources (SQL tables, native vector collections and
their indexes, graph schemas) are created by one setup step,
`memmachine-server prepare`, run before servers start. A serving process
creates none of them, and validates the ones it opens. This document records
how that step is built, what it covers, and what is validated.

## The setup step

`memmachine-server prepare` loads the configuration the way the server does,
calls `prepare` on every store the configuration names, and exits. It is
the same executable as the server and runs from the same image, so the setup
step and the servers share one code version and one configuration.
A relative SQLite path resolves against the configuration file's directory,
so every process loading the file opens the same database wherever it was
started.

The setup step relies on assumptions a serving process cannot make:

- **One process runs it at a time.** Nothing arbitrates between concurrent
  runs; compose runs it as a one-shot service and Helm as an init container
  of a single-replica deployment.
- **No server is running.** Creating schema never races a server's reads
  and writes of the same database.
- **It may hold privileges servers do not need**, such as creating a
  PostgreSQL extension.

The operator runs it before servers first start and after every configuration
change that names a store or embedder no earlier run covered. Such changes
are made in the configuration file with servers stopped, never through a
running server's configuration API, and an embedder's model never changes
under an existing name.

## Checking without preparing

`memmachine-server prepare --check` answers whether every store `prepare`
covers is prepared, creating and changing nothing, so a deployment can run
it before starting a server and run `prepare` only when the answer is no.
It builds the same stores `prepare` builds, store for store, unstarted, and
calls each one's `validate_prepared`. It exits with:

- **0** when every store validates;
- **3** when at least one is not prepared, after one line for each, with
  what its validation found. An uncaught Python error exits with 1 and a
  usage error with 2, so 3 means `prepare` is the answer and no other code
  does;
- **any other code** when the check could not be made, such as a database
  that cannot be reached or a configuration that is not valid. The check
  stops at the first such error.

Semantic memory's partition, for the vector store backend, is checked by
looking its name up in its registry, only when the registry validated. A
pending partition, from a `prepare` that is running or that stopped between
reserving the partition and confirming it, ends the check without an answer:
`prepare` gives up on a pending partition too.

It does not validate:

- **graph stores**, which have no `validate_prepared`. A configured
  NebulaGraph graph store makes the check exit with 3, and running `prepare`
  for it is safe, since it creates only what is missing. So with a
  NebulaGraph graph store configured the check always answers 3, and a
  caller that follows it runs `prepare` on every start, as it would without
  the check. Neo4j graph stores are not prepared, so they do not affect the
  answer.
- **a partition's own resources**, such as a SQLite vector store's tables
  for each partition, created on the request path, nor whether the vector
  store holds semantic memory's partition: finding a SQLite store's
  partition takes a started store.

A 3 does not promise that `prepare` will change the answer. The pgvector
semantic storage's tables come from Alembic migrations, and `prepare` applies
only migrations the database has not recorded: if one of those tables is
dropped afterwards, the check answers 3 before and after `prepare`. The same
holds for a table or collection that exists with a shape other than the one
this version defines, since `prepare` creates only what is missing. A SQLite
vector store whose index directory is missing answers 3 even when it holds
data: `prepare` then creates an empty directory, the check passes, and the
lost indexes show only when a request fails to load one.

It builds embedders and opens stores as `prepare` does, so it makes the same
network calls, and on SQLite it creates a database file that is missing.
Unlike the other modes it does not clear `PROMETHEUS_MULTIPROC_DIR`, which a
live server may share; it creates the directory if it is missing, and, like
any process with the variable set, leaves its own metric files there.

## The store contract

Every storage interface has `prepare`. On a store with none of its durable
resources, it creates what the store needs; run again on what it created, it
changes nothing. It runs before `startup`, while no other process uses the
store, and promises nothing for any other state. Some stores' creation code
does more, such as converting session tables and Neo4j semantic memory data
of an older shape or upgrading pgvector semantic storage's tables, but
nothing relies on that, and a database an earlier release created is
recreated.

`validate_prepared` changes nothing. It raises `NotPreparedError` when
something `prepare` creates is missing, or is not what the store needs. It is
a method of its own, apart from `startup`, so a store can be validated
without starting a server.

`startup` creates nothing: it calls `validate_prepared`, opens the store on
what `prepare` created, and does what serving needs beyond that, such as
loading a Milvus collection or replaying a SQLite vector store's pending
operations. So a server that meets a store that is not prepared for it fails
when it opens the store, with an error that says what to do, rather than in
some later query.

Graph stores have neither `startup` nor `validate_prepared`.

## What is validated

- **A SQL store** compares its database with the tables its code declares,
  and accepts only an exact match. Each declared table must have exactly the
  declared columns, each of the declared type, nullability, and collation,
  with a default exactly where one is declared, and exactly the declared
  primary key, foreign keys, unique constraints, check constraints, and
  indexes. Alembic's `compare_metadata` compares the types, nullability,
  indexes, unique constraints, and foreign keys; the store compares the rest.
  Defaults are compared by whether they exist, not by their expressions:
  Alembic compares an expression by running it in the database, which fails
  on a PostgreSQL `json` column. Tables the code does not declare are not
  compared, since several stores share a database.
- **A change that another version made to what a store compares is
  refused**, since each store accepts only an exact match. Whether an older
  version should start on a database that a newer version changed, as a
  rolling upgrade would need, is open (#2026).
- **The SQL lease lock** also requires its fencing counter, a row that
  `prepare` inserts.
- **A vector store** compares its dimensions, metric, and declared
  properties, by type, and accepts only an exact match. Qdrant and Milvus
  report their collection's schema. The SQLite stores keep vectors and
  properties in tables of each partition, so `prepare` records the store's
  schema in the store's catalog, and validation reads that record. `prepare`
  keeps a collection or a record that is already there, so it validates the
  store after creating, and refuses one that has another schema. A
  `SQLiteVectorStore` that saves its indexes also requires their directory;
  if the directory is missing while the store already has saved indexes,
  both `validate_prepared` and `prepare` refuse with a non-`NotPreparedError`
  error instead of creating an empty directory.
  Qdrant and Milvus also require the indexes and settings that `prepare`
  gives their collection, which their documents list.
- **Semantic memory's Neo4j storage** requires its constraints. Its vector
  store backend requires its one partition, when its storage is opened rather
  than in `validate_prepared`: finding the partition takes the partition
  registry, which the storage does not have.

## What `prepare` covers

Every store a server can open under the configuration:

- the session data manager and SQL lease lock on the session database, and
  the episode store;
- event memory's segment store, vector store, and partition registry, the
  deployment's, when it configures event memory;
- every NebulaGraph graph store (a Neo4j graph store creates its indexes as
  its labels grow);
- semantic memory's storage and config store, each when configured, whether
  or not semantic memory is enabled; for the vector store backend, that is
  its vector store, its partition registry, and its one partition.

Some creation stays on the request path, as data-plane work rather than
schema: a SQLite vector store's tables for each partition, Neo4j and
NebulaGraph indexes and types for each session, and Neo4j semantic memory's
index for each set.
