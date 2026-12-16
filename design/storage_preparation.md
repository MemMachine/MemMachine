# Storage preparation

Every store's durable resources (SQL tables, native vector collections and
their indexes, graph schemas) are created by one setup step,
`memmachine-server prepare`, run before servers start. A serving process
creates none of them, and checks the ones it opens. This document records how
that step is built, what it covers, and what the check compares.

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

## The store contract

Every storage interface has `prepare`. On a store with none of its durable
resources, it creates what the store needs; run again on what it created, it
changes nothing. It runs before `startup`, while no other process uses the
store, and promises nothing for any other state. Some stores' creation code
does more, such as converting session tables and Neo4j semantic memory data
of an older shape or upgrading pgvector semantic storage's tables, but
nothing relies on that, and a database an earlier release created is
recreated.

`check_schema` changes nothing. It raises `SchemaMismatchError` when the
store's durable resources are missing or have another schema than the store
needs. It is a method of its own, apart from `startup`, so a store can be
checked without starting a server.

`startup` creates nothing: it calls `check_schema`, opens the store on what
`prepare` created, and does what serving needs beyond schema, such as loading
a Milvus collection or replaying a SQLite vector store's pending operations.
So a server that meets an unprepared or differently shaped store fails when
it opens the store, with an error that says what to do, rather than in some
later query.

Graph stores have neither `startup` nor `check_schema`.

## What the check compares

- **A SQL store** compares its database with the tables its code declares, by
  table and column name. It accepts tables and columns the code does not
  declare: several stores share a database, and a column another version added
  does not by itself stop this one from serving. It does not compare column
  types, constraints, indexes, or collations, so a database that differs only
  in those passes.
- **A vector store** compares its dimensions, metric, and declared
  properties, by type, and accepts only an exact match. Qdrant and Milvus
  report their collection's schema. The SQLite stores keep vectors and
  properties in tables of each partition, so `prepare` records the store's
  schema in the store's catalog, and the check reads that record. `prepare`
  keeps a collection or a record that is already there, so it makes the same
  check after creating, and refuses a store that has another schema.
- **Semantic memory's Neo4j storage** checks that its constraints exist, and
  its vector store backend that its one partition exists.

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
