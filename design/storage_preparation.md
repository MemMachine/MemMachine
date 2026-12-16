# Storage preparation

Every store's durable resources (SQL tables, native vector collections and
their indexes, graph schemas) are created and evolved by one setup step,
`memmachine-server prepare`, run before servers start. A serving process
changes none of them, and validates the ones it opens. This document records
how that step is built, what it covers, what is validated, and how schema
changes are carried.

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
- **No server is running.** A schema change never runs beside code that
  expects the previous schema.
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
changes nothing. A SQL store's `prepare` also brings tables an earlier
`prepare` created up to date, through its lineage. It runs before `startup`,
while no other process uses the store, and promises nothing for any other
state. Pgvector semantic storage's Alembic chain also upgrades that storage's
tables, but nothing relies on that, and a database an earlier release created
another way is recreated.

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

- **A SQL store with a lineage** compares the revision its lineage's version
  table records with the newest revision its code has. It refuses a missing,
  older, or unknown revision, so a server refuses a database that a newer
  release prepared. The SQL lease lock's fencing counter is a row that its
  first revision inserts, so the lease lock also requires that row.
- **Semantic memory's SQL stores**, which have no lineage, compare their
  database with the tables their code declares, by table and column name. They
  accept tables and columns the code does not declare, since several stores
  share a database.
- **A vector store** compares its dimensions, metric, and declared
  properties, by type, and accepts only an exact match. Qdrant and Milvus
  report their collection's schema. The SQLite stores keep vectors and
  properties in tables of each partition, so `prepare` records the store's
  schema in the store's catalog, and validation reads that record once the
  catalog's lineage is valid. `prepare` keeps a collection or a record that
  is already there, so it validates the store after creating, and refuses one
  that has another schema. A `SQLiteVectorStore` that saves its indexes also
  requires their directory.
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

## SQL: one Alembic lineage per store

Each SQL store owns a lineage: the Alembic revisions that create and evolve
its tables, declared beside the store with the store's table metadata. A
lineage records its revision in a version table of its own,
`alembic_version_<lineage>`.

- **Why one version table per lineage.** The configuration places each store
  on a database of its own choosing, so one database holds the tables of
  several stores and another holds a different set. With separate version
  tables, upgrading one store's tables never creates or touches another's,
  and a revision this code does not know is attributed to its lineage: the
  database is newer than the code, not unprovisioned. One shared table with
  a branch per store would lose that attribution.
- **One environment.** A single Alembic environment serves every lineage;
  the lineage selects the revision directory, the version table, and the
  tables autogenerate compares.
- **One transaction per lineage.** A revision that fails leaves the tables as
  they were. On SQLite that needs an engine set up to begin each transaction
  explicitly, since the driver otherwise commits each schema change on its
  own.
- **First revisions start from nothing.** A database whose tables were created
  some other way is not adopted: its first upgrade fails on the existing
  tables, and the database is recreated.

Semantic memory keeps its own mechanisms, since it is expected to be
replaced: pgvector storage runs its existing Alembic chain, and the other
semantic stores create their tables directly.

## Carrying schema changes

### Upgrade procedure

1. Stop the servers.
2. Back up the databases.
3. Run `memmachine-server prepare` from the new release.
4. Start the servers.

### SQL, including EventMemory's segment store

- A change to a store's tables is a new revision in its lineage, generated
  with `alembic -n <lineage> -x url=<database URL> revision --autogenerate`
  against a database upgraded to the previous revision, then reviewed.
- Revisions spell out their operations and never import the store's models,
  which describe only the newest revision.
- A data change belongs in the revision that needs it.
- SQLite revisions alter tables in batch mode, which recreates the table.
  Recreating a table other tables reference needs foreign keys off for the
  transaction and `foreign_key_check` after it.
- Revisions run inside the runner's transaction, so an operation PostgreSQL
  refuses in a transaction, such as `CREATE INDEX CONCURRENTLY`, runs in an
  `autocommit_block`.
- A test upgrades every lineage on empty SQLite and PostgreSQL databases and
  compares the result with the store's models, so a model changed without a
  revision fails it.
- Until a release ships a lineage, a change to it replaces its first
  revision under a new revision id instead of adding one. A development
  database built from the replaced revision then reports a revision the code
  does not know, instead of drifting unnoticed.

### Vector stores

A vector store's schema is a small declaration: dimensions, metric, and
declared properties. Qdrant and Milvus report their collection's live
schema; the SQLite stores keep vectors per partition, so `prepare` records
a store's schema in its catalog, one row for the store and one for each
declared property. So vector stores reconcile instead of keeping versioned
revisions: `prepare` compares the live or recorded schema with the
declaration.

- **A key added to the declaration** is applied in place; records written
  before lack the key, which a declared property allows.
  - Qdrant: a payload index.
  - Milvus: a nullable field and its index.
  - SQLite: a column and index on each partition's tables, and the key's row
    in the recorded schema.
- **Any other change** (dimensions, metric, a key's type, a removed key) is a
  rebuild into a new store, then a switch to it; Qdrant and Milvus aliases
  can make the switch atomic.

Versioned revisions calling vector clients are possible, since the registry's
database is SQL, but the two would not commit together, so every such
revision would have to be an idempotent reconciliation anyway.

### EventMemory data changes

A change of embedder, deriver, or segmenter, or a vector store change that is
not additive, rebuilds the vector side from the segment store: re-derive each
partition's derivatives from its segments, embed them, and write the vector
records and derivative links into the new store, partition by partition.

### Semantic memory, short-term memory, Neo4j, and NebulaGraph

No migration plan: semantic memory is expected to be replaced and
short-term memory removed. A replacement starts with lineages of its own.

### Rolling upgrades

Upgrades stop every server. Running two versions side by side needs:

- revisions tagged expand (additive, readable by the previous release) or
  contract;
- a server check that accepts a database ahead of its code only by expand
  revisions;
- `prepare` refusing a contract revision unless forced;
- online DDL on PostgreSQL;
- every schema change split into expand, a release that reads and writes both
  shapes, and contract, with the previous release tested against the new
  schema.
