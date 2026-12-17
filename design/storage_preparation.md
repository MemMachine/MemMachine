# Storage preparation

Every store's durable resources (SQL tables, native vector collections and
their indexes, graph schemas) are created by one setup step, `memmachine-server
prepare`, run before servers start. A serving process creates no schema. What a
request creates for a partition, session, or set is data-plane work (see [What
`prepare` covers](#what-prepare-covers)). This document records how that step
is built and what it covers.

## The setup step

`memmachine-server prepare` loads the configuration as the server loads it,
prepares every store a server can open under that configuration, and exits. It
is the same executable as the server and runs from the same image, so the setup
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

The operator runs it before servers start on any store that it has not
prepared: before they first start, after a configuration change that names
another store, and after a store is dropped or recreated. A new embedder
needs a vector store that holds nothing yet: a store keeps the dimensions it
was created with, and vectors from two embedders cannot be compared. The
store's collection has a fixed name, so that means another server or
database, or dropping the collection, and not only a new id for the same one.
A change of store or embedder is made in the configuration file with servers
stopped, never through a running server's configuration API, and an
embedder's model never changes under an existing name.

## The store contract

Every storage interface has `prepare`. On a store with none of its durable
resources, it creates what the store needs; run again on what it created, it
changes nothing. It runs before `startup`, while no other process uses the
store, and promises nothing for any other state. Some stores' creation code
does more, such as converting session tables and Neo4j semantic memory data
of an older shape or upgrading pgvector semantic storage's tables, but
nothing relies on that, and a database an earlier release created is
recreated. `startup` creates nothing: it opens the store on what `prepare`
created, and does what serving needs beyond schema, such as loading a Milvus
collection or replaying a SQLite vector store's pending operations.

## What `prepare` covers

Every store a server can open under the configuration, whether or not the
configuration enables the memory that uses it.

Structures for a partition, session, or set that a request creates stay on
the request path, as data-plane work rather than schema.
