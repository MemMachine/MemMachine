# Vector store horizontal scaling

## Problem

A `VectorStore` contract under which at most one process manages a
collection, with the consumer sharding names across processes, makes the
stores' correctness depend on sharding that no consumer performs. Qdrant and
Milvus stores built on that contract fail across processes:

- a catalog kept inside the backend, read and then written, does not
  arbitrate a create, a delete, or a purge between processes;
- process-local locks serialize one process's operations only;
- with a collection's name as the tenant discriminator on its records,
  deleting and re-creating a name does not end the old partition (#1563).

The goal is that any number of MemMachine server processes, on any hosts, can
serve any partition of a Qdrant or Milvus store they share, with:

- creation of a partition name arbitrated once;
- deletion final, not undone by a write in flight;
- a re-created name starting empty;
- reclamation of deleted data bounded in cost and safe to run from every
  process;
- reads whose relation to earlier writes the contract states;
- partitions isolated from one another whatever record UUIDs they carry.

The SQLite stores keep their single-process (engine-backed store) and
single-node (sqlite-vec) bounds.

## The store and its partitions

A vector store is constructed with a name and a schema: a dimensionality, a
similarity metric, and declared properties. Every record it holds has a vector
of that dimensionality, and any declared property it carries has its declared
type. The composition root builds the stores its services
need, and the name keeps two stores over one backend apart. Within a store, a
partition holds one tenant's records, addressed by the UUID its owner's
[partition registry](partition_registry.md) mints for it, and every search
runs within one partition. Every partition of a store shares the store's
schema.

## Documents

Shared: contracts and choices made with every backend in mind.

| Document | What it covers |
|---|---|
| [partition registry](partition_registry.md) | The SQL catalog that arbitrates which partitions exist and their UUIDs, reservations and registrations, handles and their fencing, creation races, and the partition manager's creation and purge rounds over the owner's stores. |
| [purge](vector_store_purge.md) | Tombstones, the retention, the claim, backoff, the sweeper. |
| [consistency](vector_store_consistency.md) | What a query sees of earlier writes, as the contract states it; why the contract has no `get`; asynchronous clients; how tests observe state. |
| [isolation](vector_store_isolation.md) | Isolation between partitions, record UUIDs and their reuse, and whether other vector databases can meet the guarantee. |

Per backend: how each implementation meets the contracts, and the measurements
behind its choices.

| Document | What it covers |
|---|---|
| [Qdrant](qdrant_vector_store.md) | One native collection per store, per-tenant graphs, derived point ids, filtered-search correctness, purge by filter, consistency on one node and replicated. |
| [Milvus](milvus_vector_store.md) | One native collection per store, partition-key tenancy, the composite key, the index, purge in batches, consistency levels, the async client. |

## Lifecycle of a partition

1. **Create.** The owner, such as event memory, creates the partition by
   name through its partition manager. The manager reserves the name in the
   registry, which inserts a pending row under a freshly minted UUID, then
   creates the partition in each store and confirms the reservation, which
   marks the row live. On Qdrant and Milvus, creating the partition does
   nothing, since its records go into the store's one native collection,
   which `prepare` created. A racing creator loses at the registry's primary
   key, and a lookup of a pending partition raises `PartitionPendingError`.
2. **Get.** The registry resolves the partition name to the live partition
   and returns its registration, and the owner gets each store's handle on
   the partition's UUID.
3. **Use.** Every record a handle writes is stored under the partition's
   UUID, and every read and delete is scoped to it. Before each of its
   writes and reads, and after each of its writes and deletes, the owner
   checks that the partition is still live.
4. **Delete.** One registry transaction removes the partition's row and
   queues a tombstone. Every operation the owner begins on that partition
   afterward raises, in every process.
5. **Purge.** Once the retention (a day by default) has passed, sweepers in
   every process that has used the memory since it started claim tombstones
   oldest first and purge each partition's records from the owner's stores, a
   round at a time. The round that finds the purge finished in every store
   drops the partition from the stores, and the registry deletes its
   tombstone.

## Guarantees by store

| Store | Processes that may serve a partition | Queries reflect a write | Deletion reclaims |
|---|---|---|---|
| SQLite (engine-backed) | one | as soon as it returns | by purge rounds, after the retention |
| sqlite-vec | any on one node | as soon as it returns | by purge rounds, after the retention |
| Qdrant | any, sharing the owner's registry | not stated; on one node as soon as it returns, since the store waits for each write; replicated, with no bound that Qdrant documents | by purge rounds, after the retention |
| Milvus | any, sharing the owner's registry | within the server's `common.gracefulTime` (5 s by default) at Bounded | by purge rounds, after the retention |

## Configuration

Event memory's long-term memory configuration names the relational database
that holds its partition registry (`partition_registry`) and the retention
before a deleted partition's purge starts (`tombstone_retention_seconds`, a
day by default). `request_timeout_seconds` (30 s by default) in `QdrantConf`
and `MilvusConf` bounds each request to Milvus, and to Qdrant over gRPC.
Over REST, the default, it bounds each step of a Qdrant request: connecting,
sending, and each wait for data. On a Qdrant or Milvus vector store, event
memory's retention must be at least 300 seconds plus 10 times the request
timeout (see [purge](vector_store_purge.md)).

## Related work

- The segment store's shared tables ([its
  design](segment_store_shared_tables.md)), like a vector store's partitions,
  are keyed by the partition UUID its owner's registry mints.

## Deployment consequences

- Existing Qdrant and Milvus data is not carried over. The stores name their
  native collections by vector store name. No release through 0.4.0 used those
  names, so an existing collection stays as it is, never read or purged, until
  it is dropped, before or after upgrading. No migration is provided.
- Milvus Lite is not supported; the Milvus store needs a Milvus server.
- Event memory needs a relational database for its partition registry.
