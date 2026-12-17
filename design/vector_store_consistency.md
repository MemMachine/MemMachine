# Vector store: consistency

Part of [vector store horizontal scaling](vector_store_horizontal_scaling.md).

## Problem

Once any process may serve any partition, what a read sees of earlier writes,
including writes from other processes, is part of the contract. A contract
that says nothing about it leaves every store, caller, and test to make an
assumption of its own:

- a Milvus store can read at Session consistency, which stalls every search in a
  process behind that process's own writes, and does not make another process's
  searches reflect those writes;
- a caller can read a record back to write it again, which loses an update if
  the read misses an earlier write (#1721);
- a test can require every write to be visible to the next read.

## The contract

`VectorStorePartition` states:

> An `upsert` or `delete` is durable once it returns; queries may not
> reflect it right away. A store that guarantees more states it.

The contract promises only what every store can keep, and a store that
guarantees more says so in its own docstring: if a store states nothing, its
callers assume that queries can lag a write. The contract says nothing about
overlapping writes to one record, so no caller may depend on their outcome. It
promises no read-your-writes, and a query returns records' UUIDs and scores,
from which no caller can read back what it wrote.

## What each store states

| Store | Delay before queries reflect a write (stated by the store) | Overlapping writes to one record (not in the contract) |
|---|---|---|
| SQLite (engine-backed) | none; stated | a known bug: the table and the search engine can apply them in different orders (#1468) |
| sqlite-vec | none; stated | one SQL transaction each |
| Qdrant, one node | not stated; a write returns once applied, since the store waits for it (see [Qdrant](qdrant_vector_store.md)) | applied in one order |
| Qdrant, replicated | not stated, and Qdrant documents no bound: a query reads one replica, which can lack a write while its node is cut off from the others | can diverge across replicas under Qdrant's default `weak` ordering (see below) |
| Milvus | at most `common.gracefulTime` (5 s by default) at Bounded, the level of every read; stated | one write-ahead log order |

The measurements and mechanisms are in the [Qdrant](qdrant_vector_store.md)
and [Milvus](milvus_vector_store.md) documents.

## Read-your-writes on Qdrant and Milvus

Qdrant and Milvus put the cost of a read reflecting every earlier write on
opposite sides. A Qdrant write returns once applied, so on one node every
later read reflects it without waiting: 4 clients searched 1,243-1,414 times
per second (p99 5.8-7.3 ms) beside 4 clients upserting 5 points at a time
777-843 times per second, each upsert taking a p50 of 4.3-4.5 ms (Qdrant
1.19.1 over REST, 4 CPUs / 4 GB, 300 tenants x 1,000 points of 128
dimensions). A Milvus write returns once logged, and a Strong read waits until
the query node has applied the log up to the read's start: 8 tasks made 34-37
searches per second at a p99 of 5.4-6.7 s beside writers in another process
(Milvus 2.6.24, 4 CPUs / 5 GB, the same tenants and points).

Qdrant's write ordering is not the counterpart of Milvus's Strong. It is a
write setting: it orders one point's writes the same way on every replica, and
what it costs, measured in the [Qdrant](qdrant_vector_store.md) document, is
write throughput. Milvus orders every write through its log with no setting. On
a replicated Qdrant the store states no delay: by Qdrant's documentation, a
read can miss a write another replica has (see
[Qdrant](qdrant_vector_store.md)).

## Decisions

**The contract has no `get`.** An `upsert` replaces a whole record, so a caller
that changes part of a record needs the rest of it. Semantic memory's
`update_feature` changes part of a feature and needs nothing from the vector
store. A feature's vector record holds the embedding alone, and the feature's
row in semantic memory's SQL database is the authority for everything else. An
update that is given a new embedding writes the row and the whole vector
record, and any other update writes the row alone. The alternative, an update
that reads the stored embedding back with a `get` and writes it again with the
feature's changed properties, was rejected:

- A read that feeds a write turns a stale read into a lasting wrong write.
  Concurrent updates could write an old embedding back over a new one on every
  backend at every consistency level, and a read that missed the record would
  fail the update after the row had committed (#1721).
- A `get` safe to write from must reflect every write that returned before it
  began, from any process. Qdrant gives that on one node; on replicas, by its
  documentation, a read can miss a write another replica has. Milvus gives it
  only at Strong, whose wait under steady writes is measured in the
  [Milvus](milvus_vector_store.md) document.

**A query returns UUIDs and scores.** Returned properties would be copies
of what the callers' own stores hold, only as fresh as the store's reads,
and an invitation to treat them as the record; no caller needs them. Each
caller resolves a hit through the store that owns the mapping: event
memory through the derivative link rows of the [segment
store](segment_store_shared_tables.md#design), semantic memory through the
feature row's `vector_uuid` column. Properties are still stored and filtered
on.

**Every read of a store runs at one level.** On Milvus that is Milvus's
default, Bounded, for searches and for the purge's listing alike; the purge is
correct at it because the retention exceeds the delay (see
[purge](vector_store_purge.md)).

**Tests do not require a store to read at Strong.** A test that checks what
the backend holds reads it past the store, at Strong where the backend has
levels (the `count_stored` and `stored_uuids` hooks of the partition lifecycle
tests that the remote vector stores share). A test whose subject is what the
store's own read returns first settles: `settle(partition)` returns once the
store's reads reflect every earlier write, a no-op on Qdrant and one Strong
read on Milvus.

**Clients are asynchronous.** A library's async client is used whenever one
exists, except inside a callback that another library runs on a worker thread,
such as the filter check a search engine makes for each candidate, which
cannot await; a synchronous client on worker threads holds a thread of the
process's shared executor for every request's duration, and slow requests then
starve every other call (measured in the [Milvus](milvus_vector_store.md)
document).

## Overlapping writes on replicated Qdrant

Under Qdrant's default `weak` ordering, overlapping writes to one point through
different nodes can leave replicas disagreeing. `medium` and `strong` prevent
it at a cost to write throughput (measured in the
[Qdrant](qdrant_vector_store.md) document), with two exceptions in Qdrant's
documentation. `medium` "might cause minor inconsistencies in case of leader
change". And while a shard is copied with the default transfer method, updates
reach the new replica unordered, whatever the ordering. The contract does not
promise convergence, so the store keeps the default. A caller that depended on
the outcome of such writes would need `medium`, or `strong` to rule out the
leader-change case, and for either a transfer method that keeps order. `strong`
costs the same as `medium` but makes writes unavailable while a shard's
permanent leader is down.

## Alternatives considered

- **Leave consistency unstated.** Every caller would have to assume the
  weakest backend, and nothing would tell a store's author what to meet.
- **Promise read-your-writes.** Strong on Milvus stalls every read behind
  every tenant's writes (measured in the [Milvus](milvus_vector_store.md)
  document), and Qdrant documents that a read on a replicated collection can
  miss a write another replica has.
- **A `get` that reads at Strong.** It takes little code, the level on one
  call, but an update that reads back and writes again still has the
  lost-update race, and the contract would have a clause that Milvus meets
  only at Strong's cost.
- **Carry write timestamps across processes**, in the registry (a SQL write
  per upsert) or as session tokens returned to API clients (an API change),
  for read-your-writes. No caller needs read-your-writes on search.
- **Per-handle guarantee timestamps on Milvus**, so a tenant waits only for
  its own writes: pymilvus does not return a write's timestamp from its client
  API and documents a caller's guarantee timestamp as valid only at the
  `Customized` level, and the timestamp lives in one process.
