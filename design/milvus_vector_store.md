# Milvus vector store

How the Milvus store meets the shared contracts: [partition
registry](partition_registry.md),
[purge](vector_store_purge.md), [consistency](vector_store_consistency.md),
[isolation](vector_store_isolation.md).

## Layout

- **One native collection per store**, named `sys_` followed by the vector
  store name. It holds every partition of the store, one partition UUID each.
  Creating a partition creates nothing in Milvus.
- **Fields:** `id` (VARCHAR primary key, `"{partition_uuid}:{record_uuid}"`),
  `record_uuid` (VARCHAR), `partition_key` (VARCHAR, the partition UUID,
  `is_partition_key`), `vector` (FLOAT_VECTOR), and one nullable typed field
  per declared property, `_p_<name>`. Dynamic fields are off, and a record or
  a filter naming an undeclared key is refused, so every property is a typed
  field.
- **Tenancy:** partition-key multi-tenancy with `partitionkey.isolation`: each
  sealed segment's vector index is built per group of tenants, so in a sealed
  segment, a search filtered on one partition UUID searches only its group.
  Milvus documents isolation for HNSW indexes; the store's HNSW_SQ is one.
- **Vector index:** HNSW_SQ, 4-bit codes with FP16 refinement, M=18,
  efConstruction=240: what AUTOINDEX builds on CPU from Milvus 2.6.10
  (`autoIndex.params.build`, `autoindex_param_nocuda.go`). Naming it keeps the
  index from depending on the server's version (2.6.8 and 2.6.9 build float32
  HNSW) or its `autoIndex.params.build` if the server's `autoIndex.enable` is
  off, its default. A server that turns it on, which Milvus marks as for cloud
  instances, builds `autoIndex.params.build` in place of the named index's
  type and parameters (`internal/proxy/task_index.go`). A search sets only
  `refine_k = 8` and leaves `ef` at knowhere's default, `max(limit, 16)`. With
  these settings, knowhere walks the graph on the 4-bit codes keeping `max(ef,
  limit x refine_k)` candidates, and rescores `limit x refine_k` of them
  against the FP16 vectors. Neither the index's type and parameters nor the
  search parameters are configurable until something needs them.
- **Declared properties:** each has a scalar AUTOINDEX, which Milvus resolves
  by type (on 2.6.24, BITMAP for BOOL, STL_SORT for TIMESTAMPTZ, HYBRID
  otherwise: BITMAP under 100 distinct values, STL_SORT above). A datetime is
  a TIMESTAMPTZ field holding its instant, written in UTC, because a filter
  compares only instants, a search returns only record UUIDs and scores, and
  the SQL store that is the source of truth keeps the offset. Milvus caps a
  collection at `proxy.maxFieldNum` fields (by default 64 on 2.6 and 256 on
  3.0), so with the default a store declares at most 60 properties on 2.6. A
  condition other than `!=` whose value is of another type than its key
  declares matches nothing; its negation, and `!=` with such a value, match
  every record. Negation is the complement, as on Qdrant: a negated comparison
  or membership test holds where the property has no value, which Milvus's
  SQL-style null evaluation does not give on its own.
- **Scores** are the server's (cosine similarity, inner product, and the
  square root of Milvus's squared Euclidean distance).
- **Server-configured limits stay the server's.** A search `limit` reaches the
  server, which refuses one above `quotaAndLimits.limits.topK`. A declared
  string's VARCHAR length is `max_varchar_length` (65,535 by default,
  within `proxy.maxVarCharLength`), and a purge batch `purge_batch_size`
  (10,000 by default, within `quotaAndLimits.limits.maxQueryResultWindow`);
  both are settings, not constants. A native collection keeps the VARCHAR
  length it was created with, so a changed `max_varchar_length` applies to
  native collections created afterward. A declared property's field name is its
  key, at most 32 bytes, under `_p_`, within `proxy.maxNameLength` (255 by
  default).
- **Preparation converges:** `prepare` creates the collection if it is
  missing, and each index, named by its field, that is missing. `startup`
  loads the collection, a no-op when it is loaded already.
- **A delete raises if Milvus did not accept every key sent.** Milvus counts the
  primary keys a delete accepts, present or not (milvus-io/milvus#51566), and
  pymilvus's async client returns that count for a delete Milvus rejected, so
  the store compares it with the keys it sent.
- **Oversized upserts are halved.** Milvus refuses a request over
  `proxy.grpc.serverMaxRecvSize` (64 MiB by default, 128 MiB from 3.0.2) with
  gRPC's RESOURCE_EXHAUSTED status before writing any of it, and pymilvus
  raises that status as it is. An upsert refused so is halved until its halves
  fit or a single entity is refused, as on Qdrant. The store raises any other
  error it gets from pymilvus and does not send the upsert again: a timed-out
  request may still be applied, and sending it again adds load to a server
  already too slow. pymilvus itself raises at once if a request timed out; if a
  request failed with a gRPC status such as UNAVAILABLE, it sends the request
  again until the store's `request_timeout_seconds` has passed
  (`retry_on_rpc_failure`).
- **Milvus Lite is not supported.** It is not a realistic production
  deployment, and it is a separate embedded engine that indexes and enforces
  collection properties differently, so tests on it say little about a Milvus
  server; a URI ending in `.db`, which pymilvus serves with Lite, is refused.
  Every call the store makes exists in Milvus 2.6.8 and later; CI tests
  against 2.6.24.

### Why a shared collection

Measured (Milvus 2.6.24, 4 CPUs / 5 GB; 200 tenants: 1 of 50,000, 10 of 5,000,
50 of 1,000, 139 of 100; 163,900 vectors of 128 dimensions; one run):

| | Shared (partition key + isolation) | One collection per tenant |
|---|---|---|
| Setup (create, insert, index, load) | 18 s wall, 30 CPU-s | 839 s wall, 167 CPU-s |
| Memory after load | 0.83 GB | 0.98 GB (about 0.7 MB more per collection) |
| Admitting a tenant | a registry row; nothing in Milvus | 2.0 s: create, index, load an empty collection |
| Recall@10 (50k / 5k / 1k / 100-row tenants) | 1.00 / 0.985 / 0.997 / 1.00 | 1.00 / 0.983 / 1.00 / 1.00 |
| Search p50 (same classes) | 2.4 / 1.6 / 1.2 / 1.2 ms | 1.8 / 1.1 / 1.0 / 0.9 ms |
| Searches per second, 4 at a time | 3,007/s | 2,982/s |

A search of a tenant's own collection took 0.2 to 0.6 ms less at the median,
and 4 searches at a time ran at the same rate within 1%. The shared collection
takes far less to set up, holds less memory, and admits a tenant without
creating anything in Milvus. The collections of this comparison and of the
key, purge, consistency, and client measurements below also had a JSON field,
which the store does not have.

The per-tenant collections' 1k-row recall of 1.00 is an artifact: Milvus does
not index a segment under 1,024 rows, so those tenants were searched exactly.
Milvus also caps a deployment's collection count.

### Why this index

The Milvus issue that asked for HNSW_SQ as AUTOINDEX's default names lower
memory, faster search, and accuracy kept by FP16 refinement, and says to raise
`ef` and `refine_k` if recall is insufficient (milvus-io/milvus#47386); with
no search parameters, knowhere rescores only the results the 4-bit codes
picked (`refine_k = 1`). The store keeps every default but `refine_k`.

Measured on Milvus 2.6.24 (180k vectors of 384 dimensions from a mixture of
64 clusters; tenants of 100k, 10k, 1k, and 100 rows; 100 queries per tenant
size; recall@k against exact search within the tenant), on the 100k-row
tenant, over two runs, or one run where marked:

| Index and search | Recall@10 | Recall@100 | Search p50, k=10 / k=100 |
|---|---|---|---|
| AUTOINDEX, no search parameters (one run) | 0.73 | 0.88 | |
| HNSW_SQ, `refine_k = 4` | 0.945-0.955 | 0.998-0.999 | 2.2 / 2.6-3.0 ms |
| HNSW_SQ, `refine_k = 8` (the store) | 0.988-0.990 | 0.999 | 2.2-2.3 / 2.7-3.0 ms |
| HNSW_SQ, `refine_k = 16` | 0.993-0.994 | 0.999 | 2.4 / 3.7-4.0 ms |
| HNSW_SQ, `ef = max(k, 128)`, `refine_k = 4` | 0.989-0.990 | 0.998-0.999 | 2.3-2.4 / 2.5-2.6 ms |
| Float32 HNSW, M=18, efConstruction=240 | 0.855-0.860 | 0.984-0.986 | 2.3-2.6 / 2.5-2.6 ms |
| Float32 HNSW, M=18, efConstruction=240, `ef = max(k, 128)` | 0.998-1.000 | 0.992-0.993 | 2.3-2.5 / 2.5-2.6 ms |
| Qdrant store as configured (one run) | 0.977 | 0.940 | 5.8 / 5.9 ms |

Smaller tenants recall 0.99 or more in every HNSW_SQ row with `refine_k` of
4 or more. The build is not deterministic: one float32 index scored 0.987 and
0.998 at recall@10 in two runs, so a difference of 0.01 is noise.

Recall is lost mainly to the 4-bit codes and to keeping too few candidates
during the walk; the two graph builds compared differed in recall by at most
0.03. Across 96 comparisons in two runs, an index built with MemMachine's own
HNSW engines' parameters (hnswlib and usearch: M=16, efConstruction=128)
recalled up to 0.03 less than one built with AUTOINDEX's and at most 0.002
more, and building took 1.3 to 1.7 times as long with AUTOINDEX's. Raising
`ef` to `max(k, 128)` added 0.034-0.045 to recall@10 at `refine_k = 4` and at
most 0.007 at `refine_k` of 8 or 16; with `ef = max(k, 128)`, recall@10 was
0.80, 0.94, and 0.99 for `refine_k` of 1, 2, and 4 (one run). With the default
`ef`, `refine_k = 8` is the smallest value measured that comes within about
0.01 of float32 HNSW searched with `ef = max(k, 128)` at k=10 and at least
matches it at k=100, at a latency within noise of `refine_k = 4`; 16 recalls
within noise of 8 and adds 1 ms at k=100.

Memory, measured on Milvus 3.0.2 at 600k vectors of 768 dimensions (tenants
of 200k, 50k, 5k, and 2,000 of 100; M=16, efConstruction=200, `ef = 64`,
`refine_k = 2`, and 4 searches at a time; 4 CPUs; one run): HNSW_SQ took 0.8
GB less than float32 HNSW and 2.9 against 3.7 ms of CPU per search on the 200k
tenant, at similar recall. Partition-key isolation halved the index-build CPU
there (855 against 448 CPU-seconds) for about 0.2 GB more memory, with search
throughput unchanged.

## The composite key

The partition UUID is in the primary key because Milvus's upsert inserts an
entity and deletes every entity that the native collection already holds under
the same primary key, whatever its partition key (`AllPartitionsID`): with the
bare record UUID as the primary key, one partition's upsert would delete
another partition's record of the same UUID. With the composite key, two
partitions' records of one UUID are two entities, and a reused UUID's record is
stored, which meets the [isolation](vector_store_isolation.md) guarantee. The
record UUID is also kept in its own field, which a search returns. Measured
against bare keys (Milvus 2.6.24, 4 CPUs / 5 GB; 1.3M rows: 1,000 tenants of
1,000 and 3 dead tenants of 100,000; one run):

| p50 | Composite key | Bare key | Bare, filtered on partition UUID |
|---|---|---|---|
| Delete 1 id | 1.16 ms | 0.97 ms | 200 ms (a delete by filter queries first) |
| Upsert 5 | 1.72 ms | 1.46 ms | |
| Search | 1.48 ms | 1.69 ms | |

A separate sweep (Milvus 2.6.24, 300 tenants x 1,000 rows, read at Session)
found overwrites slower with the composite key in both of two rounds: 3-12%
fewer points per second at 1 point per request, 7-10% at 100, and 26-31% at
1,000, where the throughput with each key also varied by 38-47% between
rounds. For new points, overwrites of 10, deletes, 8 concurrent writers, and
searches alone, single rounds showed costs of up to 21.5% in throughput or
median latency, but the cost that every round showed was at most 6%.

## Purge

Bounded batches. A round lists up to `purge_batch_size` of the partition's
primary keys, by a query on the partition UUID field at the store's read
level, and deletes them by key. Measured (Milvus 3.0.2; 2.11M points indexed
with AUTOINDEX, without isolation, and read at Session; deleted partitions of
10k to 1M among live tenants under search, upsert, and scroll traffic, with a
one-second pause after each round; 2 CPUs / 4 GB): rounds stayed flat to the
end of a 1M purge, at a median of about 100 ms in one run and 200 ms in two
others, and no other tenant's request took more than 0.7 s; one filter-delete
of 1M points instead stalled every tenant's reads for 3-4 s and writes for
2.5-9 s; that filter-delete was not measured in the store's layout. In that
layout, at Bounded, beside searches only, with a one-second pause after each
round (one run at each memory size), a 1M purge took 100 rounds and 123 s at 6
GB. At 4 GB, Milvus ran short of memory and refused deletes: one early on,
and, once 960,000 entities had been deleted, every one until the run gave up
after five minutes. In a separate measurement (Milvus 2.6.24, 4 CPUs / 5 GB,
1.4M rows, rounds 1 s apart), a round that listed and deleted 10,000 keys took
a median of 88-106 ms when it listed by the partition UUID field and 91 ms
when it listed by primary-key range, and listing by the field used 16-26% less
server CPU.

The listing reads at Bounded, like every other read, and is correct there: a
Bounded read is at most `common.gracefulTime` (5 s by default) behind, far
inside the tombstone retention, and waits rather than read staler, so a round
that lists nothing has found the partition empty. When the query node keeps
up, a Bounded read waits for nothing, so a round can list entities whose
deletion by the previous round the node has not applied yet, and delete them
again. With one purging process and no concurrent writes, the one-second pause
between the rounds of the server's [sweeper](vector_store_purge.md#the-sweeper)
left nothing to list again. Under concurrent writes the node can apply a delete
more than a second late, and sweepers in several processes can claim consecutive
rounds of one partition with no pause between them, so a round can still list
entities already deleted and delete them again: repeated work, never a wrong
result.
Measured with one purger and no writers (Milvus 2.6.24, 4 CPUs / 5 GB; one
deleted partition of 200,000 entities among 50 live tenants of 2,000, 128
dimensions; rounds of 10,000 on the async client while 4 tasks search live
tenants; two runs each):

| Listing level | Pause | Rounds | Entities listed again | Wall | Search p99 |
|---|---|---|---|---|---|
| Bounded | 1 s | 20 | 0 | 21.5-22.7 s | 4.7-8.9 ms |
| Session | 1 s | 20 | 0 | 21.4-21.7 s | 3.4-5.8 ms |
| Strong | 1 s | 20 | 0 | 24.2-24.4 s | 3.7-4.2 ms |
| Bounded | none | 63-78 | 430,000-580,000 | 6.2-7.7 s | 29-47 ms |
| Session | none | 20 | 0 | 4.2-4.5 s | 7.1-9.1 ms |
| Strong | none | 20 | 0 | 2.1-2.5 s | 7.8-8.1 ms |

At 1M (Milvus 3.0.2, the collection and traffic of the first measurement in
this section, with the listing and the other tenants' reads at the level
named; one deleted partition of 1M, rounds of 10,000): at the one-second pause
Bounded took 114.4 and 114.9 s over 101-102 rounds and Session, in three runs,
111.4 to 121.2 s over 101, every entity purged each time. With no pause,
Bounded took 118.9 s over 379 rounds, and other tenants' requests took up to
52 s; Session took 12.7 and 25.0 s over 101 rounds, and no request took more
than 0.8 s.

## Consistency

**How Milvus orders and reads.** Each write is appended to its shard's
write-ahead log, which stamps it with a timestamp at append
(`internal/streamingnode/server/wal/interceptors/timetick/timetick_interceptor.go`,
v2.6.24), and every replica applies the log in that order, so a record's
writes take effect in one order everywhere. A query node searches at its
*tsafe*, the point up to which it has applied the log, after waiting until
that reaches the request's guarantee timestamp (`waitTSafe`,
`internal/querynodev2/delegator/delegator.go`):

- `Strong`: the request's own start, so the read reflects every write that
  returned before it;
- `Bounded`: the start less `common.gracefulTime` (5,000 ms by default);
- `Session`: the searching process's last write, which pymilvus caches per
  process and collection (`GlobalCache.collection_ts`); a process that wrote
  nothing waits for nothing;
- `Eventually`: no wait.

A request that names a level overrides the collection's
(`internal/proxy/task_query.go`). The wait is per shard, not per tenant: every
tenant of a native collection shares its shards' logs, so a Strong or Session
read waits for every tenant's writes. When the node keeps up, a Bounded read
waits for nothing and reads the node's latest state; when it falls further
behind, the read waits rather than reads staler, and fails over to another
replica if the node's tsafe stalls for 3 s (`queryNode.waitTsafeStallTimeout`,
from 2.6.16).

**The store reads at Bounded**: it creates its native collection at Bounded by
name, rather than at whatever level pymilvus defaults to, and names no level
on a read, so every read runs at the collection's level. The level is not
configurable until something needs it, like the index and the search
parameters.

Measured on Milvus 2.6.24 (4 CPUs / 5 GB; one native collection in this
layout, 300 tenants x 1,000 rows of 128 dimensions; 8 tasks searching tenants
0-149, top 10, on the async client; 4 writers upserting 5 new points at a time
into tenants 150-299, which the searches never read; collection created at
Bounded, the level named on each search; 15 s per phase, two rounds, the
second in reverse order):

| Writers | Search level | Searches/s | p50 | p99 |
|---|---|---|---|---|
| none | Session | 852-3,486 | 2.0-5.2 ms | 6.1-57 ms |
| none | Bounded | 1,143-3,816 | 1.9-4.3 ms | 4.3-36 ms |
| same process | Session | 4.8-7.5 | 674-898 ms | 3.6-5.9 s |
| same process | Strong | 5.8-6.9 | 386-565 ms | 6.8-8.9 s |
| same process | Bounded | 627-1,212 | 4.7-8.1 ms | 38-60 ms |
| same process | Eventually | 628-1,151 | 4.9-7.6 ms | 42-59 ms |
| other process | Session | 798-881 | 6.0-6.5 ms | 46-56 ms |
| other process | Bounded | 665-862 | 6.2-6.6 ms | 47-57 ms |
| other process | Strong | 34-37 | 5.7-7.0 ms | 5.4-6.7 s |

Writes grow the collection, so later phases run slower; the ranges cover both
rounds. Session stalls whenever the searching process also writes, which is
MemMachine's normal case, and Strong stalls whoever writes; Bounded serves as
many searches as Eventually.

**Tests** run the store at Bounded, its only level, and settle before its
reads: one Strong read of the native collection, after which, with one
replica, the store's reads reflect every earlier write (see
[consistency](vector_store_consistency.md)).

## Client

The store calls pymilvus's `AsyncMilvusClient`, whose docstring calls it
experimental and partial; it has every call the store makes. The alternative,
the synchronous `MilvusClient` under `asyncio.to_thread`, holds a thread of
the event loop's default executor, min(32, CPUs + 4) threads shared by every
`to_thread` call of the process, for as long as Milvus takes to answer, a
read's wait for its level included. Measured on Milvus 2.6.24
(collection Bounded; writers in another process; the measured process running
8 Bounded searches plus G gets by id at level L; 15 executor threads for the
synchronous client; two rounds):

| Beside the 8 searches | Client | Searches/s | Search p99 | Get p99 |
|---|---|---|---|---|
| nothing | sync | 859-1,586 | 30-45 ms | |
| 4 Strong gets | sync | 995-1,379 | 31-46 ms | 2.8-3.4 s |
| 32 Bounded gets | sync | 233-237 | 66-81 ms | 66-78 ms |
| 32 Strong gets | sync | 13-14 | 8.6-9.7 s | 11.9-12.5 s |
| nothing | async | 1,222-1,624 | 31-41 ms | |
| 4 Strong gets | async | 887-1,182 | 33-46 ms | 2.6-3.4 s |
| 32 Bounded gets | async | 210-249 | 76-104 ms | 74-102 ms |
| 32 Strong gets | async | 315-947 | 46-64 ms | 0.1-5.0 s |

On the synchronous client, once more calls waited than the executor had
threads, every other call of the process queued behind them; on the async
client a waiting call holds no thread. The server-side wait is the same on
both. So is the drop beside 32 Bounded gets, which keep the server's CPUs
busy whichever client sends them.

## Consequences

- A native Milvus collection from release 0.4.0 or earlier has another name
  than this store's, so the store neither reads nor purges it; dropping it
  frees its space.
- A deployment that raises `common.gracefulTime` lengthens the store's read
  delay, which the tombstone retention must still exceed by far.
