# Vector store: isolation between partitions, and record UUIDs

Part of [vector store horizontal scaling](vector_store_horizontal_scaling.md).

## Problem

A record is addressed by its UUID within its partition, and an upsert
replaces a whole record. On a backend where the partitions of a store share
one id space, one partition's upsert of a UUID another partition already
holds would replace that other partition's record. Qdrant is such a backend
as MemMachine lays it out: a store's partitions share its native collection
and that collection's one space of point ids. A rule on callers, that a
record's UUID is minted by the service and never a value a caller supplied,
prevents the replacement as long as every ingestion path honors the rule.
This document answers what keeps partitions apart, what happens when a UUID
is reused (across partitions, across partitions created under one name, or
by a caller that chose it), and what the contract can promise, given that
every backend has to be able to keep the promise.

## Partitions under one name

- A partition's UUID is a random UUID (version 4) minted by the registry when
  the partition's name is reserved, one for each partition created under the
  name (see [partition registry](partition_registry.md)). Every read, write,
  and delete of a handle is scoped to it.
- A UUID is never minted again while a pending or live partition holds it
  or its tombstone is queued, so a partition created again under a name
  starts empty: it adopts no deleted partition's records, and no deleted
  partition's purge reclaims the new partition's records, whatever record
  UUIDs either partition used.

## The guarantee

`VectorStorePartition`'s contract scopes every data operation to the
partition: a record's UUID names a record in that partition only, and the
same UUID in another partition names another record.

A record UUID may come from anywhere, a caller included: reusing one in
another partition stores another record, and no operation on one partition
reads, replaces, or deletes another's.

| Store | How ids are scoped to a partition |
|---|---|
| SQLite, sqlite-vec | a records table per partition |
| Milvus | the partition UUID in the primary key, `"{partition_uuid}:{record_uuid}"` (see [Milvus](milvus_vector_store.md)) |
| Qdrant | the point id is a UUIDv5 of the record UUID under the partition UUID, with the record UUID kept in the payload (see [Qdrant](qdrant_vector_store.md)) |

A UUIDv5 carries 122 bits of a SHA-1 hash, and deriving one from a random
partition UUID and any record UUID gives a caller no way to aim at another
partition's point: the known collision attacks on SHA-1 have to choose both of
the inputs that collide, and the input of the other partition's point is already
fixed.

### Other backends

Surveyed from vendor documentation and source (2026-09-29, rechecked
2026-12-16; none was run for the survey, though Qdrant and Milvus are
measured in their own documents). Every one of them can keep the guarantee,
almost always by scoping the id.

| Backend | Per-tenant unit that scopes ids | Tenant in the native id | Conditional write (outcome on collision) |
|---|---|---|---|
| Qdrant | (custom shard keys; ids "only enforced to be unique within a shard key", which Qdrant calls an anti-pattern) | id must be a u64 or UUID: a derived UUID | `update_filter` (skipped silently) |
| Milvus | collection (deployment caps) | composite VARCHAR key | none found |
| Pinecone | namespace (100 to 1M per index by plan) | string id, 512 characters | none |
| Chroma | collection (Chroma Cloud: 1M) | string id (Chroma Cloud: 128 bytes) | `add` of an existing id is skipped silently; no conditional replace |
| Weaviate | multi-tenancy tenant (recommended; 1M+ tenants) | id must be a UUID: UUIDv5 of the pair | a single insert of an existing id fails (422), not atomically; batch overwrites |
| turbopuffer | namespace (recommended; unlimited) | string id, 64 bytes (a 73-character pair does not fit) | `upsert_condition` (row count 0) |
| PostgreSQL + pgvector | table, or list partition (a few thousand partitions) | composite primary key | `ON CONFLICT ... DO UPDATE ... WHERE` (row count 0) |
| Elasticsearch, OpenSearch | index (shard limits cap it) | composite `_id` (512 bytes); custom routing does not scope `_id` | `op_type=create` (409); scripted upsert (`noop`) |
| Redis Query Engine | none: one keyspace | key prefix | `JSON.SET NX` (nil); Lua |
| LanceDB | table | `merge_insert` on (tenant, id); a write does not check that ids are unique | `merge_insert ... where` (row count 0) |
| MongoDB Atlas | collection (not recommended) | composite `_id` or unique compound index | a filtered upsert on a raw id raises DuplicateKey |
| Vespa | streaming-mode group (`g=` in the document id) | document id | test-and-set (412); a write with `create` ignores the condition while every replica of the document is unavailable |
| Azure AI Search | index (at most 10,000 per service on Serverless, 3,000 on S3 HD) | composite key `{tenant}_{record}` (1,024 characters; no colon) | none |

## Alternatives considered

- **Keep the rule that UUIDs are service-minted.** It holds while every
  ingestion path honors it, and a slip replaces another tenant's record, a
  security failure far from its cause.
- **A conditional upsert on Qdrant** (`update_filter` on the writer's
  partition UUID, first write wins). It keeps partitions from replacing each
  other's points, but a reused UUID's record is dropped without an error, the
  contract has to keep a uniqueness rule for callers, and 8 clients writing
  single points completed about a quarter fewer requests. Conditional writes
  also differ by backend in form and in what a collision answers, and some
  backends, Milvus among them, have none, while scoping the id works on
  nearly every backend in the table above.
- **Check before writing** (read the id, then write if it is absent or the
  writer's). Not atomic: another partition's write can land between the read
  and the write.
- **Bare or reversible point ids on Qdrant.** A bare record UUID as the point
  id lets one partition's upsert replace another's point; a derivation that the
  partition UUID alone can reverse lets anyone who learns two partitions' UUIDs
  and the UUID of a record in one of them compute a record UUID that has the
  same point id in the other. The [Qdrant](qdrant_vector_store.md) document has
  the analysis and the cost of reading the record UUID from the payload.
