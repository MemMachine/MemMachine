# Qdrant vector store

How the Qdrant store meets the shared contracts: [partition
registry](partition_registry.md),
[purge](vector_store_purge.md), [consistency](vector_store_consistency.md),
[isolation](vector_store_isolation.md).

## Layout

- **One native collection per store**, named by the vector store name. It
  holds every partition of the store, one partition UUID each. Creating a
  partition creates nothing in Qdrant.
- **Vectors:** one unnamed dense vector, the store's dimensions and metric.
- **Graphs per tenant, not per store:** HNSW `m=0`, `payload_m=16`. No
  collection-wide graph is built; each value, or range of values, of an
  indexed payload field gets its own graph once it has enough points in a
  segment, so a search filtered on one tenant walks that tenant's graph.
- **The partition UUID:** payload field `sys-partition_uuid`, a keyword
  index with `is_tenant=true`, which also has Qdrant keep a tenant's points
  together. A handle's searches, and the purge's scrolls and deletes, filter
  on it. A handle's deletes name its points' ids instead (see [Point
  ids](#point-ids)).
- **Declared properties:** a payload index per property the store declares,
  typed by the property's type. A record or a filter naming any other key is
  refused. A datetime is written as its instant in UTC: a filter compares only
  instants, a search answers with record UUIDs and scores, and qdrant-client
  drops the seconds component of an offset.
- **Strict mode:** the collection is created with filtering on unindexed
  fields off, for reads and updates alike, so the server refuses a filter on
  a field it has not indexed instead of scanning for it. Every key a filter
  may name is indexed: the declared keys and the partition UUID, so a missing
  index fails a search rather than slowing it. A condition
  whose value is of another type than its key declares matches nothing; the
  store answers it with a filter no point satisfies, since the server would
  refuse it for the field's index.
- **Preparation converges:** `prepare` creates the collection and each payload
  index under separate already-exists guards, so a preparation that failed
  between them is completed by the next. `startup` creates nothing.
- **Client:** `AsyncQdrantClient`, with `request_timeout_seconds` as its
  timeout.
- **Oversized upserts are halved.** Qdrant's REST API refuses a request over
  `service.max_request_size_mb` (32 by default) with a 400 (measured on
  1.19.1; the status is not documented), and a proxy in front of it may refuse
  one with a 413. An upsert refused with either is halved until its halves fit
  or a single point is refused. A malformed batch that Qdrant refuses with a
  400 is halved too, since only the message, which the store does not parse,
  tells the two 400s apart. Sizing requests beforehand would mean repeating
  the encoding qdrant-client does inside its generated API code. gRPC has no
  such limit, because Qdrant's server and qdrant-client set none; an upsert of
  144 MB as REST JSON, a 52 MB gRPC message, went through. Any other error
  raises at once. A timed-out request is not sent again, because it may still
  be applied, and sending it again would add load to a server that may already
  be too slow.

## Point ids

A point's id is `uuid5(partition UUID, record UUID)`, and the record UUID is
kept in the payload, `sys-record_uuid`. A search returns that one payload
field, from which the store reads each match's record UUID; a delete names
the derived ids directly; someone inspecting a collection finds a record by
its derived id, since strict mode refuses a filter on the field, which has no
index.

The id space is the native collection's, shared by the store's partitions,
and Qdrant's upsert replaces a whole point, vectors and payload alike
(`lib/shard/src/update/points/upsert.rs` at v1.19.1). With the record UUID as
the point id, an upsert of a UUID that another partition's point holds would
replace that point and move it to the writer's partition UUID. Derived ids
differ between partitions whatever record UUIDs they carry, so the store keeps
the [isolation](vector_store_isolation.md) guarantee without a rule on callers,
and a partition created again under the same name writes ids that cannot
collide with its deleted predecessor's points awaiting purge.

Measured on Qdrant 1.19.1 (4 CPUs / 4 GB, gRPC; 300 tenants x 1,000 points of
128 dimensions in this layout; searches filtered on a tenant, top 10; one idle
collection for searches, six rounds; a fresh collection per upsert phase,
three rounds):

| | Record UUID as the point id | Derived id, record UUID in the payload |
|---|---|---|
| Searches, 8 clients | 4,748-5,392/s, p50 1.30-1.46 ms | 4,159-4,613/s, p50 1.52-1.67 ms (returning `sys-record_uuid`) |
| Upserts of 1 point, 8 clients | 4,193-4,722/s | 4,064-4,745/s |
| Upserts of 10 points, 8 clients | 1,462-1,733/s | 1,627-1,629/s |

A keyword index on `sys-record_uuid` would let someone who has a record's UUID,
and not the UUID of its partition, find the record by a filter on the field, at
a cost of 4-20% of 10-point upsert throughput over gRPC in two runs, and no
consistent cost over REST in one; it is not added.

The search cost is reading the field back, not the ids: both search variants
ran on one collection with the same derived ids and payload, and differed only
in whether each hit returned `sys-record_uuid`. Qdrant keeps payloads out of
RAM by default (`on_disk_payload: true`; only indexed filter fields stay in
memory), so each hit's field is read from payload storage. Upserts, which
compute the UUIDv5 and store the field, ran the same as with bare ids. If
search throughput at saturation matters, keeping the payload in RAM
(`on_disk_payload=false`) would serve the field from RAM and keep the derived
ids, at the memory of every property's payload; it is not measured.

**Why one-way ids.** The record UUID has to come back from the payload because
a UUIDv5 cannot be inverted, and that is also what makes it safe. An attacker
who writes through the API into one partition, and wants to hide a record of
another partition sharing the native collection, needs a record UUID whose
point id equals the target's. With UUIDv5 that is a second preimage of SHA-1
on 122 bits, about 2^122 work, even for someone who knows both partition UUIDs
and the target's record UUID. The known collision attacks on SHA-1 have to
choose both of the inputs that collide, and the target's input is already fixed.
Isolation then holds as long as the attacker cannot write to Qdrant or the
registry directly; no id scheme protects against an attacker who can write to
either of them.

**Why not reversible ids.** A point id the store can invert, such as the
record UUID XOR the partition UUID, would let a search recover the record UUID
from the point id and return no payload. But if the partition UUID is all the
store needs to invert the mapping, anyone holding the partition UUIDs can aim
a collision: an attacker who knows the target's partition UUID, their own, and
the target's record UUID computes the colliding UUID directly (`record ^
partition_uuid_A ^ partition_uuid_B`), and a write of it through an ingestion
path that passes a caller's UUID through replaces the target's point, which
then disappears from its partition. Partition UUIDs are not guarded as
secrets, since the registry logs them in its warnings and in the errors of
failed purge rounds, and they are in its tables and any backup, as record
UUIDs are in any Qdrant snapshot. So a read-level leak plus an ordinary tenant
account would become targeted deletion of other tenants' records, where under
UUIDv5 the same deletion needs write access to Qdrant or the registry. Any
mapping that the partition UUID alone can reverse, encryption included, is
open to the same attack. An XOR of the whole UUIDs is also not a proper UUID,
because an XOR of two version-4 UUIDs has version 0 and variant 0, and a
UUIDv8 fixes 6 of its 128 bits, leaving 122 free, too few to hold an arbitrary
record UUID's 122 random bits and 4 version bits reversibly.

**Why not a conditional upsert.** Qdrant documents `update_filter` from 1.16.0
(qdrant/qdrant#7006): an upsert filtered on the writer's partition UUID leaves
another partition's point as it is and skips the writer's point without an
error. It keeps bare ids, but a reused UUID's record is dropped without an
error, callers still need a uniqueness rule, and the writer bears its cost
(measured on Qdrant 1.19.1 in two runs on the data and layout above, one client
over REST; the second run applied the filter to derived ids):

| Request | p50 with `update_filter` against without, each round of the first run | Each round of the second run | Server CPU per point, with against without, every round |
|---|---|---|---|
| 1 new point | +57%, +35% | +10%, +5% | x0.75-2.20 |
| 1 point overwritten | +13%, -1% | -14%, +4% | x0.97-1.31 |
| 10 new points | +14%, +11% | -16%, +4% | x0.95-1.20 |
| 10 points overwritten | +12%, +16% | +71%, +7% | x1.07-1.29 |
| 100 new points | +6%, +1% | -4%, +4% | x0.99-1.10 |
| 100 points overwritten | +21%, +60% | +8%, +50% | x1.36-1.76 |
| 1,000 new points | +2%, -1% | -2%, +3% | x1.07-1.53 |
| 1,000 points overwritten | +13%, +11% | +16%, +12% | x0.96-1.30 |
| 8 clients, 1 new point each: requests/s, without -> with | 4,384-4,684 -> 3,440-3,554 (-24%), over gRPC | 2,441-2,549 -> 1,553-1,981 (-27%), over REST | x1.03-1.21 per request |

Both runs show a cost with 8 clients and in overwrites of 100 points or more.
With one client, new points and overwrites of up to 10 points ranged from 16%
faster to 71% slower from round to round.

## Filtered-search correctness

With per-tenant graphs, a search filtered on a tenant *and* a second condition
can return nothing, or unrelated points. Measured on Qdrant 1.19.1 (12 tenants
of 100k points, `m=0, payload_m=16`, a boolean set on half the points; top 10
filtered on the tenant and the boolean, against the same query run exactly):
26 of 60 searches correct with the boolean indexed; 30 returned nothing while
the exact search returned 10; 4 returned 10 points sharing nothing with the
exact top 10; none violated the filter. These failures first appear in 1.15.0
(0 of 60 returned nothing on 1.14.1, 15 on 1.15.0, and 30-45 on 1.15.5, 1.17.0,
and 1.19.1) and are reachable for tenants of a few thousand points and up at
default settings. The store is written as if Qdrant answered these searches
correctly: it has no graphless layout or exact-search workaround.
[#1742](https://github.com/MemMachine/MemMachine/issues/1742) tracks the bug.

## Purge

One filter-delete of the whole partition per round: the round scrolls for one
point of the partition and, when it finds one, deletes by filter. Measured
(Qdrant 1.18.3, 1.19.0, and 1.19.1; 2.11M points with this layout's graphs and
tenant index, and random point ids; deleted partitions of 10k to 1M among live
tenants under search, upsert, and scroll traffic; 2 CPUs / 4 GB): the delete
stalls writes and scrolls on the shard, never searches, for its duration, 1.3
to 2.7 s per 1M points on 1.19.1 at 3 segments per shard (7.3 to 7.5 s at
101), with no errors. Deleting in batches instead collapsed once a vacuum
rebuilt the partition's segments mid-purge: every batched 1M purge at 2 CPUs
(7 of 7 runs, on all three versions) slowed to purge requests of 1 to 10
minutes and 60-120 s stalls for every tenant; at 4 CPUs, one run had a 32 s
stall and no delete longer than 25 s.

## Consistency

**One node.** Upserts and deletes pass `wait=True` and return once Qdrant has
applied them, so a later query reflects them; writes to a point apply in one
order. The store does not state that a later query reflects a write, because
Milvus does not give that at Bounded, the consistency level the Milvus store
reads at, and the two stores are to give similar guarantees by default. The
write is durable once it returns, as the contract promises, because Qdrant
syncs its write-ahead log before it applies a write whose caller waits.

**Why the writes wait.** Without `wait`, Qdrant replies once it has appended a
write to its write-ahead log, which it syncs to disk every 5 s by default
(`flush_interval_sec`), and applies the write from a queue. So a power loss can
lose a write that returned. Measured over gRPC with one writer process (Qdrant
1.19.1, 4 CPUs / 4 GB; each phase on a fresh collection of 100 tenants x 1,000
points of 768 dimensions in the store's per-tenant layout; two rounds):

| | `wait=True` | `wait=False` |
|---|---|---|
| One writer, 1 point: p50 | 1.4-1.9 ms | 0.7 ms |
| One writer, 10 points: p50 / p99 | 3.5-4.3 / 17-18 ms | 2.7-3.1 / 7-10 ms |
| One writer, 100 points: p50 / p99 | 24-26 / 112-154 ms | 22-23 / 58-68 ms |
| 800 points/s in batches of 10 beside 4 searchers: write p50 / p99 | 4.6-4.8 / 133-191 ms | 3.3-3.4 / 11-14 ms |
| The same: search p50 / p99 | 1.4-1.5 / 3-5 ms | 1.5 / 4-5 ms |
| 2,400 points/s: write p50 / p99 | 6.9-10.9 / 760-1,115 ms | 3.4 / 36-54 ms |
| The same: search p50 / p99 | 2.1-2.2 / 11-13 ms | 2.0 / 8-9 ms |
| Delay until a retrieve sees a write, less the retrieve's own time: p99 / max | none | 0 / 3-153 ms at 800 points/s; 119-207 / 276-386 ms at 2,400 |

In this run, not waiting saved 0.4 to 1.6 ms at the median for one writer that
sent 1 or 10 points at a time back to back, 1.2 to 1.5 ms for batches of 10 at
800 points/s, and much of the tail at load. At 800 points/s, the searches and
the CPU showed no consistent difference. At 2,400 points/s, writers that wait
stall. In eight rounds (two over gRPC with one writer process, two over gRPC
with three, and four over REST with three), the p99 of a waiting write was 0.5
to 13.6 s, and waiting writers sent as little as 1,957 of the 2,400 points/s.
Writers that did not wait kept the rate, and their writes returned within 1.3
s, except 2 of 115,200 that failed when the server closed the connection.
Beside waiting writers, the 4 searchers completed 5-46% fewer searches than
beside writers that did not wait. In a separate run over REST, in the one
round at 2,400 points/s without waiting, a write took 4.4 s. The store waits
so that, on one node, a write is visible once it returns, which lets a test
read right after it writes, since Qdrant has no read that waits for earlier
writes, while a Strong read on Milvus waits for them. For one writer that
sends 1 or 10 points at a time back to back, the wait costs little. It also
keeps writes from building up unseen, because those Qdrant has accepted but
not applied are at most the store's writes in flight, whose callers see the
wait as latency, and those whose callers stopped waiting. And a failure to
apply reaches the caller.

**Replicated.** Qdrant's consistency documentation: a write succeeds once
`write_consistency_factor` replicas (1 by default) apply it; a query reads one
replica by default and can miss a write another replica has; and with the
default `weak` write ordering "write operations can be freely reordered",
while `medium` and `strong` serialize them through a leader. The store sets
none of these, and creates its native collection with the server's default
replication factor. It states no replicated read delay, since Qdrant documents
no bound on it.

Measured on a three-node Qdrant 1.19.1 cluster in Docker (1.5 CPUs / 1.5 GB
per node; one shard replicated on all three nodes; write consistency factor 1;
each node's reads served by its local replica, so reading from each node
compares the replicas; for the cases below, 10 ms +- 10 ms of network jitter on
every node, and 400 points per case):

| Case | `weak` | `medium` | `strong` |
|---|---|---|---|
| Upsert through node 1, then, once it returned, delete through node 2: replicas still holding the point | 0 | 0 | 0 |
| Upsert v1 through node 1, then v2 through node 2: replicas holding v1 | 0 | 0 | 0 |
| Two clients upsert different values of one point at once, through nodes 1 and 2: points whose replicas disagree | 115 of 400 | 0 | 0 |

So sequential writes kept their order under the default, but overlapping
writes to one point left replicas disagreeing (compared 5 s after the writes).
Qdrant's consistency documentation says that concurrent updates of one point
can leave its replicas in different states, and the contract says nothing about
overlapping writes. The cost of the stricter orderings falls on writes, so the
next table measures writes alone, with no reads running and no network jitter:
each phase on a fresh collection, 8 gRPC clients for 10 s, three rounds with the
orderings rotated:

| Upserts | `weak` | `medium` | `strong` |
|---|---|---|---|
| cluster, 1 point: per second (p50) | 2,331-2,612 (2.8-3.1 ms) | 1,560-1,781 (4.1-4.7 ms) | 1,659-1,748 (4.2-4.6 ms) |
| cluster, 10 points: per second (p50) | 1,616-1,649 (3.3-3.9 ms) | 1,047-1,313 (5.6-6.9 ms) | 1,228-1,307 (5.6-5.9 ms) |
| single node, 1 point: per second (p50) | 5,570-5,727 (1.2-1.3 ms) | 3,533-4,425 (1.7-1.9 ms) | 3,684-4,321 (1.7-1.9 ms) |
| single node, 10 points: per second (p50) | 1,968-2,103 (1.9 ms) | 1,988-2,096 (2.6-2.8 ms) | 1,918-2,126 (2.5-2.7 ms) |

The store passes no ordering: the contract promises nothing about overlapping
writes to one record, so no caller may depend on their outcome (see
[consistency](vector_store_consistency.md)).

## Consequences

- A Qdrant tenant's filtered searches can be wrong on Qdrant 1.15.0 and
  later.
