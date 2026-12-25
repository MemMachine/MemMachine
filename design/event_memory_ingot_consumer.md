# Event memory as the ingot store's consumer

## Problem

Event memory keeps each event in two stores that share no transaction: the
segment store holds the event's segments and their derivatives' UUIDs, and
the vector store holds the derivatives' vectors. An ingest that stops
between them, or a delete that races a write still in flight, leaves the
stores apart: vectors with no segments, or segments with no vectors. The
[ingot store](ingot_store.md) accepts each input once and hands it to every
consumer as durable jobs, run in batches under leases. Event memory needs
the properties that make it such a consumer: a job may run again, a
deletion may race a job still writing, and a partition may be deleted while
its jobs run.

## Design

`EventMemoryIngotConsumer` (`episodic_memory/event_memory/ingot_consumer.py`)
implements `IngotConsumer` over an `EventMemory`. Each ingot is one event:

- **The event takes the ingot's incarnation UUID.** A decoder the consumer is
  built with turns a record into an event, and the consumer gives the event
  the record's incarnation UUID. An ingot added again under its UUID is
  another event, and a deletion forgets that incarnation's event alone.
- **The ingot store's partition is event memory's partition named by the
  string of the partition's UUID**, the name its owner creates it under.
- **A batch is encoded in one call.** A record that does not decode fails its
  own job. An event whose properties event memory refuses fails the whole
  call before any work, so the consumer then encodes each event alone, and
  only the refused event's job fails.
- **A partition event memory no longer holds keeps nothing.** Its jobs end
  with nothing written or deleted, since the partition's purge reclaims what
  remains.

### Encoding again stores nothing twice

Event memory names each segment by its event's UUID, its index, and its
offset (`uuid5(event_uuid, "segment <index> <offset>")`), and each derivative
by its segment's UUID and its position (`uuid5(segment_uuid, "derivative
<position>")`). The segment store keeps a segment, or a derivative UUID of a
segment, that it holds already, and the vector store replaces a record under
an existing UUID. So a job that runs again, after a lease that ran out once
its writes landed, writes the same rows and records, and two runs of one job
at once write the same ones.

That rests on segmenters and derivers being deterministic: the same event
gives the same segments, no two of an event's segments share both index and
offset, and the same segment gives the same derivatives in the same order.
Their interfaces state it.

### Writes follow the batch's renewal and the partition check

`encode_events` takes a `before_write` callback, which it awaits once the
events are segmented, derived, and embedded, right before any write. Only the
events whose UUIDs it returns are stored. The consumer passes the batch's
renewal, so an ingot deleted while its batch was processed is not stored, and
a deletion that commits after the renewal is followed by the delete job's
passes.

The partition's registration is checked after those slow steps, right before
the writes, so a write that follows a deletion of the partition lands within
the retention the purge waits out. A check after the writes reports a
deletion during them, as before.

### Two passes of forgetting

A delete job runs twice: right after the deletion, and once the ingot store's
second-pass delay has passed. A write in flight at the first pass can commit
its segments before it and land its vectors after it, so the second pass must
find vectors whose segments are gone. The segment store keeps their UUIDs:

- **A first pass** (`forget_events(..., final=False)`) deletes the events'
  segments in one transaction and keeps their derivatives' UUIDs for the
  events (`segment_store_fd`), then deletes the vectors. A failed delete of
  the vectors leaves the kept UUIDs for a retry.
- **The final pass** (`forget_events(...)`, the default) reads the events'
  derivative UUIDs, those of any segments written since and those kept,
  deletes the vectors, then deletes the segments and the kept UUIDs in one
  transaction. The vectors go first, so a failed delete of the vectors
  leaves the UUIDs for a retry.

`delete_events` locks the events' segment rows in event UUID order, one
lookup per event, after the partition's row in the mode the purge's lock
conflicts with, so deletions of overlapping events cannot deadlock and take
turns with the partition's purge. The purge deletes the kept UUIDs of a
deleted partition once the walk of its segments finds no full batch.

### Tables

`segment_store_fd` holds a derivative UUID kept for an event whose segments
were deleted: (`partition_uuid`, `event_uuid`, `uuid`), the primary key.
`prepare` creates it; no existing table changes.

## Decisions

- **Derived UUIDs over reading what a job wrote before.** A run that finds an
  event's segments would still need their derivatives' texts to embed them
  again, which the segment store does not hold. Derived UUIDs make every run
  write the same rows, with no read and no state.
- **The consumer is event memory's own adapter.** It knows events and
  partitions; the decoder holds what a record's content means, so event
  memory stays free of the model that encodes ingots.
- **The first pass deletes the segments at once.** Keeping only the
  derivative UUIDs removes the events' content from the segment store at the
  first pass, while the second pass still finds every vector.

## Alternatives considered

- **Delete only the vectors at the first pass, and the segments at the
  second.** The derivative UUIDs would need no table, but the events' content
  would stay in the segment store for the second-pass delay.
- **Delete vectors by a property filter on the event.** The vector store
  interface deletes by record UUID only.

## Consequences

- An event is searchable once its job has run.
- A deleted event's content leaves the segment store at the first pass, and
  its derivative UUIDs stay until the second.
- A segmenter or deriver that changed its output between two runs of one job
  leaves the first run's segments and vectors beside the second's; the
  event's deletion finds both.
