# MemMachine partitions: one identity for everything a project owns

MemMachine registers each project of the v2 API as a partition in a [partition
registry](partition_registry.md). A partition is an isolated set of memories
with its own configuration and lifecycle: it has its episodes and the memories
built from them. One partition contains every conversation that an application
writes into it.

Three words mean the same thing. The API says project, the server's code says
session, and this document says partition, the registry's word.
[#1812](https://github.com/MemMachine/MemMachine/issues/1812) is about which
word the API and its documentation use. A partition's name is the API's
`org_id/project_id`.

## Scope

This design changes how a partition is identified and the order of the steps
that create and delete it. It has one aim: requests are served by a partition
only after all of its creation steps have completed, and deleting it stops
requests and frees its name in one transaction. The design changes as little of
the server as that aim needs.

The components keep their schemas and their existing operations. The components
are the session data manager, the episode store, the episodic memory manager
with its instance cache, short-term memory, long-term memory, and semantic
memory. The design relies on one property of a component: it stores a
partition's data under a single key and treats the key as an opaque string.
Semantic memory lacks that property, and [Semantic memory](#semantic-memory)
describes what follows. [What this design leaves
open](#what-this-design-leaves-open) lists what this design does not decide.

## Problem

A partition's data is spread over several components. The session data manager
stores the partition's record, which has the partition's description and
configuration, and it stores short-term memory's summary. The episode store
stores the partition's episodes. Long-term memory stores its data in event
memory or in declarative memory.

When each component stores that data under the partition's name, deleting a
partition takes one step for each component, and the steps cannot be hidden from
requests:

- **A partition being deleted is a third state.** Between the first step and the
  last, the partition is neither present nor absent. Every request has to handle
  that state, and a creation under the same name has to wait, be refused, or
  fail until the last step succeeds.
- **A lock on the deletion does not limit what the deletion deletes.** A lease
  can keep two processes from running the steps at the same time. The steps
  delete by name, and a component cannot tell the partition that the deletion
  started on from a later partition with the same name. A process that keeps
  running after its lease expires deletes the later partition's data.
- **A partition created again under a name inherits what a deletion left
  behind.** Data that the deletion did not reach is stored under the name, so it
  belongs to the next partition created under that name.
- **A late write lands in the next partition.** Take a request that looked up
  its partition before a deletion, and that writes after the deletion and after
  a new creation under the same name. It writes under the name, so it writes
  into the new partition.

## Design

MemMachine has its own partition namespace, `memmachine`, in a [partition
registry](partition_registry.md). The registry mints a UUID for each partition
created under a name. For each request, MemMachine resolves the name to the
partition's UUID and calls the components with the UUID's string. That string is
the partition's key. The session data manager, the episode store, short-term
memory, and long-term memory store a partition's data under the key: it is the
value of their `session_key` parameter, which they treat as opaque. In the
`MemMachine` class, the name is the `session_key` argument, and the key is
called the partition key.

The registry decides when a partition exists. The partition manager reserves a
name, and the partition serves requests only after the manager confirms the
reservation. Unregistering a partition is one transaction in the registry: when
it commits, a request that resolves the name finds no partition, and the name is
free. A partition created later under the same name has a different UUID, and so
a different key, and a component called with the new key returns none of the old
partition's data. The data stored under the old key is therefore out of reach of
every later request, and the namespace's purge rounds delete it.

### What a component stores under the key

- The session data manager stores the partition's record, which has the
  partition's description and configuration. It stores short-term memory's
  summary beside the record.
- The episode store stores the partition's episodes.
- Long-term memory stores its data in event memory or in declarative memory.
  Event memory has its own partition namespace, and it stores a MemMachine
  partition's data in one event memory partition whose name is derived from the
  key. Declarative memory stores the data in collections whose names are derived
  from the key.
- Each server process has two caches by key: the episodic memory manager's cache
  of episodic memory instances and, when the episode store's count cache is on,
  a cache of episode counts. A partition created again under the same name has a
  different key, so its entries in both caches start empty.
- Semantic memory stores nothing under the key (see [Semantic
  memory](#semantic-memory)).

The API returns each listed episode with the key it is stored under, as the
episode's `session_key` field.

### Stores

MemMachine builds its partition manager over three stores. Each store is a
`PartitionedStore` that creates, purges, and drops one component's data for a
key by calling the component's operations. A store's purge returns whether it
found records to delete, as the registry's contract for a store says.

| Store | Create | Purge | Drop |
|---|---|---|---|
| Session data | Writes the partition's record. | Deletes nothing, and returns that it found no records. | Deletes the record. The summary is deleted with it, by cascade. |
| Episodes | Does nothing. | Deletes one batch of the episodes stored under the key, and returns whether it found any. When the deployment configures semantic storage, it first deletes the history and citations that semantic memory has for those episodes. | Does nothing. |
| Long-term memory | When the deployment configures event memory, creates the event memory partition for the key. | When the deployment configures event memory, deletes the event memory partition for the key, by name. When the partition's record selects declarative memory, deletes the partition's episodes from declarative memory. Returns that it found no records. | Does nothing. |

A purge round claims the tombstone of one deleted partition and calls every
store's purge once. If any purge found records, the round records progress, and
a later round continues, in the same server process or another. If no purge
found records, the round calls every store's drop, and the purge of that
partition is complete. The long-term memory store's purge reads the partition's
record to learn whether the partition uses declarative memory. The record is
deleted in the drop, which runs after every purge of the last round.

Event memory has its own partition namespace and registry. Deleting an event
memory partition by name is one transaction in that registry, and event memory's
own purge rounds then delete the event memory partition's data after event
memory's own retention. No two MemMachine partitions have the same key, so the
event memory partition named for a key belongs to one MemMachine partition.

The stores work on every memory that the deployment configures, including a
memory whose `enabled` setting is off. A disabled memory can have data that was
written while it was enabled, and the purge deletes that data too.

### Creation

The partition manager creates a partition in three steps: it reserves the name
in the registry, calls every store's create, and confirms the reservation.
Between the reservation and the confirmation the partition is pending. After the
confirmation it is live. The session data store writes the partition's record
under the key, with the partition's description and configuration, and the
long-term memory store creates the event memory partition when the deployment
configures event memory. Every live partition therefore has its record, and its
event memory partition when the deployment configures event memory.

A creation under a name that a live partition has creates nothing. It compares
the configuration in the request with the configuration in the stored record.
When they are equal, the creation returns the existing partition. When they
differ, it raises `SessionAlreadyExistsError`. The comparison covers the
configuration only: the stored description is kept, whatever description the
request has.

A creation ends before the confirmation in one of two ways. When a step raises,
the partition manager cancels the reservation: the name is free again, and the
purge rounds delete what the stores created. When the server process stops
before it confirms or cancels, the partition stays pending, and its record may
or may not have been written.

MemMachine treats a pending partition as follows:

- Getting it by name returns no partition.
- Creating a partition under its name raises the registry's
  `PartitionPendingError`, which reports when the name was reserved.
- An add, or a search of episodic memory, under its name waits for the creation,
  as described below.
- A list of the organization's partitions includes it, marked as not live (see
  [Listing](#listing)).
- Deleting it unregisters it (see [Deletion and purge](#deletion-and-purge)).

The registry cannot tell a creation that is running from one that was abandoned.
Deciding that a pending partition was abandoned is left to the caller, who
deletes the partition and can then create it again. The drop that completes the
deleted partition's purge deletes its record, if one was written.

An add, or a search of episodic memory, under a name that no partition has
creates the partition in the same three steps, with the deployment's default
configuration. When another creation has the name pending, the add or search
waits and retries a bounded number of times, and raises `PartitionPendingError`
if the partition is pending at the last attempt. A search of semantic memory
alone resolves no partition.

### Requests and the check after a write

A request resolves its partition's name once, when it starts, and calls the
components with the key. When no live partition has the name, a request that
lists or counts episodes returns no episodes or a count of zero, and a request
that updates a partition's configuration raises `SessionNotFoundError`.

An add, an update of a partition's configuration, and a creation check after
their writes that the partition is live, and raise `SessionNotFoundError` when
it was deleted in the meantime. Such a write is therefore reported as successful
only if the partition was live after the write. What the failed request wrote
under the key stays there, out of reach of every later request, until the purge
deletes it. A request that only reads makes no second check. The data under a
deleted partition's key stays in place until its purge, so a read that is
running when the unregistration commits returns what it would have returned just
before.

### Deletion and purge

A delete request first resolves the name, and raises `SessionNotFoundError` when
no partition has it. For a live partition, when the deployment configures
semantic storage, the request then deletes features from semantic memory (see
[Semantic memory](#semantic-memory)). For a pending partition it skips that
step. Last, the request unregisters the name. Unregistering is one transaction
in the registry: when it commits, resolving the name finds no partition, the
name is free, and the registry has a tombstone for the partition's UUID, which
marks the data under that UUID's key for purge.

The semantic step and the unregistration are separate steps. When either raises,
the request raises and the partition stays live. The semantic step may have
deleted some or all of the two sets' features by then, and a later delete
request deletes the rest.

The data under the key is deleted later, by purge rounds. The registry makes a
tombstone claimable once the namespace's retention has passed since the
unregistration. Every server process runs the namespace's purge rounds in the
background from the time the process starts, and each round works on one
tombstone, as [Stores](#stores) describes. The rounds for one tombstone can run
in different processes, so a process that stops leaves the rest of a purge to
the others. A round that raises is logged, and the registry makes its tombstone
claimable again after a backoff.

### Listing

Listing an organization's partitions calls the registry's
[`list_partitions`](partition_registry.md#operations) with the organization's id
followed by `/` as the prefix. The registry returns the pending and the live
partitions whose names have that prefix, each with whether it is live. Listing
calls no component.

The API returns all of an organization's partitions in one response. MemMachine
gets them from the registry in a sequence of calls, each for a fixed number of
partitions, and concatenates the results.

### Semantic memory

Semantic memory is not partitioned by this design. It stores features in sets,
and it names a set by the organization, optionally the project, and tags. Every
other component is called with one key, and semantic memory is called with an
organization and a project. A request finds its sets by building their ids from
the request's organization, project, and tags, and semantic memory has no
operation that returns the sets of a project
([#2004](https://github.com/MemMachine/MemMachine/issues/2004)). A purge knows
only a partition's UUID, so it cannot find a partition's sets, and semantic
memory is not one of the stores.

A partition and a later partition under the same name therefore use the same
sets. To limit what the later partition inherits, the delete request for a live
partition deletes the features of two sets before it unregisters the name: the
project's default set and the organization's default set. Every project of the
organization uses the organization's default set, and the features of the
project's sets that have tags are kept
([#1732](https://github.com/MemMachine/MemMachine/issues/1732)).

Semantic memory stores its history and citations by episode UUID, and the
episode store's purge deletes them for the episodes it deletes. Until then, a
deleted partition's episodes are still stored, and semantic memory's background
ingestion loads the episodes of pending history by episode UUID. MemMachine
gives ingestion a check that resolves an episode's key with the partition
manager's `resolve_partition_uuid` (see
[Operations](partition_registry.md#operations)), and ingestion handles an
episode whose partition is not live as a missing episode: it extracts no
features from the episode, and deletes the episode's history once the history is
older than `missing_episode_grace_period_sec`.

A later partition under the same name can therefore read semantic data that came
from a deleted partition: features in the project's sets that have tags,
features that an ingestion pass extracts from an episode it loaded before the
unregistration and writes after the delete request deleted the two default sets'
features, and features written through the API's feature operations, which take
a set id and resolve no partition.

### Retention

The registry's tables are in the database that the `session_manager`
configuration names, and `memmachine-server prepare` creates them. The same
configuration sets the namespace's retention: the time between a partition's
unregistration and the start of its purge. The retention has to be longer than
any request takes to finish its writes. A write under the key that was running
at the unregistration has then finished before the purge starts, and the purge
deletes it.

The long-term memory store's purge deletes a deleted partition's event memory
partition, and event memory keeps that partition's data for event memory's own
retention before it deletes it. That data is therefore deleted after the two
retentions, one after the other.

## Decisions

- **One UUID identifies everything a partition stores under the key, and the
  registry mints it.** A partition created again under a name starts with no
  data under its key. A write or a purge that was issued for one partition and
  arrives late reaches only that partition's key. The components named in
  [Design](#design) store data under the UUID's string and never under the name,
  so renaming a partition would rewrite none of their data. A store derives the
  names it needs from the UUID's string, which has one fixed form, and never
  from text that a caller chose.
- **The registry decides whether a partition exists.** A name has a pending
  partition, a live partition, or no partition, and unregistering changes it to
  no partition in one transaction. No request has to handle a partition that is
  part way through deletion, and a creation under the name of a deleted
  partition succeeds immediately.
- **The registry lists the partitions.** The registry has every partition,
  pending ones included, and the name of every partition of an organization
  starts with the organization's id. MemMachine therefore keeps no table of its
  own for listing.
- **The components' schemas and existing operations are unchanged.** The key is
  passed in the `session_key` parameter that each component has, and each store
  calls a component's operations. Long-term memory's wiring gains two functions,
  which create and delete the event memory partition for a key.
- **Event memory manages its own partitions.** MemMachine creates one event
  memory partition for each MemMachine partition and deletes it by name. Event
  memory's own registry and purge rounds then delete that partition's data.
- **A pending partition is reported as pending, and the server sets no time
  limit on a creation.** A creation under a pending partition's name raises
  `PartitionPendingError`, and the list of partitions marks the partition as not
  live. Deciding that a creation was abandoned is left to the caller, who
  deletes the pending partition.
- **The stores work on every configured memory, whether or not it is enabled.**
  A disabled memory can have data that was written while it was enabled, and the
  purge deletes that data.

## Alternatives considered

- **The partition's record as the registry**, with provisioning, active, and
  deleting states on the record, and a job table for deletions. This would be a
  second catalog of partitions beside the registry, and a second mechanism for
  claiming deletion work beside the registry's tombstone claims. A partition
  being deleted would remain a state that every request handles.
- **A deletion queue in each process**, with a mark on the partition's record, a
  lease on each deletion, and a periodic rescan for marked partitions. A marked
  partition remains a third state, and its name stays unusable until the last
  deletion step succeeds. A lease protects data only when the code that writes
  checks the lease's fencing token, the number that tells the current holder of
  a lease from an expired one. Components addressed by name take no token, so a
  process that stalls past its lease could delete the data of the next partition
  under the name, and giving every component a token to check would change every
  component. A purge addressed by UUID needs no lease to be safe, because a UUID
  never identifies a second partition, and the registry's claim on a tombstone
  keeps two processes from purging one partition at the same time.
- **Deleting the record in the delete request**, so that the records alone could
  serve as the list of partitions. The records would then be a second source,
  beside the registry, for which partitions exist.
- **Listing from the records and checking each against the registry.** Every
  record would store its partition's name and organization. Listing would read
  the registry once for each record. A partition whose creation stopped before
  its record was written would be in no list.
- **A creation that replaces a pending partition after a wait.** The server
  would then set, for every caller, how long a creation may run before it counts
  as abandoned.
- **Deleting semantic features in the purge rounds, by name.** A purge round
  runs after the name is free, so it would delete the features that a later
  partition under the same name wrote.
- **Passing the key to semantic memory as the project.** The project's sets
  would then be named for the key. The API returns set ids, and they would
  change every time a partition is created again under the same name. A purge
  could not find a partition's sets even then, because semantic memory has no
  operation that returns the sets of a project.

## What this design leaves open

- **Components that store partitions by UUID themselves**, with a UUID column or
  parameter in place of `session_key`. That would change each component's schema
  and operations. A component changed that way would replace its store here.
- **Semantic sets that belong to one partition.** Semantic memory is not
  partitioned by this design (see [Semantic memory](#semantic-memory)). A store
  could then purge a partition's sets by its UUID, and deleting a partition's
  semantic data would be accepted with the unregistration and completed by the
  purge rounds, as every other store's data is.
- **Whether a request other than a creation creates a partition.** An add, or a
  search of episodic memory, under a name that no partition has creates one.
- **How the server's work is divided among the components.** The session data
  manager stores short-term memory's summary, each process has its own instance
  cache, and MemMachine itself writes an episode to each memory.
- **What requests other than a creation and a list do for a pending partition**,
  and whether the server deletes a pending partition that no caller deletes.
- **Renaming a partition.** The registry has no rename operation, and semantic
  sets are named by organization and project.
- **Paging the API's list of partitions, or limiting how many one request
  returns.** A request returns all of an organization's partitions.
- **Creating all of a partition's storage before the partition is confirmed.**
  Declarative memory creates a partition's collections and indexes at the
  partition's first write, and semantic memory creates a set at the set's first
  write.
- **Which word the API and its documentation use for a partition**
  ([#1812](https://github.com/MemMachine/MemMachine/issues/1812)).

## Consequences

- A request resolves its partition's name in the registry before it calls the
  components. An add, an update of a partition's configuration, and a creation
  read the registry again after their writes.
- Listing an organization's partitions reads the registry and no component.
- A list of partitions includes pending partitions, and getting a pending
  partition by name returns no partition.
- A request that starts after a partition's unregistration commits reads none of
  the data under the partition's key. Purge rounds delete that data after the
  namespace's retention, and event memory deletes the partition's event memory
  data after its own retention on top of that.
- A name can be used again as soon as the unregistration of its partition
  commits.
- The `session_key` field of a listed episode is the partition's key, the string
  of a UUID.
- A project whose `org_id/project_id` the registry refuses as a partition name
  cannot be created.
- Semantic data is shared by every partition created under the same name, and
  the organization's default set by every project of the organization.
- No migration is provided. Data that a component stores under a partition's
  name is not found under the partition's key, and a name that the
  `memmachine` namespace's registry does not have is not a partition.
