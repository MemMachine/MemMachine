# MemMachine partitions: one identity for everything a project owns

MemMachine keeps each project of the v2 API as one partition in a [partition
registry](partition_registry.md). A partition is an isolated memory with its own
settings and lifecycle: it holds its episodes and the memories built from them.
A partition is not a conversation: one partition holds every conversation an
application writes into it.

Three words name the same thing. The API calls it a project, the server's code
calls it a session, and this document calls it a partition, as the registry
does. Which word the API and its documentation should use is undecided (#1812).
A partition's name is the API's `org_id/project_id`.

## Scope

This design changes two things: how a partition is identified, and the order of
the steps that create and delete it. It has one aim: a partition serves requests
only once it is completely created, and when it is deleted it stops serving
requests and frees its name in one step. The design changes as little of the
server as that aim needs.

Every component keeps its schema, its interface, and its share of the work: the
session data manager, the episode store, the episodic memory manager with its
instance cache, short-term memory, long-term memory, and semantic memory. They
are unchanged because the aim does not need them changed; this document makes no
claim that their design is settled. The design depends on one property of a
component: the component stores a partition's data under a single key that it
treats as opaque. [What this design leaves open](#what-this-design-leaves-open)
lists the questions about the components that this design does not answer.

## Problem

A partition's data is spread over several components. The session data manager
holds the partition's record, which has its description and settings, and
short-term memory's summary. The episode store holds the partition's episodes.
Event memory or declarative memory holds its long-term memory. Suppose each
component stores that data under the partition's name. Then a creation or a
deletion that stops part way is visible to requests, whatever mechanism orders
the steps:

- **A partition being deleted is a third state.** Deletion marks the partition's
  record and then empties each component in turn, so until the last step the
  partition is neither present nor absent. Every request has to handle that
  state. A creation under the same name waits, is refused, or fails for as long
  as any step keeps failing.
- **A lease on the deletion does not limit what the deletion deletes.** A lease
  keeps two processes from running the steps at the same time. The steps delete
  by name, and no component checks the lease. A deleter that keeps running after
  its lease expires deletes the data of whichever partition holds the name by
  then.
- **A partition created again under a name inherits what a deletion left
  behind.** Data that the deletion did not reach is still stored under the name,
  so it belongs to the next partition created under that name.
- **A late write lands in the next partition.** Take a request that looked up
  its partition before a deletion, and that writes after the deletion and after
  a new creation under the same name. It writes under the name, so it writes
  into the new partition.
- **A creation that stops leaves a partition that every request fails on.** The
  partition's record exists, and its long-term memory storage has not been
  created.

## Design

MemMachine has its own partition namespace, `memmachine`, in a [partition
registry](partition_registry.md). The registry mints a UUID for each partition
created under a name. For each request, MemMachine resolves the request's name
to the partition's UUID and passes the UUID's string to every component. That
string is the partition's key: the key under which each component stores the
partition's data. The components are unchanged, because each already stores a
partition's data under one key that it treats as opaque, the value of its
`session_key` parameter.

The registry decides when a partition exists. A partition serves requests only
after the registry confirms its reservation. When the registry commits a
partition's deletion, the partition is unreachable and its name is free, in that
one transaction. A partition created later under the same name has a different
UUID, and so a different key, and no component returns the deleted partition's
data for the new key. The data that the deletion has yet to remove is therefore
invisible to every request, and the namespace's purge rounds remove it.

### What a component holds under the key

- The session data manager holds the partition's record, which has the
  partition's description and settings, and it holds short-term memory's
  summary.
- The episode store holds the partition's episodes.
- Long-term memory holds the partition's long-term memory. Event memory holds it
  as one event memory partition, in event memory's own partition namespace,
  named for the key. Declarative memory holds it as episodes in collections
  named for the key.
- Each server process keeps two caches by key: the episodic memory manager's
  cache of episodic memory instances, and the episode store's cache of episode
  counts. A partition created again under the same name has a new key, so it
  starts with new entries in both caches.
- Semantic memory holds nothing under the key. It names its sets by
  organization, project, and tags, and it records history and citations by
  episode UUID (see [Semantic memory](#semantic-memory)).

The API returns each listed episode with the key it is stored under, as the
episode's `session_key` field, so that field holds the UUID's string.

### Stores

MemMachine builds its partition manager over three stores. Each store is a
`PartitionedStore` that calls one component's existing operations with the key,
so no component's schema or interface changes. A component that is later changed
to hold partitions by UUID natively takes the place of its store here, and
nothing else changes.

| Store over | Create | Purge | Drop |
|---|---|---|---|
| The session data manager | Writes the partition's record. | Deletes nothing, and reports that no records remain. | Deletes the record. The summary is deleted with it, by cascade. |
| The episode store | Does nothing. | Deletes one batch of the key's episodes. When the deployment configures semantic storage, it first deletes the history and citations that semantic memory holds for those episodes. | Does nothing. |
| Long-term memory | Creates the event memory partition for the key, when the deployment configures event memory. | Deletes the event memory partition for the key, by name. When the partition's record selects declarative memory, it also deletes the partition's episodes from declarative memory. | Does nothing. |

A purge round calls every store's purge for the partition. When a store reports
that it deleted records, another round follows. When no store reports that, the
round calls every store's drop. The long-term memory store's purge reads the
partition's record, to learn whether the partition uses declarative memory. The
record is deleted in the drop, after every purge has finished reading it.

Event memory has its own partition namespace and registry. Deleting an event
memory partition by name is one transaction in that registry, and event memory's
own purge rounds delete the partition's records after event memory's own
retention. The key is a UUID that no other MemMachine partition has, so deleting
the event memory partition named for a key deletes the event memory of exactly
one MemMachine partition.

The stores act on every memory that the deployment configures, whether or not
the memory's `enabled` setting is on. A memory that is configured and disabled
can hold data that was written while it was enabled, and a deletion deletes that
data too.

### Creation

The partition manager creates a partition in three steps: it reserves the name
in the registry, calls every store's create, and confirms the reservation. The
session data manager's store writes the partition's record under the key, with
the partition's description and settings. The long-term memory store creates the
event memory partition, when the deployment configures event memory. Both stores
do this before the confirmation, while the partition is pending, so every live
partition has its record and its event memory partition.

A creation under a name that a live partition already holds creates nothing. It
compares the description and settings in the request with those in the stored
record. When they are equal, the creation returns the existing partition. When
they differ, it raises `SessionAlreadyExistsError`.

A creation that stops before the confirmation leaves the partition pending, and
its record may or may not have been written. A pending partition serves no
request:

- Getting it by name returns no partition.
- Creating a partition under its name raises the registry's
  `PartitionPendingError`, which reports when the name was reserved.
- An add or a search under its name waits for the creation, as described below.
- A list of the organization's partitions includes it, marked as not live (see
  [Listing](#listing)).

The registry cannot tell a creation that is still running from one that was
abandoned. A caller that decides a pending partition was abandoned deletes it,
and can then create it again. The purge of the deleted partition deletes its
record, if one was written.

An add or a search under a name that no partition holds creates the partition in
the same three steps, with the deployment's default settings. When another
creation holds the name pending, the add or search waits and retries a bounded
number of times, and raises `PartitionPendingError` if the partition is still
pending at the last attempt.

### Requests and fencing

A request resolves its partition's name once, when it starts, and calls the
components with the key. When no live partition holds the name, the request is
answered as for a partition that does not exist: a request that lists or counts
episodes returns none, and a request that updates a partition raises
`SessionNotFoundError`.

A request that writes checks, after its writes, that its partition is still
registered, and raises `SessionNotFoundError` when the partition was deleted in
the meantime. A write is therefore acknowledged only if the partition was still
live after the write. Whatever the refused request wrote stays under the deleted
partition's key, where no request reads it, until the purge deletes it. A
request that only reads makes no second check. A deleted partition's data stays
in place until its purge, so a read that is in flight when the deletion commits
returns what it would have returned just before the deletion.

### Deletion and purge

Deleting a partition first resolves the name, and raises `SessionNotFoundError`
when no partition holds it. For a live partition, the deletion then deletes the
features of the project's semantic sets (see [Semantic
memory](#semantic-memory)). A pending partition has served no request, so the
deletion skips that step for it. Last, the deletion unregisters the name.
Unregistering is one transaction in the registry: when it commits, no request
resolves the partition, the name is free, and the registry holds a tombstone for
the partition's UUID.

The registry makes a tombstone available to purge rounds once the namespace's
retention has passed since the deletion. A purge round claims a tombstone,
purges the partition from every store until no store reports deleted records,
and then drops it. Every server process runs the namespace's purge rounds in the
background from the time the process starts. Whichever process claims a
tombstone finishes that deletion, and a process that stops part way leaves the
tombstone for another process to claim. A round that fails is retried after the
registry's backoff.

### Listing

Listing an organization's partitions calls the registry's
[`list_partitions`](partition_registry.md#operations) with the organization's id
followed by `/` as the prefix. The registry returns a partition from the time
its name is reserved until it is deleted, with whether it is live, so a pending
partition appears in the list, marked as not live. Listing reads no component.

The API returns all of an organization's partitions in one response. MemMachine
reads them from the registry in several calls of a fixed size and joins the
results.

### Semantic memory

Semantic memory names its sets by organization, project, and tags. Some of its
sets belong to one project, and others span every project of an organization.
Every other component takes one key, and semantic memory takes an organization
and a project. It keeps no record of which sets exist for a project: a request
reaches a set by building the set's id from the request's organization, project,
and tags (#2004). A purge knows only a partition's UUID, so it has no way to
find the partition's sets.

For these reasons semantic memory is not one of the stores, and its sets are not
tied to one partition: every partition created under the same name uses the same
sets. To keep one partition's features from reaching the next, the deletion of a
live partition deletes the features of the project's sets, by the project's
name, before it unregisters the name. At that point the name still refers to the
partition being deleted. A deletion by name that ran after the name was free
would delete the features of a partition created under the same name in the
meantime.

One gap remains. Semantic memory extracts features from episodes in the
background. Take episodes that were added before the name was unregistered and
whose features are extracted after the deletion deleted the sets' features.
Those features stay in the sets, and the next partition created under the same
name reads them.

### Retention

The registry's tables are in the session manager's database, and
`memmachine-server prepare` creates them there along with the tables of every
other configured store. The session manager's configuration sets the namespace's
retention: the time between a partition's deletion and the start of its purge.
The retention has to be longer than any request takes to finish its writes.
Every write that was in flight at the deletion has then been stored before the
purge starts, and the purge deletes it.

A deleted partition's event memory partition is deleted when a purge round
processes the MemMachine partition. Event memory then keeps that partition's
records for its own retention. Those records are therefore deleted after both
retentions have passed, one after the other.

## Decisions

- **One UUID identifies everything a partition owns, and the registry mints
  it.** A partition created again under a name starts empty in every component.
  A write or a purge that arrives late reaches only the partition it was issued
  for. The components store a partition's data under the UUID's string and never
  under the name, so renaming a partition would rewrite no component's data,
  apart from semantic memory's sets. A store applies its naming rules to the
  UUID's string, which has one fixed form, and never to text that a caller
  chose.
- **The registry decides whether a partition exists.** In the registry a name
  has a pending partition, a live partition, or no partition, and the name of a
  deleted partition has none. No request has to handle a partition that is part
  way through deletion, and a creation under the name of a deleted partition
  succeeds immediately.
- **The registry lists the partitions.** The registry records every partition,
  pending ones included, and the name of every partition of an organization
  starts with the organization's id. MemMachine therefore keeps no index of its
  own for listing.
- **The change is confined to the `MemMachine` class and three stores.** The
  UUID's string is passed in the `session_key` parameter that each component
  already has, and each store is a thin layer over a component's existing
  operations.
- **Event memory manages its own partitions.** MemMachine creates one event
  memory partition for each MemMachine partition, named for the MemMachine
  partition's key, and deletes it by that name. Event memory's own registry and
  purge rounds then delete that partition's records.
- **A pending partition is reported as pending, and the server never gives up on
  a creation by itself.** A creation under a pending partition's name raises
  `PartitionPendingError`, and a list marks the partition as not live. Deciding
  that a creation was abandoned is the caller's policy: the caller deletes the
  pending partition. The server holds no timeout for it.
- **The stores act on every configured memory, whether or not it is enabled.** A
  disabled memory can hold data that was written while it was enabled, and a
  deletion deletes that data.

## Alternatives considered

- **The partition's record as the registry**, with provisioning, active, and
  deleting states on the session data manager's row, and a job table for
  deletions. This would be a second catalog of partitions and a second way to
  claim deletion work, beside the partition registry's. A partition being
  deleted would remain a state that every request handles.
- **A deletion queue in each process**, with a mark on the partition's record, a
  lease on each deletion, and a periodic rescan for marked partitions. A marked
  partition remains a third state, and its name stays unusable until the last
  deletion step succeeds. A lease protects data only when the code that writes
  checks the lease's fencing token. The components are addressed by name and
  accept no token, so a deleter that stalls past its lease can still delete the
  data of the next partition under the name. Giving every component a token to
  check would change every component. A purge addressed by UUID needs no lease
  to be safe, because a UUID never identifies another partition, and the
  registry's claim on a tombstone keeps two processes from purging one partition
  at the same time.
- **Deleting the record in the delete request**, so that the records alone could
  serve as the list of partitions. The records would then be a second source,
  beside the registry, for which partitions exist.
- **Listing from the records and checking each against the registry.** Every
  record would hold its partition's name and organization. A listing would read
  the registry once for each record. A partition whose creation stopped before
  its record was written would appear in no list.
- **A creation that replaces a pending partition after a wait.** The server
  would then hold, for every caller, a rule for how long a creation may run
  before it counts as abandoned.
- **Deleting the project's semantic features in the purge round, by name.** A
  purge round runs after the name is free, so it would delete the features of a
  partition created under the same name after the deletion.
- **Passing the UUID to semantic memory as the project.** The sets of one
  project would then be named for the key. Set ids are returned by the API, and
  they would change every time a partition is created again under the same name.
  A purge still could not find a partition's sets, because nothing records which
  sets a partition has.

## What this design leaves open

- **Components that hold partitions by UUID natively**, with a UUID column or
  parameter in place of `session_key`. That changes each component's schema and
  interface, which this design avoids. Each component changed that way takes the
  place of its store here.
- **Semantic sets that belong to one partition.** Every partition created under
  the same name uses the same sets (see [Semantic memory](#semantic-memory)).
- **Whether a request other than a creation may create a partition.** An add or
  a search under a name that no partition holds creates one.
- **How the components are divided and how MemMachine combines them**: the
  session data manager holds short-term memory's summary, each process has its
  own instance cache, and MemMachine itself writes an episode to each memory.
- **What requests other than a creation and a list should do for a pending
  partition**, and whether the server should ever delete a pending partition
  that no caller deletes.
- **Renaming a partition.** The registry has no rename operation. Semantic sets
  are named by organization and project, so a rename would also have to rename
  them.
- **Paging the API's list of partitions, or limiting how many one request
  returns.** A request returns all of an organization's partitions.
- **Creating all of a partition's storage before the partition is confirmed.**
  Declarative memory creates a partition's collections and indexes at the
  partition's first write, and semantic memory creates a set at the set's first
  write.
- **Which word the API and its documentation use for a partition** (#1812).

## Consequences

- A request reads the registry once before its work. A request that writes reads
  it once more after its writes.
- Listing an organization's partitions reads the registry once for each call it
  makes to `list_partitions`, and reads no component.
- A list of partitions includes pending partitions. Getting a pending partition
  by name returns no partition.
- From the moment a partition's deletion commits, no request reads the
  partition's data. The data is deleted from storage after the namespace's
  retention, and the partition's event memory records after event memory's
  retention as well.
- A name can be used again as soon as the deletion of its partition commits.
- Components store the partition's UUID string where they stored the name, and
  the API's listed episodes report it as `session_key`.
- A project whose `org_id/project_id` the registry refuses as a partition name
  cannot be created.
- Every partition created under the same name uses the same semantic sets.
