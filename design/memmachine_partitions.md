# MemMachine partitions: one identity for everything a project owns

MemMachine registers each project of the v2 API as a partition in a [partition
registry](partition_registry.md). A partition is an isolated set of episodic
memory with its own configuration and lifecycle: it has its episodes and the
episodic memories built from them. Semantic memory is not partitioned (see
[Semantic memory](#semantic-memory)). One partition contains every conversation
that an application writes into it.

The API's project, which the server's code calls a session, is registered as a
partition. The project's name, the API's `org_id/project_id`, is the partition's
name, and a project deleted and created again under the same name is a new
partition. [#1812](https://github.com/MemMachine/MemMachine/issues/1812) is
about which word the server's code, configuration, and documentation use for a
project.

## Scope

This design changes how a partition is identified and the order of the steps
that create and delete it. It has one aim: a partition serves requests only
after all of its creation steps have completed, and unregistering it frees its
name, and makes it unreachable to every request that resolves the name
afterward, in one transaction. The design changes as little of the server as
that aim needs.

The components are the session data manager, the episode store, the episodic
memory manager with its instance cache, short-term memory, long-term memory, and
semantic memory. They keep their schemas. The design relies on one property of a
component: it stores a partition's data under a single string, and treats that
string as opaque. Semantic memory lacks that property, and [Semantic
memory](#semantic-memory) describes what follows. [What this design leaves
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
created under a name, and the string of that UUID is the partition's key. A
request that reads or writes a partition's episodic data resolves the
partition's name to its UUID, and calls the components with the key. The session
data manager, the episode store, short-term memory, and long-term memory store a
partition's data under the key: it is the value of their `session_key` parameter
(`session_id` in long-term memory's configuration), which they treat as opaque.
In the `MemMachine` class, the name is the `session_key` argument, and the key
is called the partition key.

MemMachine's partition manager runs each step of a partition's lifecycle on the
registry and on every store (see [Stores](#stores)). The registry decides when a
partition exists: the partition manager reserves a name, and the partition
serves requests only after the manager confirms the reservation. Unregistering a
partition is one transaction in the registry: when it commits, a request that
resolves the name finds no partition, and the name is free. A partition created
later under the same name has a different UUID, and so a different key, and a
component called with the new key returns none of the old partition's data. The
data stored under the old key is therefore out of reach of every later request,
and the namespace's purge rounds delete it (see [Deletion and
purge](#deletion-and-purge)).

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
  of episodic memory instances and, when `episode_store.with_count_cache` is on,
  a cache of episode counts. A partition created again under the same name has a
  different key, so its entries in both caches start empty.
- Semantic memory stores nothing under the key (see [Semantic
  memory](#semantic-memory)).

The API returns each listed episode with the key it is stored under, as the
episode's `session_key` field.

### Stores

MemMachine builds its partition manager over three stores: the session data
store, the episodes store, and the long-term memory store. Each is a
`PartitionedStore` that creates, purges, and drops a partition's data in one or
two components by calling their operations.

| Store | Create | Purge | Drop |
|---|---|---|---|
| Session data | Writes the partition's record. | Deletes nothing, so the purge is finished at once. | Deletes the record. The summary is deleted with it, by cascade. |
| Episodes | Does nothing. | Deletes one batch of the episodes stored under the key; the purge is finished once none remain. When the deployment configures semantic storage, it first deletes the history and citations that semantic memory has for those episodes. | Does nothing. |
| Long-term memory | When the deployment configures event memory, creates the event memory partition for the key. | When the deployment configures event memory, deletes the event memory partition for the key, by name. When the partition's record selects declarative memory, deletes all of the partition's episodes in declarative memory. The purge is finished after that one call. | Does nothing. |

A purge round claims the tombstone of one deleted partition and calls every
store's purge once. While the purge is not finished in every store, the round
records progress, and a later round continues, in the same server process or
another. Once the purge is finished in every store, the round calls every
store's drop, and the partition's purge rounds are complete. The long-term
memory store's purge runs in every round, and reads the partition's record to
learn whether the partition uses declarative memory. The record is deleted in
the drop, which runs after every store's purge of the last round.

Event memory has its own partition namespace and registry. Deleting an event
memory partition by name is one transaction in that registry, and event memory's
own purge rounds then delete the event memory partition's data after event
memory's own retention. No two MemMachine partitions have the same key, so the
event memory partition named for a key belongs to one MemMachine partition.

The stores work on every memory that the deployment configures, including a
memory whose `enabled` setting is off. A disabled memory can have data that was
written while it was enabled, and the purge rounds delete that data too.

### Creation

The partition manager creates a partition in three steps: it reserves the name
in the registry, calls every store's create, and confirms the reservation.
Between the reservation and the confirmation, the partition is pending; after
the confirmation, it is live. The session data store writes the partition's
record under the key, with the partition's description and configuration, and
the long-term memory store creates the event memory partition when the
deployment configures event memory. Every live partition therefore has its
record, and its event memory partition when the deployment configures event
memory.

A create request under a name that a live partition has creates nothing. It
compares the configuration in the request with the configuration in the stored
record. When they are equal, the request returns the existing partition. When
they differ, it raises `SessionAlreadyExistsError`. The comparison covers the
configuration only: the stored description is kept, whatever description the
request has.

When a step of a creation raises, the partition manager cancels the reservation.
Once the cancellation commits, the name is free, and the purge rounds delete
what the stores created. When the cancellation fails, the failure is logged and
the partition stays pending. When the server process stops before it confirms or
cancels, the partition also stays pending, and its record may or may not have
been written. A confirmation that committed before it raised stands, and the
partition is live.

MemMachine treats a pending partition as follows:

- A get request returns it, marked as not live, with the description and
  configuration that its creation has recorded, or empty ones if it has recorded
  none yet.
- A create request under its name raises `PartitionPendingError`, which reports
  when the name was reserved.
- An add, or a search of episodic memory, under its name raises
  `PartitionPendingError`.
- Reading and updating the memory configuration, and listing, counting, and
  deleting episodes, treat it as absent (see [Requests and the check after a
  write](#requests-and-the-check-after-a-write)).
- A list of the organization's partitions includes it, marked as not live (see
  [Listing](#listing)).
- Deleting it unregisters it (see [Deletion and purge](#deletion-and-purge)).

The registry cannot tell a creation that is running from one that was abandoned.
Deciding that a pending partition was abandoned is left to the caller, who
deletes the partition and can then create it again. The drop that completes the
deleted partition's purge rounds deletes its record, if one was written.

A request that reads or writes memories creates no partition. Two callers create
one without a create request from a client, in the same three steps and with the
deployment's default configuration, if no partition has the name:

- **The server, when it starts**, creates the project `universal/universal`,
  which a request that omits `org_id` and `project_id` names. When that creation
  fails, the failure is logged and the server starts without the project.
- **The MCP add tool** creates the project it adds to. MCP has no tool that
  creates a project.

When another creation has the name pending, they wait and try again a bounded
number of times, and raise `PartitionPendingError` if the partition is still
pending at the last attempt.

### Requests and the check after a write

A request resolves its partition's name before it calls the components, and uses
the key from that resolution until it ends. When no live partition has the name,
a request that lists or counts episodes returns no episodes or a count of zero,
and a request that updates a partition's configuration raises
`SessionNotFoundError`. When no partition has the name, an add, or a search of
episodic memory, raises `SessionNotFoundError`, and the add writes nothing. A
search of semantic memory alone resolves no partition.

An add, an update of a partition's configuration, and a creation check after
their writes that the partition is live, and raise `SessionNotFoundError` when
it was deleted in the meantime. Such a write is therefore reported as successful
only if the partition was live after the write. What the failed request wrote
under the key stays there, out of reach of every later request, until the
partition's purge rounds delete it. Deleting episodes, and a request that only
reads, make no second check. The data under a deleted partition's key stays in
place until its purge rounds, so a read that is running when the unregistration
commits returns what it would have returned just before.

### Deletion and purge

A delete request first resolves the name, and raises `SessionNotFoundError` when
no partition has it. For a live partition, when the deployment configures
semantic storage, the request then deletes the features of two semantic sets
(see [Semantic memory](#semantic-memory)). For a pending partition, the request
skips the semantic step. Last, the request unregisters the partition it
resolved, by the UUID that the registration carries or that
`PartitionPendingError` reports, with the partition manager's
`delete_partition_uuid` (see [Operations](partition_registry.md#operations)).
Unregistering is one transaction in the registry: when it commits, the
partition is unreachable, and the registry holds a tombstone for the
partition's UUID, a record that the data under that UUID's key is to be purged.
When another request deleted the resolved partition meanwhile and the name was
registered again, the newer partition carries another UUID and stays
registered.

When the semantic step raises, the request raises before it unregisters the
name, and the partition stays registered, with some or all of the two sets'
features already deleted. A later delete request deletes the rest. When the
unregistration raises, the request raises, and the unregistration may or may not
have committed.

The data under the key is deleted later, by the partition's purge rounds. The
registry makes a tombstone claimable once the namespace's retention,
`session_manager.tombstone_retention_seconds`, has passed since the
unregistration. Each server process runs the namespace's purge rounds in the
background from the time MemMachine starts, and each round works on one
tombstone, as [Stores](#stores) describes. A claim on a tombstone is a lease
that spreads rounds across processes, and a round is safe to repeat, so a
process that stops leaves the rest of the rounds to the others. A round that
raises is logged, and the registry makes its tombstone claimable again after a
backoff.

### Listing

Listing an organization's partitions calls the registry's
[`list_partitions`](partition_registry.md#operations) with the organization's id
followed by `/` as the prefix. The registry returns the pending and the live
partitions whose names have that prefix, each with whether it is live. Listing
calls no component.

The API returns all of an organization's partitions in one response. MemMachine
gets them from the registry in a sequence of calls, each for a fixed number of
partitions, and concatenates the results. A partition created or deleted while
the calls run may or may not be in the response.

### Semantic memory

Semantic memory is not partitioned by this design. It stores features in sets,
and it names a set by the organization, optionally the project, and tags. Every
other component is called with one key, and semantic memory is called with an
organization and a project. A request finds its sets by building their ids from
the request's organization, project, and tags, and semantic memory has no
operation that returns the sets of a project
([#2004](https://github.com/MemMachine/MemMachine/issues/2004)). A purge round
knows only a partition's UUID, so it cannot find a partition's sets, and
semantic memory is not one of the stores.

A partition and a later partition under the same name therefore use the same
sets. To limit what the later partition inherits, the delete request for a live
partition deletes the features of two sets before it unregisters the name: the
project's default set and the organization's default set. Every project of the
organization uses the organization's default set. The features of the project's
sets that have tags, and of the organization's sets that have tags, such as the
set for an episode's producer, are kept
([#1732](https://github.com/MemMachine/MemMachine/issues/1732)).

Semantic memory keeps, by episode UUID, a history of the episodes each set has
yet to ingest and the citations from features to episodes. The episodes store's
purge deletes both for the episodes it deletes. Until then, a deleted
partition's episodes are still stored, and semantic memory's background
ingestion loads the episodes of the history it has not yet ingested. MemMachine
gives ingestion a check that resolves an episode's key with the partition
manager's `resolve_partition_uuid` (see
[Operations](partition_registry.md#operations)). When the check reports that an
episode's partition was deleted, ingestion deletes the episode's history at once
and extracts no features from it.

A later partition under the same name can therefore read semantic data that came
from a deleted partition:

- features in the project's sets that have tags;
- features that an ingestion pass extracts from an episode it loaded before the
  unregistration, and writes after the delete request deleted the two default
  sets' features;
- features that an ingestion pass writes into the two default sets between the
  delete request's semantic step and its unregistration;
- features that a feature operation, which takes a set id and resolves no
  partition, writes into a default set after the delete request deleted that
  set's features.

A delete request's semantic step can also delete a later partition's features.
The request resolves the name, then deletes the two default sets' features by
the organization's and the project's names. When another request deletes the
resolved partition and a create request registers the name again between the
lookup and the end of that step, the step deletes features that the later
partition already has in the project's default set, and features that other
projects wrote into the organization's default set since the other request's
own semantic step. The later partition stays registered, with its episodes and
long-term memory. Nothing of the deleted partition remains or becomes readable
this way; the later partition has fewer features than it would otherwise, and no
request reports it.

### Retention

The registry's tables are in the database that the `session_manager`
configuration names, and `memmachine-server prepare` creates them. The same
configuration sets the namespace's retention. The retention has to be longer
than any request takes to finish its writes, including the writes a request
starts in the background, such as short-term memory's summary. A write under the
key that was running at the unregistration has then finished before the purge
rounds start, and they delete it.

When the deployment configures event memory, the long-term memory store's purge
deletes a deleted partition's event memory partition, and event memory keeps
that partition's data for event memory's own retention before it deletes it.
That data is therefore deleted after the two retentions, one after the other.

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
- **The components keep their schemas.** The key is passed in each component's
  own parameter for it, and each store calls a component's operations. Long-term
  memory's wiring has two functions that create and delete the event memory
  partition for a key, and semantic memory's `start` takes the check that
  ingestion uses to tell whether an episode is live.
- **Event memory manages its own partitions.** When the deployment configures
  event memory, MemMachine creates one event memory partition for each
  MemMachine partition and deletes it by name. Event memory's own registry and
  purge rounds then delete that partition's data.
- **No memory request creates a partition.** An add or a search that created the
  project it names would give it the deployment's default configuration without
  the caller asking for a project, and a mistyped name would answer from a new,
  empty project. `SessionNotFoundError` tells the caller that the project does
  not exist. The project that a request naming none goes to, and the projects of
  MCP, whose tools cannot create one, are created for the caller (see
  [Creation](#creation)).
- **Readiness counts event memory's stores as required whenever the deployment
  configures event memory.** Creating a project creates its event memory
  partition whatever the project's backend and whether its long-term memory is
  on. Readiness counts as required the stores that creating a project, or a
  default request on it, reaches (see [Required and optional
  stores](health_probes.md#required-and-optional-stores)), so it counts event
  memory's vector store, segment store, and partition registry.

  The alternative was to create the event memory partition only for a project
  whose long-term memory uses event memory, so that readiness and creating any
  other project would not depend on event memory's stores. It was not taken:

  - It adds a branch on each project's configuration to creation.
  - A resource of a project is either tied to the project, created and deleted
    with it, or separate from it, created on its own and still deleted with the
    project. An event memory partition created with some projects and at first
    use for others is neither.
  - A separate resource needs its own layer of lifecycle, as an AWS account's
    EC2 instances have: they are not created with the account, an account can
    have any number of them, and a pending instance does not keep the account
    from being used. MemMachine partitions have no such layer. Without one, a
    creation at first use that is abandoned leaves a live project with a
    pending event memory partition (see [Creation](#creation)).
- **A delete request unregisters the partition it resolved, by its UUID.** The
  request resolves the name first, to answer `SessionNotFoundError` and to run
  the semantic step for a live partition. Unregistering by name afterward would
  unregister whichever partition holds the name by then: when another request
  deleted the resolved partition and a create request registered the name
  again in between, that is the newer project, and with semantic storage
  configured, the request would have deleted the older project's semantic
  features and the newer project's partition. A project's name comes from its
  caller and is reused, so the delete request cannot rely on fresh names. The
  registry's design records why deletion by UUID sits on the registry and the
  manager beside deletion by name.
- **A create request, a get request, and a list report a pending partition as
  pending, and the server sets no time limit on a creation.** A create request
  under a pending partition's name raises `PartitionPendingError`, and a get
  request and the list return the partition marked as not live. Deciding that a
  creation was abandoned is left to the caller, who deletes the pending
  partition. A get request that answered "does not exist" for a partition that
  the list includes, that a create request refuses as pending, and that a delete
  request deletes would contradict all three. Google's AIP-151 asks the same of
  a resource a long-running operation is creating: it is included in List and
  Get calls and indicates that it is not usable, generally with a state enum;
  DynamoDB's `DescribeTable` returns a table being created with the status
  `CREATING`. A successful get therefore does not mean the project is usable:
  a caller reads `live`.
- **The stores work on every configured memory, whether or not it is enabled.**
  A disabled memory can have data that was written while it was enabled, and the
  purge rounds delete that data.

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
  component. A purge addressed by UUID needs no fencing token, because a UUID
  never identifies a second partition. The registry's claim on a tombstone
  spreads purge rounds across processes, and a round is safe to repeat or to run
  beside another round on the same tombstone.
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
  round could not find a partition's sets even then, because semantic memory has
  no operation that returns the sets of a project.
- **Keeping the name held through a delete request's semantic step**, so that no
  later partition exists while the step deletes features by name. Each way of
  holding it was weighed against the loss it prevents, which needs concurrent
  deletes of one partition and a creation inside one request's semantic step,
  and costs only features of the later partition:
  - A deleting state in the registry, which holds the name until the request
    unregisters the partition. Semantic memory is the one component addressed by
    name, so the state would serve it alone.
  - A lease lock on the name, held by the delete request through its semantic
    step and taken by every creation before its reservation. A holder stalled
    past its lease would let a creation through, so the lock's correctness would
    rest on a clock.
  - Keeping the partition's record marked as deleting until every component's
    data is deleted. A name would then stay taken until its data was purged, so
    a project could not be created again under it in the meantime.
- **A semantic step addressed by the partition**, which deletes the features
  that cite the deleted partition's episodes instead of the two default sets'
  features. It cannot reach a later partition's features, but it changes what a
  deletion removes: a feature added through the API cites no episode, and a
  feature in the organization's default set can cite several projects' episodes.
  Semantic storage has no operation for it.

## What this design leaves open

- **Components that store partitions by UUID themselves**, with a UUID column or
  parameter in place of `session_key`. That would change each component's schema
  and operations. Such a component would itself be a partitioned store, in place
  of its store in `main/partitioned_stores.py`.
- **Semantic sets that belong to one partition.** Semantic memory is not
  partitioned by this design (see [Semantic memory](#semantic-memory)). With
  such sets, a store could purge a partition's sets by its UUID: the
  unregistration would accept the deletion of a partition's semantic data, and
  the purge rounds would complete it.
- **How the server's work is divided among the components:** whether short-term
  memory's summary moves out of the session data manager, whether the instance
  cache is shared across processes, and whether MemMachine stops writing an
  episode to each memory itself.
- **Whether the requests that treat a pending partition as absent (see
  [Creation](#creation)) report it as pending.** Also whether the server deletes
  a pending partition that no caller deletes.
- **Renaming a partition.** The registry has no rename operation, and semantic
  sets are named by organization and project.
- **Paging the API's list of partitions, or limiting how many one request
  returns.** A request returns all of an organization's partitions.
- **Creating all of a partition's storage before the partition is confirmed.**
  Declarative memory creates a partition's collections at the partition's first
  write, and their indexes once a collection grows past a size threshold.
  Semantic memory creates a set at the set's first write.
- **Which word the server's code, configuration, and documentation use for a
  project** ([#1812](https://github.com/MemMachine/MemMachine/issues/1812)).

## Consequences

- A request that reads or writes a partition's episodic data resolves its name
  in the registry before it calls the components. An add, an update of a
  partition's configuration, and a creation read the registry again after their
  writes. Semantic ingestion reads the registry once for each episode it loads.
- Listing an organization's partitions reads the registry and no component.
- A list of partitions and a get request include pending partitions, marked as
  not live.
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
  the organization's sets by every project of the organization.
- No migration is provided. Data that a component stores under a partition's
  name is not found under the partition's key, and a name that the `memmachine`
  namespace's registry does not have is not a partition. Semantic ingestion
  fails on every pass for a set that holds history of an episode stored under a
  name, and leaves that history in place.
