# HTTP API v3: raw events in, one mounted API for each memory

**Status: proposal.** Nothing here is implemented.

A caller gives MemMachine *events*, the raw record of what happened, and each
memory derives data of its own from them. The v2 API presents both as
"memories" and serves every memory through shared routes. Version 3 separates
them:

- **Events** have one small API: add, read, and delete.
- **Each memory** has an API of its own, mounted under its own path, with the
  operations and parameters that suit it.

## Scope

This design covers the HTTP API's shape: its paths, methods, statuses, and
errors, and how the server composes them. It also covers the MCP tools. It says
what it needs from the event model
([#1909](https://github.com/MemMachine/MemMachine/issues/1909)) and the ingot
store ([#2025](https://github.com/MemMachine/MemMachine/pull/2025)), and leaves
how to them.

It replaces the "Server API" section of the deferred redesign
[#1579](https://github.com/MemMachine/MemMachine/pull/1579), and takes much of
its shape from that section and from
[#1690](https://github.com/MemMachine/MemMachine/pull/1690).

`/metrics`, `/ready`, and `/live` keep their names and answers.

## Problem

References are to `main` at `520308d0c`.

- **The caller doesn't add memories.** `POST /memories` takes messages, which
  the server stores and derives memories from. The same path then serves the
  derived data, so one word means both.
- **Shared routes fit no memory.** `/memories/search` has one set of parameters
  for every memory. `expand_context`, `score_threshold`, and `agent_mode` mean
  nothing to semantic memory, and `set_metadata` means nothing to episodic
  memory, so half of its eight parameters suit one memory only. The shared answer
  has no place to say that one memory failed
  ([#2086](https://github.com/MemMachine/MemMachine/issues/2086)).
- **The API is defined apart from the memories it serves.** Whoever changes a
  shared route has to know every memory's parameters, and a memory's owner can't
  change its interface without changing everyone's.
- **`/memories/list` lists two unrelated things.** It returns raw episodes under
  `episodic_memory` and derived features under `semantic_memory`, paged by the
  same page number.
- **A caller can't choose an id,** so an add that is sent again stores a duplicate
  ([#1919](https://github.com/MemMachine/MemMachine/issues/1919)).
- **Each route decides its own errors**
  ([#2135](https://github.com/MemMachine/MemMachine/issues/2135)). When the memory
  layer raises an invalid-argument error, 1 of the 34 `POST` routes answers 422, and
  33 answer 500.
- **Routes accept a scope that they don't use.** 15 of the 37 routes outside
  `/config`, all of them semantic memory's, take `org_id` and `project_id` and act on
  another id alone. A caller believes that the project limits the request, while one
  project can delete another's features ([#1921](https://github.com/MemMachine/MemMachine/issues/1921)).
- **A search can create a project** ([#1576](https://github.com/MemMachine/MemMachine/issues/1576)), so
  a misspelled name is never reported.
- **Reads are `POST` requests** with the scope in the body, so proxies, access
  logs, and gateways can't tell a read from a write or one scope from another.

One fault of v2 is not the interface's, and a new API alone wouldn't fix it: an add
can reach one store and not another ([#1738](https://github.com/MemMachine/MemMachine/issues/1738)). The ingot
store fixes this, by making one durable write from which every memory then works.

## Principles

1. **A path names a thing, and the method says what to do to it.** An operation
   that computes an answer, such as a search, is a `POST` to a named operation.
2. **The scope is in the path**, and one piece of code resolves it before any
   component's code runs.
3. **Each component owns everything under its path.** No route serves two
   components.
4. **A route does what it says, and takes only what it uses.** Only an explicit
   request creates anything.
5. **A request that is safe to send again says so**, and adding events is one.

## Words

- **Project:** one memory, isolated from every other: nothing is shared or searched
  across two of them. It can be the memory of one user, of a team, or of one piece of
  work (see [What a project is for](#what-a-project-is-for)).
- **Partition:** the same thing in the server's code, from the [partition
  registry](partition_registry.md). Only the routes, the clients, and the
  documentation for users say "project". A v3 project isn't a v2 project, which belongs
  to an organization.
- **Stream:** events that belong together and follow one another, such as a chat, a
  run of a coding agent, or the commits of a repository. A project holds many.
- **Event:** one thing that happened, as the caller recorded it. It replaces the
  episode.
- **Component:** a part of the server that is mounted under a project. The
  event store and each memory are components.

## What a project is for

**Everyone and everything in a project shares one memory. If two users shouldn't see each
other's memories, give them separate projects.** Nothing else isolates them: a property
such as the author's id only narrows a search, and one forgotten filter would show one
user's memories to another. An application whose users have nothing to do with each other
therefore creates a project for each, and not one for itself. The documentation says so
first, and its examples do it.

How much shares a memory is the application's choice. For an assistant or a coding agent,
it is usually everything of one user: all of their conversations, about all of their
work. A user who wants work kept apart has several projects. A group that wants to share
a memory has a project of its own, and an application searches both for a member of it.

v2 never settled this. Its scope is called a project in the API and a session in the
code. Short-term memory treats it as a single conversation, with one summary for all
of it. Semantic memory treats it as a part of an organization, and keeps a user's
profile outside of it. Each reading suits another scope, so none of them works well
together with the others.

Nothing searches two projects at once, and dividing one means adding its events again
elsewhere. So a project should be as wide as what is remembered together, and properties
narrow a search within it. One for each pull request would be too narrow, since little is
worth remembering in a scope that ends so soon.

With one scope that means one memory, each thing has one place:

| | Where it goes |
|---|---|
| A user, or a group that shares a memory | The project |
| A chat, an agent's run, or a repository's commits | The event's `stream_id` |
| A repository, or another subject of the work | A property of the event |
| Who said something | Properties for the author's id and role, and the context for the name |

## Components are mounted

A component is defined in one place and registered once, under one name:

| It supplies | What the server does with it |
|---|---|
| Routes | Mounts them at `/projects/{project}/{component}` |
| Its stores | Creates a project's storage in them before its first event, and erases what is deleted (see [Storage and deletion](#storage-and-deletion)) |
| An ingot consumer, if it derives data from events | Registers it with the ingot store, and runs its jobs |
| MCP tools, if it has any | Serves them at `/projects/{project}/{component}/mcp` |

This works like mounting file systems. The server owns the project's path and
knows nothing of what is below a component's. A component sees only its own
part of the path, and is handed a project that the server has already
resolved.

What follows:

- **Whoever owns a memory owns its API:** its routes, parameters, answers, tools,
  and their compatibility. A shared API has to hold every memory's parameters and
  results, under a key for each. Nobody owns it, no caller needs all of it, and it
  makes a poor tool for a model, which needs few parameters that all matter.
- **Adding a memory changes no existing route,** and neither does removing one.
  A memory that a deployment doesn't list isn't mounted, so its paths answer 404.
- **A component can't be reached without a scope.** Its code runs only once the
  server has found the project, and it is given that project, not the text
  of the path.
- **Components don't call each other's routes** or import each other's API
  models. They share the project, the error type, and the paging form, and
  nothing else.

The event store is a component that has no consumer: it is the source that the
consumers read.

A component's name is permanent. The ingot store keeps a consumer's progress
under its name, and a consumer registered under another name starts from the
first event. A path can therefore be renamed only if the consumer's name stays.

### Adding a memory

A new memory is one class, and one line in the deployment's configuration. Nothing in the
server, the event routes, or another memory changes for it.

```python
class Component(ABC):
    name: str  # its path, and its consumer's name

    def get_partitioned_stores(self) -> Sequence[PartitionedStore]: ...
    def get_ingot_consumer(self) -> IngotConsumer | None: ...
    def get_router(self) -> APIRouter: ...
    def get_mcp_server(self) -> FastMCP | None: ...
```

The signatures are a sketch. `PartitionedStore` is the partition registry's, and
`IngotConsumer` is the ingot store's, with one method for added events and one for
deleted ones. The component's class for its configuration is its own too.

What a consumer has to do is the same for every memory:

1. **Take every event.** It gets all events of all projects, from the first one, also if
   it is added years later. An event with nothing in it for this memory, such as a kind of
   block that it doesn't know, is a success with nothing stored.
2. **Return only when its work is finished.** A memory with a queue of its own that
   returned early would report events as processed that aren't, and lose them if the queue
   is lost. If the work is slow, the call takes long.
3. **Be safe to repeat.** An event can be handed to it again, to two workers at once, or
   after a later one. No order is promised, so a memory that needs one sorts by the
   event's own time.
4. **Key what it derives by the event's server id,** and remove it when the event is
   deleted. A memory that combines events decides what a deletion does to the
   combination.
5. **Raise if it fails.** The event comes again until it succeeds, and other projects go
   on meanwhile. An event that was accepted is never skipped: if a memory can't process
   it, that is a fault to repair in the memory.

One set of tests checks these rules for any component, as the vector stores' contract
tests do for a store.

### Storage and deletion

This uses the [partition registry](partition_registry.md) and its purge as they are, with
two additions. A project is a partition, and every store of every memory is a partitioned
store that holds its records under the project's UUID.

**Registering a project touches no store.** It adds one row to the registry, and the project
is live.

**Storage is created when it is first needed.** Before a store is written to for a project,
the server checks that the project is live, and creates there what is missing. That is safe
to repeat. The rule is the same for a new project, for a memory that is added years later,
and for the ingot store. A project without storage has no events yet: a read answers that it
is empty, and creates nothing. It must never be taken for a deleted project, or a new memory
would skip every earlier event and nothing would show it.

**Deleting a project** takes it out of the registry, so that nothing reaches it any more, and
leaves a tombstone. After the retention, purge rounds remove everything under its UUID from
every store, and then drop the tombstone. The retention outlasts every write or creation of
storage that was under way, so the purge finds those too.

The additions:

1. **A purge ends only on a server that has every registered memory.** Another server purges
   what it has, and leaves the tombstone. In the [right order](#setting-up-a-server) of an
   update, no such server runs. If somebody registers a memory too early, the purge waits,
   and no data is left behind without a sign.
2. **Each registration of a memory has storage of its own,** with nothing of another
   registration in it. So a memory can be unplugged as a whole (see [Setting up a
   server](#setting-up-a-server)).

**Deleting an event** is the ingot store's: it tells every memory, again until each has
succeeded, and once more after a delay, for writes that were under way. So a memory has to
find everything that it made from an event by the event's id, also when a part of it is
gone. Event memory finds an event's vectors through its segments today, so a vector that
lands after them would be missed. A record that was made from several events is the memory's
to decide on, such as making it again from the others.

**Nothing deadlocks,** since each step is one short transaction in one database, and no lock
is held while anything else is called.

The rules for a project were checked by trying every order of the steps for one project, one
event, two memories, two workers, and an old server, with crashes. The model assumes that
the retention outlasts a write. The code needs a test of the same kind.

**Whatever changes how data is derived,** such as another embedder, is a new registration of
the memory, which starts from the first event. The old one is unplugged when the new one has
caught up.

## Two planes

The *control plane* decides which projects exist: `/projects`, and
`/projects/{project}` itself. The *data plane* is everything below a project:
its events, and what is derived from them.

An application needs the control plane when it sets a project up, and the data
plane from then on. The client libraries keep them apart: the client manages
projects, and gives out a *handle* on one project, which has that project's
data plane and no way to name another.

This limits what code can do by mistake. It isn't access control: the server
authenticates no one, and a deployment that needs that puts a gateway in front of
it. The planes and the project are both in the path, so a gateway can limit a
credential to one project's data plane by a prefix.

## Routes

All paths are under `/api/v3`.

Three rules hold for every route:

- **An unknown field is refused** with 422. v2 ignores one, so a misspelled id
  silently selects another project
  ([#2069](https://github.com/MemMachine/MemMachine/issues/2069)).
- **There is no default project.**
- **A project in the path that doesn't exist answers 404. Deleting something
  else that doesn't exist answers 204,** so a deletion can be repeated after a
  lost answer.

### The standard for every collection

Every route in this API follows these rules, and so does every route that is added
later. A collection is a set of things of one kind, such as `/events`.

| | One | Many |
|---|---|---|
| Create | `POST /things` | `POST /things/batch-create` |
| Read | `GET /things/{id}` | `POST /things/batch-get` |
| Delete | `DELETE /things/{id}` | `POST /things/batch-delete` |
| List | | `GET /things` |

- **A collection offers only what it needs,** but what it offers has these paths,
  methods, and meanings. A new operation on many things is `batch-<verb>`.
- **One thing uses plain HTTP.** Creating answers 201 with the thing, or 202 if it isn't
  ready yet.
- **Many things are always a `POST`,** also for reading and deleting. They need a body,
  and HTTP gives a body in a `GET` or `DELETE` no meaning. Creating answers 201, reading
  200, and deleting 204.
- **The bodies have one form:** `{"items": [...]}` to create, and `{"ids": [...]}` to
  read or delete. Where callers have ids of their own, `external_ids` can take the place
  of `ids`. A request has one or the other.
- **A batch create happens whole or not at all,** and answers `{"items": [...]}` in the
  order of the request.
- **A batch read answers `items` and `not_found`,** since something can be deleted at
  any time. A batch delete ignores what is already gone.
- **A batch has a limit** on its number of items and its size, which the OpenAPI
  document gives. A larger one answers 413.
- **A list is only for going through everything,** in pages, with filters that the
  collection defines.
- **What isn't one of these is a `POST` to a verb** under what it works on, such as
  `/episodic-memory/search`.
- **An id in a path is always the server's.** A caller's own id can hold personal
  data, such as an email address, and paths end up in access logs, proxies, and error
  reports. [Zep](https://help.getzep.com/v4/migrating-from-v3) stopped using its
  callers' ids in URLs for this reason.

Google, HubSpot, and Square pair single routes with named batch routes in the same way.

### Projects

| Method and path | Effect | Success |
|---|---|---|
| `POST /projects` | Create, with an `external_id` | 201 |
| `GET /projects` | List by `external_id`, in pages, with an optional `prefix` | 200 |
| `GET /projects/{project}` | Read | 200 |
| `POST /projects/batch-get` | Read many, by `id` or by `external_id` | 200 |
| `DELETE /projects/{project}` | Delete it with everything in it | 204 |

A project has nothing to describe it or to change. v2's has a description, which no code
uses. What a user sees of a project belongs to the application above.

**Creating.** The request registers the `external_id` in the partition registry, in one
transaction, and the project is ready when it answers. Storage for it [is
created](#storage-and-deletion) in each store when the first event comes. So a project has no
state such as `creating`, no request has to wait for one, and no project can get stuck. Such
a state would also be misleading: after a memory is added, every project is old, and none is
set up in it.

v2 reserves the name first, creates every store's part within the request, and cancels if
that fails. If the cancellation fails too, or the process stops, the project stays pending
and nothing finishes it ([#1934](https://github.com/MemMachine/MemMachine/issues/1934)).

**Listing** is for whatever is built on top, such as a dashboard.

Its `prefix` selects the projects whose `external_id` starts with it, such as those of one
organization.

**Two ids, as for an event.** `{project}` in every path is the project's `id`, which the
server makes and never uses again. Creating answers with it. The `external_id` is the
caller's own, such as the id of the user in its database. It is any string
of up to 255 bytes of UTF-8. It is required, and only one project can have
it at a time.

- **A caller can keep either one.** With only its own id, it finds the project through
  `batch-get`, for example once when a process starts.
- **After a lost answer,** creating again answers 409 `project_exists`, and `batch-get`
  then gives the `id`. A repeat isn't accepted as it is for an event, because two callers
  that each believe they made a new project would share one memory.
- **An old URL never reaches another project.** After a deletion answers, no request can
  reach the project's data, which is erased in the background. A project created
  again with the same `external_id` is a new one, with a new `id`.

An `external_id` should still not be a name or an email address if the caller has
something better, since the server stores it.

Inside, the `id` is the partition's UUID and the `external_id` is its name, so the
registry stays as it is. It already finds and deletes a partition by either one, and lists
partitions by a prefix of their names.

v3's projects have a partition namespace of their own. So the two versions can't take each
other's names, and neither lists the other's projects.

### Events

| Method and path | Effect | Success |
|---|---|---|
| `POST .../events` | Add one | 201 |
| `POST .../events/batch-create` | Add many | 201 |
| `GET .../events` | List in pages, in the order of acceptance | 200 |
| `GET .../events/{id}` | Read one, with its processing status | 200 |
| `POST .../events/batch-get` | Read many, by `id` or by `external_id` | 200 |
| `DELETE .../events/{id}` | Delete one | 204 |
| `POST .../events/batch-delete` | Delete many, by `id` or by `external_id` | 204 |

There is no update. Deleting an event and adding it again does the same, and keeps
the logic simple for the store and for every memory, which then only ever see an
event appear or disappear. An update can be added if it turns out to be necessary.

An event's fields are the event model's (#1909). As an example of a batch:

```json
{
  "items": [
    {
      "external_id": "support-chat/8841/message/12",
      "timestamp": "2026-12-28T14:35:27-08:00",
      "timestamp_tiebreaker": 12,
      "stream_id": "7d1f0c52-3c0e-4c55-9a55-1f3b8a0f6c21",
      "properties": {
        "memmachine_author_id": "u_8f3a",
        "memmachine_role": "user",
        "memmachine_act": "message",
        "channel": "mobile"
      },
      "context": {"author_name": "Caroline"},
      "blocks": [{"kind": "text", "text": "I joined a support group."}]
    },
    {
      "external_id": "deployments/881",
      "timestamp": "2026-12-28T14:41:03-08:00",
      "stream_id": "deployments/api",
      "properties": {"environment": "production", "duration_seconds": 42},
      "blocks": [{"kind": "json", "json": {"version": "3.1", "steps": ["build", "test"]}}]
    }
  ]
}
```

**One place for each fact.** The two events above have little in common, and the model
is the same for both:

| | Holds | Can be filtered |
|---|---|---|
| Fields | What nearly every event has: its ids, times, and stream | Yes |
| `properties` | Any other value worth filtering by, as a flat map | Yes |
| `context` | What only a reader needs, such as a name or a tool call's details | Never |
| `blocks` | The content | No, it is searched |

So a new kind of entry needs no change here: its data is a JSON block, and the caller
copies the few values worth filtering by into properties. Such a value is then in two
places, which the caller keeps the same. OpenTelemetry divides
[fields from attributes](https://opentelemetry.io/docs/specs/otel/logs/data-model/) in
the same way, and Sentry
[tags from contexts](https://docs.sentry.io/platforms/python/enriching-events/context/).

**Well-known properties.** MemMachine defines a few keys, all optional, so that every
caller uses the same ones:

- `memmachine_author_id`, a permanent id and not a name.
- `memmachine_role`, `user` or `assistant`.
- `memmachine_act`: `message`, `reasoning`, `tool_call`, `tool_result`, or `injected` for
  text that a harness inserted.

The server checks their values, and a memory can show them to a model. Any other key
that begins with `memmachine_` is refused. The property key rule reserves the whole
prefix today, so it has to change to let callers write these.

**Two times.** The caller gives `timestamp`, when the event happened. A read also
answers with `received_at`, when the server stored it, which helps to explain a late or
imported event. The second isn't called `created_at`. In most APIs that is when the
server created the object, but v2 and Redis Agent Memory use it for when the event
happened, so on an event it can be read either way. For a project, which only has
the first meaning, `created_at` is clear.

Times are accepted and returned to the microsecond, since some agents record several
events within a millisecond. A time without an offset from UTC is refused, since nobody
can tell afterward which moment it meant.

Property values keep their types: strings, numbers, and booleans
([#2068](https://github.com/MemMachine/MemMachine/issues/2068)). Their keys follow the [property key rule](property_keys.md).

**Adding.** A batch is judged on what it carries alone. The
event model's rules are strict enough for every memory, so an event that one of
them could not hold is refused here, and not later by that memory.
Once the request answers, the events are stored, and every memory will process
them, whatever fails later. An event may be readable before a memory's search
finds it.

**Two ids, for two uses.** An event has:

- **`id`, which the server makes.** It names one event as it was added, never changes,
  and is never used again. An add answers with it, and so does every search hit.
- **`external_id`, which the caller chooses:** the event's id in the system that it
  comes from, such as a message's id or a commit's hash. It is any string of up to
  1,000 bytes of UTF-8, compared byte for byte. It is required, and only one event in
  the project can have it at a time. After deleting the event, the caller may use it
  again, for anything.

Whoever keeps a reference to an event keeps its `id`, which is also what most would
keep without being told. It always finds exactly that event, or answers 404 once the
event is gone. If hits gave only the `external_id`, a stored reference could later name
an event that it never meant, and nothing would show it. Zendesk and Intercom use the
same two names.

**Adding again.** The `external_id` lets a caller repeat a request whose answer it
lost. An event that is already stored with the same content is accepted again, stored
once, and answered with the same `id`. An `external_id` that is stored with other
content refuses the batch with 409 and is named in the answer. It is required, since a
caller without one could store duplicates on a retry and not notice. The client
libraries make one for callers that have none.

Two systems can use the same id for different things. A caller that collects events
from several puts the system into the `external_id`, as in `github/pull/42`. If it
forgets, the second event is refused with 409, and not lost silently.

**UUIDs inside.** Only the API says `id`. In the server's code, database, and logs, both
are UUIDs, and their names say so. The API's `id` is the ingot's `incarnation_uuid`, or
the `event_uuid` once a memory holds it as an event. It is all that consumers use. A
segment's id is made from it, so an old one that an agent still has in its transcript
finds the same text or nothing.

For the ingot store, which knows a caller's ingot by a UUID, the event routes compute
one from the `external_id` (UUID version 5) and keep the string in the event. So the
store and its indexes stay as they are, whatever length the string has.

In the API, an `id` is a string that a caller doesn't interpret, so that its form can
change.

**A stream is only an id.** `stream_id` is the source's own permanent id, such as a
Slack channel's or a session's, and not a name, which can change. Streams have no route
and no metadata here. Titles, topics, and the like depend on the application, which has
them already and can look them up by the id. If a memory ever needs them, a record can
be added later under the same `stream_id`.

**Order.** A memory orders events by:

1. `timestamp`, when the event happened.
2. `timestamp_tiebreaker`, a number that grows from one event of a stream to the next,
   such as the line of a transcript or the number that a harness gives its messages. It
   is an optional integer, 0 if it is missing, and may have gaps.
3. The server's id, so that the order is always the same.

The order means something only within a stream. Events of two streams at the same time
are concurrent, so either may come first.

The tiebreaker is needed because ties are common and can matter. Some agents record
whole seconds, so a prompt and its answer can carry the same time, and only the source
knows which came first. With the tiebreaker on the event, its place doesn't depend on
how it arrived: adds can run at once, a failed one can be sent again late, and an event
can be deleted and added again. Elasticsearch [breaks ties between
timestamps](https://www.elastic.co/docs/explore-analyze/query-filter/languages/eql) in
the same way, with a field that the caller picks.

Events that are equal in both keep the order of the request's list, since the server
gives the events of one add ids that sort in that order, as v2 does. Between two adds,
their order is fixed but arbitrary.

The tiebreaker is a part of the event, so sending an event again with another one is a
conflict. An integration has to take it from something that doesn't change.

**Deleting.** When a deletion answers, no read returns the event. Each memory
then removes what it derived from the event alone. Semantic memory doesn't do
this today ([#2005](https://github.com/MemMachine/MemMachine/issues/2005)).
A memory that combines many events into one piece of data decides for itself
what a deletion does to it, and can offer a route of its own to delete that data.

**Finding events.**

- **By `id` or `external_id`, or by paging through all of them** in the order in which
  they were accepted. An event is there as soon as its add answers, and new events
  appear only at the end, so a caller can page to the end and later continue from there.
- **By what they say:** search a memory, within a range of time if needed. Each of
  episodic memory's hits has its event's `id` and `external_id`.

**Processing status.** An add answers once the event is stored, before any memory has
worked on it. To see how far they are, read the event:

```json
{"processing": {"episodic-memory": "processed"}}
```

There is one entry for each memory that consumes events:

| Status | Meaning |
|---|---|
| `pending` | The memory hasn't finished with the event |
| `retrying` | The same, and its last attempt failed |
| `processed` | The memory has finished: everything that it derives from the event is written |

`processed` doesn't promise that a search finds the event at that moment. A database with
replicas can answer from one that is a little behind, and the server can't tell. There is
no `failed`, since an attempt is repeated until one succeeds. An option for an add to wait
until its events are processed can come later without changing anything here.

#### What this asks of the ingot store

The ingot store keeps an ingot's content without interpreting it, and hands each
ingot to its consumers. Whatever needs to look inside an event is a consumer.

**Needed for the first version.** The interface in #2025, at `ea9cba807`, reads
ingots only by an id that the store makes. The event routes also need to:

1. **Read ingots by the caller's UUIDs,** as soon as the add has returned, to answer a
   repeated add and to find an event by its `external_id`.
2. **Page through a partition's live ingots in the order of acceptance.** The
   store already numbers them in that order.
3. **Ask, for given ingots, how far each consumer is:** finished, not finished, or not
   finished with a failed last attempt. The store already records this for its own use.
4. **Give the ingots of one add incarnation UUIDs that sort in the order of its list.**
   It makes as many UUIDs as it needs, sorts them, and hands them out in turn.

**Met outside the store, or possible later.** Each row says whether it would
change what the store keeps, since that is what is hard to add afterward:

| Requirement | How it would be met | Changes the store's tables? |
|---|---|---|
| List, find, or count events by time, source, or property | A consumer that keeps their ids and those fields, but no content | No |
| Delete all events before a date, or of a source | Find them through such a consumer, and delete by id | No |
| Wait until an event has been processed | Ask for the status until it is `processed` | No |
| Add an identical event again and succeed | The event routes compare the refused events with the stored ones, and send the rest | No |
| Derive one partition again, for a new embedder | One consumer starts one partition over | No, but the store needs an operation for it |
| Encrypt what an event says | The content is encrypted, and the properties are not, so a name never goes in a property | No |
| Images, audio, and files | An event refers to them, or the limit on an ingot's size grows | No, if events refer to them |
| Refuse an add while a partition has too much waiting | A 429, as for any other [limit](#rate-limits) | No |

One thing can't be added later: the order of acceptance has to be stored from the first
release, since it can't be recovered. #2025 stores it.

### Episodic memory

| Method and path | Effect | Success |
|---|---|---|
| `POST .../episodic-memory/search` | Find segments by a query | 200 |
| `POST .../episodic-memory/expand` | Read the timeline around a segment | 200 |

Both are read-only. Episodic memory has no other routes: its content comes from
events, and is deleted by deleting them.

**Search** takes a `query` string, a `limit`, and optional filters: `since`,
`until`, `stream_ids`, and a `filter` on properties. A hit is a segment: its id, its
event's two ids, and the event's timestamp, stream, properties, context, and matching
block.

**Expand** takes a `segment_id`, a `direction` (`around`, `earlier`, or
`later`), a `limit`, and the same filters. It returns segments in timeline
order, and the ids to continue from in each direction. An id is absent where the
timeline ends. An expansion stays within the stream of its segment.

**Hits are in the order of time,** oldest first, like an expansion. `limit` keeps the
best matches, and their order then shows what happened when. The research so far finds
the order of time [level with rank or ahead of it](https://arxiv.org/abs/2612.40094),
from small samples for memories, and [clearly
ahead](https://arxiv.org/abs/2409.01666) for many passages of one document. An order by
rank can be added as an option.

**Filters are structured.** `filter` is a JSON tree and not a language to learn, so the
OpenAPI document describes it fully and a mistake in it is refused. It names properties,
the well-known ones and the caller's own, and never a field or the context. Its operators,
and what they do with a missing value or another type, are those of the server's filters
([#1616](https://github.com/MemMachine/MemMachine/pull/1616)) and aren't decided here.

**Indexes change how fast a search is, and never what it finds.** The well-known
properties are always indexed, with the timestamp and the stream. A deployment can declare
a few more in its configuration. It is worth it for a property that is often filtered by
and matches few events. No key is indexed because it appears, since callers can send any
number of them. A filter on any other property has to find the same events, more slowly.
Event memory doesn't do this yet: it checks such a filter only on the best matches of the
vector search, so few or none can be left. It could fetch more until the limit is
reached, or first find the matching events in the database. Which is better has to be
measured.

**Time zone.** A memory that reads times in a query or writes them as text needs to
know the caller's zone, for example for "yesterday evening". Each such route takes an
optional `time_zone`, an IANA name such as `America/Los_Angeles`, under the same name
in every memory. Without it, times are written with the offset that their events
have. Over MCP, whoever configures the agent sets it, and not the model.

Choices, each from use of a coding agent's memory built on event memory:

- **Search and expand are separate.** A search finds the moment, and an
  expansion reads what surrounds it. How much to read isn't known before
  reading, so `search` has no `expand_context`.
- **Expansion reaches what search can't.** Tool calls and results are kept on
  the timeline and aren't embedded, so the way to them is from a message nearby.
- **Fields are filtered by named parameters,** and properties by the tree. A well-known
  property's name and value are checked, so a misspelled one is refused and doesn't
  match nothing.
- **Filters apply during an expansion's walk,** not to its result. Otherwise the
  limit is spent on segments that are then dropped.
- **`limit` is a maximum.** Fewer results is a normal answer.
- **A hit has no score, and a search takes no threshold.** A score depends on the
  query, on what else is stored, and on the ranking configuration, so no fixed
  value marks relevance
  ([#1880](https://github.com/MemMachine/MemMachine/issues/1880)). A score can be
  added if a use justifies it. It could not be taken away.

A search for exact strings, such as an error code or a file name, is a likely
addition: embeddings rank them poorly. It would be one more optional parameter.

### Semantic memory

**This design leaves semantic memory's API undefined, and keeps its place.** The name
`semantic-memory` is reserved for it. Whoever comes to own it designs its routes and tools,
and mounts it [as any other memory](#adding-a-memory). Version 3 ships without it, and
nothing else here depends on it.

Today's semantic memory doesn't meet the rules for a consumer yet. It returns once an event
is in its own queue, and keeps what it derived from a deleted event
([#2005](https://github.com/MemMachine/MemMachine/issues/2005)). It also builds its sets'
ids from names, which can collide
([#1716](https://github.com/MemMachine/MemMachine/issues/1716)).

## MCP

Each memory defines its own MCP tools, and the server serves them under the memory's
path. Whoever configures the agent gives it that URL, which names one project.

- **The model never sees a project.** No tool takes one, and no answer asks for
  one. In v2 the model can pass any `org_id` and `proj_id`, which makes it an
  administrator instead of a user of memory
  ([#1278](https://github.com/MemMachine/MemMachine/issues/1278)).
- **It has no control plane.** A tool belongs to a component, and a component is
  given one project, already resolved. The same rule holds for its routes.
- **A tool and a route call the same function,** so what they do can't diverge. The
  tool only takes less, and turns the answer into text.
- **It offers less than the data plane.** It only reads. The application adds
  events as they happen, and deletes them, rather than the model choosing what
  to remember or forget
  ([#1910](https://github.com/MemMachine/MemMachine/issues/1910)).
- **There is no default project.** v2 makes one up from the host's MAC address
  ([#1750](https://github.com/MemMachine/MemMachine/issues/1750)). Here a URL without
  a project doesn't exist.

The tools for episodic memory:

| Tool | Takes | Answers with |
|---|---|---|
| `search` | `query` | Text: the hits, each with its time, author, and segment id |
| `expand` | `segment_id`, `direction` | Text: the timeline around the segment, with the ids to continue from |

- **A tool takes only what the model can judge.** A model can't know how much it
  will need to read, so the deployment sets the sizes. It can judge, after reading,
  whether to go on. A time range is a likely addition to `search`.
- **The answer is text to read, not the route's JSON.** The code that makes the text
  is shared with the client libraries, so an application without MCP can give a
  model the same.
- **Both tools are marked read-only,** and a failure is an MCP error, not a
  successful result that contains a status.
- **It keeps no state between requests,** so any replica can answer any of them.

An agent that can only start local MCP servers uses a generic bridge, such as
`fastmcp run <url>`. Today `memmachine-mcp-stdio` instead runs a whole MemMachine
beside the agent, with the server's configuration file and access to its databases.
Version 3 has no such program.

A FastMCP application can be mounted under a path with a parameter, and its tools
can read the parameter (checked with fastmcp 4.0.3 and Starlette 1.6.0).

## Clients

- **Python has an asynchronous client and a synchronous one,** with the same
  methods. Today's Python client is only synchronous, so an asynchronous
  application has to run it in threads. The synchronous client is generated from
  the asynchronous one, or shares all but its transport, so the two can't drift
  apart.
- **TypeScript has one client,** which is asynchronous already.
- **Both give out handles on a project** (see [Two planes](#two-planes)), and
  both can format a memory's answer as text for a model.
- **Each memory's part of a client belongs to that memory's owner,** as its routes
  do.
- **They raise a typed error for each code** (see [Errors in the
  clients](#errors-in-the-clients)).

## Errors

One handler turns every error into one form, including malformed requests, unknown paths,
and uncaught exceptions:

```json
{
  "error": {
    "code": "invalid_request",
    "message": "The request has 1 invalid field.",
    "retryable": false,
    "request_id": "0f6c1a9e-6a0e-4b52-9a55-3f0b8f0f6c21",
    "fields": [{"path": "/items/0/timestamp", "message": "It has no offset from UTC."}]
  }
}
```

- **`code`** is what a program matches. There is one for each thing that a caller would do
  differently, and not one for each cause.
- **`message`** is for a person, and can change at any time. It never holds an event's
  content, an exception's text, or a traceback.
- **`retryable`** says whether the same request can succeed later without a change.
- **`request_id`** is made by the server for each request. It is also in the header
  `X-Request-ID` of every answer, and in the server's log, where the cause is.

A few codes have a further field, which the table names.

| Status | Code | When | What the caller does | `retryable` |
|---|---|---|---|---|
| 404 | `route_not_found` | No such path, or a memory that isn't mounted | Correct the URL, or the deployment | No |
| 404 | `project_not_found` | The project never existed or was deleted | Create one, or stop | No |
| 404 | `event_not_found` | The same, for one event | Drop the reference | No |
| 405 | `method_not_allowed` | The path has no such method | Correct the method | No |
| 409 | `project_exists` | Another project has the `external_id` | Find it with `batch-get` | No |
| 409 | `event_conflict` | Events with these `external_ids` are stored with other content. The same content is no error, and answers with the stored event's `id` | Correct the ids, or delete the stored events first | No |
| 413 | `request_too_large` | Too many items, or too many bytes in all | Split the request | No |
| 413 | `event_too_large` | One event is over the limit. `fields` names it | Shorten it, since splitting the batch doesn't help | No |
| 422 | `invalid_request` | The request isn't valid JSON, or breaks a rule. `fields` lists every fault | Correct the request | No |
| 429 | `rate_limited` | Too many requests, or too much work waiting | Wait | Yes |
| 500 | `internal_error` | A fault in the server | Try a few times, then report the `request_id` | Yes |
| 503 | `unavailable` | A database or a model doesn't answer | Wait | Yes |

**A request can be sent again after a lost answer,** when nobody knows whether it took
effect. So no error has to say whether it did.

- Reading and searching change nothing.
- Adding an event again gives the same `id`, and deleting it again succeeds.
- Creating a project again answers `project_exists`, and `batch-get` then finds it. Deleting
  it again answers `project_not_found`, so it is gone.

One case is left to the caller: an add that is sent again after somebody deleted the event
stores it again, as a new event.

**Clients wait and retry** if `retryable` is true, a limited number of times. They wait for
as long as `Retry-After` says, or else longer after each attempt, with some randomness so
that many clients don't return at once.

**Something in front of the server can answer too,** in a form of its own: a gateway with
401, 403, or 429, and a proxy with 502 or 504. If an answer doesn't have the form above, a
client goes by its status, and retries on 429, 502, 503, and 504.

**A component can define codes of its own,** such as `segment_not_found`, with one of the
statuses above. It raises typed errors, and one table maps each to its code. No component
writes an error's answer itself.

**An MCP tool** answers an error with its message, and with whether trying again can help.
It leaves out the rest, which a model can't use.

### Errors in the clients

The Python and TypeScript clients raise one type of error for each code, named after it:
`project_exists` is `ProjectExistsError`. So an application catches the case that it can
handle, and doesn't compare strings:

```python
try:
    project = await client.create_project(external_id=user_id)
except ProjectExistsError:
    project = await client.get_project(external_id=user_id)
```

- **All of them share one base type,** `MemMachineAPIError`, with the status and every field
  of the answer: `code`, `message`, `retryable`, `request_id`, and `fields`.
- **An unknown code raises the base type,** so a client that is older than the server still
  gives the application all that the server said.
- **An answer in another form,** such as a gateway's, raises the base type without a code. A
  429 raises `RateLimitedError` whoever sent it.
- **No answer at all,** such as after a lost connection, raises `MemMachineConnectionError`,
  which isn't an API error.
- **The client has already retried.** If the error is one to retry, it is raised only once
  the attempts are used up, so the application needs no loop of its own.
- **A memory's own codes have types in that memory's part of the client.**

The types are made from the same list of codes as the OpenAPI document, so neither can have
one that the other lacks.

### Rate limits

**Limits are enforced in front of the server, and this API says what the answer is.** A
limit has to count a customer's requests over all of the server's processes, and has to
know the customer. A gateway does both, and the server does neither: it authenticates no
one. It also stops a flood before it costs the server anything.

- **The answer is 429** with `Retry-After` in seconds. The client libraries obey it
  whether it comes from a gateway or the server, and whatever its body is.
- **A gateway can limit by path.** The project and the component are in it, so adds and
  searches can have limits of their own, as can one project.
- **The size of a request is limited by the server,** with 413, since only the server knows
  what an event is.
- **A limit on work that is waiting** can be added to the server later. A gateway counts
  requests, and can't see that a project's events arrive faster than its memories process
  them. It would be a 429 as well, so clients wouldn't change.

## Compatibility

From its release on, v3 changes only in ways that a correct client doesn't notice.

| Can change within v3 | Needs a new version |
|---|---|
| A new route, or a new memory | Removing or renaming a route, field, parameter, or code |
| A new optional field or parameter in a request, which does nothing if it is left out | A new required one, or making an optional one required |
| A new field in an answer | Changing a field's type or meaning |
| A new error code, with a status from the table above | Another status or code for a case that has one |
| A new processing status, act, or kind of block | Removing one |
| Accepting what was refused, or a higher limit | Refusing what was accepted, or a lower limit |
| The text of a `message` | A default, or the order of a list |

What a client has to do for this to hold, which the client libraries do:

- **Ignore a field in an answer that it doesn't know.**
- **Go by `retryable` and the status** for a code that it doesn't know.
- **Treat a processing status that it doesn't know as not finished,** and show
  or skip an act or a kind of block that it doesn't know.

The server does the opposite, and refuses a field that it doesn't know. So a new client that
uses a new field with an older server gets an error, and not an answer that ignored it.

**A memory can break its own API without a new version of the rest.** Its owner mounts the
new API beside the old one under another path, over the same data, and removes the old path
with the next version of the whole.

## Paging

Every list takes `limit` and `after`, and answers with `items` and `next`. A
caller passes `next` back as `after`, and doesn't interpret it. `next` is absent
on the last page. Page numbers are gone: they skip or repeat items when
something is added or deleted between two pages.

## What is removed

| v2 | Why, and what replaces it |
|---|---|
| `/config/...` (18 routes) | A change reaches one process and rewrites the configuration file ([#1752](https://github.com/MemMachine/MemMachine/issues/1752)), and can point stored data at another store ([#1973](https://github.com/MemMachine/MemMachine/issues/1973)). The configuration file is read at startup, and nothing else sets it. |
| `/memory/episodic/...` (6 routes) | They set three switches for each project. The deployment decides which memories exist. |
| `config` in `POST /projects` | It exposes the backend and the ids of resources. |
| `/memories/search`, `/memories/list` | Each memory defines its own routes for the data it derives. Listing raw events is the event store's. |
| Organizations | See [No organizations](#no-organizations). |
| `/projects/episode_count/get` | Nothing in the server needs it. Both clients and the CLI offer it, so if it has users, it can return as a field of the project. |
| `agent_mode` | It wraps a search in an LLM's loop. The caller's own agent can do that with `search` and `expand`. |

### No organizations

In v2, an organization is a string that comes before a project's id. It has no
record, so it can't be created, configured, or deleted, and has no permissions. It
still decides who shares semantic memory's sets, which makes it dangerous:

- **Two organizations can share data by accident.** A set's id is made by joining
  names, so project `web` of `acme` and organization `acme_project_web` get the same
  id for a set with the same tag. Each then reads and changes the other's. It takes
  a set type that somebody added for projects
  ([#1716](https://github.com/MemMachine/MemMachine/issues/1716)).
- **Deleting one project deletes data that others use.** It removes the
  organization's own set, which all of its projects share and which is empty unless
  somebody gives it categories
  ([#1732](https://github.com/MemMachine/MemMachine/issues/1732)).
- **Nothing deletes an organization's data.** No route deletes an organization, or a
  set ([#2004](https://github.com/MemMachine/MemMachine/issues/2004)).

A level above projects would need a lifecycle of its own: creating it, deleting it
with everything below it, and saying who may use it. The server doesn't need one. An
application or a platform above it knows its organizations already, and can keep a
list of the projects that belong to each. That is cheap, and lets it decide what an
organization means.

If the server ever needs such a level, for permissions or billing, it has to be a
resource with its own identity, and not a part of a project's name:

- **Rights and bills need something to belong to.** With only a name, there is nowhere
  to store a limit, a member, or an owner.
- **A name is not an identity.** If an organization is deleted and another one takes
  its name, it would take over the rights and the projects of the first.
- **Changing it must not mean renaming.** Moving a project to another organization,
  or renaming the organization, would change the names that every client uses.
- **A mistake must be refused.** A misspelled part of a name is just another name, and
  creates another organization.

The two things that v2's organization does have other places:

- **Listing an organization's projects** is done by a prefix of their `external_id`.
- **Sharing a user's profile between projects** needs no level above them, since all of
  a user's work can be in one v3 project.

Sets for a whole organization would also not scale. Semantic memory works through a
set's messages one after another for each category, with a call to a language model
for each, because each call needs the result of the one before. The model is given
only a message's text, without its author, so one set mixes what many people said
about themselves.

## Setting up a server

**The deployment's configuration lists the components, and what is listed is mounted.**
There is no separate switch that turns a memory on or off. v2 has one, so a memory can
be configured, hold data, and be off at the same time, and each place that deletes or
reads has to decide what that means.

- **A component that isn't listed has no routes,** so a request to it answers 404. No
  other component has to know whether it is there.
- **An add doesn't name components.** Every component that consumes events gets every
  event.
- **A memory that is added later** starts from the first event and catches up. Before it is
  given a project's first event, its storage for that project is created, as [for any
  other](#storage-and-deletion).
- **Removing a memory is unplugging it, for good.** An operator's command unregisters it,
  and deletes none of its data. If it is registered again, it is a new memory, with empty
  storage and every event to process.
- **Wiping what was unplugged is the operator's,** and not the server's: it is a large
  operation, and a database can drop a whole collection, schema, or file at once. Until
  then, it can hold data that has been deleted elsewhere, so it falls under the same
  deadline. The command says which storage it was. The operator wipes it once no server is
  configured with it any more.
- **A memory that is registered has to be configured, or the server doesn't start.** Its
  events, its deletions, and the purges of deleted projects would otherwise pile up. So a mistake in
  the file is noticed at once, and destroys nothing. A server also doesn't register a
  memory by itself, since one with an old configuration would bring back what was unplugged.
  A command does.

**Registering is the switch, and every running server has to know the memory while it is
on.** So a memory is added to the configuration of every server first, and then registered.
Until then it gets no events and holds nothing, and a search in it finds nothing. To remove
it, it is unregistered first, and then taken out of the configuration. No other flag is
needed for an update of many servers.

The server reports, for each memory, how far it is behind and how old its oldest unapplied
deletion is, and how old the oldest tombstone is that is due.

## Settings for a project

The first version has none. The deployment's configuration decides which memories
exist and how each works, and every project gets the same. Episodic memory's
segmenter and deriver in particular are not for a shared service to vary; an
application that needs another uses MemMachine as a library.

The reranker is the deployment's too. v2 lets each project choose one at creation and
never change it, so a project can be left naming one that is gone
([#2071](https://github.com/MemMachine/MemMachine/issues/2071)). It affects no stored
data, so it can become a project's setting, or a parameter of a search, without
changing any data or breaking a client.

If a component needs a setting for each project, the mount already says where it
goes:

- **Each component keeps its own settings** in its own storage for the project,
  and is the only one that reads them. v2 has one record that several components
  read, so a change for one touches all.
- **At creation,** `POST /projects` would take a section for each component,
  under the component's name. The server gives each component its section, and
  refuses a name that no component has. Everything is created in one step, so no
  project is left half configured.
- **Afterward,** the component's own routes would change the settings that can
  change. One that shapes stored data can't.

### Customers' own models, keys, and databases

None of this is in the first version, and nothing in this API prevents it. It depends on
what a customer brings:

- **A database or an embedder** needs a deployment of its own. A database is where the
  data lives. Vectors of two embedders can't be compared and can differ in length, so an
  embedder needs vector storage set up for it.
- **A key for a language model** can be used in a shared deployment, since it stores
  nothing. It would belong to a customer, and serve all of that customer's projects.
  Processing runs after the add has answered, so a key can't come with a request.
- **The address of a customer's own model** could be used against others. It needs
  protection from reaching the internal network and from receiving the deployment's
  keys, and limits, so that a slow one doesn't hold the workers that all share.

## Alternatives considered

- **Create a project in the background, with a `creating` state.** Every client would
  have to wait for new projects, for storage that isn't needed until a memory gets an
  event. It would also need a second way to set up a memory that is added later.
- **Never drop a tombstone,** and repeat its purge for good. It would also find a write
  that lands after any delay. In exchange, one row for each deletion would stay for ever,
  and the purge would work differently from today's.
- **Search every store for data without a source.** Every store would have to list all that
  it holds, and each round would read all of it.
- **Let each project choose its memories.** Every old project would have to be changed for a
  new memory, and one that is forgotten would miss it without a sign.
- **Set up a new memory for all projects with a command,** when it is deployed. Servers that
  still run the old configuration can create projects after the command has passed.
- **Call it a REST API.** The word has many meanings, and by [its author's
  own](https://roy.gbiv.com/untangled/2008/rest-apis-must-be-hypertext-driven) an API has
  to be driven by links, which this one isn't.
- **One search route, with the memory types as a parameter and a dictionary of
  results.** It saves a caller of two memories one request. In exchange, its
  parameters are the union of every memory's, its answer is as slow as the
  slowest memory, one memory's failure has to be fitted into another's success,
  and each new memory changes it. A caller that wants two memories can send two
  requests at once. A shared route could embed the query once for several memories.
  If that ever matters, the server can keep a short-lived cache of query embeddings,
  separate for each project so that nobody learns what others search for. A small
  saving in cost isn't worth an API that is harder to use.
- **Change v2 in place.** Nearly every path, method, body, and error changes, so
  every client breaks either way. A new version lets each one move when it is
  ready.
- **Let the ingot store list events by time, source, or property.** Each field would
  change its tables, and the store would have to know what an event is.
- **Call a project something else**
  ([#1812](https://github.com/MemMachine/MemMachine/issues/1812)). "Project" is a
  familiar word that fits a person's memory, a team's, and a piece of work's. It says
  little about what is inside, so the documentation has to. "Partition" would match the
  code, and "namespace" is used by
  [Supermemory](https://supermemory.ai/docs/concepts/container-tags) for the same thing,
  but both are too technical. "Memory bank" says what it is, but is two words and an odd
  image. "User" and "tenant" don't fit a group, or a customer with many projects.
- **Call it v1,** as #1690 does. An earlier v1 API was removed, and a v1 that is
  newer than v2 misleads.
- **Make the MCP server a client of this API,** in a program of its own. That
  gives it one project and no control plane, which the mount gives too. It adds a
  request to every call, another program to run and release, and a second place
  where parameters and errors are defined. It would be worth it if agents needed a
  local program, but they can reach the server over HTTP or through a bridge.
- **Put the caller's own id for a project in the path.** A caller then has no second id
  to look up or keep. But a project is often one user, so the id of that user would be in
  every URL, and an old URL could reach a new project under the same id.
- **Put the project in a header.** Access logs and gateways see paths, and a
  missing header needs a rule of its own.

## Order of work

Each step is a pull request or a short stack, and leaves the server working.

1. Agree on this document.
2. Remove `/config`, and the settings routes under `/memory`. This breaks v2
   clients that use them.
3. The event model (#1909), and the ingot store (#2025) with what is needed above.
4. The partition registry and the partition manager
   ([#2167](https://github.com/MemMachine/MemMachine/pull/2167)): registering a project in one
   step, creating storage when it is first needed, and a purge that ends only with every
   registered memory.
5. The mount: a component's registration, project resolution, errors, paging,
   and the project routes.
6. The event routes, with episodic memory as the first consumer
   ([#2041](https://github.com/MemMachine/MemMachine/pull/2041)).
7. Episodic memory's `search` and `expand`, and the MCP tools for them.
8. The Python and TypeScript clients, and the documentation.
9. Remove v2 and the MCP server at `/mcp`. This also removes semantic memory's other
   routes, unless somebody has taken them over by then.

From step 6 until step 9, both versions are served. They don't share data,
because the data model changes too much: a v2 project isn't visible as a v3
project, and a client moves by adding its events to a new one.
