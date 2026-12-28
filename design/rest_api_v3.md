# REST API v3: raw events in, one mounted API for each memory

**Status: proposal.** Nothing here is implemented. [Open
questions](#open-questions) lists what is undecided.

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
  memory. If one memory fails, the whole search fails
  ([#2086](https://github.com/MemMachine/MemMachine/issues/2086)).
- **The API is defined apart from the memories it serves.** Whoever changes a
  shared route has to know every memory's parameters, and a memory's owner can't
  change its interface without changing everyone's.
- **`/memories/list` lists two unrelated things.** It returns raw episodes under
  `episodic_memory` and derived features under `semantic_memory`, paged by the
  same page number.
- **A route can ignore its own scope.** 15 of the 37 routes outside `/config`
  accept `org_id` and `project_id` and don't use them, so one project can delete
  another's features
  ([#1921](https://github.com/MemMachine/MemMachine/issues/1921)).
- **A read can write.** Searching episodic memory in a project that doesn't exist
  creates the project
  ([#1576](https://github.com/MemMachine/MemMachine/issues/1576)).
- **An add can half succeed, and a retry duplicates it.** An add writes to each
  store separately ([#1738](https://github.com/MemMachine/MemMachine/issues/1738)),
  under ids the caller can't choose
  ([#1919](https://github.com/MemMachine/MemMachine/issues/1919)).
- **Each route decides its own errors**
  ([#2135](https://github.com/MemMachine/MemMachine/issues/2135)).
- **Reads are `POST` requests** with the scope in the body, so proxies, access
  logs, and gateways can't tell a read from a write or one scope from another.

## Principles

1. **A path names a thing, and the method says what to do to it.** An operation
   that computes an answer, such as a search, is a `POST` to a named operation.
2. **The scope is in the path**, and one piece of code resolves it before any
   component's code runs.
3. **Each component owns everything under its path.** No route serves two
   components.
4. **Only an explicit request creates anything.**
5. **A request that is safe to send again says so**, and adding events is one.

## Words

- **Partition:** an isolated scope that holds many conversations. Nothing
  crosses from one to another.
  It is what v2 calls a project and what the server's code calls a session. The
  word is a placeholder, taken from the [partition registry](partition_registry.md):
  [#1812](https://github.com/MemMachine/MemMachine/issues/1812) decides the
  public one. The code must not call it a session, which everywhere else means
  one conversation.
- **Event:** one thing that happened, as the caller recorded it. It replaces the
  episode.
- **Component:** a part of the server that is mounted under a partition. The
  event store and each memory are components.

## Components are mounted

A component is defined in one place and registered once, under one name:

| It supplies | What the server does with it |
|---|---|
| Routes | Mounts them at `/partitions/{partition}/{component}` |
| Storage for each partition | Creates and purges it with the partition, through the partition registry |
| An ingot consumer, if it derives data from events | Registers it with the ingot store, and runs its jobs |
| MCP tools, if it has any | Serves them at `/partitions/{partition}/{component}/mcp` |

This works like mounting file systems. The server owns the partition's path and
knows nothing of what is below a component's. A component sees only its own
part of the path, and is handed a partition that the server has already
resolved.

What follows:

- **Whoever owns a memory owns its API:** its routes, parameters, answers, and
  their compatibility.
- **Adding a memory changes no existing route,** and neither does removing one.
  A memory that a deployment doesn't enable isn't mounted, so its paths answer
  404.
- **A component can't be reached without a scope.** Its code runs only once the
  server has found the partition, and it is given that partition, not the text
  of the path.
- **Components don't call each other's routes** or import each other's API
  models. They share the partition, the error type, and the paging form, and
  nothing else.

A memory that a deployment turns off is therefore not served by any route, which
v2's `semantic_memory.enabled` doesn't ensure
([#1600](https://github.com/MemMachine/MemMachine/issues/1600)).

The event store is a component that has no consumer: it is the source that the
consumers read.

A component's name is permanent. The ingot store keeps a consumer's progress
under its name, and a consumer registered under another name starts from the
first event. A path can therefore be renamed only if the consumer's name stays.
Turning a memory off has the same weight: the store keeps work for a registered
consumer until it is done, and an unregistered one that returns starts over.

## Two planes

The *control plane* decides which partitions exist: `/partitions`, and
`/partitions/{partition}` itself. The *data plane* is everything below a partition:
its events, and what is derived from them.

An application needs the control plane when it sets a partition up, and the data
plane from then on. The client libraries keep them apart: the client manages
partitions, and gives out a *handle* on one partition, which has that partition's
data plane and no way to name another.

This limits what code can do by mistake. It isn't access control: the server
authenticates no one, and a deployment that needs that puts a gateway in front of
it. The planes and the partition are both in the path, so a gateway can limit a
credential to one partition's data plane by a prefix.

## Routes

All paths are under `/api/v3`.

Three rules hold for every route:

- **An unknown field is refused** with 422. v2 ignores one, so a misspelled id
  silently selects another project
  ([#2069](https://github.com/MemMachine/MemMachine/issues/2069)).
- **There is no default partition.**
- **A partition in the path that doesn't exist answers 404. Deleting something
  else that doesn't exist answers 204,** so a deletion can be repeated after a
  lost answer.

### Partitions

| Method and path | Effect | Success |
|---|---|---|
| `POST /partitions` | Create, with a `name` and an optional `description` | 201 |
| `GET /partitions` | List by name, in pages, with an optional `prefix` | 200 |
| `GET /partitions/{partition}` | Read | 200 |
| `PATCH /partitions/{partition}` | Change the `description` | 200 |
| `DELETE /partitions/{partition}` | Delete it with everything in it | 204 |

Creating a name that is taken answers 409. After a deletion answers, no request
can reach the partition's data, and its purge continues in the background. A
partition created again under the name is a new one.

A name can't contain `/`. The server registers a v2 project under
`org_id/project_id`, so no v3 name can be a v2 project's.

### Events

| Method and path | Effect | Success |
|---|---|---|
| `POST .../events` | Add a batch | 201 |
| `GET .../events` | List in the order of acceptance, in pages | 200 |
| `GET .../events/{event_id}` | Read one, with its processing status | 200 |
| `DELETE .../events/{event_id}` | Delete one | 204 |
| `POST .../events/delete` | Delete a batch, by id | 204 |

There is no update. Deleting an event and adding it again does the same, and keeps
the logic simple for the store and for every memory, which then only ever see an
event appear or disappear. An update can be added if it turns out to be necessary.

An event's fields are the event model's (#1909). As an example:

```json
{
  "events": [
    {
      "id": "0193f0a2-7c1e-7d44-9a53-0d6f3a1f5b11",
      "timestamp": "2026-12-28T14:35:27-08:00",
      "source_id": "u_8f3a",
      "context": {"author": {"name": "Caroline"}},
      "blocks": [{"kind": "text", "text": "I joined a support group."}],
      "properties": {"channel": "mobile"}
    }
  ]
}
```

Property values keep their types: strings, numbers, and booleans
([#2068](https://github.com/MemMachine/MemMachine/issues/2068)). Their keys follow the [property key rule](property_keys.md).

**Adding.** A batch is accepted or refused whole, on what it carries alone. The
event model's rules are strict enough for every memory, so an event that one of
them could not hold is refused here, and not later by that memory.
Once the request answers, the events are stored, and every memory will process
them, whatever fails later. An event may be readable before a memory's search
finds it.

**Adding again.** Every event has an `id`, a UUID that the caller chooses, so a
caller can repeat a request whose answer it lost. An event that is already
stored with the same content is accepted again and stored once. An id that is
stored with other content refuses the batch with 409 and names the id. The id is
required: if the server made one when it is missing, a caller could store
duplicates on a retry and not notice. The client libraries make ids for callers
that have none.

**Deleting.** When a deletion answers, no read returns the event. Each memory
then removes what it derived from the event alone. Semantic memory doesn't do
this today ([#2005](https://github.com/MemMachine/MemMachine/issues/2005)).
A memory that combines many events into one piece of data decides for itself
what a deletion does to it, and offers its own route to delete that data, as
semantic memory does for features.

**Finding events.** There are three ways, and only the first is the event store's:

- **By id, or by paging through all of them** in the order in which they were
  accepted. An event is there as soon as its add answers, and new events appear
  only at the end, so a caller can page to the end and later continue from there.
- **By what they say:** search a memory. Each of episodic memory's hits has its
  event's id.
- **By time, source, or property:** an *event index*, which would be one more
  component. It would consume events as a memory does, keep only the fields to
  look up, and define its own routes. It isn't part of the first version. A
  consumer that is registered later starts from the first event, so nothing is
  lost by adding it later.

**Processing status.** Reading an event says how far each memory that consumes
events has got with it:

```json
{"processing": {"episodic-memory": "done", "semantic-memory": "retrying"}}
```

A status is `pending`, `retrying` after a failed attempt, or `done`. There is no
`failed`, since the ingot store retries until an attempt succeeds. An option
for an add to wait until processing is done can come later without changing
anything here.

#### What this asks of the ingot store

The ingot store keeps an ingot's content without interpreting it, and hands each
ingot to its consumers. This design keeps it that way: whatever needs to look
inside an event is a consumer. The store then has to offer little to the API, and
a new way to read events never changes its tables.

**Needed for the first version.** The interface in #2025, at `ea9cba807`, reads
ingots only by an id that the store makes. The event routes also need to:

1. **Read ingots by the caller's UUIDs,** as soon as the add has returned.
2. **Page through a partition's live ingots in the order of acceptance.** The
   store already numbers them in that order.
3. **Ask, for given ingots, how far each consumer is:** done, not done, or failed
   at least once. The store already records this for its own use.

**Met outside the store, or possible later.** Each row says whether it would
change what the store keeps, since that is what is hard to add afterward:

| Requirement | How it would be met | Changes the store's tables? |
|---|---|---|
| Find or count events by time, source, or property | The event index | No |
| Delete all events of a source, or older than a date | The event index finds the ids, and the store deletes them | No |
| Wait until an event has been processed | Ask for the status until it is done | No |
| Add an identical event again and succeed | The event routes compare the refused events with the stored ones, and send the rest | No |
| Derive one partition again, for a new embedder | One consumer starts one partition over | No, but the store needs an operation for it |
| Encrypt what an event says | The content is encrypted, and the properties are not, so a name never goes in a property | No |
| Images, audio, and files | An event refers to them, or the limit on an ingot's size grows | No, if events refer to them |
| Refuse an add while a partition has too much waiting | A new error, which says to try again | No |

One thing can't be added later: the order of acceptance has to be stored from the
first release, since it can't be recovered. #2025 stores it.

### Episodic memory

| Method and path | Effect | Success |
|---|---|---|
| `POST .../episodic-memory/search` | Find segments by a query | 200 |
| `POST .../episodic-memory/expand` | Read the timeline around a segment | 200 |

Both are read-only. Episodic memory has no other routes: its content comes from
events, and is deleted by deleting them.

**Search** takes a `query` string, a `limit`, and optional filters: `since`,
`until`, `source_ids`, `block_kinds`, and a `filter` on properties. A hit is a
segment: its id, its event's id, and the event's timestamp, source, context,
matching block, and properties.

**Expand** takes a `segment_id`, a `direction` (`around`, `earlier`, or
`later`), a `limit`, and the same filters. It returns segments in timeline
order, and the ids to continue from in each direction. An id is absent where the
timeline ends. An expansion stays within the conversation of its segment.

Choices, each from use of a coding agent's memory built on event memory:

- **Search and expand are separate.** A search finds the moment, and an
  expansion reads what surrounds it. How much to read isn't known before
  reading, so `search` has no `expand_context`.
- **Expansion reaches what search can't.** Tool calls and results are kept on
  the timeline and aren't embedded, so the way to them is from a message nearby.
- **Filters are named parameters** where the server knows the field. A caller
  then can't write an expression that parses and matches nothing.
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

Semantic memory has no owner at present, and nothing else in this design depends on
it, so version 3 can ship without it. This is the least that serves it, under
`.../semantic-memory`:

| Method and path | Effect | Success |
|---|---|---|
| `POST /search` | Find features by a query | 200 |
| `GET /features` | List features, in pages | 200 |
| `DELETE /features/{feature_id}` | Delete one | 204 |

It works with the categories of the deployment's configuration. v2's other routes,
for set types, sets, categories, templates, tags, and writing features by hand, have
no counterpart until somebody owns them. Whoever does can add them under the same
path.

Semantic memory itself stays as it is. The component around it does four things:

1. **It passes the partition's UUID as both the organization and the project.**
   Semantic memory puts both into its sets' ids as text, which is ambiguous for
   names ([#1716](https://github.com/MemMachine/MemMachine/issues/1716)) and
   not for UUIDs. It does not have to record anything new.
2. **It treats another partition's feature as one that doesn't exist.** A feature
   has its set's id, and the id shows the partition by its prefix.
3. **It hands events to semantic memory as the episodes it expects,** and reads
   their content back from the ingot store. An event's `processing` is then `done`
   once semantic memory has queued it, not once it has extracted features.
4. **It deletes a partition's sets by the same prefix,** which v2 can't do reliably
   ([#1732](https://github.com/MemMachine/MemMachine/issues/1732)).

One thing is lost: sets at the level of an organization, such as a user's profile,
are no longer shared between projects (see [No organizations](#no-organizations)).

## MCP

Each memory defines its own MCP tools, and the server serves them under the memory's
path. Whoever configures the agent gives it that URL, which names one partition.

- **The model never sees a partition.** No tool takes one, and no answer asks for
  one. In v2 the model can pass any `org_id` and `proj_id`, which makes it an
  administrator instead of a user of memory
  ([#1278](https://github.com/MemMachine/MemMachine/issues/1278)).
- **It has no control plane.** A tool belongs to a component, and a component is
  given one partition, already resolved. The same rule holds for its routes.
- **A tool and a route call the same function,** so what they do can't diverge. The
  tool only takes less, and turns the answer into text.
- **It offers less than the data plane.** It only reads. The application adds
  events as they happen, and deletes them, rather than the model choosing what
  to remember or forget
  ([#1910](https://github.com/MemMachine/MemMachine/issues/1910)).
- **There is no default partition.** v2 makes one up from the host's MAC address
  ([#1750](https://github.com/MemMachine/MemMachine/issues/1750)). Here a URL without
  a partition doesn't exist.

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

Semantic memory gets a tool when it has an owner and its results are good enough to
put in front of a model. It is then a tool of its own, under its own path.

## Clients

- **Python has an asynchronous client and a synchronous one,** with the same
  methods. Today's Python client is only synchronous, so an asynchronous
  application has to run it in threads. The synchronous client is generated from
  the asynchronous one, or shares all but its transport, so the two can't drift
  apart.
- **TypeScript has one client,** which is asynchronous already.
- **Both give out handles on a partition** (see [Two planes](#two-planes)), and
  both can format a memory's answer as text for a model.
- **Each memory's part of a client belongs to that memory's owner,** as its routes
  do.

## Errors

One handler turns every error into one form, including malformed requests and
uncaught exceptions:

```json
{"error": {"code": "event_conflict", "message": "..."}}
```

A client matches on `code`. The codes are a closed set in the OpenAPI document.

| Status | Meaning for the client | Example codes |
|---|---|---|
| 404 | The thing in the path doesn't exist | `partition_not_found`, `event_not_found` |
| 409 | The request conflicts with what is stored | `partition_exists`, `event_conflict` |
| 413 | Split the request | `request_too_large` |
| 422 | Correct the request | `invalid_request` |
| 503 | Try again later | `store_unavailable`, `provider_unavailable` |
| 500 | A server fault | `internal` |

No answer carries a traceback or an exception's text. #2135 asks the same
question of v2. The components raise typed errors and choose no statuses.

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
| `/projects/episode_count/get` | Nothing in the server needs it. Both clients and the CLI offer it, so if it has users, it can return as a field of the partition. |
| `agent_mode` | It wraps a search in an LLM's loop. The caller's own agent can do that with `search` and `expand`. |

### No organizations

In v2, an organization is a string that comes before a project's id. It can't be
created, read, configured, or deleted, and has no permissions. It does two things:

- **It is part of the project's name,** and lists projects by it. A prefix of the
  partition's name does the same.
- **It lets semantic memory share sets between the organization's projects.** By
  default these sets have no categories, so nothing is extracted into them.

The sharing also doesn't suit a large organization. Semantic memory works through a
set's messages one after another for each category, with a call to a language model
for each, because each call needs the result of the one before. A set for a whole
organization therefore processes all of its messages in a single line. The model is
given only a message's text, without its author, so one set mixes what many people
said about themselves. For a single user, an organization is one more id to fill in.

If a level above partitions is needed later, for permissions, billing, or deleting
many partitions at once, it should be a thing of its own with those operations, and
not a part of a name.

## Settings for a partition

The first version has none. The deployment's configuration decides which memories
exist and how each works, and every partition gets the same. Episodic memory's
segmenter and deriver in particular are not for a shared service to vary; an
application that needs another uses MemMachine as a library.

If a component needs a setting for each partition, the mount already says where it
goes:

- **Each component keeps its own settings** in its own storage for the partition,
  and is the only one that reads them. v2 has one record that several components
  read, so a change for one touches all.
- **At creation,** `POST /partitions` would take a section for each component,
  under the component's name. The server gives each component its section, and
  refuses a name that no component has. Everything is created in one step, so no
  partition is left half configured.
- **Afterward,** the component's own routes would change the settings that can
  change. One that shapes stored data can't.

### Choosing models, and bringing keys

A hosted deployment may want its customers to choose models, or to supply their own
keys. That isn't part of the first version, and removing `/config` doesn't prevent
it. Three things are separate:

- **Which models exist** is the deployment's configuration.
- **Which model a partition uses** is a setting of the component that uses it, and
  names one of those models. A language model can change at any time. An embedder
  is fixed at creation: vectors of two models can't be compared, so a change means
  deriving them all again from the events.
- **Whose key pays** doesn't affect stored data. Processing runs after the add has
  answered, so a key can't come with a request. It has to be found from the
  partition whenever a job runs.

## Alternatives considered

- **One search route, with the memory types as a parameter and a dictionary of
  results.** It saves a caller of two memories one request. In exchange, its
  parameters are the union of every memory's, its answer is as slow as the
  slowest memory, one memory's failure has to be fitted into another's success,
  and each new memory changes it. A caller that wants two memories can send two
  requests at once.
- **Change v2 in place.** Nearly every path, method, body, and error changes, so
  every client breaks either way. A new version lets each one move when it is
  ready.
- **Let the ingot store list events by time and source.** It would have to be given
  those fields beside the content, keep them in its tables, and index them, and
  every further field would change its tables again.
- **Call it v1,** as #1690 does. An earlier v1 API was removed, and a v1 that is
  newer than v2 misleads.
- **Make the MCP server a client of the REST API,** in a program of its own. That
  gives it one partition and no control plane, which the mount gives too. It adds a
  request to every call, another program to run and release, and a second place
  where parameters and errors are defined. It would be worth it if agents needed a
  local program, but they can reach the server over HTTP or through a bridge.
- **Put the partition in a header.** Access logs and gateways see paths, and a
  missing header needs a rule of its own.

## Order of work

Each step is a pull request or a short stack, and leaves the server working.

1. Agree on this document.
2. Remove `/config`, and the settings routes under `/memory`. This breaks v2
   clients that use them.
3. The event model (#1909), and the ingot store (#2025) with the three reads above.
4. The mount: a component's registration, partition resolution, errors, paging,
   and the partition routes.
5. The event routes, with episodic memory as the first consumer
   ([#2041](https://github.com/MemMachine/MemMachine/pull/2041)).
6. Episodic memory's `search` and `expand`, and the MCP tools for them.
7. The Python and TypeScript clients, and the documentation.
8. Semantic memory's three routes, if they are wanted.
9. Remove v2 and the MCP server at `/mcp`. This also removes semantic memory's other
   routes, unless somebody has taken them over by then.

From step 5 until step 9, both versions are served. They don't share data,
because the data model changes too much: a v2 project isn't visible as a v3
partition, and a client moves by adding its events to a new partition.

## Open questions

1. **What is a partition called in public?** (#1812) "Project" is what callers know
   from v2. "Partition" is the word the code uses, where it also names the parts
   that a memory divides its own storage into. The confusion on record comes from
   "session", and from the lack of any definition, so either word needs one.
2. **Where does an event name its conversation?** (#1909,
   [#1715](https://github.com/MemMachine/MemMachine/pull/1715)) Expansion needs it.
   A field has one name for everybody. With a property, each caller picks its own
   name, unless the API takes the conversation and stores it, as #1690 does.
3. **Are search hits ordered by rank or by time?** Rank serves a caller choosing
   what to expand. Time serves a caller that gives the hits to a model as they
   are.
4. **What form does `filter` take?** A JSON tree, as in #1579, or v2's string.
5. **Is the reranker the deployment's, or a partition's?** v2 lets each project
   choose one at creation and never change it
   ([#2071](https://github.com/MemMachine/MemMachine/issues/2071)). It affects no
   stored data, so it can start as the deployment's and become a setting later.
