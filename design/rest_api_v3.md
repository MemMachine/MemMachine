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
errors, and how the server composes them. It also covers the MCP server, which is
a client of this API. It says what it needs from the event model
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
  crosses from one to another, except semantic memory's organization-level sets.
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

This works like mounting file systems. The server owns the partition's path and
knows nothing of what is below a component's. A component sees only its own
part of the path, and is handed a partition that the server has already
resolved.

What follows:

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

The *control plane* decides what exists and how it behaves. The *data plane* puts
events in and gets them, and what is derived from them, out.

| Plane | Routes |
|---|---|
| Control | Partitions; semantic memory's set types, templates, sets, categories, and tags |
| Data | Events; episodic memory's `search` and `expand`; semantic memory's `search` and features |

An application needs the control plane when it sets a partition up, and the data
plane from then on. The client libraries keep them apart: the client manages
partitions, and gives out a *handle* on one partition, which has that
partition's data plane and no way to name another. Code that is given a handle
can't create, delete, or change to a partition.

This limits what code can do by mistake. It isn't access control: the server
authenticates no one, and a deployment that needs that puts a gateway in front of
it. With the partition in the path, a gateway can limit a credential to one
partition.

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
| `GET .../events` | List, in pages | 200 |
| `GET .../events/{event_id}` | Read one, with its processing status | 200 |
| `DELETE .../events/{event_id}` | Delete one | 204 |
| `POST .../events/delete` | Delete a batch, by id | 204 |

There is no update. A stored event is immutable, because every memory derives
data from it. To change one, delete it and add it again.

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

**Adding.** A batch is accepted or refused whole, on what it carries alone.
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
this today ([#2005](https://github.com/MemMachine/MemMachine/issues/2005)). A memory that combines many events into one
piece of data decides for itself what a deletion does to it, and offers its own
route to delete that data, as semantic memory does for features.

**Finding events.** A list is ordered by the events' own timestamps, then by id,
which is the order episodic memory's timeline uses. It takes `since`, `until`,
and `source_id`. To find an event by what it says, search episodic memory: each
hit has its event's id. The raw events have no text index of their own.

**Processing status.** Reading an event says how far each memory that consumes
events has got with it:

```json
{"processing": {"episodic-memory": "done", "semantic-memory": "retrying"}}
```

A status is `pending`, `retrying` after a failed attempt, or `done`. There is no
`failed`, since the ingot store retries until an attempt succeeds. An option
for an add to wait until processing is done can come later without changing
anything here.

#### What the event routes need from the ingot store

The ingot store fits this API. It accepts a batch whole on what the batch
carries, takes the caller's UUIDs, and knows which consumers still owe work on an
ingot. Its interface in #2025, at `ea9cba807`, serves consumers, and reads ingots
only by an id that the store makes. The event routes need four things more:

1. **Read an ingot by the caller's UUID.**
2. **List a partition's ingots in the order of event time, in pages, by time
   range and source.** The store doesn't interpret an ingot's content, so it has
   to be given the time and the source beside the content, and to index them.
3. **Say whether each consumer is done with an ingot,** and whether an attempt
   has failed.
4. **Accept an identical ingot again.** The store refuses any UUID that a live
   ingot holds.

The second changes the store's tables, so it should be settled before the store
is first released.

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
timeline ends.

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
  ([#1880](https://github.com/MemMachine/MemMachine/issues/1880)).

A search for exact strings, such as an error code or a file name, is a likely
addition: embeddings rank them poorly. It would be one more optional parameter.

### Semantic memory

Semantic memory keeps its concepts and its behavior. Its routes change to follow
the principles above. All are under `.../semantic-memory`.

| v2, under `/memories` | v3 |
|---|---|
| `search`, for semantic memory | `POST /search` |
| `list`, for semantic memory | `GET /features` |
| `semantic/feature` | `POST /features` |
| `semantic/feature/get` | `GET /features/{feature_id}` |
| `semantic/feature/update` | `PATCH /features/{feature_id}` |
| `semantic/delete` | `DELETE /features/{feature_id}`, and `POST /features/delete` for a batch |
| `semantic/set_type` | `POST /set-types` |
| `semantic/set_type/list` | `GET /set-types` |
| `semantic/set_type/delete` | `DELETE /set-types/{set_type_id}` |
| `semantic/category/template` | `POST /set-types/{set_type_id}/category-templates` |
| `semantic/category/template/list` | `GET /set-types/{set_type_id}/category-templates` |
| `semantic/set_id/get` | `POST /sets`, since it can register the set |
| `semantic/set_id/list` | `GET /sets` |
| `semantic/set/configure` | `PATCH /sets/{set_id}` |
| `semantic/category` | `POST /sets/{set_id}/categories` |
| `semantic/category/disable` | `PUT /sets/{set_id}/disabled-categories/{name}` |
| `semantic/category/get` | `GET /categories/{category_id}` |
| `semantic/category/delete` | `DELETE /categories/{category_id}` |
| `semantic/category/set_ids/get` | `GET /categories/{category_id}/sets` |
| `semantic/category/tag` | `POST /categories/{category_id}/tags` |
| `semantic/category/tag/delete` | `DELETE /tags/{tag_id}` |

Two behaviors have to change to follow the rules for every route:

- **An id that belongs to neither the partition nor its organization answers
  404.** In v2, 15 routes ignore the project, and these are among them. A stored
  set doesn't record its project
  ([#2004](https://github.com/MemMachine/MemMachine/issues/2004)), so semantic memory has to start recording it.
- **`limit` is the most that a search returns.** v2 applies it to each set
  ([#1979](https://github.com/MemMachine/MemMachine/issues/1979)).

No route deletes a set, in v2 or in this table (#2004). `DELETE /sets/{set_id}`
is the natural place for it, once semantic memory can do it.

Semantic memory shares organization-level sets between projects, so a partition
needs an organization for as long as it does. See [Open
questions](#open-questions).

## MCP

The MCP server is a client of this API. It is a small program over the Python
client library. Whoever configures the agent gives it a server's address and one
partition, and it holds a handle on that partition, not the client.

- **The model never sees a partition.** No tool takes one, and no answer or error
  asks for one. In v2 the model can pass any `org_id` and `proj_id`, which makes
  it an administrator instead of a user of memory
  ([#1278](https://github.com/MemMachine/MemMachine/issues/1278)).
- **It has no control plane.** The handle has none, so no tool can offer it, now
  or later.
- **It offers less than the data plane.** It only reads. The application adds
  events as they happen, and deletes them, rather than the model choosing what
  to remember or forget
  ([#1910](https://github.com/MemMachine/MemMachine/issues/1910)).
- **Without a partition it doesn't start.** v2 makes one up from the host's MAC
  address ([#1750](https://github.com/MemMachine/MemMachine/issues/1750)).

The tools for episodic memory:

| Tool | Takes | Answers with |
|---|---|---|
| `search` | `query` | Text: the hits, each with its time, author, and segment id |
| `expand` | `segment_id`, `direction` | Text: the timeline around the segment, with the ids to continue from |

- **A tool takes only what the model can judge.** A model can't know how much it
  will need to read, so sizes are set by whoever configures the server. It can
  judge, after reading, whether to go on. A time range is a likely addition to
  `search`.
- **The answer is text to read, not the route's JSON.** The client library makes
  the text, so an application without MCP can give a model the same.
- **Both tools are marked read-only,** and a failure is an MCP error, not a
  successful result that contains a status.
- **It keeps no state between requests,** so any number of copies can serve one
  agent.

**Where it runs.** Beside the agent, over stdio, it needs an address and nothing
else. Today `memmachine-mcp-stdio` runs a whole MemMachine in its own process,
which needs the server's configuration file and access to its databases. An agent
that can only reach remote MCP servers needs the same program served over HTTP,
with the partition in its URL. This is possible: a FastMCP application mounted
under a path with a parameter can read it (checked with fastmcp 4.0.3 and
Starlette 1.6.0).

Two costs come with being a client:

- Each call is one more request between two processes. Embedding the query takes
  far longer than that.
- The Python client blocks while it waits for an answer, so an MCP server that
  serves many agents needs an asynchronous one.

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
| `/projects/episode_count/get` | Nothing in the server needs it. Both clients and the CLI offer it, so if it has users, it can return as a field of the partition. |
| `agent_mode` | It wraps a search in an LLM's loop. The caller's own agent can do that with `search` and `expand`. |

## Room for choosing models

Removing `/config` must not prevent a hosted deployment from letting its
customers choose models, or supply their own keys. That is not part of v3. The
design leaves room for it, because it needs none of what `/config` did. Three
things are separate:

- **Which models exist** is the deployment's configuration.
- **Which model a partition uses** would be a field of the component's settings
  for that partition, naming one of those models. A language model can change at
  any time. An embedder is fixed once a partition has vectors: vectors of two
  models can't be compared, so a change means deriving them all again from the
  events.
- **Whose key pays** doesn't affect stored data. Processing runs after the add
  has answered, so a key can't come with a request. It has to be found again
  from the partition whenever a job runs.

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
- **Call it v1,** as #1690 does. An earlier v1 API was removed, and a v1 that is
  newer than v2 misleads.
- **Serve the MCP tools from inside the server,** mounted beside each memory's
  routes, as #1691 does. It saves a request. The tools would then hold the
  server's own objects, so only care would keep them from other partitions and
  from the control plane, and running MCP beside an agent would still take a
  whole server.
- **Put the partition in a header.** Access logs and gateways see paths, and a
  missing header needs a rule of its own.

## Order of work

Each step is a pull request or a short stack, and leaves the server working.

1. Agree on this document.
2. Remove `/config`, and the settings routes under `/memory`. This breaks v2
   clients that use them.
3. The event model (#1909), and the ingot store (#2025) with the four additions
   above.
4. The mount: a component's registration, partition resolution, errors, paging,
   and the partition routes.
5. The event routes, with episodic memory as the first consumer
   ([#2041](https://github.com/MemMachine/MemMachine/pull/2041)).
6. Episodic memory's `search` and `expand`.
7. The Python client for the routes so far, then the MCP server over it.
8. Semantic memory's routes.
9. The TypeScript client, the rest of the Python client, and the documentation.
10. Remove v2 and the MCP server at `/mcp`.

From step 5 until step 10, both versions are served. They don't share data: a v2
project isn't visible as a v3 partition, and a client moves by adding its events
to a new partition.

## Open questions

1. **What is a partition called in public?** (#1812) "Project" is familiar, and
   has been read as one conversation or one body of work. "Partition" says what
   it does, and is the word the code uses.
2. **Where does the organization go?** Only semantic memory uses it. The proposal
   is an optional `org_id` on a partition, set at creation and never changed. The
   alternative is a path level, `/orgs/{org_id}/partitions/{partition}`, which
   every caller would pay for.
3. **Is the conversation an event belongs to a field of the event?** (#1909,
   [#1715](https://github.com/MemMachine/MemMachine/pull/1715)) If it is, listing
   events, `search`, and `expand` each take it as a filter.
4. **Are search hits ordered by rank or by time?** Rank serves a caller choosing
   what to expand. Time serves a caller that gives the hits to a model as they
   are.
5. **Does semantic memory become an ingot consumer,** or keep its own queue? If it
   keeps its queue, an event's `processing` can't report on it.
6. **What form does `filter` take?** A JSON tree, as in #1579, or v2's string.
7. **Does the server also host the MCP server over HTTP,** in its own process, so
   that a deployment runs one program? The MCP server would still go through the
   client.
8. **Does semantic memory get an MCP tool?** If it does, it is a tool of its own.
