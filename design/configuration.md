# Configuration: read once, checked once, never written back

**Status: proposal.** Nothing here is implemented. [Open
questions](#open-questions) lists what is undecided.

The configuration file belongs to the person who runs the server. The server
reads it once when it starts, checks all of it, and never changes it. This
document says how the open configuration issues follow from that one rule, and
recommends [removing the runtime configuration
API](#the-runtime-configuration-api).

## Scope

This design covers the configuration of the v2 server: how the file is loaded
and checked, the `/api/v2/config` routes, the setup wizard
(`memmachine-configure`), `memmachine-compose.sh`, and `sample_configs/`.

- **The deferred redesign ([#1579])** also reads settings once at startup. It
  keeps secrets in environment variables only. This design still accepts a secret
  in the file.
- **The REST API v3 proposal ([#2153])** also has no route that changes the
  deployment's settings. It has no switch that turns a memory off either. v2 has
  one, and this design keeps it until v3.

Not covered:

- Building every configured resource at startup ([#2124]). Four of the issues that
  [#1975] tracks belong there: [#1600], [#1709], [#1836], and [#1878].
- Changing the settings that a project already has ([#2071]).

## Problem

References are to `main` at `520308d0`.

One `Configuration` object is three things at once: what the user wrote, what the
server worked out from it, and what gets written to disk ([#2123]). Most of the
issues below come from that.

**The file is written back wrong.** The configuration API and the wizard save the
object after the server has filled it in.

- A change reaches one process, and the next save by another process undoes it
  ([#1752]).
- `$OPENAI_API_KEY` in the file becomes the real key ([#1889]).
- An explicit `null` or `[]` is dropped, so the default returns ([#2048]).
- A route can point the server at another database. The memories stay in the old
  one, where the server no longer looks ([#1973]).

**The file is read too loosely.** Each of these loads today without an error:

| In the file | What happens | Issue |
|---|---|---|
| An embedder named `Emb`, used as `Emb` | It is stored as `emb`, so the reference finds nothing | [#2047] |
| Embedders `Emb` and `emb`, or one id twice | The last one replaces the other | [#2047] |
| `rerankr:` instead of `reranker:` | The setting is ignored | [#2051] |
| A reranker id that nothing declares | `prepare` succeeds, the server starts, and the first session fails | [#1873] |
| Event memory without `partition_registry` | The server logs a warning when it starts, and then refuses every session | [#2008] |
| Semantic memory turned off, with vector storage named but no `vector_dimensions` or `embedding_model` | `prepare` fails, and so does deleting a project | [#2008] |
| `k: -5` for the RRF reranker | The component refuses it when it is built | [#1723] |

**The file is read more than once.** The main process reads it, and then each worker
reads it again. Uvicorn replaces a worker that dies, and the new one reads the file
as it is by then. With two workers and an edited file, one server gave two different
answers. With a mistake in the edit, replacing one worker stopped the whole server.

**The file is generated in several ways.** The wizard builds it from the
configuration classes. `memmachine-compose.sh` edits a sample with `sed` and
`awk`, so a key that contains `&` is written wrong ([#1997]). The samples are
written by hand and drift: the NebulaGraph sample loads with semantic memory off
([#2046]).

## Principles

1. **The user owns the file.** The server reads it and never writes it.
2. **One step turns the file into a checked configuration, once for each start.**
   Every worker uses the result, `memmachine-server prepare` uses the same step, and
   nothing changes the result afterward.
3. **A mistake stops startup, not a request.** Every mistake is reported at once,
   with its place in the file. The report names ids. It never prints another value,
   which can be a secret.
4. **What the user wrote is used as written:** ids, provider fields, `null`, and
   `[]`.
5. **Each default and its limits have one owner:** the configuration model.
6. **One generator writes the files** that the wizard, Compose, and the samples give
   to a user.
7. **An upgrade says what to change.** A file that worked in the last release gets a
   message that names the setting and the fix.

## The runtime configuration API

`/api/v2/config` has 18 routes: 9 change the configuration, 6 read it, and 3 retry
a resource that failed to build. They are mounted only if the operator turns them
on, with `MEMMACHINE_CONFIG_API` or `--with-config-api`.

**Recommendation: remove it, all of it, in the next breaking release.** Remove the 9
changing routes first, since they cause the four issues above, and then the other 9.

- **The changing routes can't be repaired in place.** To be correct with more than
  one process they need a shared store, a way to tell every process, the checks
  that loading does, a rebuild of whatever used the old value, and a place for
  secrets that isn't the file. That is a new feature, not a fix.
- **The retry routes have nothing to retry.** Nothing at startup records a failed
  build, and a provider that failed is tried again by the next request that needs
  it.
- **The read routes say little.** Every database is reported as `ready` without a
  check, and vector stores aren't listed.

**What is lost** is changing these without a restart:

- the language models and embedders;
- which memories are on;
- the default models, reranker, and stores of long-term and semantic memory;
- when semantic memory processes new messages.

### What replaces each use

| Use | After |
|---|---|
| Change a setting | Stop the servers, edit the file, run `memmachine-server prepare` if the change names a store or an embedder that no earlier run covered, and start them |
| Add or remove a model | The same |
| Ask whether the stores work | `/api/v2/ready` |
| Retry a failed provider | Nothing to do: the next request tries again |
| See the configuration in use | One startup log line for each memory, which names the resources it uses |
| Different settings for each customer | Not the deployment's configuration. See "Settings for a partition" in [#2153] |

The servers are stopped because `design/storage_preparation.md` requires it. Two
changes stay unsafe, as they are today, because the data stays where it was: another
store under the same setting, and another model under an embedder's name.

`Config` in the Python client and `config resources` in its command line go with the
routes. The TypeScript client doesn't use them. A start command that has
`--with-config-api` must not fail, so v0.6.0 still accepts the flag and the variable,
ignores them, and logs that the API was removed.

### If a runtime API is needed later

These are the formats considered:

| Format | For | Against |
|---|---|---|
| Keep today's routes and fix them | No client breaks | All that is listed above, and two owners of one file |
| **Add and remove models in memory only,** for a single process, and never save them. [#1752] allows an API that is documented as single-process | The smallest change. It avoids [#1889], [#1973], and [#2048] | A model added this way is gone after a restart. A semantic memory set that was given the model keeps its name, and then fails |
| **Reload the file** on a signal or a request. Prometheus [does this][prometheus] and keeps the old configuration if the new one is malformed | The file stays the only source | Each process has to be told. Whatever is built from a setting must be replaceable while requests use it |
| **Models in the database**, with routes to manage them. LiteLLM [does this][litellm], encrypts the credentials, and doesn't let its UI edit the models that the file declares | Every process sees the change, and the file is never written | A table, an encryption key to manage, and rules for a model in use |
| **Read-only routes.** Kong's Admin API is [effectively read-only][kong] when its configuration comes from a file | Cheap, and safe with many processes | Today's answers aren't worth keeping, and `/ready` covers the stores |

If a user needs it, the format to build is **models in the database**: language
models, embedders, and rerankers only. Stores stay in the file, and an embedder's
model never changes under its name, because either change would cut the server off
from stored data. It would be a new feature with its own design, and nothing here
gets in its way.

## Loading and checking

Startup does four things, in order. Any problem found on the way is added to one
report, and the server stops at the end if there is an error in it.

1. **Read** the file.
2. **Resolve** `$NAME` references and the environment's overrides.
3. **Check** the whole configuration against the rules below.
4. **Freeze** it. What the server works out is kept in a separate object: absolute
   SQLite paths, borrowed ids, and a memory that is off because its key is empty.
   `/ready`, session creation, and `prepare` read that object.

A report would look like this:

```text
The configuration /app/configuration.yml has 2 errors and 1 warning:
  error    episodic_memory.long_term_memory.rerankr: unknown setting. Did you mean "reranker"?
  error    episodic_memory.long_term_memory.reranker: "rr" is not declared under resources.rerankers, but "RR" is. Rename the declaration to "rr", because existing projects have saved that name.
  warning  episodic_memory.short_term_memory: removed in v0.6.0 and ignored. Delete it.
```

Today's parser stops at the first resource that has a mistake, so one report for the
whole file is new work.

### One load for each start

The main process reads the file once and gives every worker what it read. A worker
that is replaced later uses that same copy, so an edit takes effect at the next start
and not before. The copy can hold secrets, so it isn't written where another user can
read it.

### Rules

| Rule | Today | Issue |
|---|---|---|
| Only the names of settings match regardless of case. Ids, and the keys of the maps that are passed on to a provider, keep theirs | Every key at every depth is lowercased | [#2047] |
| An id or a setting that is written twice is an error | The last one wins | [#2047] |
| An id is text. `1` and `on` need quotes, and the message says so | The loader fails without saying where | |
| A name that was never a setting is an error | It is ignored | [#2051] |
| A setting that was removed or renamed is [a warning](#removed-and-renamed-settings) | It is ignored | [#2051] |
| An id names a declared resource [of a kind that fits](#which-resource-a-setting-accepts) | `prepare` stops at the first undeclared store or embedder. An undeclared reranker waits for a session | [#1873] |
| A section that is on is complete | An incomplete one is turned off with a warning, or fails when it is used | [#2008] |
| A section that is off but names storage has what deleting needs. For semantic memory's vector storage that is `vector_dimensions` or `embedding_model` | `prepare` and deleting a project fail | [#2008] |

An incomplete section is an error on purpose. [#1873] suggested turning it off with a
log line, which is what hides the mistake today.

### Removed and renamed settings

**Without this rule, nearly every existing file would stop working.** The main
samples, the Helm chart, the install guide, and the wizard all write
`episodic_memory.short_term_memory`, which [#2125] removes.

One list names the settings that were removed or renamed, the release that did it, and
what to do. A setting on the list is a warning and is ignored, as [#2125] and [#2133]
promise for theirs. The first entries are:

- what [#2125] and [#2133] remove;
- two names that our own guides still use: `prompt.session`, which v0.3.0 replaced,
  and `username` for Neo4j, which was always `user`.

An entry can go in the next breaking release. The list only explains. It doesn't
convert old values to new ones.

### Which resource a setting accepts

These are all the settings that name a resource, after [#2125] and [#2133]:

| Setting | Accepts |
|---|---|
| `session_manager.database`, `episode_store.database` | `postgres`, `sqlite` |
| `long_term_memory`: `segment_store`, `partition_registry` | `postgres`, `sqlite` |
| `long_term_memory.vector_store` | `qdrant`, `milvus`, `sqlite_vector_store`, `sqlite_vec_vector_store` |
| `semantic_memory`: `config_database`, `feature_store` | `postgres`, `sqlite` |
| `semantic_memory.vector_collection` | The same as `vector_store` |
| `semantic_memory.database` | `postgres` or `neo4j`, as `storage_backend` says. `auto` accepts both |
| `long_term_memory.embedder`, `semantic_memory.embedding_model`, a reranker's `embedder_id` | Any embedder |
| `long_term_memory.reranker`, `retrieval_agent.reranker`, a reranker's `reranker_ids` | Any reranker. One that leads back to itself is an error |
| `semantic_memory.llm_model`, `retrieval_agent`: `llm_model`, `answer_llm_model`, `judge_llm_model` | Any language model |

**An id that is left out is never invented.** `gpt-4.1` and `default_store` are filled
in today, and nothing declares them ([#1873]). [#2125] and [#2133] remove both.

**It can be borrowed, as today.** `retrieval_agent` uses semantic memory's language
model and long-term memory's reranker when it names none. Both are declared, the
configuration reference documents it, and the Helm chart relies on it. An id that
`retrieval_agent` does name has to be declared. Today it only gets a warning.

### Ids that the database holds

Some ids aren't only in the file. Each project saves its reranker's id when it is
created, and a semantic memory set can save an embedder's and a language model's. The
checks at startup can't see them, which has two consequences:

- **Saved ids are in lowercase,** because the loader lowercased every declaration. If
  `RR` is declared and used as `rr`, the fix is to rename the declaration to `rr`.
  Changing the reference to `RR` instead makes every existing project that saved `rr`
  fail to open.
- **A new default doesn't reach existing projects,** and removing a reranker breaks
  the projects that saved it. Both are true today ([#2071]).

### The environment

**References.** Every text setting in a resource's `config` can use `$NAME` or
`${NAME}`, except the maps and templates that are passed on to a provider. Today 21
settings can, each added by hand: Milvus's `uri` can, and PostgreSQL's `host` and
`user` can't.

| Value | Result |
|---|---|
| `$NAME`, and the variable isn't set | An error that names the variable. Today the text `$NAME` is sent as the key |
| `$NAME` inside longer text, and the variable isn't set | Kept as written, with a warning, since a password can contain a `$` |
| A password that contains a `$` and the name of a variable that is set | Put the password in a variable of its own. A variable's value isn't searched for references |
| Empty text, or a variable that is set but empty | The same as `null`, wherever `null` is allowed. Elsewhere it is checked like any other text. For an OpenAI key, see [question 2](#open-questions) |

**Overrides.** `HOST`, `PORT`, `LOG_LEVEL`, `LOG_FORMAT`, and `LOG_PATH` override the
file, and are checked like values in it. They apply whether or not the file has the
section. Today `HOST` and `PORT` from `.env` are ignored if it has no `server`
section.

**AWS credentials** come together, for embedders, language models, and rerankers: all
from the resource's `config`, or all from the environment. Today a key from the file
is combined with a session token from the shell.

### Defaults and limits

**The configuration model owns each default and its limits, and the component's
`Params` requires the value** ([#1723]). The configuration model is the better owner
for four reasons:

- **It already has most of them.** After [#2133], 22 provider defaults have no field
  in any `Params`, and `Params` already requires 6 others, such as model names.
- **Limits are checked at startup.** `Params` can't be built then. RRF's needs live
  rerankers, so a limit that only it knows is found by a request.
- **`null` stays a choice.** For PostgreSQL's `command_timeout` and `connect_timeout`,
  `null` means no limit, and leaving them out means 60 and 10 seconds.
- **[#1868] needs it.** A default install without a file takes its defaults from the
  configuration model.

A default applies only when the setting isn't in the file. The cost is that code which
builds a component directly, such as a test, has to give every value.

25 number settings have no limits, so a negative one loads. They get limits here,
except where a negative number has a meaning, such as `pool_recycle: -1`.

## One table of providers

Each of the four resource sections (databases, embedders, language models, and
rerankers) keeps a separate dictionary for each provider, with a parser of its own.
Every consumer then repeats the choice between providers, and the copies drift
([#2123]).

One table maps a provider's name to its settings model and to the function that builds
it. One parser reads all four sections, and adding a provider adds one row. It is the
"kind table" of [#1579], and changes nothing that a user sees.

## Writing a configuration

**The wizard writes what the user typed**, as a plain mapping and not by dumping the
configuration classes. `$NAME` stays `$NAME`, nothing is taken from the shell, and
settings that weren't asked about are left out. It asks again when an answer would
give a file that the server can't load, and loads the result before it writes the
file.

**The generator is split from the prompts.** One function turns answers into a
configuration. The wizard asks its questions and calls it.
`memmachine-compose.sh` asks its own and calls the same function inside the server's
image, so the host needs no Python and no value passes through `sed` ([#1997]):

- The answers go in through standard input, because a command's arguments are visible
  to other users. The file comes out through standard output, so it belongs to the
  user and not to the container.
- Keys are written to `.env` only, and the configuration names them, as in
  `$OPENAI_API_KEY`. Compose has to pass the AWS ones to the container, which it
  doesn't do today. The script writes `.env` with `sed` too, so that edit is replaced
  as well. A test checks that `&`, `$`, and quotes arrive as typed.
- An older image has no generator. The script then stops and names the first release
  that has it.

**Samples are generated, not written.** There is one for each install path that copies
one, it declares only what it uses, and a test fails if it is out of date. The
alternatives that the samples carry as comments and unused entries move to the
configuration reference ([#2046]).

**Two more places hold a configuration.** The Helm chart is a template, and the
documentation has complete examples, including the AWS CloudFormation guide. They
aren't generated. A test renders or extracts each one and loads it.

## What breaks for users

- Clients of `/api/v2/config` get a 404 or 405.
- These stop the server at startup:
  - a name that was never a setting;
  - an undeclared id, or one of the wrong kind;
  - an incomplete section that is on;
  - a `$NAME` that isn't set.
- A reference has to match an id's case.
- A `$NAME` that the wizard used to replace with the real key has to be set where the
  server runs.

Removed settings don't stop it. All of this belongs in one breaking release, so that
an operator edits the file once. That is v0.6.0, the milestone of all these issues but
[#1926].

**To upgrade:**

1. Write every declared id in lowercase. The server has used it that way until now.
2. Stop the servers, and run `memmachine-server prepare`. It uses the same checks, so
   it lists every mistake.
3. Fix what it lists, run it again, and start the servers.

## Order of work

This document is agreed on first, with an answer to question 1. Each step after that is
one pull request, and leaves the server working.

1. **Stop writing the file:** remove the changing routes and the code that saves, and
   make the wizard write a plain file. Closes [#1752], [#1889], [#1973], and [#2048].
2. **Remove the rest of `/config`,** and add the startup log lines. Closes [#1926].
3. **One loading step:** one load for each start, the environment, one report, and
   unknown and removed settings. Corrects the names in our own guides. Closes [#2051].
4. **Ids, references, and sections.** Closes [#2047] and [#2008], and checks the ids
   that are left of [#1873].
5. **Defaults and limits.** Closes [#1723].
6. **One generator** for the wizard, Compose, and the samples. Closes [#1997] and
   [#2046].
7. **One table of providers.** Closes what is left of [#2123]. It comes last because
   it changes no behavior and touches the same files as the others.

Step 1 comes after [#2125], and step 3 after [#2133] as well. They remove short-term and
declarative memory along with their settings, both invented ids, and the NebulaGraph
sample.

Also changed along the way:

- **In steps 1 and 2:** the integration tests that call the routes,
  `installation-test.yml` which mounts them, the OpenAPI file and the client's
  documentation, and `design/health_probes.md` and `design/storage_preparation.md`,
  which describe the API. Compose mounts the file read-only.
- **In step 3:** `username` and `prompt.session` in the install guide, the AWS guide,
  and the configuration reference.

Open pull requests cover parts of this: [#2141] (case of ids), [#2061] (warns about
unknown settings), [#1851] and [#1846] (defaults), [#1848] (the wizard's Qdrant
address), [#2076] (`null` when saving), and [#1930] (the API's switch). Step 1 removes
the code that #2076 repairs, but its fix for an empty `logging.path` is still needed.
#1930 fixes the switch until step 2 removes it. Steps 3 to 6 build on the others where
they fit.

## Alternatives considered

- **Fix each issue alone.** Most have a small fix, and several are open. They would
  leave one object with three jobs, which is where the next such issue comes from.
- **Repair the code that saves,** so that it keeps `$NAME`, `null`, and `[]`. It would
  have to remember the original text of every value, for the sake of the wizard only.
- **Warn instead of stopping.** A warning is easy to miss in a container's log, and
  the first sign is then a failed request.
- **Stop for removed settings too.** Nearly every existing file has one, and ignoring
  it does no harm.
- **Match saved ids regardless of case.** Existing projects would open either way, but
  every lookup would carry the rule for good. Renaming a declaration once is enough.
- **Let each component own its defaults,** with `None` in the configuration for "not
  set" ([#1723]). `null` would then no longer be a choice, and limits would be checked
  by a request.
- **Keep both copies of each default and test that they agree** ([#1846]). It is less
  work, but every new setting still has to be declared twice.

## Open questions

1. **Does anyone use `/api/v2/config`,** and in particular the hosted platform? This
   needs an answer before step 1 ships. Anyone who does needs another way first: a
   restart, or models in the database.
2. **Should an empty OpenAI key stop the server?** Today it turns the memories that
   need it off, with a warning. The exception is `api_key: ""` on an
   `openai-responses` model, which stops the server. This document turns the memories
   off in every case, so that a first run without a key still starts. Compose passes a
   key that isn't set as empty, so this covers it. A `$NAME` that isn't set at all
   stops the server.
3. **Should a name that was never a setting stop the server at once,** or warn for one
   release first? This document stops it, since the message names the setting and
   removed settings only warn.
4. **When can the models of the removed routes leave `memmachine-common`?** The released
   0.4.0 client imports them and doesn't pin the package, so removing them breaks its
   import. [#2125] has the same question open. This document keeps them until that is
   answered, and then does the same. The server itself also uses one of them,
   `ResourceStatus`.

[#1579]: https://github.com/MemMachine/MemMachine/pull/1579
[#1600]: https://github.com/MemMachine/MemMachine/issues/1600
[#1709]: https://github.com/MemMachine/MemMachine/issues/1709
[#1723]: https://github.com/MemMachine/MemMachine/issues/1723
[#1752]: https://github.com/MemMachine/MemMachine/issues/1752
[#1836]: https://github.com/MemMachine/MemMachine/issues/1836
[#1846]: https://github.com/MemMachine/MemMachine/pull/1846
[#1848]: https://github.com/MemMachine/MemMachine/pull/1848
[#1851]: https://github.com/MemMachine/MemMachine/pull/1851
[#1868]: https://github.com/MemMachine/MemMachine/issues/1868
[#1873]: https://github.com/MemMachine/MemMachine/issues/1873
[#1878]: https://github.com/MemMachine/MemMachine/issues/1878
[#1889]: https://github.com/MemMachine/MemMachine/issues/1889
[#1926]: https://github.com/MemMachine/MemMachine/issues/1926
[#1930]: https://github.com/MemMachine/MemMachine/pull/1930
[#1973]: https://github.com/MemMachine/MemMachine/issues/1973
[#1975]: https://github.com/MemMachine/MemMachine/issues/1975
[#1997]: https://github.com/MemMachine/MemMachine/issues/1997
[#2008]: https://github.com/MemMachine/MemMachine/issues/2008
[#2046]: https://github.com/MemMachine/MemMachine/issues/2046
[#2047]: https://github.com/MemMachine/MemMachine/issues/2047
[#2048]: https://github.com/MemMachine/MemMachine/issues/2048
[#2051]: https://github.com/MemMachine/MemMachine/issues/2051
[#2061]: https://github.com/MemMachine/MemMachine/pull/2061
[#2071]: https://github.com/MemMachine/MemMachine/issues/2071
[#2076]: https://github.com/MemMachine/MemMachine/pull/2076
[#2123]: https://github.com/MemMachine/MemMachine/issues/2123
[#2124]: https://github.com/MemMachine/MemMachine/issues/2124
[#2125]: https://github.com/MemMachine/MemMachine/pull/2125
[#2133]: https://github.com/MemMachine/MemMachine/pull/2133
[#2141]: https://github.com/MemMachine/MemMachine/pull/2141
[#2153]: https://github.com/MemMachine/MemMachine/pull/2153
[kong]: https://developer.konghq.com/gateway/db-less-mode/
[litellm]: https://docs.litellm.ai/docs/proxy/model_management
[prometheus]: https://prometheus.io/docs/prometheus/latest/configuration/configuration/
