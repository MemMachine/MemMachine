# Configuration: read once, checked once, never written back

**Status: proposal.** Nothing here is implemented. [Open
questions](#open-questions) lists what is undecided.

The configuration file belongs to the person who runs the server. The server
reads it at startup, checks all of it, and never changes it. This document says
how the open configuration issues follow from that one rule, and recommends
[removing the runtime configuration API](#the-runtime-configuration-api).

## Scope

This design covers the configuration of the v2 server: how the file is loaded
and checked, the `/api/v2/config` routes, the setup wizard
(`memmachine-configure`), `memmachine-compose.sh`, and `sample_configs/`.

It follows the settings rules of the deferred redesign ([#1579]) and agrees with
the REST API v3 proposal ([#2153]): "The configuration file is read at startup,
and nothing else sets it."

Not covered: building every configured resource at startup ([#2124]). Four of the
issues that [#1975] tracks belong there: [#1600], [#1709], [#1836], and [#1878].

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

**The file is read too loosely.** Each of these loads today with no error and no
warning:

| In the file | What happens | Issue |
|---|---|---|
| An embedder named `Emb`, used as `Emb` | It is stored as `emb`, so the reference finds nothing | [#2047] |
| Embedders `Emb` and `emb` | One replaces the other | [#2047] |
| `rerankr:` instead of `reranker:` | The setting is ignored | [#2051] |
| A reranker id that nothing declares | `prepare` succeeds, the server starts, and the first session fails | [#1873] |
| Event memory without `partition_registry` | `prepare` succeeds, and then every session is refused | [#2008] |
| `k: -5` for the RRF reranker | The component refuses it when it is built | [#1723] |

**The file is generated in several ways.** The wizard builds it from the
configuration classes. `memmachine-compose.sh` edits a sample with `sed` and
`awk`, so a key that contains `&` is written wrong ([#1997]). The samples are
written by hand and drift: the NebulaGraph sample loads with semantic memory off
([#2046]).

## Principles

1. **The user owns the file.** The server reads it and never writes it.
2. **One step turns the file into a checked configuration.** The server and
   `memmachine-server prepare` both use it, and nothing changes the result
   afterward.
3. **A mistake stops startup, not a request.** Every mistake is reported at once,
   with its place in the file and without its value, which can be a secret.
4. **What the user wrote is kept as written.** Ids, provider fields, `null`, `[]`,
   and `$NAME` are data.
5. **Each default has one owner:** the component that uses it.
6. **One generator writes configuration files.**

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

### What replaces each use

| Use | After |
|---|---|
| Change a setting | Edit the file, run `memmachine-server prepare` if the change names a store or an embedder that no earlier run covered, and restart |
| Add or remove a model | The same. **This is the one thing that is lost:** today it needs no restart |
| Ask whether the stores work | `/api/v2/ready` |
| Retry a failed provider | Nothing to do: the next request tries again |
| See the configuration in use | The file, and one startup log line for each memory that names the resources it uses |
| Different settings for each customer | Not the deployment's configuration. See "Settings for a partition" in [#2153] |

`Config` in the Python client and `config resources` in its command line go with the
routes. The TypeScript client doesn't use them.

### If a runtime API is needed later

The case that could justify one is adding or replacing a model without a restart.
These are the formats considered:

| Format | For | Against |
|---|---|---|
| Keep today's routes and fix them | No client breaks | All that is listed above, and two owners of one file |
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
report, and the server stops at the end if there is one.

1. **Read** the file.
2. **Resolve** `$NAME` references and the environment's overrides, in one place and
   by one rule for every secret.
3. **Check** the whole configuration against the rules below.
4. **Freeze** it. What the server works out later, such as an absolute SQLite path,
   is kept apart from what the user wrote.

| Rule | Today | Issue |
|---|---|---|
| Only the names of settings match regardless of case. Ids and provider fields keep theirs | Every key at every depth is lowercased | [#2047] |
| An unknown setting is an error | It is ignored | [#2051] |
| An id names a declared resource, of a kind that fits | `prepare` stops at the first undeclared store or embedder. An undeclared reranker waits for a session | [#1873] |
| An id that is left out is never invented. It is an error if its section needs it | `gpt-4.1` and `default_store` are filled in, and nothing declares them | [#1873] |
| A section is complete, turned off, or absent | An incomplete one loads, or is turned off with a warning | [#2008] |
| A `$NAME` whose variable isn't set is a warning, since a real password can contain a `$` | The text `$NAME` is used as the key, without a word | |

A report would look like this:

```text
The configuration /app/configuration.yml has 2 problems:
  episodic_memory.long_term_memory.rerankr: unknown setting. Did you mean "reranker"?
  episodic_memory.long_term_memory.vector_store: "vectors" is not declared under resources.databases.
```

### Defaults

The component's `Params` owns each default. The configuration's field is `None`
unless the user sets it, and only what is set is passed on. A default and its limits
are then declared once, so they can't disagree as RRF's `k` does ([#1723]).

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
give a file that the server can't load, and checks the result with the step above
before it writes the file.

**The generator is split from the prompts.** One function turns answers into a
configuration. The wizard asks its questions and calls it.
`memmachine-compose.sh` asks its own and calls the same function inside the server's
image, so the host needs no Python and no value passes through `sed` ([#1997]).

**One short sample is generated, not written.** It declares only what it uses, and a
test fails if it is out of date or doesn't load. The alternatives that the samples
carry as comments and unused entries move to the configuration reference ([#2046]).

## What breaks for users

- Clients of `/api/v2/config` get a 404 or 405.
- A file with an unknown setting, an undeclared id, or an incomplete section no
  longer starts. Today it starts, and part of it doesn't work.
- A reference has to match an id's case.
- A `$NAME` that the wizard used to replace with the real key has to be set where the
  server runs.

All of these belong in one breaking release, v0.6.0, so that an operator edits the
file once. `CONTRIBUTING.md` allows breaking changes in a 0.x minor release.

## Order of work

Each step is one pull request, and leaves the server working.

1. Agree on this document.
2. **Stop writing the file:** remove the changing routes and the code that saves, and
   make the wizard write a plain file. Closes [#1752], [#1889], [#1973], and [#2048].
3. **Remove the rest of `/config`,** with its switch. Closes [#1926].
4. **One loading step** with the rules above. Closes [#2047], [#2051], [#1873],
   [#2008], and [#1723].
5. **One generator** for the wizard, Compose, and the sample. Closes [#1997] and
   [#2046].
6. **One table of providers.** Closes what is left of [#2123]. It comes last because
   it changes no behavior and touches the same files as the others.

Steps 2 and 4 come after [#2125] and [#2133], which remove short-term and
declarative memory along with their settings, both invented ids, and the NebulaGraph
sample.

Open pull requests cover parts of this: [#2141] (case of ids), [#2061] (warns about
unknown settings), [#1851] and [#1846] (defaults), [#1848] (the wizard's Qdrant
address), [#2076] (`null` when saving), and [#1930] (the API's switch). Step 2
makes #2076 unnecessary, and #1930 fixes the switch until step 3 removes it. Steps 4
and 5 build on the others where they fit.

## Alternatives considered

- **Fix each issue alone.** Most have a small fix, and several are open. They would
  leave one object with three jobs, which is where the next such issue comes from.
- **Repair the code that saves,** so that it keeps `$NAME`, `null`, and `[]`. It would
  have to remember the original text of every value, for the sake of the wizard only.
- **Warn instead of stopping.** A warning is easy to miss in a container's log, and
  the first sign is then a failed request.
- **Keep both copies of each default and test that they agree** ([#1846]). It is less
  work, but every new setting still has to be declared twice.

## Open questions

1. **Does anyone use `/api/v2/config`,** and in particular add models without a
   restart? If so, they need another way before step 2 ships: a restart, or models in
   the database.
2. **Should an empty OpenAI key stop the server?** Today it turns the memories that
   need it off, with a warning. This document keeps that, so that a first run without
   a key still starts.
3. **Should an unknown setting stop the server at once,** or warn for one release
   first? This document stops it, since v0.6.0 breaks configurations anyway.
4. **When can the models of the removed routes leave `memmachine-common`?** The released
   0.4.0 client imports them and doesn't pin the package, so removing them breaks its
   import. [#2125] has the same question open. This document keeps them until that is
   answered, and then does the same.

[#1579]: https://github.com/MemMachine/MemMachine/pull/1579
[#1600]: https://github.com/MemMachine/MemMachine/issues/1600
[#1709]: https://github.com/MemMachine/MemMachine/issues/1709
[#1723]: https://github.com/MemMachine/MemMachine/issues/1723
[#1752]: https://github.com/MemMachine/MemMachine/issues/1752
[#1836]: https://github.com/MemMachine/MemMachine/issues/1836
[#1846]: https://github.com/MemMachine/MemMachine/pull/1846
[#1848]: https://github.com/MemMachine/MemMachine/pull/1848
[#1851]: https://github.com/MemMachine/MemMachine/pull/1851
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
