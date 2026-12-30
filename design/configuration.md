# Configuration: one file, read once, used as written

**Status: proposal.** Nothing here is implemented. [Open
questions](#open-questions) lists what is undecided.

The person who runs the server owns the configuration file. The server reads it once
when it starts, checks all of it, reports every mistake together, and never writes it.
This document defines the file from scratch: its rules, its structure, how it is loaded,
and how its settings reach the code. A file written for v0.5 or earlier has to be written
again.

## Scope

This design covers the file, the step that loads it, the settings classes, the function
that builds what the file lists, `memmachine-server prepare`, and how a user gets a file.

- **The HTTP API v3 ([#2153])** decides the API. This design only says what v2 answers for
  a memory that the file doesn't list.
- **Settings of a project or of a semantic set** are designed as if they don't exist. They
  have to be gone before the new file arrives (see [Order of work](#order-of-work)).
- **Starting and stopping ([#2124])** begins where this design ends (see [Where this
  design ends](#where-this-design-ends)).

## Problem

References are to `main` at `3ce54b6b`.

- **One object has three jobs.** It is what the user wrote, what the server worked out,
  and what is saved to disk ([#2123]). So saving it writes real keys ([#1889]), drops
  `null` and `[]` ([#2048]), undoes another process's change ([#1752]), and can point the
  server away from its data ([#1973]).
- **Mistakes load.** A misspelled setting is ignored ([#2051]), ids are lowercased so a
  reference finds nothing ([#2047]), and an incomplete section fails at the first request
  ([#2008]).
- **The environment changes the file in several ways.** `HOST`, `PORT`, and `LOG_*`
  override it, some settings read `$NAME` and others don't, and a password `pa$SETVAR-x`
  becomes `paZZZ-x` if `SETVAR` is `ZZZ`.
- **A default is declared in up to three places:** the configuration class, the
  component's `Params`, and the code that builds it ([#1723]).
- **There are three ways to get a file,** and each drifts: the wizard, the edits of
  `memmachine-compose.sh` ([#1997]), and the samples ([#2046]).

## Rules

1. **The file is the only source of settings.** No environment variable changes a setting
   or supplies one that is missing. The loader reads the environment only where the file
   refers to it.
2. **A reference has one form and works the same everywhere.** `${NAME}` is the value of
   an environment variable, and `${file:PATH}` is the content of a file. A secret is
   always one reference and nothing else.
3. **What is written is used exactly, or refused.** Only a setting that is left out gets
   its default. Nothing is guessed, borrowed from another section, or `auto`. Empty text
   is empty text, and `null` is `null`.
4. **Everything is known and complete.** An unknown name, a name written twice, an
   undeclared id, and a missing setting each stop startup. There are no warnings.
5. **What is listed runs, and what isn't listed doesn't exist.** This holds for memories
   and for models. No setting switches our own behavior on or off. A true-or-false setting
   states a fact about something outside the server, such as `https`.
6. **Each setting is declared once,** with its default and limits, in one class in the
   package of the component that uses it.
7. **A setting has one value for the whole deployment.** The server saves it nowhere and
   doesn't compare the file with an earlier one.
8. **The file says which providers and models to use. The code decides how they fit
   together.**

No rule has an exception. [What the rules cost](#what-the-rules-cost) lists where one has a
price, and the one library that a rule can't reach.

## The file

This is the example for Docker Compose:

```yaml
server:
  host: 0.0.0.0             # a container has to listen on every address
  database: main
databases:
  main:
    provider: postgres
    host: postgres
    user: memmachine
    password: ${POSTGRES_PASSWORD}
    database: memmachine
vector_stores:
  main:
    provider: qdrant
    host: qdrant
    api_key: null           # this Qdrant asks for no key
embedders:
  small:
    provider: openai
    model: text-embedding-3-small
    dimensions: 1536
    api_key: ${OPENAI_API_KEY}
language_models:
  main:
    provider: openai-responses
    model: gpt-6-luna
    api_key: ${OPENAI_API_KEY}
rerankers:
  hybrid:
    provider: rrf-hybrid
    rerankers:              # contained, not named, so a cycle can't be written
      - provider: identity
      - provider: bm25
memories:
  episodic:
    database: main
    vector_store: main
    embedder: small
    reranker: hybrid
    retrieval_agent:
      language_model: main
      reranker: hybrid
  semantic:
    database: main          # PostgreSQL, so it keeps the vectors too
    embedder: small
    language_model: main
```

- **The kinds are apart.** `databases` holds only SQL databases and `vector_stores` only
  vector stores, so a reference can't name the wrong kind.
- **`server.database` holds the server's own records:** projects, their partition registry,
  and the episodes. Each memory names one database and one vector store for its data. Where
  a memory keeps its segments or its own partition registry is not a setting.
- **Every component can have a database of its own.** Moving a memory to another one is one
  new entry and one changed name. No query, foreign key, or transaction may cross from one
  component's tables to another's. That holds today: no foreign key does, and creating and
  deleting a project worked with sessions, episodes, segments, the registry, features, and set
  configuration each in a SQLite database of its own. A test keeps it so. Moving existing data
  isn't covered.
- **`semantic.vector_store` can be left out while pgvector exists.** The vectors are then in
  the semantic memory's database, which has to be PostgreSQL. With SQLite, leaving it out
  is an error. Once [#1729] is fixed and pgvector is removed, the setting is required, and
  nothing else in the file changes.
- **Names of settings are lowercase.** Ids keep their case, have letters, digits, `-`, and
  `_`, and have to match exactly.
- **A relative path is relative to the file's directory,** for a SQLite database, an index,
  a log, and `${file:PATH}` alike. The server then opens the same files wherever it is
  started.

### Settings

**Bold** settings have no default. A credential never has one: leaving it out by mistake is
an error, and `null` says that the service asks for none.

| Section | Provider | Settings |
|---|---|---|
| `server` | | **`database`**, `host`, `port`, `metrics_port`, `tombstone_retention_seconds` |
| `logging` | | `level`, `format`, `path` (`null`: no file) |
| `databases` | `postgres` | **`host`**, **`user`**, **`password`**, **`database`**, `port`, `ssl_mode`, `pool_size`, `max_overflow`, `pool_timeout_seconds`, `pool_recycle_seconds`, `command_timeout_seconds`, `connect_timeout_seconds` |
| | `sqlite` | **`path`** |
| `vector_stores` | `qdrant` | **`host`**, **`api_key`**, `port`, `grpc_port`, `protocol`, `https`, `pool_size`, `request_timeout_seconds` |
| | `milvus` | **`uri`**, **`token`**, `database`, `request_timeout_seconds`, `max_varchar_length`, `purge_batch_size` |
| | `sqlite` | **`path`**, `engine`, `index_directory` |
| | `sqlite-vec` | **`path`** |
| `embedders` | `openai` | **`model`**, **`dimensions`**, **`api_key`**, `base_url`, `max_input_length`, `batch_size`, `max_retry_interval_seconds` |
| | `amazon-bedrock` | **`region`**, **`model`**, **`dimensions`**, **`credentials`**, `similarity_metric`, and the last three above |
| | `sentence-transformer` | **`model`**, **`dimensions`**, `max_input_length`, `batch_size` |
| `language_models` | `openai-responses`, `openai-chat-completions` | **`model`**, **`api_key`**, `base_url`, `max_retry_interval_seconds` |
| | `amazon-bedrock` | **`region`**, **`model`**, **`credentials`**, `inference_config`, `additional_model_request_fields`, `max_retry_interval_seconds` |
| | `litellm` | **`model`**, **`api_key`**, `base_url`, `api_version`, `extra_kwargs`, `max_retry_interval_seconds` |
| `rerankers` | `bm25` | `tokenizer`, `language`, `k1`, `b`, `epsilon` |
| | `cohere` | **`model`**, **`api_key`**, `base_url`, `additional_body_parameters`, `query_template`, `document_template` |
| | `amazon-bedrock` | **`region`**, **`model`**, **`credentials`**, `additional_model_request_fields` |
| | `cross-encoder` | **`model`**, `max_input_length`, `extra_kwargs` |
| | `embedder` | **`embedder`** |
| | `rrf-hybrid` | **`rerankers`**, `k` |
| | `identity` | |
| `memories` | `episodic` | **`database`**, **`vector_store`**, **`embedder`**, `reranker`, `tombstone_retention_seconds`, `retrieval_agent` |
| | `semantic` | **`database`**, **`embedder`**, **`language_model`**, `vector_store`, `categories`, `ingestion_trigger_messages`, `ingestion_trigger_age_seconds`, `max_features_per_update` |

What changes besides names:

- **Decided by the code from now on:** the segmenter and deriver, the three caches, the
  similarity metric and vector length of semantic memory, `storage_backend`,
  `metrics_factory_id`, `pool_pre_ping`, `save_threshold`, and the grace period for missing
  episodes.
- **`dimensions` is required for every embedder.** The length of the stored vectors
  depends on it. Today the builder assumes 1536 for OpenAI, and asks AWS for the length
  when it builds a Bedrock embedder. If a local model has another length, the server
  doesn't start.
- **`drop_params` for LiteLLM goes in `extra_kwargs`,** and `prefer_grpc` becomes
  `protocol: grpc`. Both were switches.
- **`ssl_mode` for PostgreSQL is new.** It can be set only through `PGSSLMODE` today.

### References

| Written | Means |
|---|---|
| `${NAME}` | The variable's value. A variable that is unset or empty is an error |
| `${file:PATH}` | The file's content without line breaks at its end. A file that is missing or empty is an error |
| `$${` | The text `${` |
| `${` followed by anything else, such as `${NAME:-x}` | An error |
| Any other `$` | Itself: `pa$word` is plain text |

- **A reference is replaced after the file is parsed,** and its value isn't searched for more
  references. So a value with `$`, `&`, `#`, quotes, or a backslash arrives as it is.
- **A reference gives text.** For a number or a true-or-false setting the text is read as
  one, and refused if it isn't one. It never gives `null`. In a map that we pass on to a
  provider it stays text.
- **References are only in values.** A name or an id can't have one.
- **A secret is one reference.** The setting's class declares that it is a secret. One that
  is written in the file, or that has text around the reference, is refused, and the message
  names the setting and never shows a value. An address that contains a password is refused
  for the same reason.
- **In YAML's one-line form, a reference needs quotes:** `{api_key: "${KEY}"}`. YAML
  itself refuses it without them. The examples use the long form.

**`${file:PATH}`: yes.** Rule 2 refuses a secret in the file, so without this an environment
variable would be the only way to give one, and [OWASP][owasp] advises against that where
another way exists. Docker and Kubernetes both mount secrets as files. It is a few lines
beside `${NAME}`, and the OpenTelemetry Collector has the same form.

- **Line breaks at the end are removed,** since many tools add one. The PostgreSQL image does
  the same for `POSTGRES_PASSWORD_FILE`.
- **It works for every setting,** because "for secrets only" would be an exception.
- **Our Compose file and Helm chart keep environment variables,** so the examples show one
  way. In Compose, the key is in `.env` already, and the PostgreSQL container needs the same
  password. An operator can change to files in the configuration alone.

### AWS credentials

`credentials` is required for every Bedrock entry and names its source:

```yaml
credentials:
  source: keys
  access_key_id: ${AWS_ACCESS_KEY_ID}
  secret_access_key: ${AWS_SECRET_ACCESS_KEY}
  session_token: ${AWS_SESSION_TOKEN}     # only for temporary keys
```

```yaml
credentials:
  source: default-chain                   # the AWS SDK finds them, such as a role
```

`default-chain` is the AWS SDK's own search, and it reads the environment. That can't be
narrowed to "a role", because EKS and ECS announce a role through environment variables
(`AWS_ROLE_ARN`, `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`). The file asks for this search by
name, so rule 1 holds: the variables don't replace a missing setting.

### The retrieval agent

Its settings are in `memories.episodic.retrieval_agent`. It isn't a memory, but it only ever
searches episodic memory. At the top level, the file could list an agent with no memory to
search, which would need a check of its own.

It names its language model and its reranker. Which of its two implementations stays is
decided separately, and the switches between them don't move to the new file. If the section
is left out, there is no agent, and a request with `agent_mode` is an error instead of a plain
search. The section goes with v2, since [#2153] drops `agent_mode`.

`judge_llm_model` and `answer_llm_model` are read only by the scripts in `evaluation/`, and
become arguments of those scripts.

## Loading

`memmachine-server --config FILE` and `memmachine-server prepare --config FILE` run the
same step. `--config` is required, also in the command of our image. `MEMORY_CONFIG` goes, and
nothing searches for a file. The two MCP programs take `--config` too, and `MM_USER_ID`,
`MM_PROJ_ID`, and `MM_ORG_ID` become arguments of theirs until [#2153] removes them. The server
stops loading `.env` files, which it searches for today. Compose, systemd, and a shell each
have their own way.

1. **Parse** the YAML, and refuse a name that is written twice.
2. **Replace** the references.
3. **Check** every setting against its class, and every id against the section that it has to
   be in.
4. **Freeze** the result.

Each step adds what it finds to one report, and the server stops at the end if there is
anything in it. The report goes to standard error, since the log isn't set up yet. A prototype
of this step gave this one for a file with nine mistakes:

```text
bad.yml has 9 errors:
  line 1: server.port: Input should be less than 65536
  line 5: vector_stores.main.api_key: missing
  line 10: embedders.Small.dimensions: the environment variable DIMENSIONS is not set
  line 11: embedders.Small.api_key: a secret has to be one reference and nothing else, such as ${NAME}
  line 12: embedders.Small.api_key: written twice, first on line 11
  line 17: memories.episodic.embedder: "small" is not declared under embedders, but "Small" is
  line 18: memories.episodic.rerankr: unknown setting. Did you mean "reranker"?
  line 19: memories.semantic.language_model: "main" is not declared under language_models
  line 19: memories.semantic.vector_store: missing. Only PostgreSQL can keep the vectors itself, and the database "main" is SQLite
```

**The YAML is read by version 1.2's rules.** PyYAML follows version 1.1, which changes what is
written: `0123` becomes 83, `12:30` becomes 750, and `on` becomes `true`. A few lines in our
loader replace its rules for plain values, without a new dependency.

**Types are strict.** `"1536"` in quotes is text and isn't accepted for a number, and `4.1`
isn't accepted for text. `null` and empty text are accepted only where the setting allows
them. A map that we pass on to a provider, such as `extra_kwargs`, is one setting. Its contents
are the provider's to check, and no message shows them.

### Libraries that read the environment

Removing our own reads isn't enough for rule 1. The libraries that we call fill in what we
leave out. With no `base_url` in the file, the OpenAI SDK uses the address in
`OPENAI_BASE_URL`. `asyncpg` does the same with `PGPASSWORD` and `PGSSLMODE`.

So each builder passes a value for everything that its library would look up, and `base_url`
has the provider's real address as its default. A test builds every provider with those
variables set to wrong values, and checks that none is used.

Settings of the machine and not of MemMachine, such as `HTTPS_PROXY`, `SSL_CERT_FILE`, and
the directory of downloaded models, stay with the libraries. The file has no setting for them.

## From settings to objects

- **A component takes its settings object, and each live dependency as an argument of its
  own,** such as a client, an engine, or an embedder. A settings class never holds a live
  object, so all of it can be checked while the file loads. RRF's `k` can't be checked then
  today, because its `Params` also holds the rerankers.
- **The settings class is in the component's package, in a module of its own.** Rule 6 says
  "beside the component", but it can't be in the same module: those of Qdrant, Milvus,
  Bedrock, Cohere, sentence-transformers, and sqlite-vec import a package that is installed
  only with an extra. The loader has to know every class without any extra.
- **One table maps each provider to its settings class and to the function that builds it.**
  A provider is one row. If its extra isn't installed, building it says which one to install.
- **One function builds everything the file lists.** It goes through the kinds in a fixed
  order: databases, vector stores, embedders, language models, rerankers, memories. A
  section can only refer to one that comes before it, so nothing is sorted and nothing is
  looked up by name afterward. It also makes the metrics factory and passes it on ([#1709]).
- **No code copies fields between models, and builders have no defaults.** The `*Conf` and
  `*Partial` classes, `merge_partial_configs`, `ResourceManagerImpl`, and its managers go.

### Where this design ends

| Here | In [#2124] |
|---|---|
| Reading, checking, and freezing the settings | Connecting to the stores, and checking that they are prepared |
| The settings classes, and what a constructor takes | Background work, such as purge rounds ([#1836]) |
| One function that builds everything the file lists, instead of getters that build on first use | The order of starting and closing, and closing the clients that nothing closes today |
| | Whether startup calls a model's provider, and what the server does while something is down |

A listed embedder is therefore *built* at startup by this design: its extra is installed, its
settings are valid, and a local model is loaded. Our advice to [#2124] for the call to the
provider is to make one for each model, and to stop only if the provider refuses it, for
example because of a wrong key. An outage isn't a mistake in the file, and `health_probes.md`
already says that one must not restart servers.

## What a list of memories means

**A request for a memory that isn't listed is an error.** Until [#2153] gives each memory its
own path:

- a request that names no memory types uses the listed ones;
- one that names a memory that isn't listed answers 422, and says which are listed;
- semantic memory's own routes answer 404 if it isn't listed.

The Python client names both memories in every search, and the TypeScript client and the MCP
tools do unless told otherwise. All of that would fail on a server that lists only one of them,
so they stop naming memories by default in the same release.

**Deleting a project reaches only the listed memories,** so the data of one that isn't listed
stays, and no later project may be able to reach it. Episodic memory already keeps its data
under the project's UUID. Semantic memory names a project's sets by the project's *name*, which
a later project can have again. It has to use the UUID before the new file arrives. The sets of
an organization stay shared by name, as v2 defines them.

## Several replicas

Each replica reads its own copy of the file when it starts. The deployment tool gives every
replica the same copy and restarts them after a change. Servers don't share, compare, or pass
on settings.

**A server is one process.** `MEMMACHINE_WORKERS`, `PROMETHEUS_MULTIPROC_DIR`, and the code
that combines the metrics of several processes go. Uvicorn starts a new worker when one dies,
and that worker reads the file as it is by then, so one server could run on two different
files. Preventing it needs a copy of the settings, with the secrets, that a parent hands to
its workers. Separate replicas need neither.

- **It costs the most on a single machine with Compose.** FastAPI advises [one process per
  container][fastapi] for a cluster, but names Compose on one server as a case for several
  workers, since Compose doesn't balance requests by itself. Our Compose file drops its fixed
  container name and port, and its guide shows a proxy in front of several replicas.
- **Our sizing tool counts on 8 workers for each server,** as measured in `tools/sizing`. The
  same machine runs 8 replicas instead, with as many connections to PostgreSQL. The tool and
  its guide change with this step.
- **Replicas need PostgreSQL and Qdrant or Milvus.** A SQLite file belongs to one server.
- **The Helm chart keeps one replica for now.** `prepare` may run only once and with no server
  running, and the chart runs it in an init container, which runs for every replica. Changing
  that belongs to [#2026].

## Getting a file

The wizard, the samples, and the editing in the Compose script go, with everything under
`installation/`. Nothing generates a configuration file.

- **Three example files, one for each way to install:** `sample_configs/pip.yml`, on SQLite,
  `compose.yml`, and `helm.yml`. Each lists only what it uses, and a test loads each one.
- **`memmachine-compose.sh` goes too.** Without the editing, what is left of its 1,068 lines
  is copying two files and `docker compose up -d --wait`. The guide has those three commands,
  and they also work on Windows.
- **The image no longer sets `HOST`,** and `docker-compose.yml` passes only the variables that
  the example refers to. A test sends values with `$`, `&`, `#`, quotes, and a backslash
  through `.env` and checks that they arrive unchanged. The example `.env` has its values in
  single quotes, because Compose replaces a `$NAME` in the others.
- **The Helm chart passes on the file that it is given,**
  `--set-file config=sample_configs/helm.yml`, and has no settings of its own for it. It takes
  the name of a Secret for the variables. Its pods get a checksum of the file, so that a
  change restarts them. It doesn't today.
- **The documentation shows the examples as generated copies.** Mintlify can include only
  `.md`, `.mdx`, `.jsx`, and `.tsx` files, so it can't show the YAML files themselves. A script
  writes them into the pages, and a test fails if a page is out of date. A guide for one
  provider shows only the entries that differ, and the test loads those too.
- **The reference of all settings is generated** from the settings classes and their
  descriptions, so the examples don't explain options.
- **A default install without a file ([#1868])** can later use `pip.yml`, shipped in the
  package. It needs no second set of defaults.

## What the rules cost

- **LiteLLM looks up keys by itself (rule 1).** It reads a different variable for each of its
  providers, so we can't pass a value for all of them. What the file gives is used. With
  `api_key: null`, LiteLLM may still find a key in the environment. The reference says so.
- **Another model with the same vector length isn't noticed (rule 7).** Vectors of two models
  can't be compared, so searches get worse without an error. Another length does stop the
  server. We checked both. Only a comparison with the last start could notice it, and the rule
  excludes that. The reference says at `model` that a new model needs a new vector store.
- **Data of a memory that was off the list stays on disk (rule 5).** If a project is deleted
  meanwhile, nothing deletes that memory's part later, even if it is listed again. [#1878]
  reports the same for the `enabled` flags. Those go, and what is left is this rule. An operator
  who has to erase the data drops the memory's database, which is a reason to give each memory
  its own. In [#2153], the ingot store keeps a note of each deletion until the memory has
  applied it, which solves this.
- **Every later rename breaks files (rule 4).** Settings can be renamed only in a breaking
  release, and the release notes are the only place that says so.

## Order of work

This document is agreed on first. Each step is one pull request, except where it says
otherwise, and leaves the server working.

1. **Remove `/config`:** all 18 routes, the code that saves the file for them, `Config` and
   `config resources` in the Python client, the models in `memmachine-common`,
   `--with-config-api`, and `MEMMACHINE_CONFIG_API`. The server uses one of those models,
   `ResourceStatus`, and keeps a copy until step 5. Closes [#1752], [#1973], and [#1926]. It is
   the first half of step 2 in [#2153].
2. **One process for each server.** It waits for [question 1](#open-questions).
3. **Remove what is saved for a project or a set,** and name a project's semantic sets by its
   UUID. See [question 2](#open-questions).
4. **Components take their settings objects.** One pull request for each kind of component. The
   old builders fill the new objects, as they fill `Params` today. Closes [#1723] with the last
   one.
5. **The new file.** The loader, the function that builds, the answers for memories that
   aren't listed, the clients' defaults, the examples, the documentation, the Helm chart,
   Compose, and the scripts in `evaluation/`. Deletes the old loader,
   `common/configuration/`, `common/resource_manager/`, the wizard, and the samples in the
   same change. Closes [#1889], [#2047], [#2048], [#2051], [#2008], [#1997], [#2046],
   [#2123], [#1600], [#1709], and [#1878]. Also corrects `storage_preparation.md` and
   `health_probes.md`.
6. **The generated reference.**

Step 5 is large because the old loader and the new one can't both be in use. Steps 1 to 4
make it smaller, and nothing in them is thrown away. Step 5 comes after [#2133], [#2162],
and [#2163], which remove declarative memory and the graph databases. [#1873] is closed by
[#2133].

Seven open pull requests repair code that these steps delete: [#1846], [#1848], [#1851],
[#1930], [#2061], [#2076], and [#2141].

## Alternatives considered

- **Keep old files working,** with a list of renamed settings and warnings. It needs an
  exception to nearly every rule.
- **Repair the current loader in stages.** Each stage would keep the three jobs of one object
  for longer, and change the file's format several times.
- **A generator for the wizard, Compose, and the samples.** It is one more thing to keep in step
  with the settings, and a short example does the same.
- **`${NAME}` only.** `${file:PATH}` could be added later without breaking a file. But until
  then the only way to give a secret would be the one that OWASP advises against.
- **`credentials` left out means a role.** Then a forgotten key looks like a decision.
- **An optional `api_key`.** A forgotten key would be found by the first request.
- **Keep several workers and give them a copy of the settings.** It suits a single machine, but
  keeps the metrics code and adds a copy of the secrets to protect.
- **The settings class in the component's own module.** The loader would need every extra, or
  would have to import a module only after reading the provider's name, and then the reference
  couldn't be generated without all extras.

## Open questions

1. **Does the hosted platform run several workers?** The sizing tool's numbers come from a
   server and "the full platform" with 8 workers each. Whoever runs it has to change to
   replicas before step 2.
2. **Is anyone already removing the settings of projects and sets?** Both are saved in the
   database and name ids from the file: a project its reranker, and a set its embedder and
   language model. Step 5 can't come before they are gone. Step 2 of [#2153] covers the routes,
   but not the settings of a set. Unless someone has it, step 3 does it.
3. **Should the server mention a memory that was taken off the list?** [#2153] says yes: at
   startup, for a consumer that is registered and not listed. Rule 5 says no. This document
   follows rule 5. The ingot store can report the backlog in its own metrics, since the backlog
   is its data. One of the two documents has to change.

[#1600]: https://github.com/MemMachine/MemMachine/issues/1600
[#1709]: https://github.com/MemMachine/MemMachine/issues/1709
[#1723]: https://github.com/MemMachine/MemMachine/issues/1723
[#1729]: https://github.com/MemMachine/MemMachine/issues/1729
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
[#1997]: https://github.com/MemMachine/MemMachine/issues/1997
[#2008]: https://github.com/MemMachine/MemMachine/issues/2008
[#2026]: https://github.com/MemMachine/MemMachine/issues/2026
[#2046]: https://github.com/MemMachine/MemMachine/issues/2046
[#2047]: https://github.com/MemMachine/MemMachine/issues/2047
[#2048]: https://github.com/MemMachine/MemMachine/issues/2048
[#2051]: https://github.com/MemMachine/MemMachine/issues/2051
[#2061]: https://github.com/MemMachine/MemMachine/pull/2061
[#2076]: https://github.com/MemMachine/MemMachine/pull/2076
[#2123]: https://github.com/MemMachine/MemMachine/issues/2123
[#2124]: https://github.com/MemMachine/MemMachine/issues/2124
[#2133]: https://github.com/MemMachine/MemMachine/pull/2133
[#2141]: https://github.com/MemMachine/MemMachine/pull/2141
[#2153]: https://github.com/MemMachine/MemMachine/pull/2153
[#2162]: https://github.com/MemMachine/MemMachine/pull/2162
[#2163]: https://github.com/MemMachine/MemMachine/pull/2163
[fastapi]: https://fastapi.tiangolo.com/deployment/docker/
[owasp]: https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html
