# Configuration: one file, read once, used as written

**Status: proposal.** Nothing here is implemented.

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
- **Settings of a project or of a semantic set** are designed as if they don't exist. Step 3
  of the [order of work](#order-of-work) removes them before the new file arrives.
- **Settings that `main` doesn't have yet** go in the section of their component, such as the
  properties to index in v3, time limits for models ([#1931]), and `reasoning_effort`
  ([#1877]).
- **Starting and stopping ([#2124])** begins where this design ends (see [Where this
  design ends](#where-this-design-ends)).

## Problem

References are to `main` at `3ce54b6b`.

- **One object has three jobs.** It is what the user wrote, what the server worked out, and
  what is saved to disk ([#2123]). So saving it writes real keys ([#1889]), drops `null` and
  `[]` ([#2048]), undoes another process's change ([#1752]), and keeps a change that points the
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

1. **The file is the only source of settings.** No environment variable changes a setting or
   supplies one that is missing, in our code or in a library that we call. The loader reads the
   environment only where the file refers to it.
2. **A reference has one form and works the same everywhere.** `${NAME}` is the value of an
   environment variable, and `${file:PATH}` is the content of a file. A secret is always one
   reference and nothing else, or `null` where the service asks for none.
3. **What is written is used exactly, or refused.** Only a setting that is left out gets
   its default. Nothing is guessed, borrowed from another section, or `auto`. Empty text
   is empty text, and `null` is `null`.
4. **Everything is known and complete.** An unknown name, a name written twice, an
   undeclared id, and a missing setting each stop startup. There are no warnings.
5. **What is listed runs, and what isn't listed doesn't exist.** This holds for memories and
   for models. There is no switch beside the list. A true-or-false setting states a fact about
   something outside the server, such as `https`.
6. **Each setting is declared once,** with its default and limits, in one class. It belongs to
   the component that uses it, or to all that share it.
7. **A setting has one value for the whole deployment.** No project and no set changes it. The
   server saves it nowhere and doesn't compare the file with an earlier one.
8. **The file says which providers and models to use. The code decides how they fit together.**
   A setting is in the file only if its right value depends on the operator's machine,
   providers, or data.

No rule has an exception. [What the rules cost](#what-the-rules-cost) lists where one has a
price, and the places that the server can't check.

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
    database: main
    vector_store: null      # PostgreSQL keeps the vectors too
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
- **`semantic.vector_store: null` keeps the vectors in the semantic memory's database,** with
  pgvector, so that has to be PostgreSQL. It has to be written, since a forgotten store would
  otherwise look like a decision. Once [#1729] is fixed and pgvector is removed, `null` isn't
  accepted any more, and nothing else in the file changes.
- **Names of settings are lowercase.** Ids keep their case, have letters, digits, `-`, and
  `_`, and have to match exactly.
- **A relative path is relative to the file's directory,** for a SQLite database, an index,
  a log, and `${file:PATH}` alike. The server then opens the same files wherever it is
  started.

### Settings

**Bold** settings have to be written. The others show their default. "Or `null`" means that the
setting accepts `null` as well, and so does one whose default is `null`. No setting accepts
empty text. A credential never has a default: leaving it out by mistake is an error, and `null`
says that the service asks for none. `server`, `databases`, and `memories` are required
sections.

| Section | Provider | Settings |
|---|---|---|
| `server` | | **`database`**, `host: localhost`, `port: 8080`, `metrics_port: null`, `tombstone_retention_seconds: 86400` |
| `logging` | | `level: info`, `format` (today's), `path: null` |
| `databases` | `postgres` | **`host`**, `port: 5432`, **`user`**, **`password`** or `null`, **`database`**, `ssl_mode: prefer`, `ssl_root_cert: null`, `pool_size: 5`, `max_overflow: 10`, `pool_timeout_seconds: 30`, `pool_recycle_seconds: null`, `command_timeout_seconds: 60` or `null`, `connect_timeout_seconds: 10` or `null` |
| | `sqlite` | **`path`** |
| `vector_stores` | `qdrant` | **`host`**, **`api_key`** or `null`, `port: 6333`, `grpc_port: 6334`, `protocol: rest`, `https: false`, `pool_size: null`, `request_timeout_seconds: 30` |
| | `milvus` | **`uri`**, **`token`** or `null`, `database: default`, `request_timeout_seconds: 30`, `max_varchar_length: 65535`, `purge_batch_size: 10000` |
| | `sqlite` | **`path`**, `engine: usearch`, `index_directory: null` |
| | `sqlite-vec` | **`path`** |
| `embedders` | `openai` | **`model`**, **`dimensions`**, **`api_key`** or `null`, `base_url` (the provider's address), `max_input_length: null`, `batch_size: null`, `max_retry_interval_seconds: 120` |
| | `amazon-bedrock` | **`region`**, **`model`**, **`dimensions`**, **`credentials`**, `similarity_metric: cosine`, `max_input_length: null`, `batch_size: null`, `max_retry_interval_seconds: 120` |
| | `sentence-transformer` | **`model`**, **`dimensions`**, `max_input_length: null`, `batch_size: null` |
| `language_models` | `openai-responses`, `openai-chat-completions` | **`model`**, **`api_key`** or `null`, `base_url` (the provider's address), `max_retry_interval_seconds: 120` |
| | `amazon-bedrock` | **`region`**, **`model`**, **`credentials`**, `inference_config: {}`, `additional_model_request_fields: {}`, `max_retry_interval_seconds: 120` |
| | `litellm` | **`model`**, **`api_key`** or `null`, `base_url: null`, `api_version: null`, `extra_kwargs: {}`, `max_retry_interval_seconds: 120` |
| `rerankers` | `bm25` | `tokenizer: default`, `language: english`, `k1: 1.5`, `b: 0.75`, `epsilon: 0.25` |
| | `cohere` | **`model`**, **`api_key`** or `null`, `base_url` (the provider's address), `additional_body_parameters: {}`, `query_template: null`, `document_template: null` |
| | `amazon-bedrock` | **`region`**, **`model`**, **`credentials`**, `additional_model_request_fields: {}` |
| | `cross-encoder` | **`model`**, `max_input_length: null`, `extra_kwargs: {}` |
| | `embedder` | **`embedder`** |
| | `rrf-hybrid` | **`rerankers`**, `k: 60` |
| | `identity` | |
| `memories` | `episodic` | **`database`**, **`vector_store`**, **`embedder`**, `reranker: null`, `tombstone_retention_seconds: 86400`, `retrieval_agent` (left out: no agent) |
| | `episodic.retrieval_agent` | **`language_model`**, **`reranker`** |
| | `semantic` | **`database`**, **`vector_store`** or `null`, **`embedder`**, **`language_model`**, `categories`, `ingestion_trigger_messages: 5`, `ingestion_trigger_age_seconds: 300`, `max_features_per_update: 50` |
| | `semantic.categories` | `organization: []`, `project: [profile_prompt]`, `user: []` |

What changes besides names:

- **Decided by the code from now on:** the segmenter and deriver, the three caches, the
  similarity metric and vector length of semantic memory, `backend`, `storage_backend`,
  `metrics_factory_id`, `pool_pre_ping`, `save_threshold`, the pool of a SQLite database,
  `multi_hop_sub_limit`, and the grace period for missing episodes.
- **A model has no default,** and neither has the address of the operator's own store. Today a
  default decides which model the operator pays for, and `localhost` stands in for a forgotten
  address.
- **`dimensions` is required for every embedder.** The length of the stored vectors depends on
  it, and `prepare` needs it. Today the builder assumes 1536 for OpenAI, and asks AWS for the
  length when it builds a Bedrock embedder. If a local model has another length, the server
  doesn't start. A wrong length for a provider's model shows at the first request.
- **`server.database` is one database.** Today the projects and the episodes can be in two.
- **`drop_params` for LiteLLM goes,** and the code always passes it. Our code sends `store`,
  and without `drop_params` LiteLLM refuses that for Anthropic, Bedrock, Gemini, and Ollama.
  `prefer_grpc` becomes `protocol: grpc`. Both were switches.
- **LiteLLM gets its credentials from its entry.** Today it finds them in variables such as
  `ANTHROPIC_API_KEY`. The key goes in `api_key`, and whatever else a provider needs, such as
  AWS keys, in `extra_kwargs`. `null` passes no key. Ollama accepts that, and OpenAI and
  Anthropic refuse it.
- **`ssl_mode` and `ssl_root_cert` for PostgreSQL are new.** `verify-ca` and `verify-full` need
  the certificate file. Without a setting for it, `asyncpg` would look in the home directory.
- **`logging.path` is `null` by default,** so the log goes only to standard error. Today a
  `MemMachine.log` appears wherever the server is started.
- **`categories` replaces `prompt`.** Its three lists say which of our categories a set of each
  kind has.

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
- **References work in every value,** also in an id or a provider. A name, which is what is
  left of the colon, can't have one.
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
  session_token: null                     # permanent keys have none
```

```yaml
credentials:
  source: default-chain                   # the AWS SDK finds them, such as a role
```

`session_token` has to be written like every credential. If it is forgotten with temporary
keys, AWS refuses every request.

`default-chain` is the AWS SDK's own search, and it reads the environment and the files in
`~/.aws`. That can't be narrowed to "a role", because EKS and ECS announce a role through
environment variables (`AWS_ROLE_ARN`, `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`). The file asks
for this search by name, so rule 1 holds: it is the file that refers to these places.

The search is for credentials only. Every Bedrock entry gets its address from its `region`, and
one with `keys` uses nothing but its keys, also in a file where another entry asks for the
search. The builders pass the arguments that this takes: `ignore_configured_endpoint_urls`,
`use_fips_endpoint`, `use_dualstack_endpoint`, and for `keys` also `signature_version`.

### The retrieval agent

Its settings are in `memories.episodic.retrieval_agent`. It isn't a memory, but it only ever
searches episodic memory. At the top level, the file could list an agent with no memory to
search, which would need a check of its own.

It names its language model and its reranker. Which of its two implementations stays is decided
separately, and the switches between them don't move to the new file. If the section is left
out, there is no agent, and a request with `agent_mode` answers 422 instead of doing a plain
search. The section goes with v2, since [#2153] drops `agent_mode`.

`judge_llm_model` and `answer_llm_model` are read only by the scripts in `evaluation/`, and
become arguments of those scripts.

## Loading

`memmachine-server --config FILE` and `memmachine-server prepare --config FILE` run the same
step. `--config` is required, also in the command of our image. `MEMORY_CONFIG` goes, and
nothing searches for a file. The server stops loading `.env` files, which it searches for
today. Compose, systemd, and a shell each have their own way.

The three ways to start only the MCP server run the same step: `memmachine-server --stdio`,
`memmachine-mcp-stdio`, and `memmachine-mcp-http`. `MM_USER_ID`, `MM_PROJ_ID`, and `MM_ORG_ID`
become arguments of theirs. `memmachine-mcp-http` loses `--host` and `--port` and listens where
`server` says. Beside the server on one machine it needs another port, which `port: ${PORT}`
allows with the same file.

1. **Parse** the YAML, and refuse a name that is written twice.
2. **Replace** the references.
3. **Check** every setting against its class, every id against the section that it has to be
   in, and that the extra of each listed provider is installed. Two checks compare sections:
   `semantic.vector_store: null` needs PostgreSQL, and `episodic.tombstone_retention_seconds`
   has to be longer than a write to its vector store can take. `main` has the second one too.
4. **Freeze** the result, and [clear the environment](#libraries-that-read-the-environment).

Each step adds what it finds to one report, and the server stops at the end if there is
anything in it. Only a file that isn't valid YAML has a report with one error, since nothing
after it can be read. The report goes to standard error, since the log isn't set up yet. A
prototype of this step gave this one for a file with nine mistakes:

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
  line 19: memories.semantic.vector_store: null means that the database keeps the vectors. Only PostgreSQL can, and "main" is SQLite
```

**The YAML is read by version 1.2's rules.** PyYAML follows version 1.1, which changes what is
written: `0123` becomes 83, `12:30` becomes 750, and `on` becomes `true`. A few lines in our
loader replace its rules for plain values, without a new dependency.

**Types are strict.** `"1536"` in quotes is text and isn't accepted for a number, and `4.1`
isn't accepted for text.

**A map that we pass on to a provider,** such as `extra_kwargs`, is one setting. Its contents
are the provider's to check, and no message shows them. Only a name that the server sends
itself, such as `model`, is refused there, as `main` does for Cohere and the cross-encoder.

### Libraries that read the environment

Removing our own reads isn't enough for rule 1, since the libraries that we call read the
environment too. Passing them every value isn't enough either. With values from the file and
other ones in the environment, this happened:

- **OpenAI** adds the headers in `OPENAI_CUSTOM_HEADERS` to every request, even in place of its
  own. No argument turns that off.
- **Bedrock** prefers `AWS_BEARER_TOKEN_BEDROCK` to the keys, and takes its address from
  `AWS_ENDPOINT_URL`. Only special arguments turn that off.
- **LiteLLM** looks up hundreds of names for its many providers.

So the loader removes the environment from the server's own process, after the references are
replaced. A variable stays only if it describes the machine and not MemMachine. This is the
whole list:

| Stays | Variables |
|---|---|
| Where things are | `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `TMPDIR`, `TEMP`, `TMP`, `LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`, `PYTHON*` |
| What Windows needs | `SYSTEMROOT`, `SYSTEMDRIVE`, `WINDIR`, `COMSPEC`, `PATHEXT`, `USERNAME`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `PROGRAMDATA`, `NUMBER_OF_PROCESSORS`, `PROCESSOR_ARCHITECTURE` |
| Language and time | `LANG`, `LANGUAGE`, `LC_*`, `TZ` |
| The network | `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE` |
| Hardware | `CUDA_*`, `NVIDIA_*`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `OMP_*`, `MKL_*`, `OPENBLAS_*` |
| Downloaded models | `XDG_CACHE_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE`, `SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME`, `NLTK_DATA` |
| Only if an entry says `default-chain` | `AWS_*` |

The file has no setting for any of these. `HF_TOKEN` doesn't stay, because it is a credential.
A model that needs one is downloaded before the server starts.

- **It has to come first.** `prometheus_client`, for example, decides at its import what it
  does with `PROMETHEUS_MULTIPROC_DIR`, and fails if the variable is removed later. Today,
  importing any part of our package loads `MemMachine`, and `prometheus_client` with it. So
  each command starts in a small module that reads the file and clears the environment, and the
  package loads `MemMachine` only when somebody asks for it.
- **Only the commands clear the environment.** Tests, and programs that import the package,
  keep theirs.
- **One list instead of one fix for each library.** A library can start to read another
  variable in any release, and nobody would notice. If the list lacks a variable that a machine
  needs, something stops working, which is noticed.
- **`.env` files are the same problem.** `litellm`, `pymilvus`, and FastMCP each look for one
  by themselves. The loader turns that off with the switches that `python-dotenv` and FastMCP
  have.
- **So are files in the home directory.** With no `AWS_*` variable set, a Bedrock client still
  took its address from `~/.aws/config`. The loader points the AWS SDK away from `~/.aws`,
  unless an entry says `default-chain`, and tells Hugging Face's library not to use a saved
  token. For `password: null`, the builder passes `asyncpg` an empty password, or it would look
  in `~/.pgpass`. It has to be a connect argument, because SQLAlchemy drops an empty password
  from the URL.
- **A test** builds every provider with wrong values in the environment, in a `.env` file, and
  in the home directory, and checks that none is used.

### Changing a setting or a key

The server keeps what it read at the start until it stops. To change a setting, change the file
and restart the server. To change a key, change it where the reference points and restart the
server. The file stays the same, and `prepare` isn't needed.

- **Compose:** change `.env` and run `docker compose up -d`. `docker compose restart` keeps the
  old value.
- **Kubernetes:** change the Secret and restart the pods.
- **Several replicas** restart one by one. The old key is turned off after the last one.
- **A role that `default-chain` finds** needs no restart, since the AWS SDK renews its keys.

## From settings to objects

- **A component takes its settings object, and each live dependency as an argument of its
  own,** such as a client, an engine, or an embedder. A settings class never holds a live
  object, so all of it can be checked while the file loads. RRF's `k` can't be checked then
  today, because its `Params` also holds the rerankers.
- **The settings class is in the component's package, in a module of its own.** It can't be in
  the component's module: those of Qdrant, Milvus, Cohere, sentence-transformers, sqlite-vec,
  and the Bedrock embedder import a package that is installed only with an extra. The loader
  has to know every class without any extra. The class for `credentials` is one for the three
  Bedrock components.
- **One table maps each provider to its settings class, its extra, and the function that builds
  it.** A provider is one row.
- **One function builds everything the file lists.** It goes through the kinds in a fixed
  order: databases, vector stores, embedders, language models, rerankers, the server's own
  records, memories. Each needs only what comes before it, so nothing is sorted and nothing is
  looked up by name afterward. It also makes the metrics factory and passes it on ([#1709]).
- **A builder gives its library what it insists on.** With `api_key: null`, the OpenAI SDK
  still wants a text, so the builder passes a placeholder, as today.
- **No code copies fields between models, and builders have no defaults.** The `*Conf` and
  `*Partial` classes, `merge_partial_configs`, `ResourceManagerImpl`, and its managers go.

### Where this design ends

| Here | In [#2124] |
|---|---|
| Reading, checking, and freezing the settings | Connecting to the stores, and checking that they are prepared ([#2073]) |
| The settings classes, and what a constructor takes | Background work, such as purge rounds ([#1836]) |
| One function that builds everything the file lists, instead of getters that build on first use | The order of starting and closing, and closing the clients that nothing closes today |
| | Whether startup calls a model's provider, and what the server does while something is down |

A listed embedder is therefore *built* at startup by this design: its extra is installed, its
settings are valid, and a local model is loaded. Whether a provider accepts the key and the
length can only be found by calling it. Our advice to [#2124] is to make one call for each
model, and to stop only if the provider refuses it. An outage isn't a mistake in the file.
`health_probes.md` says that an outage of a store must not restart servers, and the same reason
holds for a provider.

## What a list of memories means

**A request for a memory that isn't listed is an error.** Until [#2153] gives each memory its
own path:

- adding or searching without naming memory types uses the listed ones;
- naming a memory that isn't listed answers 422, and says which are listed;
- semantic memory's own routes answer 404 if it isn't listed.

`memories: {}` lists none. Such a server only keeps messages.

**Listing and deleting messages works whatever is listed.** `/memories/list` for `episodic` and
`/memories/episodic/delete` are named after episodic memory, but they work on the messages,
which are the server's own records. Deleting one also removes it from each listed memory. If
these routes went with episodic memory, one message could be deleted only with its whole
project. Without a type, `/memories/list` answers with the messages, and with semantic memory's
data if that is listed.

The Python client names both memories in every search, the MCP tools in every add and search,
and the TypeScript client in both unless told otherwise. All of that would fail on a server
that lists only one of them, so they stop naming memories by default in the same release. The
MCP tool `delete_memory` skips a memory that isn't listed.

**The server doesn't mention a memory that was taken off the list.** It does what it would do
if that memory had never been listed. This holds for v2 only. In [#2153], a command registers
each memory. The server doesn't start if a registered one isn't listed, and a listed one gets
no events until it is registered. That is more than a list, and rule 5 changes when v3 replaces
v2.

**Readiness follows the list.** `/api/v2/ready` answers 503 while a store that `server` or a
listed memory names is down. A store that is listed but that nothing names is built and
reported, and never causes a 503. Today `Configuration` works out which stores count from the
`enabled` flags and the backend, which all go.

**Deleting a project reaches only the listed memories,** so the data of one that isn't listed
stays, and no later project may be able to reach it. Episodic memory already keeps its data
under the project's UUID. Semantic memory names a project's sets by the project's *name*, which
a later project can have again. It has to use the UUID before the new file arrives. The sets of
an organization stay shared by name, as v2 defines them.

## Several replicas

Each replica reads its own copy of the file when it starts. The deployment tool gives every
replica the same copy and restarts them after a change. Servers don't share, compare, or pass
on settings.

**Not every change can reach the replicas one by one.** For one that names another store or
embedder, all servers stop, `prepare` runs, and they start again, as `storage_preparation.md`
says. Otherwise the old and the new replicas would write to different stores.

**A server is one process.** `MEMMACHINE_WORKERS`, `PROMETHEUS_MULTIPROC_DIR`, and the code
that combines the metrics of several processes go. Uvicorn starts a new worker when one dies,
and that worker reads the file as it is by then, so one server could run on two different
files. Preventing it needs a copy of the settings, with the secrets, that a parent hands to its
workers. For replicas, the deployment tool already decides which copy each one gets.

- **It costs the most on a single machine with Compose.** FastAPI advises [one process per
  container][fastapi] for a cluster, but names Compose on one server as a case for several
  workers, since Compose doesn't balance requests by itself. Our Compose file keeps port 8080
  for its one server. Its guide shows what to change for several: no fixed container name and
  port, and a proxy in front.
- **Our sizing tool counts on 8 workers for each server** (`tools/sizing`). The same machine
  runs 8 replicas instead, with as many connections to PostgreSQL. The pull request that
  removes the workers measures this again.
- **Two variables would bring them back.** Uvicorn reads `WEB_CONCURRENCY` by itself, and
  `prometheus_client` reads `PROMETHEUS_MULTIPROC_DIR`. So the same pull request passes
  `workers=1`, and removes the second variable before that package is imported.
- **Replicas need PostgreSQL and Qdrant or Milvus.** A SQLite file belongs to one server.
- **The Helm chart keeps one replica for now.** `prepare` has to run one at a time and with no
  server running, and the chart runs it in an init container, which runs for every replica.
  Changing that belongs to [#2026].

## Getting a file

The wizard, the samples, and the editing in the Compose script go, with everything under
`installation/`. Nothing generates a configuration file.

- **Three example files, one for each way to install:** `sample_configs/pip.yml`, on SQLite,
  `compose.yml`, and `helm.yml`. Each lists only what it uses, and a test loads each one. The
  wizard also downloads the language data of NLTK. The guide for pip keeps
  `memmachine-nltk-setup` for that.
- **`memmachine-compose.sh` goes too.** Without the editing, what is left of its 1,175 lines is
  copying two files, `docker compose up -d`, and other names for commands that Compose has,
  such as `stop` and `logs`. The guide has them, and they also work on Windows.
- **The image and `docker-compose.yml` no longer set `HOST`,** and `docker-compose.yml` passes
  only the variables that the example refers to. A test sends values with `$`, `&`, `#`,
  quotes, and a backslash through the environment and through `.env`, and checks that they
  arrive unchanged.
- **The example `.env` has its values in single quotes,** because Compose replaces a `$NAME` in
  the others. In single quotes, a `'` is written `\'`. Only a value that ends with a backslash
  needs double quotes, and there each `\`, `$`, and `"` needs a `\` before it.
- **The Helm chart passes on the file that it is given,**
  `--set-file config=sample_configs/helm.yml`, and has no settings of its own for it. It takes
  the name of a Secret for the variables. Its pods get a checksum of the file, so that a change
  restarts them. It doesn't today. A change in the Secret doesn't restart them, since the chart
  sees only its name, and the guide says so.
- **What Compose and the chart start themselves has to match the file:** the port of the
  server, and the user, the password, and the database of their own PostgreSQL. A test compares
  the examples with both.
- **The documentation shows the examples as generated copies,** since Mintlify can't include a
  YAML file. A script writes them into the pages, and a test fails if a page is out of date. A
  guide for one provider shows only the entries that differ, and the test loads those too.
- **The installation test in CI** starts the server with `pip.yml` instead of the wizard.
- **The reference of all settings is generated** from the settings classes and their
  descriptions, so the examples don't explain options.
- **A default install without a file ([#1868])** can later use `pip.yml`, shipped in the
  package. It needs no second set of defaults.

## What changes for users

The pull request of each step says what its users have to do. This holds for all of them:

- **Stored data stays where it is.** The names inside the databases don't come from the file,
  so a new file moves and renames nothing. Whether a release can use the databases of an
  earlier one is another question. Today it can't: the install guide says to start from new
  ones, and [#2026] is about changing that.
- **Every change needs a restart.** That is a short break if there is one server, and a mistake
  in the file makes it last until it is corrected. With several replicas the others go on
  serving, except when a store or an embedder changes. `prepare --check` ([#2075]) can try a
  new file before the restart, since it changes nothing.
- **What they get for it:** a mistake is reported with its line before any request arrives, the
  server never writes a key into the file, and the file says what is running.

## What the rules cost

- **A machine can need a variable that we forgot (rule 1).** Then something fails until the
  list has it. There is no way around the list, since that would be a switch.
- **`default-chain` keeps `AWS_*` for the whole process (rule 1).** Our own Bedrock entries
  with `keys` don't use it. But LiteLLM looks at it for every model on AWS, and the server
  can't see that, since only LiteLLM knows where a model runs. The reference says so at
  `default-chain`.
- **A library can know a place that we don't (rule 1).** Two are left in the home directory.
  `asyncpg` offers the client certificate in `~/.postgresql` if there is one, and has no switch
  for that. LiteLLM finds a saved login of Google's tools, for a model on Vertex AI. Our image
  has neither file.
- **A secret inside a map can't be recognized (rule 2).** In `extra_kwargs`, only the provider
  knows which names are secrets, so one that is written there as text is accepted. Guessing by
  the name would break rule 3. The reference says to use a reference there.
- **Another model with the same vector length isn't noticed (rule 7).** Vectors of two models
  can't be compared, so searches get worse without an error. Only a comparison with the last
  start could notice it, and the rule excludes that. The reference says at `model` that a new
  model needs a vector store that holds nothing yet. A new id for the same server isn't enough,
  since the names inside it are fixed. Another *length* isn't noticed at startup on `main`
  either: the server starts, and the first write fails. [#2073] compares the length of every
  vector store at startup. It can't for pgvector, whose column has no fixed length and takes
  both, until [#1729] ends that.
- **A memory that was off the list has a gap (rule 5).** Messages that were added meanwhile are
  in the server's records, but the memory never gets them in v2. In [#2153], a memory that
  comes back is a new one and starts from the first event.
- **Its data can outlive a project (rule 5).** Nothing deletes that memory's part of a project
  that is deleted meanwhile, even if the memory is listed again. The same holds for a project
  that was deleted up to `tombstone_retention_seconds` before, a day by default, since the
  memory's part is deleted only then. [#1878] reports this for the `enabled` flags. Those go,
  and what is left is this rule. `memmachine_partitions.md` says that the stores also clean up
  memories that are off, and has to change. In [#2153], a command takes a memory out and says
  which storage the operator then has to wipe.
- **Erasing that data takes stores of its own (rule 5).** An operator drops the memory's
  database and its vector store, which works only if nothing else uses them. In the example
  above, the database also has the server's records. That is a reason to give each memory its
  own.
- **Servers that share a machine without containers each need a port (rule 7).** The file is
  still the same for all, with `port: ${PORT}`. It is the one value that then differs, and the
  file shows it.
- **Every later rename breaks files (rule 4).** Settings can be renamed only in a breaking
  release, and the release notes are the only place that says so.

## Order of work

This document is agreed on first. Each step is one pull request, except where it says
otherwise, and leaves the server working.

1. **Remove `/config`:** all 16 routes, the code that saves the file for them, `Config` and
   `config resources` in the Python client, the models in `memmachine-common`,
   `--with-config-api`, and `MEMMACHINE_CONFIG_API`. The server uses one of those models,
   `ResourceStatus`, and keeps a copy until step 5. Closes [#1752], [#1973], and [#1926]. It is
   the first half of step 2 in [#2153]. Also corrects what `storage_preparation.md` and
   `health_probes.md` say about the configuration API. Version 0.4.0 of the client and of the
   server import those models and accept any `memmachine-common`, so whoever stays on 0.4.0 has
   to pin that package too, as [#2125] already says.
2. **One process for each server.**
3. **Remove the settings that are saved for a project or a set,** and name a project's semantic
   sets by its UUID.
   - **What goes:** a project's reranker, embedder, segmenter, deriver, and `enabled` flags,
     and a set's embedder, language model, and switched-off categories. The last ones change
     the file's `categories` for one set. Categories that somebody added to a set are data, and
     stay until v2 goes.
   - **Routes:** the four of `/memory/episodic`, `/memories/semantic/set/configure`, and
     `/memories/semantic/category/disable`.
   - **Creating a project:** both clients always send `reranker` and `embedder`, mostly empty.
     So an empty one is accepted, and one with a value answers 422 instead of being ignored.
   - **Semantic memory that a project already has isn't moved, on purpose.** The project starts
     with an empty one, and the old data stays in the store under the old name. A set that
     belongs to a whole organization keeps its name. One that was given another embedder than
     the file's has to be emptied before the upgrade, since vectors of two models can't be
     compared.
   - **The hosted platform's API** offers a project's reranker and embedder too
     (`docs/platform.openapi.json`), so whoever runs it has to know before this is released.
4. **Components take their settings objects.** One pull request for each kind of component. The
   old builders fill the new objects, as they fill `Params` today. Closes [#1723] with the last
   one.
5. **The new file.** The loader, which also clears the environment, the function that builds,
   the answers for memories that aren't listed, the clients' defaults, the examples, the
   documentation, the Helm chart, Compose, and the scripts in `evaluation/`. Deletes the old
   loader, `common/configuration/`, `common/resource_manager/`, the wizard, and the samples in
   the same change. Closes [#1889], [#2047], [#2048], [#2051], [#2008], [#1997], [#2046],
   [#2123], [#1600], [#1709], and [#1878]. Also corrects `memmachine_partitions.md`,
   `health_probes.md`, and the names of settings in the other design documents.
6. **The generated reference.**

Step 5 is large because the old loader and the new one can't both be in use. Steps 1 to 4 make
it smaller. Step 5 comes after [#2133], [#2162], and [#2163], which remove declarative memory
and the graph databases. [#1873] is closed by [#2133].

Seven open pull requests repair or test code that these steps delete: [#1846], [#1848],
[#1851], [#1930], [#2061], [#2076], and [#2141].

## Alternatives considered

- **Keep old files working,** with a list of renamed settings and warnings. It needs an
  exception to nearly every rule.
- **Repair the current loader in stages.** Each stage would keep the three jobs of one object
  for longer, and change the file's format several times.
- **A generator for the wizard, Compose, and the samples.** It is one more thing to keep in step
  with the settings, and a short example does the same.
- **`credentials` left out means a role,** or `semantic.vector_store` left out means the
  database. Then something that was forgotten looks like a decision.
- **Pass each library every value that it would look up,** and leave the environment alone. It
  doesn't work for `OPENAI_CUSTOM_HEADERS`, nor for LiteLLM.
- **Read the secret files again while the server runs.** It would save the restart after a
  change of a key. But a wrong key would show only during a request, each provider needs its
  own code for it, and the server would no longer read everything once. It can be added later
  without a change to the file.
- **An optional `api_key`.** A forgotten key would be found by the first request.
- **Keep several workers and give them a copy of the settings.** It suits a single machine, but
  keeps the metrics code and adds a copy of the secrets to protect.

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
[#1877]: https://github.com/MemMachine/MemMachine/issues/1877
[#1878]: https://github.com/MemMachine/MemMachine/issues/1878
[#1889]: https://github.com/MemMachine/MemMachine/issues/1889
[#1926]: https://github.com/MemMachine/MemMachine/issues/1926
[#1930]: https://github.com/MemMachine/MemMachine/pull/1930
[#1931]: https://github.com/MemMachine/MemMachine/pull/1931
[#1973]: https://github.com/MemMachine/MemMachine/issues/1973
[#1997]: https://github.com/MemMachine/MemMachine/issues/1997
[#2008]: https://github.com/MemMachine/MemMachine/issues/2008
[#2026]: https://github.com/MemMachine/MemMachine/issues/2026
[#2046]: https://github.com/MemMachine/MemMachine/issues/2046
[#2047]: https://github.com/MemMachine/MemMachine/issues/2047
[#2048]: https://github.com/MemMachine/MemMachine/issues/2048
[#2051]: https://github.com/MemMachine/MemMachine/issues/2051
[#2061]: https://github.com/MemMachine/MemMachine/pull/2061
[#2073]: https://github.com/MemMachine/MemMachine/pull/2073
[#2075]: https://github.com/MemMachine/MemMachine/pull/2075
[#2076]: https://github.com/MemMachine/MemMachine/pull/2076
[#2123]: https://github.com/MemMachine/MemMachine/issues/2123
[#2124]: https://github.com/MemMachine/MemMachine/issues/2124
[#2125]: https://github.com/MemMachine/MemMachine/pull/2125
[#2133]: https://github.com/MemMachine/MemMachine/pull/2133
[#2141]: https://github.com/MemMachine/MemMachine/pull/2141
[#2153]: https://github.com/MemMachine/MemMachine/pull/2153
[#2162]: https://github.com/MemMachine/MemMachine/pull/2162
[#2163]: https://github.com/MemMachine/MemMachine/pull/2163
[fastapi]: https://fastapi.tiangolo.com/deployment/docker/
[owasp]: https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html
