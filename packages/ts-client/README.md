# MemMachine REST Client

A unified TypeScript/Node.js SDK for MemMachine RESTful APIs, providing a consistent interface to manage memories.

## Installation

```bash
npm install @memmachine/client
```

## API Key

For the cloud service, sign in to [MemMachine Platform](https://console.memmachine.ai) to retrieve your API Key.

## Features

- Full memory lifecycle: create, list, search, and delete
- Configurable project management
- Server health monitoring
- Strongly typed API data structures (TypeScript)
- Unified error handling via `MemMachineAPIError`

## Usage Example

```typescript
import MemMachineClient, { MemMachineAPIError } from '@memmachine/client'

async function run() {
  const client = new MemMachineClient({ api_key: 'your_api_key' })

  // Create a MemMachineProject instance
  const project = client.project({ org_id: 'demo_org', project_id: 'demo_project' })

  // Create the project with config options on the MemMachine server if it does not exist
  // await project.create({ description: 'Demo Project' })

  // Create a MemMachineMemory instance for the project
  const memory = project.memory()

  try {
    // Add a memory
    await memory.add('I like pizza and pasta')

    // Search memories
    const result = await memory.search('What do I like to eat?')
    console.dir(result, { depth: null })

    // Search memories with options
    const agentResult = await memory.search('Summarize my preferences', {
      top_k: 20,
      agent_mode: true
    })
    console.dir(agentResult, { depth: null })
  } catch (err) {
    if (err instanceof MemMachineAPIError) {
      // Handle error
      console.error(err.message)
    }
  }
}

run()
```

## API Reference

### Main Classes

#### MemMachineClient

The core client for interacting with MemMachine RESTful APIs.

- `project()` — Create a MemMachineProject instance
- `getProjects(orgId)` — List projects in an organization
- `getMetrics()` — Retrieve Prometheus metrics from MemMachine server
- `healthCheck()` — Check that the MemMachine server is ready to serve requests (`/ready` under the base URL).
  When a required database does not answer, the server answers 503 and the call throws a `MemMachineAPIError`
  without retrying. When that 503 came from the MemMachine server, `err.body` is the `HealthStatus` listing each
  database and its status; a proxy in front of the server can answer 503 with another body, so check for `stores` first.

---

#### MemMachineProject

Provides methods to manage a project and access its associated memory.

- `memory()` — Create a MemMachineMemory instance for managing memories
- `create()` — Create the project in MemMachine
- `get()` — Retrieve the project from MemMachine
- `getEpisodicCount()` — Retrieve the count of episodic memories in the project
- `delete()` — Remove the project from MemMachine

---

#### MemMachineMemory

Provides methods to manage and interact with the memory in MemMachine.

- `add()` — Add a new memory to MemMachine
- `search()` — Search for memories in MemMachine
- `list()` — List memories in the current project
- `delete()` — Delete a memory from MemMachine
- `getContext()` — Retrieve the current memory context

### Error Handling

`MemMachineAPIError` — Custom error class for API errors. When the server answered, `status` holds the
HTTP status code and `body` the parsed response body.

### Types

**Configuration Types**

- `ClientOptions` — Options for initializing the main client
- `ProjectContext` — Represents the current project context
- `CreateProjectOptions` — Options for creating a project
- `MemoryContext` — Represents the current memory context
- `AddMemoryOptions` — Options for adding a memory
- `SearchMemoriesOptions` — Options for searching memories
- `ListMemoriesOptions` — Options for listing memories

**Data Types**

- `Project` — Represents a project entity in MemMachine
- `EpisodicMemory` — Represents an episode memory in MemMachine
- `SemanticMemory` — Represents a semantic memory in MemMachine
- `AddMemoryResult` — Result of adding a memory
- `SearchMemoriesResult` — Result of searching memories
- `HealthStatus` — Server readiness response, with the outcome of checking each database

**Value Types**

- `MemoryType` — Allowed values: 'episodic' | 'semantic'
- `MemoryProducerRole` — Allowed values: 'user' | 'assistant' | 'system'

## HTTPS proxy environments

When the client runs behind a TLS-terminating HTTPS proxy (e.g. corporate egress proxies, sandboxed CI runners), axios' default HTTP/HTTPS adapter can fail with errors like `stream has been aborted`. The client automatically selects Node's native `fetch` adapter when it detects `HTTPS_PROXY`, `HTTP_PROXY`, or their lowercase equivalents in the environment, because `fetch` (backed by undici) handles `CONNECT` tunneling through these proxies correctly.

You can also pin the adapter explicitly via the `adapter` option:

```typescript
// Force Node's fetch adapter regardless of env vars
const client = new MemMachineClient({ api_key: 'your_api_key', adapter: 'fetch' })

// Opt out of auto-detection and keep axios' default http adapter
const client = new MemMachineClient({ api_key: 'your_api_key', adapter: 'http' })
```

An explicit `adapter` value always wins over the env-var auto-detection. When no `adapter` is passed and no proxy env var is set, behavior is unchanged from axios' default.

## Examples

See [basic usage examples](../../../examples/ts_rest_client_demo/) for practical code demonstrating memory management, project operations, and error handling with the MemMachine REST Client.

## Development

1. Install dependencies:

```bash
npm install
```

2. Build the project:

```bash
npm run build
```

3. Run unit tests:

```bash
npm run test
```

4. Build docs:

```bash
npm run docs
```

## License

MemMachine REST Client is licensed under the [Apache-2.0 License](../../../LICENSE).
