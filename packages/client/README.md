# MemMachine Client

The `memmachine-client` package provides a Python client for the MemMachine server.

## Installation

```bash
pip install memmachine-client
```

For development from the MemMachine monorepo:

```bash
pip install -e packages/client
```

## Quick start

```python
from memmachine_client import MemMachineClient

with MemMachineClient(base_url="http://localhost:8080") as client:
    project = client.get_or_create_project(
        org_id="my-org",
        project_id="my-agent",
    )
    memory = project.memory(
        metadata={
            "user_id": "user123",
            "agent_id": "my-agent",
            "session_id": "session456",
        }
    )

    memory.add("I like pizza", role="user", metadata={"type": "preference"})
    result = memory.search("What food do I like?")
    print(result.content)
```

Create a `Project` with `create_project`, retrieve one with `get_project`, or use `get_or_create_project` to retrieve it when present and create it otherwise. Call `project.memory(metadata=...)` to create a `Memory` object scoped to that project and context metadata.

`Memory.add` adds an episode. `Memory.search` returns a `SearchResult` model whose `content` has episodic and semantic results when available. The `Memory` object also provides methods for deleting episodic and semantic memories by ID.

## Client options

```python
client = MemMachineClient(
    base_url="http://localhost:8080",  # required
    api_key="your-api-key",            # optional
    timeout=30,                         # seconds
    max_retries=3,
)
```

Pass `base_url` explicitly; omitting it raises `ValueError`. `api_key` sets a bearer authorization header when provided. `timeout` is the default request timeout, and `max_retries` configures retries for selected transient HTTP statuses.

The client supports `with` and closes its HTTP session when the block exits. `health_check()` requests `/api/v2/ready` and returns the server's readiness response.
