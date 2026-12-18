# Guide for AI Assistants - Using MemMachine

This guide helps AI coding assistants (like Cursor, Claude Code, Codex, etc.) understand how to help developers integrate MemMachine into their applications. MemMachine is an open-source memory layer for AI agents that enables applications to learn, store, and recall data and preferences from past sessions.

## Project Overview

MemMachine provides two types of memory:

- **Episodic Memory**: Stores conversational episodes (messages, interactions) in a graph database (Neo4j). Supports both short-term (recent context) and long-term (summarized) storage.
- **Semantic Memory**: User-specific facts, preferences, and knowledge extracted from conversations. Uses vector embeddings for semantic search and is stored in PostgreSQL.

## Installation

MemMachine is **not a hosted service**. Users must run their own MemMachine server instance.

### Quick Installation (Docker - Recommended)

The easiest way to get started is using Docker with the provided compose script:

```bash
# Download and run the setup script
./memmachine-compose.sh

# The script will:
# - Check Docker installation
# - Create .env file if needed
# - Generate cfg.yml (or configuration.yml) with provider choice (OpenAI, Bedrock, or Ollama)
# - Set up API keys
# - Start all services (MemMachine, Neo4j, PostgreSQL)

# Other useful commands:
./memmachine-compose.sh stop      # Stop services
./memmachine-compose.sh restart   # Restart services
./memmachine-compose.sh logs      # View logs
./memmachine-compose.sh clean     # Remove all data and volumes
```

### Python Package Installation

Users can install MemMachine via pip:

```bash
# Install the full suite (client + server)
pip install memmachine

# Or install components separately:
pip install memmachine-client    # Just the Python client library
pip install memmachine-server   # Just the server

# For GPU support (if using local embedding models):
pip install "memmachine-server[gpu]"

# Providers outside the configuration wizard's defaults need their extra, e.g.
# PostgreSQL with Milvus, plus AWS Bedrock models:
pip install "memmachine-server[postgres,milvus,bedrock]"
```

The extras are `postgres`, `bedrock`, `cohere`, `sqlite-vec`, `qdrant`, `milvus`, `nebula`, `litellm`, `hnswlib` and `gpu`; the install guide lists the provider each one serves. A provider whose extra is missing fails with an error naming the extra to install. The Docker image includes every extra except `gpu`, `sqlite-vec` and `hnswlib`.

### Running the Server

After installation, users can run the server:

```bash
# Using the Python package. Both commands read the configuration file named
# by MEMORY_CONFIG, or else ~/.config/memmachine/cfg.yml, or else cfg.yml in
# the working directory.

# Create the schema of the configured databases before starting the server.
memmachine-server prepare

# Start the server.
memmachine-server

# Or if using Docker, the compose script handles this automatically
```

## API Structure

### REST API v2

The v2 API uses a project-based model where all operations are scoped to an organization and project:

**Base URL**: `http://localhost:8080/api/v2`

**Key Endpoints**:

- `POST /api/v2/projects` - Create a new project
- `POST /api/v2/projects/get` - Get project information
- `POST /api/v2/projects/list` - List projects in an organization
- `POST /api/v2/projects/delete` - Delete a project
- `POST /api/v2/memories` - Add memories (episodes)
- `POST /api/v2/memories/search` - Search memories
- `POST /api/v2/memories/episodic/delete` - Delete episodic memories
- `POST /api/v2/memories/semantic/delete` - Delete semantic memories
- `GET /api/v2/live` - Liveness check, answers whenever the server runs
- `GET /api/v2/ready` - Readiness check, answers 503 when a database a default request needs does not answer, and 200 with status `degraded` when only another configured database fails
- `GET /api/v2/metrics` - Prometheus metrics endpoint

## Python SDK Usage

The Python SDK provides a convenient interface for interacting with MemMachine. Here's how users typically use it:

### Basic Setup

```python
from memmachine_client import MemMachineClient

# Initialize client
client = MemMachineClient(base_url="http://localhost:8080")

# Create or get a project
# Note: description, embedder, and reranker are optional
# - description defaults to "" (empty string)
# - embedder defaults to "" (uses server's configured default)
# - reranker defaults to "" (uses server's configured default)
project = client.create_project(
    org_id="my-org",
    project_id="my-project",
    description="My project description",  # Optional, defaults to ""
)

# Or get an existing project
project = client.get_project(org_id="my-org", project_id="my-project")
```

### Working with Memory

```python
# Create a memory interface for a specific context
memory = project.memory(
    metadata={
        "user_id": "user123",
        "agent_id": "agent456",
        "session_id": "session789",
        "group_id": "group1",
    },
)

# Add memories
# Note: Default values when not specified:
# - role defaults to an empty string
# - producer defaults to "user" on the server
# - produced_for defaults to an empty string
# - episode_type defaults to "message" on the server
# - metadata defaults to {}; project.memory metadata is merged into add metadata
# - timestamp is automatically set to current time
memory.add(
    content="I prefer Python over JavaScript",
    role="user",  # Optional, defaults to an empty string
    metadata={"type": "preference"},  # Optional, defaults to {}
)

memory.add(
    content="I understand you prefer Python",
    role="assistant",  # Optional, defaults to an empty string
)

# Search memories
# Note: Default values when not specified:
# - limit defaults to 10 (used as top_k)
# - expand_context defaults to 0
# - score_threshold defaults to None
# - agent_mode defaults to False
# - filter_dict defaults to None (metadata filters from project.memory context are applied)
results = memory.search(
    query="What are the user's preferences?",
    limit=10,  # Optional, defaults to 10
)

# Search returns a SearchResult model. Episodic results are at
# results.content.episodic_memory; semantic results are at
# results.content.semantic_memory.
```

### Memory Operations

```python
# Delete episodic memories
memory.delete_episodic(episodic_id="episode_123")
# Or delete multiple
memory.delete_episodic(episodic_ids=["ep1", "ep2"])

# Delete semantic memories
memory.delete_semantic(semantic_id="semantic_123")
# Or delete multiple
memory.delete_semantic(semantic_ids=["sem1", "sem2"])

# Get current context
context = memory.get_context()
# Returns: {"org_id": "...", "project_id": "...", "metadata": {...}}
```

## REST API Usage Examples

The following examples demonstrate how to use the MemMachine REST API v2 with `curl` commands. All examples assume the server is running at `http://localhost:8080`.

### Project Management

#### List Projects

List all projects in an organization:

```bash
curl -X POST "http://localhost:8080/api/v2/projects/list" \
  -H "Content-Type: application/json" \
  -d '{"org_id": "your-organization-id"}'
```

**Response**: Returns the organization and project IDs for projects in that organization.

#### Create a Project

Create a new project. Required fields: `org_id`, `project_id`. Optional fields: `description` (defaults to `""`), `config.embedder` (defaults to `""`, uses server default), `config.reranker` (defaults to `""`, uses server default).

```bash
curl -X POST "http://localhost:8080/api/v2/projects" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "description": "My project description",
    "config": {
      "embedder": "my-openai-embedder",
      "reranker": "my-rrf-reranker"
    }
  }'
```

**Response**: Returns the created project with its configuration.

#### Get Project Information

Retrieve information about an existing project:

```bash
curl -X POST "http://localhost:8080/api/v2/projects/get" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project"
  }'
```

**Response**: Returns the project details including description and configuration.

#### Delete a Project

Delete a project and all its associated memories:

```bash
curl -X POST "http://localhost:8080/api/v2/projects/delete" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project"
  }'
```

**Response**: Returns 204 No Content on success.

### Memory Operations

#### Add Memories

```bash
# Required fields: org_id, project_id, messages[].content
# Optional message fields:
# - producer (defaults to "user")
# - produced_for (defaults to "")
# - role (defaults to "")
# - timestamp (defaults to current time in UTC)
# - metadata (defaults to {})
# Optional request fields:
# - types (defaults to [] which means all memory types)
curl -X POST "http://localhost:8080/api/v2/memories" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "messages": [
      {
        "content": "I like pizza",
        "producer": "user123",
        "produced_for": "agent456",
        "role": "user",
        "timestamp": "2024-01-15T10:00:00Z",
        "metadata": {
          "type": "preference",
          "topic": "food"
        }
      }
    ]
  }'
```

#### Search Memories

Search for memories across episodic and semantic memory. Required fields: `org_id`, `project_id`, `query`. Optional fields: `top_k` (defaults to `10`), `filter` (defaults to `""`), `types` (defaults to `[]` which means all memory types), `agent_mode` (defaults to `false`; set to `true` to use retrieval-agent search. In agent mode, score-threshold filtering is not supported).

```bash
curl -X POST "http://localhost:8080/api/v2/memories/search" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "query": "What does the user like?",
    "top_k": 5,
    "types": ["episodic", "semantic"]
  }'
```

**Response**: Returns search results with `episodic_memory` and `semantic_memory` arrays.

**Example with filter**:

```bash
curl -X POST "http://localhost:8080/api/v2/memories/search" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "query": "user preferences",
    "top_k": 10,
    "filter": "metadata.user_id='user123'",
    "types": ["semantic"]
  }'
```

**Example with retrieval-agent mode**:

```bash
curl -X POST "http://localhost:8080/api/v2/memories/search" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "query": "user preferences",
    "top_k": 10,
    "types": ["episodic", "semantic"],
    "agent_mode": true
  }'
```

#### Delete Episodic Memories

Delete specific episodic memories by ID:

```bash
# Delete a single episodic memory
curl -X POST "http://localhost:8080/api/v2/memories/episodic/delete" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "episodic_id": "episode_123"
  }'
```

**Delete multiple episodic memories**:

```bash
curl -X POST "http://localhost:8080/api/v2/memories/episodic/delete" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "episodic_ids": ["episode_123", "episode_456", "episode_789"]
  }'
```

**Response**: Returns 204 No Content on success.

#### Delete Semantic Memories

Delete specific semantic memories by ID:

```bash
# Delete a single semantic memory
curl -X POST "http://localhost:8080/api/v2/memories/semantic/delete" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "semantic_id": "semantic_123"
  }'
```

**Delete multiple semantic memories**:

```bash
curl -X POST "http://localhost:8080/api/v2/memories/semantic/delete" \
  -H "Content-Type: application/json" \
  -d '{
    "org_id": "my-org",
    "project_id": "my-project",
    "semantic_ids": ["semantic_123", "semantic_456"]
  }'
```

**Response**: Returns 204 No Content on success.

### Utility Endpoints

#### Health Check

Check if the MemMachine server is running and healthy:

```bash
curl -X GET "http://localhost:8080/api/v2/ready"
```

**Response**: Returns server health status.

#### Metrics

Get Prometheus metrics (useful for monitoring):

```bash
curl -X GET "http://localhost:8080/api/v2/metrics"
```

**Response**: Returns Prometheus-formatted metrics.

Set `server.metrics_port` to also serve them on a port of their own. That
endpoint answers from its own thread rather than the event loop, so a busy
server still answers scrapes, and with `MEMMACHINE_WORKERS` above 1 it reports
every worker.

These metrics show how close the server is to saturation:

| Metric | Type | Meaning |
|--------|------|---------|
| `event_loop_lag_seconds` | Histogram | How late each worker's event loop ran a callback it scheduled 100 ms ahead, sampled continuously. `rate(event_loop_lag_seconds_sum[1m])` divided by the number of workers is the fraction of time the loops ran behind. |
| `db_client_connection_count{pool_name, state="used"}` | Gauge | Connections checked out of a relational database's pool, summed over the worker processes. With `MEMMACHINE_WORKERS` above 1, a worker that crashes keeps its last count in the sum until the server restarts. `pool_name` is the database's name under `resources.databases`. |
| `db_client_connection_wait_time_seconds{pool_name}` | Histogram | Time each checkout took to get a connection from the pool, including checkouts that failed. |

## Common Integration Patterns

### Pattern 1: Chatbot with Memory

```python
from memmachine_client import MemMachineClient

client = MemMachineClient(base_url="http://localhost:8080")
project = client.get_project(org_id="my-org", project_id="chatbot-project")


def handle_user_message(user_id: str, session_id: str, message: str):
    # Create memory context for this user/session
    memory = project.memory(metadata={"user_id": user_id, "session_id": session_id})

    # Store user message
    memory.add(content=message, role="user")

    # Search for relevant context
    context = memory.search(query=message, limit=5)

    # Build prompt with context
    prompt = build_prompt_with_context(message, context)

    # Get AI response (using your LLM)
    response = get_llm_response(prompt)

    # Store assistant response
    memory.add(content=response, role="assistant")

    return response
```

### Pattern 2: Multi-User Group Chat

```python
def handle_group_message(group_id: str, user_id: str, message: str):
    memory = project.memory(
        metadata={"group_id": group_id, "user_id": user_id, "session_id": f"group-{group_id}"}
    )

    # Store message
    memory.add(content=message, role="user")

    # Search for group context
    context = memory.search(query=message, limit=10)

    # Process with context...
    return process_group_message(message, context)
```

### Pattern 3: User Preference Learning

```python
def learn_user_preference(user_id: str, preference: str, category: str):
    memory = project.memory(metadata={"user_id": user_id})

    # Store the preference as an episode with searchable metadata.
    memory.add(
        content=preference,
        role="user",
        metadata={"category": category, "type": "preference"},
    )


def get_user_preferences(user_id: str, category: str = None):
    memory = project.memory(metadata={"user_id": user_id})

    query = f"user preferences"
    if category:
        query += f" about {category}"

    results = memory.search(query=query, limit=20)
    return results.content.semantic_memory
```

## Data Types and Structures

`Memory.add()` accepts message content, role, producer and recipient identifiers, an optional episode type, metadata, and timestamp. It returns a list of `AddMemoryResult` objects, each with a `uid`.

`Memory.search()` returns a `SearchResult` model. Episodic results are available at `result.content.episodic_memory`, with short-term and long-term episodes in separate fields. Semantic results are available at `result.content.semantic_memory`.

## Error Handling

Common HTTP status codes:

- **200 OK**: Request successful
- **201 Created**: Resource created successfully
- **400 Bad Request**: Invalid request data or missing required fields
- **404 Not Found**: Resource not found (e.g., project doesn't exist)
- **422 Unprocessable Entity**: Validation error
- **500 Internal Server Error**: Server-side error
- **503 Service Unavailable**: A required store is unavailable (check `/api/v2/ready`)

Always check response status and handle errors appropriately:

```python
import requests

try:
    response = requests.post(url, json=data)
    response.raise_for_status()  # Raises exception for 4xx/5xx status codes
    return response.json()
except requests.HTTPError as e:
    if e.response.status_code == 404:
        # Handle not found
        pass
    elif e.response.status_code == 400:
        # Handle bad request
        pass
    else:
        # Handle other errors
        pass
```

## Default Values Summary

### Project Creation
- `description`: Defaults to `""` (empty string)
- `config.embedder`: Defaults to `""` (uses server's configured default embedder)
- `config.reranker`: Defaults to `""` (uses server's configured default reranker)

### Memory.add() (Python SDK)
- `role`: Defaults to an empty string
- `producer`: If omitted, the server uses its default (`"user"`)
- `produced_for`: If omitted, the server uses its default (empty string)
- `episode_type`: Optional; the server defaults it to `"message"`
- `memory_types`: If omitted, the server adds the message to episodic and semantic memory
- `metadata`: Defaults to `{}`; metadata passed to `project.memory()` is merged with per-call metadata
- `timestamp`: If omitted, the server uses the current UTC time

### Memory.search() (Python SDK)
- `limit`: Defaults to `10` (used as `top_k` in API)
- `expand_context`: Defaults to `0`
- `score_threshold`: Defaults to `None` (no threshold filtering)
- `agent_mode`: Defaults to `False`
- `filter_dict`: Defaults to `None`; metadata filters from the `Memory` object's context metadata are automatically applied

### REST API v2 Defaults
- **Add Memories**: `producer` defaults to `"user"`, `produced_for` defaults to `""`, `role` defaults to `""`, `timestamp` defaults to current time, `metadata` defaults to `{}`, `types` defaults to `[]` (all memory types)
- **Search Memories**: `top_k` defaults to `10`, `filter` defaults to `""`, `types` defaults to `[]` (all memory types), `agent_mode` defaults to `false`

## Best Practices

1. **Always use projects**: The v2 API requires `org_id` and `project_id`. Use projects to isolate different applications or environments.

2. **Set explicit user IDs**: Always provide explicit `user_id` values for proper memory isolation. Never rely on defaults in production.

3. **Use appropriate roles**: Specify `role="user"` for user messages, `role="assistant"` for AI responses, and `role="system"` for system messages. The Python client and REST API default the role to an empty string.

4. **Search before responding**: Query memory for relevant context before generating responses to provide personalized, context-aware answers.

5. **Store important information**: Store user preferences, facts, and important conversation points to build up a knowledge base over time.

6. **Use metadata effectively**: Add relevant metadata to memories for better filtering and organization:
   ```python
   memory.add(
       content="I work at Acme Corp",
       role="user",
       metadata={"type": "fact", "category": "employment", "verified": True},
   )
   ```

7. **Check readiness**: Use `/api/v2/ready` to check whether the stores required for requests are available.

8. **Handle timeouts**: Set appropriate timeouts for API calls, especially for search operations which may take longer.

## Configuration

MemMachine is configured via a YAML file. The file can be named `cfg.yml` (recommended in documentation) or `configuration.yml` (used in Docker setups). Key sections include:

- **`resources.databases`**: Database connections (Neo4j for episodic, PostgreSQL for semantic)
- **`resources.embedders`**: Embedding model configurations (OpenAI, AWS Bedrock, Ollama, etc.)
- **`resources.language_models`**: LLM configurations for summarization and extraction
- **`episodic_memory`**: Episodic memory settings (short-term and long-term)
- **`semantic_memory`**: Semantic memory settings

Users typically configure this file when setting up their server. The Docker compose script can help generate it.

## Examples and Resources

- **Documentation**: [https://docs.memmachine.ai](https://docs.memmachine.ai)
- **API Reference**: [https://docs.memmachine.ai/api_reference](https://docs.memmachine.ai/api_reference)
- **Examples Directory**: Check the `examples/` directory in the repository for complete integration examples:
  - `examples/crm/` - CRM agent with memory
  - `examples/financial_analyst/` - Financial analysis agent
  - `examples/health_assistant/` - Healthcare assistant
  - `examples/writing_assistant/` - Writing assistant
  - `examples/frontend/` - Web frontend integration

## Summary

When helping users integrate MemMachine:

1. **Installation**: Guide users to install via `pip install memmachine` or use Docker with `./memmachine-compose.sh`
2. **Server Setup**: Ensure the MemMachine server is running (default: `http://localhost:8080`)
3. **Project Creation**: Help users create projects using `client.create_project(org_id, project_id)`
4. **Memory Operations**: Show how to use `memory.add()` to store and `memory.search()` to retrieve context
5. **Context Management**: Explain how to use `user_id`, `agent_id`, `session_id` for proper memory isolation
6. **Error Handling**: Implement proper error handling for API calls
7. **Best Practices**: Encourage searching before responding and storing important information

MemMachine enables AI applications to remember past interactions, learn user preferences, and provide personalized, context-aware responses across sessions.
