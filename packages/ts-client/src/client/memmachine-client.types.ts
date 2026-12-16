/**
 * Options for initializing the MemMachine Client.
 *
 * @property base_url - Base URL for the MemMachine server API (optional).
 * @property api_key - API key for authentication (optional).
 * @property timeout - Request timeout in milliseconds (optional).
 * @property max_retries - Maximum number of retry attempts for failed requests (optional).
 * @property adapter - Axios adapter to use for HTTP requests (optional).
 *   When unset, `'fetch'` is selected automatically if an HTTPS/HTTP proxy env var
 *   is detected (`HTTPS_PROXY`, `HTTP_PROXY`, `https_proxy`, or `http_proxy`);
 *   otherwise axios' default adapter is used.
 *   Set explicitly to opt in or out (e.g. `'fetch'` to force Node's native fetch,
 *   which handles CONNECT tunneling through TLS-terminating proxies correctly).
 */
export interface ClientOptions {
  base_url?: string
  api_key?: string
  timeout?: number
  max_retries?: number
  adapter?: 'http' | 'https' | 'fetch'
}

/**
 * Represents the readiness of the MemMachine server.
 *
 * The server answers 200 with status `healthy` when every checked database
 * answered, 200 with `degraded` when only optional databases failed, and 503
 * with `unhealthy` when a required one failed. Branch on the HTTP outcome;
 * `stores` says which database failed. On a 503 from the server,
 * `healthCheck()` throws a `MemMachineAPIError` whose `status` is 503 and
 * whose `body` has this shape; check for `stores` first, since a proxy in
 * front of the server can answer 503 with another body.
 *
 * @property status - `healthy`, `degraded`, or `unhealthy`.
 * @property service - Service name or identifier.
 * @property version - Server version string.
 * @property stores - The outcome of checking each database the server's memory configuration uses.
 *   - name: The name the database is configured under.
 *   - kind: The kind of database, such as `sql`, `neo4j`, or `qdrant`.
 *   - status: `ok`, `unreachable`, or `timeout`.
 *   - required: Whether creating a project uses the database, or an add or search uses it when it names no memory types and its project has the default configuration; only a required database that fails makes the server answer 503.
 */
export interface HealthStatus {
  status: string
  service: string
  version: string
  stores: {
    name: string
    kind: string
    status: string
    required: boolean
  }[]
}
