import axios, { type AxiosError, type AxiosInstance } from 'axios'
import axiosRetry from 'axios-retry'

import { handleAPIError } from '@/errors'
import { MemMachineProject, type Project, type ProjectContext } from '@/project'
import { VERSION } from '@/version'
import type { ClientOptions, HealthStatus } from './memmachine-client.types'

function hasProxyEnv(): boolean {
  if (typeof process === 'undefined' || !process.env) return false
  const { HTTPS_PROXY, HTTP_PROXY, https_proxy, http_proxy } = process.env
  return Boolean(HTTPS_PROXY || HTTP_PROXY || https_proxy || http_proxy)
}

function shouldRetry(error: AxiosError): boolean {
  return (
    axiosRetry.isNetworkOrIdempotentRequestError(error) ||
    (typeof error?.response?.status === 'number' && [429, 500, 502, 503, 504].includes(error.response.status))
  )
}

/**
 * Main API client for interacting with the MemMachine RESTful service.
 *
 * Provides a unified API for memory management, project operations, and server health checks.
 *
 * @remarks
 * Optional {@link ClientOptions}:
 * - `base_url` (default: 'https://api.memmachine.ai/v2')
 * - `api_key`
 * - `timeout` (default: 60000 ms)
 * - `max_retries` (default: 3)
 *
 * Features:
 * - Manage memories using MemMachineMemory instances
 * - Manage projects using MemMachineProject instances
 * - List projects from the MemMachine server
 * - Perform server health checks
 *
 * @example
 * ```typescript
 * import MemMachineClient from '@memmachine/client'
 *
 * async function run() {
 *   const client = new MemMachineClient({ api_key: 'your_api_key' })
 *   const project = client.project({ org_id: 'your_org_id', project_id: 'your_project_id' })
 *   const memory = project.memory()
 *   console.log(memory.getContext())
 *
 *   const projects = await client.getProjects('your_org_id')
 *   console.dir(projects, { depth: null })
 *
 *   const metrics = await client.getMetrics()
 *   console.log(metrics)
 *
 *   const healthStatus = await client.healthCheck()
 *   console.dir(healthStatus, { depth: null })
 * }
 *
 * run()
 * ```
 *
 * @param options - Configuration options for the client, see {@link ClientOptions}.
 */
export class MemMachineClient {
  client: AxiosInstance

  constructor(options?: ClientOptions) {
    const { base_url = 'https://api.memmachine.ai/v2', api_key, timeout, max_retries, adapter } = options ?? {}

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      'user-agent': `memmachine-ts-client/${VERSION}`
    }
    if (api_key) {
      headers['Authorization'] = `Bearer ${api_key}`
    }

    const resolvedAdapter = adapter ?? (hasProxyEnv() ? 'fetch' : undefined)

    this.client = axios.create({
      baseURL: base_url,
      headers,
      timeout: timeout ?? 60000,
      ...(resolvedAdapter ? { adapter: resolvedAdapter } : {})
    })

    axiosRetry(this.client, {
      retries: max_retries ?? 3,
      retryDelay: (retryCount, error) => axiosRetry.exponentialDelay(retryCount, error, 1000),
      retryCondition: shouldRetry
    })
  }

  /**
   * Creates a MemMachineProject instance for managing a specific project.
   *
   * @param projectContext - Context options for the project.
   * @returns A MemMachineProject instance.
   */
  project(projectContext: ProjectContext): MemMachineProject {
    return new MemMachineProject(this.client, projectContext)
  }

  /**
   * Retrieves projects belonging to an organization.
   *
   * @param orgId - Organization whose projects to list.
   * @returns A promise that resolves to an array of Project objects.
   * @throws {@link MemMachineAPIError} if the request fails.
   */
  async getProjects(orgId: string): Promise<Project[]> {
    try {
      const response = await this.client.post('/projects/list', { org_id: orgId })
      return response.data
    } catch (error: unknown) {
      handleAPIError(error, 'Failed to get projects')
    }
  }

  /**
   * Retrieves Prometheus metrics from the MemMachine server.
   *
   * @returns A promise that resolves to the server metrics.
   * @throws {@link MemMachineAPIError} if the request fails.
   */
  async getMetrics(): Promise<string> {
    try {
      const response = await this.client.get('/metrics')
      return response.data
    } catch (error: unknown) {
      handleAPIError(error, 'Failed to get metrics')
    }
  }

  /**
   * Checks that the MemMachine server is ready to serve requests.
   *
   * Requests `/ready` under the base URL, which checks the databases the
   * server's memory configuration uses. It resolves while every required
   * database answers, with status `degraded` when an optional one does not.
   *
   * A 503 is not retried. When the MemMachine server answered it, a required
   * database does not answer, and the error's `body` is the same
   * {@link HealthStatus} a success gives, with status `unhealthy` and `stores`
   * naming the database that failed. A proxy in front of the server can answer
   * 503 with another body.
   *
   * @returns A promise that resolves to the server status and the outcome of checking each database.
   * @throws {@link MemMachineAPIError} if the request fails. When the server answered, the error's
   *   `status` is the HTTP status code and `body` the parsed response; on a 503, check that
   *   `body` has a `stores` array before reading it as a {@link HealthStatus}.
   */
  async healthCheck(): Promise<HealthStatus> {
    try {
      // /ready answers 503 with the store list; retrying it would only delay
      // the same answer, so the health check retries every other failure.
      const response = await this.client.get('/ready', {
        'axios-retry': { retryCondition: error => error.response?.status !== 503 && shouldRetry(error) }
      })
      return response.data
    } catch (error: unknown) {
      handleAPIError(error, 'Failed to check health status')
    }
  }
}
