import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'

import { MemMachineClient } from '@/client'
import { MemMachineAPIError } from '@/errors'

const PROXY_ENV_VARS = ['HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy'] as const

const READINESS_BODY = {
  status: 'unhealthy',
  service: 'memmachine',
  version: 'test',
  stores: [{ name: 'qdrant', kind: 'qdrant', status: 'unreachable', required: true }]
}

/**
 * Starts an HTTP server on localhost that answers each path from a script, the
 * last answer repeating once the earlier ones are used up. The client's real
 * axios instance and retry setup handle the requests, so a test can count them.
 */
async function startServer(answers: Record<string, [number, unknown][]>) {
  const paths: string[] = []
  const server = createServer((request, response) => {
    const path = request.url ?? ''
    paths.push(path)
    const queue = answers[path] ?? []
    const [status, body] = (queue.length > 1 ? queue.shift() : queue[0]) ?? [404, { detail: 'Not Found' }]
    response.writeHead(status, { 'Content-Type': 'application/json' })
    response.end(JSON.stringify(body))
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const { port } = server.address() as AddressInfo
  return {
    paths,
    client(max_retries: number) {
      const client = new MemMachineClient({
        base_url: `http://127.0.0.1:${port}`,
        max_retries,
        adapter: 'http'
      })
      client.client.defaults.proxy = false
      return client
    },
    close() {
      server.closeAllConnections()
      return new Promise<void>(resolve => server.close(() => resolve()))
    }
  }
}

describe('MemMachine Client', () => {
  afterEach(() => {
    jest.restoreAllMocks()
  })

  it('should initialize MemMachine Client correctly', () => {
    const client = new MemMachineClient({
      base_url: 'http://localhost:8080/api/v2',
      timeout: 30000,
      max_retries: 2
    })
    expect(client).toBeInstanceOf(MemMachineClient)
  })

  it('should get projects successfully', async () => {
    const client = new MemMachineClient({ api_key: 'test-api-key' })
    const mockProjects = [
      { org_id: 'org-1', project_id: 'project-1', live: true },
      { org_id: 'org-1', project_id: 'project-2', live: false }
    ]
    const post = jest.spyOn(client.client, 'post').mockResolvedValue({
      data: mockProjects
    })
    const projects = await client.getProjects('org-1')
    expect(projects).toEqual(mockProjects)
    expect(post).toHaveBeenCalledWith('/projects/list', { org_id: 'org-1' })
  })

  it('should handle error when getting projects', async () => {
    const client = new MemMachineClient({ api_key: 'test-api-key' })
    jest.spyOn(client.client, 'post').mockRejectedValue(new Error('Network Error'))

    await expect(client.getProjects('org-1')).rejects.toThrow('Failed to get projects')
  })

  it('should get metrics successfully', async () => {
    const client = new MemMachineClient({ api_key: 'test-api-key' })
    const mockMetrics = 'memmachine_requests_total 42'
    jest.spyOn(client.client, 'get').mockResolvedValue({
      data: mockMetrics
    })
    const metrics = await client.getMetrics()
    expect(metrics).toEqual(mockMetrics)
  })

  it('should handle error when getting metrics', async () => {
    const client = new MemMachineClient({ api_key: 'test-api-key' })
    jest.spyOn(client.client, 'get').mockRejectedValue(new Error('Network Error'))

    await expect(client.getMetrics()).rejects.toThrow('Failed to get metrics')
  })

  it('should perform health check successfully', async () => {
    const client = new MemMachineClient({ api_key: 'test-api-key' })
    const get = jest.spyOn(client.client, 'get').mockResolvedValue({
      data: { status: 'healthy' }
    })
    const result = await client.healthCheck()
    expect(result).toEqual({ status: 'healthy' })
    expect(get).toHaveBeenCalledWith('/ready', expect.anything())
  })

  it('should handle error when performing health check', async () => {
    const client = new MemMachineClient({ api_key: 'test-api-key' })
    jest.spyOn(client.client, 'get').mockRejectedValue(new Error('Network Error'))

    await expect(client.healthCheck()).rejects.toThrow('Failed to check health status')
  })

  describe('Retries against a local server', () => {
    // A retry waits about 2 s, so each test allows one retry at most.
    const RETRY_TEST_TIMEOUT = 10000

    it(
      'should not retry a 503 from /ready and should expose its body on the error',
      async () => {
        const server = await startServer({ '/ready': [[503, READINESS_BODY]] })
        try {
          const error = await server
            .client(1)
            .healthCheck()
            .catch((thrown: unknown) => thrown)
          expect(error).toBeInstanceOf(MemMachineAPIError)
          expect(error).toMatchObject({ status: 503, body: READINESS_BODY })
          expect(server.paths).toEqual(['/ready'])
        } finally {
          await server.close()
        }
      },
      RETRY_TEST_TIMEOUT
    )

    it(
      'should keep retrying other error statuses from /ready',
      async () => {
        const server = await startServer({
          '/ready': [
            [502, { detail: 'Bad Gateway' }],
            [200, { status: 'healthy' }]
          ]
        })
        try {
          await expect(server.client(1).healthCheck()).resolves.toEqual({ status: 'healthy' })
          expect(server.paths).toEqual(['/ready', '/ready'])
        } finally {
          await server.close()
        }
      },
      RETRY_TEST_TIMEOUT
    )

    it(
      'should retry /ready no more than max_retries times',
      async () => {
        const server = await startServer({ '/ready': [[500, { detail: 'Internal Server Error' }]] })
        try {
          await expect(server.client(1).healthCheck()).rejects.toMatchObject({ status: 500 })
          expect(server.paths).toEqual(['/ready', '/ready'])
        } finally {
          await server.close()
        }
      },
      RETRY_TEST_TIMEOUT
    )

    it(
      'should keep retrying a 503 on other calls',
      async () => {
        const server = await startServer({ '/metrics': [[503, { detail: 'Service Unavailable' }]] })
        try {
          await expect(server.client(1).getMetrics()).rejects.toMatchObject({ status: 503 })
          expect(server.paths).toEqual(['/metrics', '/metrics'])
        } finally {
          await server.close()
        }
      },
      RETRY_TEST_TIMEOUT
    )
  })

  describe('HTTP adapter configuration', () => {
    const savedEnv: Record<string, string | undefined> = {}

    beforeEach(() => {
      for (const key of PROXY_ENV_VARS) {
        savedEnv[key] = process.env[key]
        delete process.env[key]
      }
    })

    afterEach(() => {
      for (const key of PROXY_ENV_VARS) {
        if (savedEnv[key] === undefined) {
          delete process.env[key]
        } else {
          process.env[key] = savedEnv[key]
        }
      }
    })

    it('should forward an explicit adapter option to axios', () => {
      const client = new MemMachineClient({ adapter: 'fetch' })
      expect(client.client.defaults.adapter).toBe('fetch')
    })

    it('should auto-select the fetch adapter when HTTPS_PROXY is set', () => {
      process.env.HTTPS_PROXY = 'http://proxy.example:3128'
      const client = new MemMachineClient()
      expect(client.client.defaults.adapter).toBe('fetch')
    })

    it('should let an explicit adapter override a detected proxy env var', () => {
      process.env.HTTPS_PROXY = 'http://proxy.example:3128'
      const client = new MemMachineClient({ adapter: 'http' })
      expect(client.client.defaults.adapter).toBe('http')
    })

    it('should not force the fetch adapter when no proxy env var is present', () => {
      const client = new MemMachineClient()
      expect(client.client.defaults.adapter).not.toBe('fetch')
    })
  })
})
