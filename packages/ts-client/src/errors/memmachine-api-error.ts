/**
 * Custom error class for MemMachine API errors.
 *
 * Used to represent errors returned by the MemMachine client methods.
 *
 * @extends Error
 * @param message - Error message describing the failure.
 * @param response - The status and parsed body of the server's answer, when the server answered.
 */
export class MemMachineAPIError extends Error {
  /**
   * The HTTP status code the server answered with. Unset when no answer
   * arrived, such as when the server could not be reached.
   */
  readonly status?: number

  /**
   * The server's response body, parsed from JSON when it is JSON. Unset when
   * no answer arrived. When `healthCheck()` gets a 503 from the MemMachine
   * server, it is a `HealthStatus` whose `stores` name the database that
   * failed; a 503 from a proxy in front of the server carries another body.
   */
  readonly body?: unknown

  constructor(message: string, response?: { status: number; body: unknown }) {
    super(message)
    this.name = 'MemMachineAPIError'
    if (response) {
      this.status = response.status
      this.body = response.body
    }
  }
}
