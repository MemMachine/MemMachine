import { AxiosError } from 'axios'

import { MemMachineAPIError } from './memmachine-api-error'

/**
 * Throws a MemMachineAPIError with a formatted message based on the provided error and context.
 *
 * When the server answered, the error also carries the response's status and body.
 *
 * @param error - The original error object or value to handle.
 * @param message - Contextual message describing the operation or error source.
 * @throws {MemMachineAPIError} Always throws a wrapped error with context information.
 */
export function handleAPIError(error: unknown, message: string): never {
  const response =
    error instanceof AxiosError && error.response
      ? { status: error.response.status, body: error.response.data }
      : undefined
  if (error instanceof AxiosError && error.response?.data?.detail) {
    throw new MemMachineAPIError(`${message}: ${error.message} - ${error.response.data.detail}`, response)
  }
  if (error instanceof Error) {
    throw new MemMachineAPIError(`${message}: ${error.message}`, response)
  }
  throw new MemMachineAPIError(`${message}: ${JSON.stringify(error)}`)
}
