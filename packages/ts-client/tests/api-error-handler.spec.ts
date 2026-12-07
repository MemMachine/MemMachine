import { AxiosError, type AxiosResponse, type InternalAxiosRequestConfig } from 'axios'

import { handleAPIError, MemMachineAPIError } from '@/errors'

describe('Handle API Error', () => {
  it('should throw MemMachineAPIError with message from AxiosError', () => {
    const mockAxiosResponse: AxiosResponse = {
      data: { detail: 'Extra detail' },
      status: 400,
      statusText: 'Bad Request',
      headers: {},
      config: { headers: {} } as InternalAxiosRequestConfig
    }
    const axiosError = new AxiosError(
      'Axios error',
      'ERR_BAD_REQUEST',
      undefined,
      undefined,
      mockAxiosResponse
    )
    expect(() => handleAPIError(axiosError, 'Context')).toThrow(MemMachineAPIError)
    expect(() => handleAPIError(axiosError, 'Context')).toThrow('Context: Axios error - Extra detail')
  })

  it('should keep the status and body of a response the server sent', () => {
    const body = { status: 'unhealthy', stores: [] }
    const mockAxiosResponse: AxiosResponse = {
      data: body,
      status: 503,
      statusText: 'Service Unavailable',
      headers: {},
      config: { headers: {} } as InternalAxiosRequestConfig
    }
    const axiosError = new AxiosError(
      'Request failed with status code 503',
      'ERR_BAD_RESPONSE',
      undefined,
      undefined,
      mockAxiosResponse
    )
    let thrown: unknown
    try {
      handleAPIError(axiosError, 'Context')
    } catch (error: unknown) {
      thrown = error
    }
    expect(thrown).toBeInstanceOf(MemMachineAPIError)
    expect(thrown).toMatchObject({
      message: 'Context: Request failed with status code 503',
      status: 503,
      body
    })
  })

  it('should leave the status and body unset when no response arrived', () => {
    let thrown: unknown
    try {
      handleAPIError(new Error('Network Error'), 'Context')
    } catch (error: unknown) {
      thrown = error
    }
    expect(thrown).toBeInstanceOf(MemMachineAPIError)
    expect((thrown as MemMachineAPIError).status).toBeUndefined()
    expect((thrown as MemMachineAPIError).body).toBeUndefined()
  })

  it('should leave the status and body unset for an AxiosError without a response', () => {
    let thrown: unknown
    try {
      handleAPIError(new AxiosError('Network Error', 'ERR_NETWORK'), 'Context')
    } catch (error: unknown) {
      thrown = error
    }
    expect(thrown).toBeInstanceOf(MemMachineAPIError)
    expect((thrown as MemMachineAPIError).message).toBe('Context: Network Error')
    expect((thrown as MemMachineAPIError).status).toBeUndefined()
    expect((thrown as MemMachineAPIError).body).toBeUndefined()
  })

  it('should construct MemMachineAPIError from a message alone', () => {
    const error = new MemMachineAPIError('Something failed')
    expect(error.message).toBe('Something failed')
    expect(error.status).toBeUndefined()
    expect(error.body).toBeUndefined()
  })

  it('should throw MemMachineAPIError with message from Error', () => {
    const error = new Error('Test error')
    expect(() => handleAPIError(error, 'Context')).toThrow(MemMachineAPIError)
    expect(() => handleAPIError(error, 'Context')).toThrow('Context: Test error')
  })

  it('should throw MemMachineAPIError with stringified error for other error', () => {
    const errorObj = { foo: 'bar' }
    expect(() => handleAPIError(errorObj, 'Context')).toThrow(MemMachineAPIError)
    expect(() => handleAPIError(errorObj, 'Context')).toThrow('Context: {"foo":"bar"}')
  })
})
