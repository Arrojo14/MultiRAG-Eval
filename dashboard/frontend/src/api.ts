import { useEffect, useState } from 'react'

export interface FetchState<T> {
  data: T | null
  error: string | null
  loading: boolean
}

/** Fetch JSON from the read-only API. */
async function getJson<T>(url: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error(`${response.status} ${url}`)
  return (await response.json()) as T
}

/** Build the query string of a run-scoped endpoint. */
export function runUrl(path: string, runId: string | null): string | null {
  return runId === null ? null : `${path}?run_id=${encodeURIComponent(runId)}`
}

/**
 * Load a GET endpoint; the previous data stays on screen while a new url loads.
 * A null url loads nothing.
 */
export function useFetch<T>(url: string | null): FetchState<T> {
  const [state, setState] = useState<FetchState<T>>({ data: null, error: null, loading: false })
  useEffect(() => {
    if (url === null) return
    const controller = new AbortController()
    setState((previous) => ({ ...previous, error: null, loading: true }))
    getJson<T>(url, controller.signal)
      .then((data) => setState({ data, error: null, loading: false }))
      .catch((error: Error) => {
        if (controller.signal.aborted) return
        setState((previous) => ({ ...previous, error: error.message, loading: false }))
      })
    return () => controller.abort()
  }, [url])
  return state
}
