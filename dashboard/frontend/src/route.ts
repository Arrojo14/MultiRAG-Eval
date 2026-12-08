import { useSyncExternalStore } from 'react'

export type Route =
  | { view: 'comparison' }
  | { view: 'question'; questionId: string }
  | { view: 'preparation' }

const QUESTION_PREFIX = '#/q/'
/** The hash of the document preparation view. */
export const PREPARATION_HASH = '#/preparation'

function subscribe(onChange: () => void): () => void {
  window.addEventListener('hashchange', onChange)
  return () => window.removeEventListener('hashchange', onChange)
}

function parseRoute(hash: string): Route {
  if (hash === PREPARATION_HASH) return { view: 'preparation' }
  if (hash.startsWith(QUESTION_PREFIX)) {
    return { view: 'question', questionId: decodeURIComponent(hash.slice(QUESTION_PREFIX.length)) }
  }
  return { view: 'comparison' }
}

/** Return the hash of a question page. */
export function questionHref(questionId: string): string {
  return `${QUESTION_PREFIX}${encodeURIComponent(questionId)}`
}

/** Follow the URL hash: `#/` is the comparison, `#/q/{id}` a question page, `#/preparation` the preparation view. */
export function useRoute(): Route {
  const hash = useSyncExternalStore(subscribe, () => window.location.hash)
  return parseRoute(hash)
}
