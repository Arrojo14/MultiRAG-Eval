/** Number formatting shared by the views. */

export const NO_VALUE = '-'

/** Format a 0-1 share as a percentage. */
export function pct(value: number | null | undefined): string {
  return value == null ? NO_VALUE : `${(value * 100).toFixed(1)}%`
}

/** Format a cost in USD, with more decimals for small amounts. */
export function usd(value: number | null | undefined): string {
  if (value == null) return NO_VALUE
  return `$${value.toFixed(value < 1 ? 4 : 2)}`
}

/** Format a duration given in milliseconds. */
export function ms(value: number | null | undefined): string {
  if (value == null) return NO_VALUE
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`
}

/** Format a token count. */
export function tokens(value: number | null | undefined): string {
  return value == null ? NO_VALUE : value.toLocaleString('en-US')
}

/** Format a retrieval score. */
export function score(value: number | null | undefined): string {
  return value == null ? NO_VALUE : value.toFixed(3)
}
