/** The headline strict accuracy per arm: the corrected answer key (R22) when the run has one. */

import type { CorrectedKey, QualityArm } from './types'

export interface HeadlineAccuracy {
  arm: string
  accuracy: number
  ciLow: number
  ciHigh: number
  /** The original-key accuracy when `accuracy` is the corrected key's; null when it is the original. */
  original: number | null
}

/**
 * Give each arm's headline accuracy: the corrected key's for the arms it rescored, with the
 * original beside it; the original key's for the rest (a run without a corrected key, or an arm
 * the corrected-key run did not copy, such as the removed JEV arms).
 */
export function headlineAccuracy(quality: QualityArm[], correctedKey: CorrectedKey | null): HeadlineAccuracy[] {
  return quality.map((item) => {
    const corrected = correctedKey?.accuracy.find((row) => row.arm === item.arm)
    if (!corrected) {
      return { arm: item.arm, accuracy: item.accuracy_share, ciLow: item.ci_low_share, ciHigh: item.ci_high_share, original: null }
    }
    return {
      arm: item.arm,
      accuracy: corrected.corrected_accuracy_share,
      ciLow: corrected.corrected_ci_low_share,
      ciHigh: corrected.corrected_ci_high_share,
      original: corrected.original_accuracy_share,
    }
  })
}
