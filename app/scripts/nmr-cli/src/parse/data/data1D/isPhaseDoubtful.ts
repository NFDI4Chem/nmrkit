import type { Spectrum1D } from '@zakodium/nmrium-core'

import { isPlainProton } from './isPlainProton.js'

const NOISE = 5
const MAX_NEGATIVE = 0.05

/**
 * Whether a 1H spectrum that was processed from its FID has much signal below
 * zero. The automatic phase correction failed then, and picked peaks are not
 * reliable. Selective and NOE experiments have negative signals by design.
 */
export function isPhaseDoubtful(spectrum: Spectrum1D): boolean {
  const { info, filters, data } = spectrum
  if (!info.experiment || !isPlainProton(spectrum)) return false
  if (!filters.some(({ name }) => name === 'phaseCorrection')) return false

  return negativeShare(data.re) > MAX_NEGATIVE
}

/** How much of the signal lies below zero, from 0 to 1. */
export function negativeShare(values: Float64Array) {
  const sizes = Float64Array.from(values, Math.abs).sort()
  const limit = NOISE * sizes[sizes.length >> 1]
  let negative = 0
  let all = 0
  for (const value of values) {
    if (Math.abs(value) <= limit) continue
    all += Math.abs(value)
    if (value < 0) negative -= value
  }
  return all > 0 ? negative / all : 0
}
