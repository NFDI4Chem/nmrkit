import type { Spectrum1D } from '@zakodium/nmrium-core'

const NOISE = 5
const MAX_NEGATIVE = 0.05

/**
 * Whether a 1H spectrum that was processed from its FID has much signal below
 * zero. The automatic phase correction failed then, and picked peaks are not
 * reliable. Selective and NOE experiments have negative signals by design.
 */
export function isPhaseDoubtful(spectrum: Spectrum1D): boolean {
  const { info, filters, data } = spectrum
  if (info.nucleus !== '1H' || info.experiment !== '1d') return false
  if (!filters.some(({ name }) => name === 'phaseCorrection')) return false

  const sizes = Float64Array.from(data.re, Math.abs).sort()
  const limit = NOISE * sizes[sizes.length >> 1]
  let negative = 0
  let all = 0
  for (const value of data.re) {
    if (Math.abs(value) <= limit) continue
    all += Math.abs(value)
    if (value < 0) negative -= value
  }
  return all > 0 && negative / all > MAX_NEGATIVE
}
