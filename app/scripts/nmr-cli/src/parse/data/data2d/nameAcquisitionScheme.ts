import type { Spectrum2D } from '@zakodium/nmrium-core'

const SIGN_CHANGING = new Set(['states-tppi', 'tppi'])

/**
 * In States-TPPI and TPPI data every other increment has the opposite sign.
 * nmr-processing undoes that only if the scheme is written in lower case, but the
 * Bruker reader writes 'States-TPPI'. The indirect axis is then off by half its
 * width. The scheme in the filter goes before the one in the info, and is stored
 * in the .nmrium file, so that a viewer transforms the signal the same way.
 */
export function nameAcquisitionScheme(spectrum: Spectrum2D) {
  const { acquisitionScheme } = spectrum.info as { acquisitionScheme?: unknown }
  const scheme = String(acquisitionScheme ?? '').toLowerCase()
  const filter = spectrum.filters.find(f => f.name === 'fftDimension2')
  if (!filter || !SIGN_CHANGING.has(scheme)) return

  filter.value = { ...(filter.value as object), acquisitionScheme: scheme }
}

/**
 * Bruker data from before FnMODE existed do not say how the increments were taken.
 * The position of the peaks on the indirect axis is a guess then.
 */
export function isIndirectAxisUnknown({ info, selector }: Spectrum2D) {
  const { acquisitionScheme, isFid } = info as {
    acquisitionScheme?: unknown
    isFid?: boolean
  }
  const files = (selector as { files?: string[] } | undefined)?.files ?? []
  return Boolean(
    isFid && !acquisitionScheme && files.some(f => /(^|\/)ser$/.test(f))
  )
}
