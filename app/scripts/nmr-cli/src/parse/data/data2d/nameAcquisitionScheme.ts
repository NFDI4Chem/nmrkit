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

const JEOL_ONE_ROW_PER_POINT =
  /^(cosy|cosy_pfg|dqf_cosy_pfg|hmbc|hmbc_pfg|hmqc)\.jxp$/
const JEOL_ECHO_ANTIECHO =
  /^(hsqc|hsqc_dec_en|ghsqcad|ghsqcad_auto|hsqcad|hsqcad_auto|ghmbcad|ghmbcad_auto)\.jxp$/

function isRawJeol({ info, selector }: Spectrum2D) {
  const files = (selector as { files?: string[] } | undefined)?.files ?? []
  return Boolean(info.isFid) && files.some(f => /\.jdf$/i.test(f))
}

/**
 * The JEOL reader does not say how the increments were taken. It follows from the
 * name of the pulse program for those that JEOL delivers. The phase-sensitive ones
 * that are not listed are transformed correctly without it.
 */
export function nameJeolScheme(spectrum: Spectrum2D) {
  const { acquisitionScheme, pulseSequence, reverse } = spectrum.info as {
    acquisitionScheme?: unknown
    pulseSequence?: unknown
    reverse?: boolean[]
  }
  if (acquisitionScheme || !isRawJeol(spectrum)) return

  const program = String(pulseSequence ?? '').toLowerCase()
  let found = {}
  if (JEOL_ONE_ROW_PER_POINT.test(program)) {
    found = { acquisitionScheme: 'notPhaseSensitive' }
  } else if (JEOL_ECHO_ANTIECHO.test(program)) {
    found = {
      acquisitionScheme: 'Echo-antiecho',
      reverse: [Boolean(reverse?.[0]), !reverse?.[1]],
    }
  }
  // the filters start again from originalInfo
  spectrum.info = { ...spectrum.info, ...found }
  const kept = spectrum as { originalInfo?: object }
  kept.originalInfo = { ...kept.originalInfo, ...found }
}

/** FnTYPE in acqus */
const BRUKER_NUS = 2

/**
 * Bruker data from before FnMODE existed do not say how the increments were taken,
 * and the JEOL reader puts the increments of non-uniform sampling side by side.
 * Where readIncrements did not find it elsewhere in the files, the position of
 * the peaks on the indirect axis is a guess.
 */
export function isIndirectAxisUnknown(spectrum: Spectrum2D) {
  const { info, selector, meta } = spectrum
  const { sampling = '', nuslist, FnTYPE } = (meta ?? {}) as {
    sampling?: unknown
    FnTYPE?: unknown
    nuslist?: number[]
  }
  if (isRawJeol(spectrum)) {
    return /^(nonuniform|nus)/i.test(String(sampling)) && !nuslist?.length
  }

  const { acquisitionScheme, isFid } = info as {
    acquisitionScheme?: unknown
    isFid?: boolean
  }
  // some archives keep the signal but not the list of the measured increments
  const isSparse = Number([FnTYPE].flat()[0]) === BRUKER_NUS
  if (isFid && isSparse && !nuslist?.length) return true

  // the reconstruction is for complex points, and TPPI has real ones
  if (isFid && nuslist?.length && /^tppi$/i.test(String(acquisitionScheme))) {
    return true
  }
  const files = (selector as { files?: string[] } | undefined)?.files ?? []
  return Boolean(
    isFid && !acquisitionScheme && files.some(f => /(^|\/)ser$/.test(f))
  )
}
