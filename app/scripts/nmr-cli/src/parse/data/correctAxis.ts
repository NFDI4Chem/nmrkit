import type { Spectrum1D, Spectrum2D } from '@zakodium/nmrium-core'

/** An axis that the file says is this much narrower was cut by the spectrometer's software. */
const LEAST_CUT = 1.02

/**
 * JEOL Delta cuts the edges of a processed spectrum off. If the file does not
 * say so in x_sweep_clipped (Delta 4.3), the points are spread over the full
 * width, and all shifts are wrong. The header holds the shifts of both ends.
 * Returns whether the axis was changed.
 */
export function correctCutAxis(spectrum: Spectrum1D | Spectrum2D): boolean {
  const { info, meta, data, selector } = spectrum as any
  if (info.isFid || !selector?.files?.some(isJeol)) return false

  const [lefts, rights] = [meta?.dataAxisStart, meta?.dataAxisStop].map(
    value => (Array.isArray(value) ? value : [value]).map(Number)
  )
  const isCut = (axis: number, from: number, to: number) =>
    lefts[axis] > rights[axis] &&
    Math.abs(to - from) / (lefts[axis] - rights[axis]) > LEAST_CUT

  if (info.dimension === 1) {
    const { x } = data
    if (!isCut(0, x[0], x.at(-1))) return false

    const step = (lefts[0] - rights[0]) / (x.length - 1)
    data.x = x.map((_: number, i: number) => rights[0] + i * step)
    return true
  }
  let isChanged = false
  for (const part of Object.values<any>(data)) {
    if (isCut(0, part.minX, part.maxX)) {
      ;[part.minX, part.maxX] = [rights[0], lefts[0]]
      isChanged = true
    }
    if (isCut(1, part.minY, part.maxY)) {
      ;[part.minY, part.maxY] = [rights[1], lefts[1]]
      isChanged = true
    }
  }
  return isChanged
}

/**
 * TopSpin's vconv writes Varian signals as Bruker files, but they turn the other
 * way round, which mirrors the spectrum. Such a file still has the name of
 * Varian's standard pulse sequence.
 */
export function correctVarianSense({ info, selector }: Spectrum1D): boolean {
  const names = (selector?.files ?? []).map(file => file.split('/').pop())
  const isConverted =
    info.isFid &&
    String(info.pulseSequence).toLowerCase() === 's2pul' &&
    names.includes('acqus') &&
    names.includes('fid')
  if (!isConverted) return false

  info.reverse = !info.reverse as any
  return true
}

function isJeol(file: string) {
  return file.toLowerCase().endsWith('.jdf')
}

/**
 * Files converted by other programs can name the default nucleus 1H for the
 * processed spectrum (AXNUC in procs) of a 13C signal. NUC1 in acqus says what
 * was measured, unless the processed spectrum has another frequency, because
 * then it belongs to another signal.
 */
export function correctNucleus({ info, meta }: any): boolean {
  const measured = String(meta?.NUC1 ?? '').replaceAll(/[<>\s]/g, '')
  if (info?.dimension !== 1 || !/^\d+[A-Z][a-z]?$/.test(measured)) return false
  if (typeof info.nucleus !== 'string' || info.nucleus === measured) return false
  if (Math.abs(Number(meta.SF ?? meta.BF1) / Number(meta.BF1) - 1) > 0.001) {
    return false
  }

  info.nucleus = measured
  return true
}
