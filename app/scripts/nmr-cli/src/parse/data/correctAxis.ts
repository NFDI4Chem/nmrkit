import type { Spectrum1D, Spectrum2D } from '@zakodium/nmrium-core'
import { getGyromagneticRatio } from 'nmr-processing'

import { addShift } from '../hints.js'

/** An axis that the file says is this much narrower was cut by the spectrometer's software. */
const LEAST_CUT = 1.02
/** ppm; the reference line of a well calibrated spectrum is not exactly at its shift */
const LEAST_SHIFT = 0.3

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
  const isConverted =
    info.isFid &&
    String(info.pulseSequence).toLowerCase() === 's2pul' &&
    isNamed(selector, 'acqus') &&
    isNamed(selector, 'fid')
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
 * then it belongs to another signal. Converted JEOL files name 1H even there,
 * and only the middle of the spectrum shows that it is 13C or 19F.
 */
export function correctNucleus({ info, meta }: any): boolean {
  const named = String(meta?.NUC1 ?? '').replaceAll(/[<>\s]/g, '')
  if (info?.dimension !== 1 || !/^\d+[A-Z][a-z]?$/.test(named)) return false
  if (typeof info.nucleus !== 'string') return false

  const measured = named === '1H' ? nucleusOfMiddle(middleOf(info)) : named
  if (info.nucleus === measured) return false

  const ratio = Number(meta.SF ?? meta.BF1) / Number(meta.BF1)
  if (Math.abs(ratio - 1) > 0.001 && !hasOtherFrequency(meta, measured)) {
    return false
  }
  info.nucleus = measured
  return true
}

/**
 * Some converted spectra have the frequency of another nucleus as SF in procs:
 * 13C with that of 1H, or the reverse. Their width in ppm is then four times too
 * small or too large.
 */
export function correctSqueezedAxis({ info, meta, data }: any): boolean {
  if (info.dimension !== 1 || info.isFid) return false
  const [left, sf, bf1] = [meta?.OFFSET, meta?.SF, meta?.BF1].map(Number)
  if (!Number.isFinite(left) || !hasOtherFrequency(meta, info.nucleus)) {
    return false
  }
  data.x = data.x.map((x: number) => left - ((left - x) * sf) / bf1)
  info.originFrequency = bf1
  info.baseFrequency = bf1
  return true
}

/**
 * The zero of some files is not where nmrium-core looks for it. The shift goes
 * into the shift filter, so that it can be taken back. Returns what was added.
 * - Varian: rfl and rfp hold where the reference line is. The carrier is only
 *   right if reffrq is the frequency at 0 ppm.
 * - JCAMP-DX of SpinWorks: the frequencies of the zero and the carrier are right.
 * - JCAMP-DX of Magritek raw signals: the middle is noted as the last point.
 * - Converted Bruker files: OFFSET can be the middle instead of the left edge.
 */
export function correctZero(
  { info, meta, data, filters, selector }: any,
  isMeasured = false
) {
  if (info.dimension !== 1) return 0

  let middle = middleOf(info)
  let right = Number.NaN
  if (isNamed(selector, 'procpar')) {
    const [rfl, rfp, width, reference] = ['rfl', 'rfp', 'sw', 'reffrq'].map(
      key => Number([meta?.[key]].flat()[0] ?? Number.NaN)
    )
    if (rfl && !isMeasured) right = ((rfp || 0) - rfl + width / 2) / reference
  } else if (String(meta?.ORIGIN).startsWith('SpinWorks') && info.isFt) {
    middle = (data.x[0] + data.x.at(-1)) / 2
    right = ((Number(meta.SFO1) - Number(meta.SF)) / Number(meta.SF)) * 1e6
  } else if (info.isFid && meta?.['.SHIFTREFERENCE']) {
    const carrier = ((Number(meta.BF1) - Number(meta.SF)) / Number(meta.SF)) * 1e6
    const noted = Number.parseFloat(
      String(meta['.SHIFTREFERENCE']).split(',').pop() ?? ''
    )
    // the reference is the middle, but the file puts it at the last point
    const isHalf =
      Math.abs(carrier - middle - info.spectralWidth / 2) <
      0.01 * info.spectralWidth
    if (isHalf && Math.abs(carrier - noted) < LEAST_SHIFT) right = carrier
  } else if (!info.isFid && isNamed(selector, '1r')) {
    const nearby = 0.01 * Number(info.spectralWidth)
    const left = data.x.at(-1)
    const isMiddle = [Number(meta?.OFFSET ?? Number.NaN), left].every(
      edge => Math.abs(edge - middle) < nearby
    )
    if (isMiddle) return moveZero(filters, (left - data.x[0]) / 2)
  }
  const shift = right - middle
  return Math.abs(shift) > LEAST_SHIFT ? moveZero(filters, shift) : 0
}

function moveZero(filters: any[], shift: number): number {
  addShift(filters, 'shiftX', shift)
  return shift
}

function middleOf(info: any): number {
  return Number(info.frequencyOffset) / Number(info.baseFrequency)
}

function nucleusOfMiddle(middle: number): string {
  if (middle > 60 && middle < 160) return '13C'
  return middle < -30 ? '19F' : '1H'
}

function hasOtherFrequency(meta: any, nucleus: string): boolean {
  const ratio = Number(meta?.SF) / Number(meta?.BF1)
  const own = getGyromagneticRatio(nucleus)
  return ['1H', '13C'].some(name => {
    const other = getGyromagneticRatio(name)
    if (name === nucleus || !other || !own) return false
    return Math.abs(ratio / Math.abs(other / own) - 1) < 0.01
  })
}

function isNamed(selector: any, name: string): boolean {
  return (selector?.files ?? []).some((file: string) => file.split('/').pop() === name)
}
