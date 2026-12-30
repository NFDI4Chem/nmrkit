import type { Spectrum2D } from '@zakodium/nmrium-core'
import type { Zone } from '@zakodium/nmr-types'
import { LIMITS } from '../../hints.js'

const SAMPLED = 256 // rows and columns that are enough to measure the noise

const SAME_LINE = 0.005 // of the width of the axis
// Where each carbon has few cross peaks of about the same height, one that is
// this much lower than another in its row or column is a wiggle or t1 noise.
const EDGE = 0.08 // of the indirect axis
const LOWEST: Record<string, number> = { hsqc: 0.1, hmqc: 0.1 }

/**
 * Leave out zones that are noise. The detection compares with the strongest
 * signal only. The noise is measured for the whole spectrum, and for the row and
 * the column of the zone, because strong signals leave ridges of noise there.
 */
export function dropNoise(
  zones: Zone[],
  spectrum: Spectrum2D,
  aboveNoise = LIMITS.aboveNoise // standard deviations
): Zone[] {
  const { rr } = spectrum.data as any
  const { z, minX, maxX, minY, maxY } = rr
  const rows = z.length
  const columns = z[0].length
  const whole = sizeOfNoise(
    every(rows).flatMap(r => every(columns).map(c => z[r][c]))
  )
  const ofRow = remember(r => sizeOfNoise(every(columns).map(c => z[r][c])))
  const ofColumn = remember(c => sizeOfNoise(every(rows).map(r => z[r][c])))

  const measured = zones.map(zone => {
    const [signal] = zone.signals
    const c = index(signal.x.delta, minX, maxX, columns)
    const r = index(signal.y.delta, minY, maxY, rows)
    let height = 0
    for (let i = Math.max(0, r - 2); i <= Math.min(rows - 1, r + 2); i++) {
      for (let j = Math.max(0, c - 3); j <= Math.min(columns - 1, c + 3); j++) {
        height = Math.max(height, Math.abs(z[i][j]))
      }
    }
    return { zone, c, r, height }
  })
  const lowest = LOWEST[String(spectrum.info.experiment).toLowerCase()] ?? 0
  // Magnetisation that did not evolve appears at both ends of the indirect axis
  const isAxial = ({ c, r }: { c: number; r: number }) =>
    lowest > 0 &&
    Math.min(r, rows - 1 - r) < EDGE * rows &&
    measured.some(
      other =>
        Math.abs(other.c - c) < SAME_LINE * columns &&
        Math.abs(other.r - r) > (1 - 2 * EDGE) * rows
    )

  const signals = measured.filter(({ c, r, height }) => {
    const noise = Math.max(whole, ofRow(r), ofColumn(c))
    return height >= aboveNoise * noise && !isAxial({ c, r })
  })
  return signals
    .filter(
      ({ c, r, height }) =>
        !signals.some(
          other =>
            height < lowest * other.height &&
            (Math.abs(other.c - c) < SAME_LINE * columns ||
              Math.abs(other.r - r) < SAME_LINE * rows)
        )
    )
    .map(({ zone }) => zone)
}

function index(ppm: number, from: number, to: number, size: number) {
  const at = Math.round(((ppm - from) / (to - from)) * (size - 1))
  return Math.min(Math.max(at, 0), size - 1)
}

/** Up to SAMPLED numbers between 0 and size, at equal distances. */
function every(size: number) {
  const step = Math.max(Math.ceil(size / SAMPLED), 1)
  return Array.from({ length: Math.ceil(size / step) }, (_, i) => i * step)
}

function sizeOfNoise(values: number[]) {
  const sizes = Float64Array.from(values, Math.abs).sort()
  return sizes[sizes.length >> 1] / 0.6745
}

function remember(measure: (index: number) => number) {
  const known = new Map<number, number>()
  return (at: number) => {
    const value = known.get(at) ?? measure(at)
    known.set(at, value)
    return value
  }
}
