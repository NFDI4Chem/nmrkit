import type { Spectrum1D } from '@zakodium/nmrium-core'
import { xFindClosestIndex } from 'ml-spectra-processing'
import {
  mapRanges,
  updateRangesRelativeValues,
  xyAutoRangesPicking,
} from 'nmr-processing'

import { findSolvent, SOLVENTS, type Solvent } from '../solvents.js'

const LINE_WIDTH = 1.5 // Hz; smoothing by about the width of a line lifts weak lines out of the noise
const ABOVE_NOISE = 7 // standard deviations
const LEAST_HEIGHT = 0.02 // of the compound's strongest line; below are impurities
const SIDE_RANGE = 1 // ppm; carbon satellites and truncation wiggles lie this near to a strong line
const SIDE_HEIGHT = 0.01
const SOLVENT_RANGE = 6 // ppm; scales that were never calibrated are off by up to that
const VALLEY = 0.7 // a line on the flank of a stronger one must rise this clearly
const INSIDE_SOLVENT = 0.3 // height of shoulders and wiggles between the lines of a solvent
const BASELINE_WINDOW = 4 // ppm; wider than any signal
const REFERENCE = 0.5 // ppm around 0, for TMS

interface Line {
  delta: number
  height: number
  range: any
}

/**
 * Pick 13C peaks above the noise. A threshold that follows the strongest line, as for
 * protons, loses most of the compound if that line belongs to the solvent.
 */
export function detectCarbons(spectrum: Spectrum1D, solventName?: string) {
  const { info, data } = spectrum
  const frequency = info.originFrequency
  const { x } = data
  const hzPerPoint = (Math.abs(x[x.length - 1] - x[0]) * frequency) / x.length
  const ppmPerPoint = hzPerPoint / frequency
  const y = flatten(
    smooth(data.re, LINE_WIDTH / hzPerPoint),
    BASELINE_WINDOW / ppmPerPoint
  )
  const sigma = medianSize(y) / 0.6745
  if (!(sigma > 0)) return

  const found = xyAutoRangesPicking({ x, y }, {
    identifyNMRSolvent: false,
    peakPicking: {
      shape: { kind: 'lorentzian' },
      realTopDetection: true,
      maxCriteria: true,
      smoothY: false,
      sensitivity: 100,
      broadWidth: 0.05,
      broadRatio: 0.0025,
      noiseLevel: ABOVE_NOISE * sigma,
      minMaxRatio: 0,
      maxAbsoluteRatio: 0,
      direction: 'positive',
      frequency,
    },
    ranges: {
      nucleus: '13C',
      compile: false,
      frequency,
      integrationSum: 100,
      frequencyCluster: 0,
      clean: 0,
      keepPeaks: true,
      joinOverlapRanges: false,
    },
  } as any)
  const lines: Line[] = found
    .map((range: any) => ({
      range,
      delta: range.signals[0].delta,
      height: Math.max(...range.signals[0].peaks.map((p: any) => p.y)),
    }))
    .filter(
      ({ height, delta }: Line) =>
        height > ABOVE_NOISE * sigma &&
        // the baseline is not known at the very ends
        delta > Math.min(x[0], x[x.length - 1]) + BASELINE_WINDOW / 2 &&
        delta < Math.max(x[0], x[x.length - 1]) - BASELINE_WINDOW / 2
    )

  const solventRanges = findSolventRanges(
    lines,
    findSolvent(solventName ?? info.solvent),
    frequency
  )
  const kept = lines.filter(
    line =>
      Math.abs(line.delta) > REFERENCE &&
      standsOut(line, lines, solventRanges, x, y) &&
      ![...lines, ...solventRanges].some(
        other =>
          Math.abs(other.delta - line.delta) < SIDE_RANGE &&
          line.height < SIDE_HEIGHT * other.height
      )
  )
  const strongest = Math.max(0, ...kept.map(({ height }) => height))
  const ranges = [
    ...kept.filter(({ height }) => height >= LEAST_HEIGHT * strongest),
    ...solventRanges,
  ]
    .sort((a, b) => a.delta - b.delta)
    .map(({ range }) => range)

  spectrum.ranges.values = spectrum.ranges.values.concat(
    mapRanges(ranges, spectrum)
  )
  updateRangesRelativeValues(spectrum)
}

/** Whether the signal falls clearly between a line and a stronger one beside it. */
function standsOut(
  line: Line,
  lines: Line[],
  solventRanges: Line[],
  x: Float64Array,
  y: Float64Array
) {
  const at = xFindClosestIndex(x, line.delta)
  for (const other of [...lines, ...solventRanges]) {
    if (
      other.height <= line.height ||
      Math.abs(other.delta - line.delta) > SIDE_RANGE
    ) {
      continue
    }
    const to = xFindClosestIndex(x, other.delta)
    let valley = line.height
    for (let i = Math.min(at, to); i <= Math.max(at, to); i++) {
      if (y[i] < valley) valley = y[i]
    }
    if (valley > VALLEY * line.height) return false
  }
  return true
}

/** The solvent of the label or, if it does not show, another one: labels can be wrong or missing. */
function findSolventRanges(
  lines: Line[],
  stated: Solvent | undefined,
  frequency: number
) {
  if (stated) {
    const found = takeSolvent(lines, stated, frequency, 3)
    if (found.length > 0) return found
  }
  for (const other of SOLVENTS) {
    if (other === stated) continue
    const found = takeSolvent(lines, other, frequency, 1.6)
    if (found.length > 0) return found
  }
  return stated ? takeStrongest(lines, stated, frequency) : []
}

/** With a bad shim the lines of the solvent run into each other. Take them if they tower over the rest. */
function takeStrongest(lines: Line[], solvent: Solvent, frequency: number) {
  const groups = solvent.carbon.map(({ ppm, coupling, heights }) => {
    const reach = 1.5 + ((heights.length / 2) * coupling) / frequency
    return lines.filter(({ delta }) => Math.abs(delta - ppm) < reach)
  })
  const others = lines.filter(line => !groups.some(g => g.includes(line)))
  const next = Math.max(0, ...others.map(line => line.height))
  const taken: Line[] = []
  for (const group of groups) {
    if (group.length === 0) continue
    const strongest = group.reduce((a, b) => (a.height > b.height ? a : b))
    if (strongest.height < 3 * next) continue

    const rest = lines.filter(line => !group.includes(line))
    lines.splice(0, lines.length, ...rest)
    const signal = { ...strongest.range.signals[0], kind: 'nmrSolvent' }
    taken.push({
      ...strongest,
      range: { ...strongest.range, signals: [signal] },
    })
  }
  return taken
}

/** Take the lines of the solvent out of the list, and return them as one range for each multiplet. */
function takeSolvent(
  lines: Line[],
  solvent: Solvent,
  frequency: number,
  /** how much the heights may differ from those of the pattern */
  tolerance: number
): Line[] {
  const taken: Line[] = []
  let moved: number | undefined
  for (const { ppm, coupling, heights } of solvent.carbon) {
    const middle = (heights.length - 1) / 2
    const gap = coupling / frequency
    const slack = Math.max(gap * 0.12, 0.02)
    let best: { score: number; members: Line[]; delta: number } | undefined

    if (heights.length === 1) {
      // a single line proves nothing: take it only beside a multiplet that was found
      if (moved === undefined) continue
      const near = lines.filter(
        l => Math.abs(l.delta - ppm - (moved as number)) < 0.15
      )
      if (near.length > 0) {
        best = { score: 1, members: [near[0]], delta: near[0].delta }
      }
    } else {
      const reach = moved === undefined ? SOLVENT_RANGE : 0.3
      for (const centre of lines) {
        if (Math.abs(centre.delta - ppm - (moved ?? 0)) > reach) continue
        const members = heights.map((_, i) =>
          strongestNear(lines, centre.delta + (i - middle) * gap, slack)
        )
        // the outer lines of a septet can drown in the noise
        const needed = heights.length === 7 ? members.slice(1, -1) : members
        if (needed.some(line => !line)) continue
        const parts = members.flatMap((line, i) =>
          line && needed.includes(line) ? [line.height / heights[i]] : []
        )
        const score = Math.min(...parts)
        if (Math.max(...parts) > tolerance * score) continue
        if (!best || score > best.score) {
          best = {
            score,
            members: members.filter(line => line !== undefined),
            delta: centre.delta,
          }
        }
      }
    }
    if (!best) continue

    const { members, delta } = best
    moved ??= delta - ppm
    const from = Math.min(...members.map(({ range }) => range.from))
    const to = Math.max(...members.map(({ range }) => range.to))
    const peaks = members.flatMap(({ range }) => range.signals[0].peaks)
    const height = Math.max(...members.map(line => line.height))
    const rest = lines.filter(
      line =>
        !members.includes(line) &&
        !(
          line.delta > from - gap / 2 &&
          line.delta < to + gap / 2 &&
          line.height < INSIDE_SOLVENT * height
        )
    )
    lines.splice(0, lines.length, ...rest)
    taken.push({
      delta,
      height,
      range: {
        ...members[0].range,
        from,
        to,
        signals: [
          {
            ...members[0].range.signals[0],
            kind: 'nmrSolvent',
            delta,
            peaks,
          },
        ],
      },
    })
  }
  return taken
}

function strongestNear(lines: Line[], at: number, slack: number) {
  let found: Line | undefined
  for (const line of lines) {
    if (Math.abs(line.delta - at) > slack) continue
    if (!found || line.height > found.height) found = line
  }
  return found
}

/** Subtract a baseline: the medians of windows, joined by straight lines. */
function flatten(values: Float64Array, window: number) {
  const parts = Math.max(Math.round(values.length / window), 1)
  const size = values.length / parts
  const levels = Array.from({ length: parts }, (_, i) => {
    const part = values.slice(Math.floor(i * size), Math.floor((i + 1) * size))
    return part.sort()[part.length >> 1]
  })
  return values.map((value, i) => {
    const at = Math.min(Math.max(i / size - 0.5, 0), parts - 1)
    const left = Math.floor(at)
    const right = Math.min(left + 1, parts - 1)
    return value - levels[left] - (levels[right] - levels[left]) * (at - left)
  })
}

export function medianSize(values: ArrayLike<number>) {
  const sizes = Float64Array.from(values, Math.abs).sort()
  return sizes[sizes.length >> 1]
}

/** Smooth with a Gaussian that is `width` points wide at half height. */
function smooth(values: Float64Array, width: number) {
  const s = width / 2.355
  if (!(s > 0.4)) return values
  const reach = Math.ceil(3 * s)
  const weights = Float64Array.from({ length: 2 * reach + 1 }, (_, i) =>
    Math.exp(-((i - reach) ** 2) / (2 * s * s))
  )
  const sum = weights.reduce((a, b) => a + b, 0)
  const out = new Float64Array(values.length)
  for (let i = 0; i < values.length; i++) {
    let value = 0
    for (let k = -reach; k <= reach; k++) {
      const at = Math.min(Math.max(i + k, 0), values.length - 1)
      value += values[at] * weights[k + reach]
    }
    out[i] = value / sum
  }
  return out
}
