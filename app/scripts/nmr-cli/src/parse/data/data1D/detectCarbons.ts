import type { Spectrum1D } from '@zakodium/nmrium-core'
import { xFindClosestIndex } from 'ml-spectra-processing'
import {
  mapRanges,
  updateRangesRelativeValues,
  xyAutoRangesPicking,
} from 'nmr-processing'

import { flatten, medianSize } from './noise.js'
import { findSolvent, SOLVENTS, type Solvent } from '../solvents.js'

const LINE_WIDTH = 1.5 // Hz; smoothing by about the width of a line lifts weak lines out of the noise
const ABOVE_NOISE = 7 // standard deviations
const LEAST_HEIGHT = 0.03 // of the compound's strongest line; below are impurities
const SIDE_RANGE = 1 // ppm; carbon satellites and truncation wiggles lie this near to a strong line
const SIDE_HEIGHT = 0.01
const SOLVENT_RANGE = 6 // ppm; scales that were never calibrated are off by up to that
const VALLEY = 0.7 // a line on the flank of a stronger one must rise this clearly
const INSIDE_SOLVENT = 0.3 // height of shoulders and wiggles between the lines of a solvent
const TOWERS = 3 // times the next line
const SINGLE_NEAR = 0.3 // ppm; a solvent carbon without deuterium beside it
const SINGLE_REACH = 1.5 // ppm
const BASELINE_WINDOW = 4 // ppm; wider than any signal
const DOWN_ABOVE_NOISE = 10 // standard deviations; lines that point down need to be clearer
const DOWN_SHARE = 0.2 // of the weaker upward lines
const DOWN_WIDTH = 0.15 // ppm at which a line has fallen to less than half
const DOWN_CLEAR = 20 // standard deviations; without a telling pulse program two lines must reach it
const MOST_DOWN = 40 // more are noise or a wavy baseline
const SAME_LINE = 0.5 // ppm around an upward line, where a downward one comes from a wrong phase
const EDITED = /jmod|apt|deptq|dept(sp)?135/i
const CH_ONLY = /dept(sp)?90/i // what points down there is left over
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

  const lines = findLines(x, y, ABOVE_NOISE * sigma, frequency)

  const solvent = findSolvent(solventName ?? info.solvent)
  const pulseSequence = String(info.pulseSequence ?? '')
  const isEdited = EDITED.test(pulseSequence)
  const turned = y.map(value => -value)
  const downLines = CH_ONLY.test(pulseSequence)
    ? []
    : findLines(x, turned, DOWN_ABOVE_NOISE * sigma, frequency)
  const pickWith = (down: Line[], downSolvent: Line[]) => {
    const up = [...lines]
    const solventRanges =
      downSolvent.length > 0 && solvent
        ? takeStrongest(up, solvent, frequency) // C=O and CN can still point up
        : findSolventRanges(up, solvent, frequency)
    const kept = up.filter(
      line =>
        Math.abs(line.delta) > REFERENCE &&
        standsOut(line, up, solventRanges, x, y) &&
        ![...up, ...solventRanges].some(
          other =>
            Math.abs(other.delta - line.delta) < SIDE_RANGE &&
            line.height < SIDE_HEIGHT * other.height
        ) &&
        !downSolvent.some(
          other =>
            Math.abs(other.delta - line.delta) < SAME_LINE &&
            line.height < other.height / 4
        )
    )
    const strongest = highest(kept)
    const shown = kept.filter(
      ({ height }) => height >= LEAST_HEIGHT * strongest
    )
    const found = findDownward(
      { x, turned },
      { up: [...shown, ...solventRanges], down, downSolvent }
    )
    const compound = found.filter(
      ({ height }) =>
        height >= LEAST_HEIGHT * Math.max(strongest, highest(found))
    )
    const clear = compound.filter(
      line =>
        line.height > DOWN_CLEAR * sigma &&
        !downSolvent.some(
          ({ delta }) => Math.abs(delta - line.delta) < SIDE_RANGE
        )
    )
    const isTold = isEdited || clear.length >= 2
    return {
      isTold,
      ranges: [
        ...shown,
        ...solventRanges,
        ...(isTold && compound.length <= MOST_DOWN ? compound : []).map(
          turnDown
        ),
        ...downSolvent.map(turnDown),
      ],
    }
  }

  // The feet of a very strong solvent can reach further below zero than its top
  // above. It points down only if lines of the compound do so too.
  const rest = [...downLines]
  const downSolvent = findDownSolvent(lines, rest, solvent, frequency)
  let picked = pickWith(rest, downSolvent)
  if (downSolvent.length > 0 && !picked.isTold) picked = pickWith(rest, [])

  const ranges = picked.ranges
    .sort((a, b) => a.delta - b.delta)
    .map(({ range }) => range)

  spectrum.ranges.values = spectrum.ranges.values.concat(
    mapRanges(ranges, spectrum)
  )
  updateRangesRelativeValues(spectrum)
}

/** The lines that point up and are higher than `limit`. */
function findLines(
  x: Float64Array,
  y: Float64Array,
  limit: number,
  frequency: number
): Line[] {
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
      noiseLevel: limit,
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
  return found
    .map((range: any) => ({
      range,
      delta: range.signals[0].delta,
      height: Math.max(...range.signals[0].peaks.map((p: any) => p.y)),
    }))
    .filter(
      ({ height, delta }: Line) =>
        height > limit &&
        // the baseline is not known at the very ends
        delta > Math.min(x[0], x[x.length - 1]) + BASELINE_WINDOW / 2 &&
        delta < Math.max(x[0], x[x.length - 1]) - BASELINE_WINDOW / 2
    )
}

/**
 * APT and DEPTQ show carbons with an even number of hydrogens and those with an
 * odd one on opposite sides of zero, and the CH2 of a DEPT-135 point down. Many
 * such spectra carry an ordinary pulse program, so the lines have to tell.
 */
function findDownward(
  spectrum: { x: Float64Array; turned: Float64Array },
  lines: { up: Line[]; down: Line[]; downSolvent: Line[] }
): Line[] {
  const { x, turned } = spectrum
  const { up, down, downSolvent } = lines
  const heights = up.map(({ height }) => height).sort((a, b) => a - b)
  const limit = DOWN_SHARE * (heights[heights.length >> 2] ?? 0)

  return down.filter(
    line =>
      line.height > limit &&
      Math.abs(line.delta) > REFERENCE &&
      isSharp(line, x, turned) &&
      standsOut(line, down, downSolvent, x, turned) &&
      !up.some(({ delta, height }) => {
        const distance = Math.abs(delta - line.delta)
        return (
          (distance < SAME_LINE && height > line.height / 4) ||
          (distance < SIDE_RANGE && height > 4 * line.height)
        )
      })
  )
}

function highest(lines: Line[]) {
  return Math.max(0, ...lines.map(({ height }) => height))
}

/** Take the signal of the stated solvent out of the downward lines, if it is there and not among the upward ones. */
function findDownSolvent(
  up: Line[],
  down: Line[],
  solvent: Solvent | undefined,
  frequency: number
) {
  if (!solvent || down.length === 0) return []

  const above = takeSolvent([...up], solvent, frequency, 3)
  const below = takeSolvent([...down], solvent, frequency, 3)
  if (highest(below) <= highest(above)) return []

  return takeSolvent(down, solvent, frequency, 3)
}

/** Waves of the baseline are broader than lines. */
function isSharp({ delta, height }: Line, x: Float64Array, y: Float64Array) {
  const at = xFindClosestIndex(x, delta)
  const step = Math.max(1, Math.round(DOWN_WIDTH / Math.abs(x[1] - x[0])))
  return [
    y.slice(Math.max(0, at - 2 * step), Math.max(1, at - step)),
    y.slice(at + step, at + 2 * step),
  ].every(side => side.length > 0 && side.sort()[side.length >> 1] < height / 2)
}

function turnDown(line: Line): Line {
  const { range } = line
  const signals = range.signals.map((signal: any) => ({
    ...signal,
    peaks: signal.peaks.map((peak: any) => ({ ...peak, y: -peak.y })),
  }))
  return { ...line, range: { ...range, signals } }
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
    if (strongest.height < TOWERS * next) continue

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
      const line = findSingle(lines, ppm + moved)
      if (line) best = { score: 1, members: [line], delta: line.delta }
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
    const side = heights.length === 1 ? SINGLE_NEAR : gap / 2
    const peaks = members.flatMap(({ range }) => range.signals[0].peaks)
    const height = Math.max(...members.map(line => line.height))
    const rest = lines.filter(
      line =>
        !members.includes(line) &&
        !(
          line.delta > from - side &&
          line.delta < to + side &&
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

/**
 * The C=O of acetone or the CN of acetonitrile. It moves more than the methyl
 * group does, with water for example, so it may lie further away if it towers
 * over the rest.
 */
function findSingle(lines: Line[], at: number) {
  const near = strongestNear(lines, at, SINGLE_NEAR)
  const line = strongestNear(lines, at, SINGLE_REACH)
  if (!line || line === near) return near
  const next = Math.max(
    0,
    ...lines.filter(other => other !== line).map(({ height }) => height)
  )
  return line.height > TOWERS * next ? line : near
}

function strongestNear(lines: Line[], at: number, slack: number) {
  let found: Line | undefined
  for (const line of lines) {
    if (Math.abs(line.delta - at) > slack) continue
    if (!found || line.height > found.height) found = line
  }
  return found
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
