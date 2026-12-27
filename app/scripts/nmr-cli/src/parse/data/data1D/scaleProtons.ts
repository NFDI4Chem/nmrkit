import type { Spectrum1D } from '@zakodium/nmrium-core'
import type { Range } from '@zakodium/nmr-types'
import { updateRangesRelativeValues } from 'nmr-processing'

import type { Hints } from '../../hints.js'
import { findSolvent, type Solvent } from '../solvents.js'

const NEAR = 0.04 // ppm
const SOLVENT_NEAR = 0.06 // ppm
const WATER_NEAR = 0.07 // ppm; water moves with the concentration
const WATER_MOVES = 0.15 // ppm; and with temperature and pH where it exchanges with the solvent
const TALL = 0.3 // of the strongest line in a range
const SIDE_RANGE = 0.3 // ppm around the solvent and water, where their feet and satellites lie
const SIDE_HEIGHT = 0.02 // of the solvent or water
const LEAST_HYDROGENS = 0.2 // below are impurities
const LEAST_SHARE = 0.005 // of the integral without solvent and water, where the compound is not known

/**
 * Mark the solvent, water and TMS, and scale the integrals of the rest so that
 * they add up to the hydrogens of the compound that give a signal.
 */
export function scaleProtons(
  spectrum: Spectrum1D,
  { hydrogens, exchangeable = 0 }: Hints,
  solventName?: string
) {
  const solvent = findSolvent(solventName ?? spectrum.info.solvent)
  for (const range of spectrum.ranges.values) {
    const kind = kindOf(range, solvent)
    if (!kind) continue
    for (const signal of range.signals) signal.kind = kind
  }
  const visible = (hydrogens ?? 0) - (solvent?.exchanges ? exchangeable : 0)
  const least = visible > 0 ? LEAST_HYDROGENS / visible : 0
  spectrum.ranges.values = dropSmall(
    spectrum.ranges.values,
    Math.max(least, LEAST_SHARE)
  )
  if (!spectrum.ranges.values.some(isCompound)) {
    // nothing to scale: without this, the solvent alone would get integrals
    for (const range of spectrum.ranges.values) range.integration = 0
    return
  }

  if (visible > 0) {
    spectrum.ranges.options = {
      ...spectrum.ranges.options,
      sum: visible,
      sumAuto: false,
    }
  }
  updateRangesRelativeValues(spectrum, true)
}

function isCompound({ signals }: Range) {
  return signals.some(({ kind }) => kind === 'signal')
}

function heightOf({ signals }: Range) {
  const peaks = signals.flatMap(signal => signal.peaks ?? [])
  return Math.max(0, ...peaks.map(peak => peak.y))
}

/** Leave out what is too small for the compound, or lies at the foot of the solvent or water. */
function dropSmall(ranges: Range[], leastShare: number) {
  const tall = ranges.filter(range => !isCompound(range))
  const kept = ranges.filter(
    range =>
      !isCompound(range) ||
      !tall.some(
        other =>
          range.from < other.to + SIDE_RANGE &&
          range.to > other.from - SIDE_RANGE &&
          heightOf(range) < SIDE_HEIGHT * heightOf(other)
      )
  )
  const all = kept
    .filter(isCompound)
    .reduce((sum, { absolute }) => sum + absolute, 0)
  return kept.filter(
    range => !isCompound(range) || range.absolute >= leastShare * all
  )
}

/**
 * Height of the strongest line that is not from the solvent, water or TMS. A
 * threshold that follows the solvent would lose a dilute compound.
 */
export function compoundHeight(
  x: Float64Array,
  y: Float64Array,
  solvent?: Solvent
) {
  const { proton = [], water, exchanges } = solvent ?? {}
  const others: Array<[number, number]> = [
    [0, WATER_NEAR],
    ...proton.map((ppm): [number, number] => [ppm, WATER_MOVES]),
    ...(water === undefined && !exchanges
      ? []
      : [[water ?? proton[0], WATER_MOVES * 2] as [number, number]]),
  ]
  let height = 0
  for (let i = 1; i < x.length - 1; i++) {
    if (y[i] <= height || y[i] < y[i - 1] || y[i] < y[i + 1]) continue
    if (others.every(([ppm, reach]) => Math.abs(x[i] - ppm) > reach)) {
      height = y[i]
    }
  }
  return height
}

/** What a range is, if all of its tall lines lie where the solvent, water or TMS is expected. */
function kindOf(range: Range, solvent?: Solvent) {
  const peaks = range.signals.flatMap(signal => signal.peaks ?? [])
  const height = Math.max(0, ...peaks.map(peak => peak.y))
  const lines = peaks.filter(peak => peak.y > TALL * height).map(peak => peak.x)
  if (lines.length === 0) return undefined

  const isAt = (ppm: number, slack: number) =>
    lines.every(line => Math.abs(line - ppm) < slack)
  if (isAt(0, NEAR)) return 'reference'
  if (!solvent) return undefined

  const { proton, water, exchanges, name } = solvent
  if (exchanges && isAt(water ?? proton[0], WATER_MOVES)) return 'nmrSolvent'
  if (proton.some(ppm => isAt(ppm, SOLVENT_NEAR))) return 'nmrSolvent'

  // many methyl groups lie near the water in chloroform, so it must fit well there
  const slack = name === 'CDCl3' || name === 'CD2Cl2' ? NEAR : WATER_NEAR
  return water !== undefined && lines.length === 1 && isAt(water, slack)
    ? 'nmrSolvent'
    : undefined
}
