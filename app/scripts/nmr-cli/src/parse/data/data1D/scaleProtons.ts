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
  if (visible > 0) {
    spectrum.ranges.options = {
      ...spectrum.ranges.options,
      sum: visible,
      sumAuto: false,
    }
  }
  updateRangesRelativeValues(spectrum, true)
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
