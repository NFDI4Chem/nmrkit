import type { Spectrum1D, Spectrum2D } from '@zakodium/nmrium-core'
import { isSpectrum2D } from './data/data2d/isSpectrum2D.js'

/** What is known about a spectrum from elsewhere. */
export interface ExperimentHints {
  /**
   * ppm to add to the scale of a nucleus, for example { "13C": -2.66 }; "F1" is
   * for the second axis of a 2D spectrum, if it differs from the first
   */
  shift?: Record<string, number>
  /** the solvent it was measured in, if the label of the file is wrong or missing */
  solvent?: string
}

/** A 2D peak has to be higher than both. */
export interface Limits {
  /** standard deviations of the noise */
  aboveNoise: number
  /** share of the strongest peak */
  ofStrongest: number
}

export const LIMITS: Limits = { aboveNoise: 15, ofStrongest: 0.03 }

export interface Hints {
  /** hydrogens in the compound; only for samples of one known compound */
  hydrogens?: number
  /** those bound to O, N or S, which give no signal in D2O or CD3OD */
  exchangeable?: number
  /** what a 2D peak must reach, by the kind of experiment, for example "hmbc" */
  limits?: Record<string, Partial<Limits>>
  /** by the name of the folder that holds the experiment */
  experiments?: Record<string, ExperimentHints>
}

export function hintsFor(
  spectrum: { selector?: { files?: string[] } },
  hints: Hints
): ExperimentHints {
  const folders = (spectrum.selector?.files?.[0] ?? '').split('/')
  const { experiments = {} } = hints
  const name = folders.find(folder => Object.hasOwn(experiments, folder))
  return name === undefined ? {} : experiments[name]
}

/**
 * Move the scale of a spectrum by adding to its shift filter, so that the files
 * stay as they are and the change can be undone. Returns what was moved.
 */
export function moveScale(
  spectrum: Spectrum1D | Spectrum2D,
  shift: Record<string, number> = {}
): string[] {
  const axes: Array<[string, string]> = isSpectrum2D(spectrum)
    ? [
        ['shift2DX', spectrum.info.nucleus[0]],
        ['shift2DY', spectrum.info.nucleus[1]],
      ]
    : [['shiftX', spectrum.info.nucleus]]
  const moved: string[] = []
  for (const [name, nucleus] of axes) {
    const add = (name === 'shift2DY' ? shift.F1 : undefined) ?? shift[nucleus]
    if (!add) continue

    addShift(spectrum.filters, name, add)
    moved.push(`${nucleus} by ${add} ppm`)
  }
  return moved
}

/** Add to a shift filter, or put one at the end. */
export function addShift(filters: any[], name: string, add: number) {
  const filter = filters.find(f => f.name === name)
  if (filter) {
    filter.value = { ...filter.value, shift: (filter.value?.shift ?? 0) + add }
  } else {
    filters.push({
      id: crypto.randomUUID(),
      name,
      enabled: true,
      value: { shift: add },
    })
  }
}
