import { xFindClosestIndex, xMaxValue } from 'ml-spectra-processing'
import { detectCarbons } from './detectCarbons.js'
import { quietNoise } from './noise.js'
import { compoundHeight, scaleProtons } from './scaleProtons.js'
import { findSolvent } from '../solvents.js'
import type { Hints } from '../../hints.js'
import { isProton } from '../../utility/isProton.js'
import { Spectrum1D } from '@zakodium/nmrium-core'
import {
  mapRanges,
  OptionsXYAutoPeaksPicking,
  updateRangesRelativeValues,
  xyAutoRangesPicking,
} from 'nmr-processing'

//TODO expose OptionsPeaksToRanges from nmr-processing
interface OptionsPeaksToRanges {
  /**
   * Number of hydrogens or some number to normalize the integration data. If it's zero return the absolute integration value
   * @default 100
   */
  integrationSum?: number
  /**
   * if it is true, it will join any overlaped ranges.
   * @default true
   */
  joinOverlapRanges?: boolean
  /**
   * If exits it remove all the signals with integration < clean value
   * @default 0.4
   */
  clean?: number
  /**
   * If true, the Janalyzer function is run over signals to compile the patterns.
   * @default true
   */
  compile?: boolean
  /**
   * option to chose between approx area with peaks or the sum of the points of given range ('sum', 'peaks')
   * @default 'sum'
   */
  integralType?: string
  /**
   * Observed frequency
   * @default 400
   */
  frequency?: number
  /**
   * distance limit to clustering peaks.
   * @default 16
   */
  frequencyCluster?: number
  /**
   * If true, it will keep the peaks for each signal
   */
  keepPeaks?: boolean
  /**
   * Nucleus
   * @default '1H'
   */
  nucleus?: string
  /**
   * ratio of heights between the extreme peaks
   * @default 1.5
   */
  symRatio?: number
}

interface AutoDetectOptions {
  from?: number
  to?: number
  minMaxRatio?: number
  lookNegative?: number
  /** what is known about the compound */
  hints?: Hints
  /** the solvent, if the label of the file is wrong or missing */
  solventName?: string
}

export function detectRanges(
  spectrum: Spectrum1D,
  options: AutoDetectOptions = {}
) {
  const { from, to, minMaxRatio = 0.05, lookNegative = false } = options
  const {
    info: { nucleus, originFrequency },
    data,
  } = spectrum
  // some files bring a list of peaks of another nucleus
  const [first, last] = [data.x[0], data.x[data.x.length - 1]]
  spectrum.ranges.values = spectrum.ranges.values.filter(
    ({ from, to }) => to > Math.min(first, last) && from < Math.max(first, last)
  )
  if (nucleus === '13C') {
    detectCarbons(spectrum, options.solventName)
    return
  }

  let { x, re } = data
  const windowFromIndex = from ? xFindClosestIndex(x, from) : undefined
  const windowToIndex = to ? xFindClosestIndex(x, to) : undefined

  const isProtonic = isProton(nucleus)

  const isPlainProton =
    isProtonic && String(spectrum.info.experiment || '1d') === '1d'
  let share = minMaxRatio
  if (isPlainProton) {
    const solvent = findSolvent(options.solventName ?? spectrum.info.solvent)
    const strongest = xMaxValue(re)
    const limit = Math.max(
      minMaxRatio * compoundHeight(x, re, solvent),
      ABOVE_NOISE * quietNoise(re)
    )
    share = Math.min(limit / strongest, 1)
  }

  const peakPickingOptions: OptionsXYAutoPeaksPicking = {
    ...defaultPeakPickingOptions,
    smoothY: undefined,
    sensitivity: 100,
    broadWidth: 0.05,
    thresholdFactor: 8,
    minMaxRatio: share,
    maxAbsoluteRatio: share,
    direction: lookNegative ? 'both' : 'positive',
    frequency: originFrequency,
    sgOptions: undefined,
  }

  const rangesOptions: OptionsPeaksToRanges = {
    nucleus,
    compile: isProtonic,
    frequency: originFrequency,
    integrationSum: isProtonic ? spectrum.ranges.options.sum : 100,
    frequencyCluster: isProtonic ? 16 : 0,
    // small ranges are dropped later, when the solvent is known
    clean: isPlainProton ? 0 : 0.5,
    keepPeaks: true,
    joinOverlapRanges: isProtonic,
  }

  if (windowFromIndex !== undefined && windowToIndex !== undefined) {
    x = x.slice(windowFromIndex, windowToIndex)
    re = re.slice(windowFromIndex, windowToIndex)
  }

  const ranges = xyAutoRangesPicking(
    { x, y: re },
    {
      peakPicking: peakPickingOptions,
      ranges: rangesOptions,
    }
  )

  spectrum.ranges.values = spectrum.ranges.values.concat(
    mapRanges(ranges, spectrum)
  )

  if (isPlainProton) {
    scaleProtons(spectrum, options.hints ?? {}, options.solventName)
  } else {
    updateRangesRelativeValues(spectrum)
  }
}

const ABOVE_NOISE = 10 // standard deviations

const defaultPeakPickingOptions: OptionsXYAutoPeaksPicking = {
  minMaxRatio: 1,
  shape: { kind: 'lorentzian' },
  realTopDetection: true,
  maxCriteria: true,
  smoothY: true,
  sensitivity: 100,
  broadWidth: 0.25,
  broadRatio: 0.0025,
  thresholdFactor: 5,
  sgOptions: { windowSize: 7, polynomial: 3 },
  frequency: 0,
}
