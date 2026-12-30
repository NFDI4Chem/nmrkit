import { Spectrum2D } from '@zakodium/nmrium-core'
import { isFt2DSpectrum } from './isSpectrum2D.js'
import { mapZones } from 'nmr-processing'
import { dropNoise } from './dropNoise.js'
import { detectionParts } from './detectionParts.js'
import { getDetectionZones } from './getDetectionZones.js'
import { Zone } from '@zakodium/nmr-types'
import { LIMITS, type Hints } from '../../hints.js'

export function detectZones(spectrum: Spectrum2D, hints: Hints = {}) {
  if (!isFt2DSpectrum(spectrum)) return

  const experiment = String(spectrum.info.experiment).toLowerCase()
  const { aboveNoise, ofStrongest } = {
    ...LIMITS,
    ...hints.limits?.[experiment],
  }

  const zones = detectionParts(spectrum).flatMap(selectedZone =>
    getDetectionZones(spectrum, {
      selectedZone,
      thresholdFactor: 1,
      maxPercentCutOff: ofStrongest,
    })
  )
  spectrum.zones.values = mapZones(
    dropNoise(zones as Zone[], spectrum, aboveNoise),
    spectrum
  )
}
