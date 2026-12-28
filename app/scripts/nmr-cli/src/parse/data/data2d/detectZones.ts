import { Spectrum2D } from '@zakodium/nmrium-core'
import { isFt2DSpectrum } from './isSpectrum2D.js'
import { mapZones } from 'nmr-processing'
import { dropNoise } from './dropNoise.js'
import { detectionParts } from './detectionParts.js'
import { getDetectionZones } from './getDetectionZones.js'
import { Zone } from '@zakodium/nmr-types'

export function detectZones(spectrum: Spectrum2D) {
  if (!isFt2DSpectrum(spectrum)) return

  const zones = detectionParts(spectrum).flatMap(selectedZone =>
    getDetectionZones(spectrum, {
      selectedZone,
      thresholdFactor: 1,
      maxPercentCutOff: 0.03,
    })
  )
  spectrum.zones.values = mapZones(
    dropNoise(zones as Zone[], spectrum),
    spectrum
  )
}
