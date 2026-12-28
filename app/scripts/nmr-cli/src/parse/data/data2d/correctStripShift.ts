import type { Spectrum2D } from '@zakodium/nmrium-core'

import { addShift } from '../../hints.js'

const DIRECTIONS = ['shift2DX', 'shift2DY']

/**
 * NMRium takes the shift of a raw 2D spectrum from OFFSET, the left edge of the
 * processed spectrum. If only a strip was processed on the spectrometer, that
 * edge is not the one of the raw data, and the spectrum ends up several ppm off.
 * SF, the frequency at 0 ppm, holds for the raw data too. The same helps if the
 * spectrum was never processed there, and OFFSET is a default or a leftover.
 */
export function correctStripShift(spectrum: Spectrum2D) {
  const {
    SF,
    SFO1,
    OFFSET,
    SW_p: processed,
    SW_h: acquired,
  } = spectrum.meta as Record<string, unknown>
  const { frequencyOffset, originFrequency } = spectrum.info
  if (!frequencyOffset || !originFrequency) return

  for (const [axis, name] of DIRECTIONS.entries()) {
    const filter = spectrum.filters.find(f => f.name === name)
    const [sf, sfo1, strip, full] = [SF, SFO1, processed, acquired].map(
      value => (Array.isArray(value) ? Number(value[axis]) : Number.NaN)
    )
    if (!filter || !(sf > 0 && sfo1 > 0 && full > 0)) continue

    const carrier = ((sfo1 - sf) / sf) * 1e6
    const width = full / sf
    const left = Array.isArray(OFFSET) ? Number(OFFSET[axis]) : Number.NaN
    const isWhole = Math.abs(strip / full - 1) < 0.01 // false if it was never processed
    const isPlausible = !(Math.abs(left - width / 2 - carrier) > 0.05 * width)
    if (isWhole && isPlausible) continue

    const shift = carrier - frequencyOffset[axis] / originFrequency[axis]
    filter.value = { ...(filter.value as object), shift }
  }
  shareCarrier(spectrum)
}

/**
 * With the same nucleus on both axes there is one transmitter, whose frequency is
 * the middle of both. The parameters of the indirect axis can hold another one
 * that was left there by an earlier experiment. The direct axis is right then.
 */
function shareCarrier({ info, filters }: Spectrum2D) {
  const { nucleus, frequencyOffset, originFrequency } = info
  if (!info.isFid || nucleus?.[0] !== nucleus?.[1]) return

  const [x, y] = DIRECTIONS.map((name, axis) => {
    const filter = filters.find(f => f.name === name)
    const { shift = 0 } = (filter?.value ?? {}) as { shift?: number }
    return frequencyOffset[axis] / originFrequency[axis] + shift
  })
  if (!(Math.abs(x - y) > 0.05)) return

  addShift(filters, 'shift2DY', x - y)
}
