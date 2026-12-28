import { test } from 'node:test'
import assert from 'node:assert/strict'
import { correctAxisEnds } from '../build/parse/data/data2d/correctAxisEnds.js'
import { getDetectionZones } from '../build/parse/data/data2d/getDetectionZones.js'

const ROWS = 64
const COLUMNS = 128

/** One signal at a row and column, as after a Fourier transform by nmr-processing. */
function spectrum(row, column) {
  const z = Array.from({ length: ROWS }, (_, i) =>
    Float64Array.from({ length: COLUMNS }, (_, j) =>
      1000 * Math.exp(-((i - row) ** 2 + (j - column) ** 2) / 8) + Math.sin(i * 7 + j * 13)
    )
  )
  return {
    info: { nucleus: ['1H', '13C'], originFrequency: [600, 150] },
    data: { rr: { z, minX: 0, maxX: 12.8, minY: 0, maxY: 128 } },
  }
}

test('the last point of a transformed spectrum lies one step before the end', () => {
  const { data } = spectrum(48, 64)
  correctAxisEnds({ data })
  assert.equal(data.rr.maxY, 126)
  assert.ok(Math.abs(data.rr.maxX - 12.7) < 1e-9)
})

test('zones are where the signals are, at the low and the high end', () => {
  for (const row of [8, 55]) {
    const one = spectrum(row, 64)
    correctAxisEnds(one)
    const zones = getDetectionZones(one, {
      selectedZone: { fromX: 0, toX: 12.7, fromY: 0, toY: 126 },
      thresholdFactor: 1,
      maxPercentCutOff: 0.03,
    })
    assert.equal(zones.length, 1)
    assert.ok(Math.abs(zones[0].signals[0].y.delta - 2 * row) < 0.2, `${zones[0].signals[0].y.delta} for ${2 * row}`)
    assert.ok(Math.abs(zones[0].signals[0].x.delta - 6.4) < 0.02)
  }
})
