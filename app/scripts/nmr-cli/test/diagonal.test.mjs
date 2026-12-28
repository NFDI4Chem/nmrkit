import { test } from 'node:test'
import assert from 'node:assert/strict'
import { alignDiagonal } from '../build/parse/data/data2d/alignDiagonal.js'

/** A processed COSY of 10 ppm, whose second axis is noted `off` ppm too low; `real` is where the diagonal lies. */
function cosy(off, real = off, info = {}, meta = {}) {
  const size = 512
  const z = Array.from({ length: size }, () => new Float64Array(size).fill(1))
  for (const ppm of [1.3, 4.2, 7.1]) {
    const column = Math.round((ppm / 10) * (size - 1))
    const row = Math.round(((ppm - real + off) / 10) * (size - 1))
    z[row][column] = 1000
  }
  return {
    info: { nucleus: ['1H', '1H'], isFid: false, isFt: true, ...info },
    meta: { SW_p: [6000, 6000], SW_h: [6000, 6000], ...meta },
    filters: [],
    data: { rr: { z, minX: 0, maxX: 10, minY: -off, maxY: 10 - off } },
  }
}

test('the second axis of a COSY is moved onto the diagonal', () => {
  const spectrum = cosy(0.8)
  assert.ok(alignDiagonal(spectrum))
  assert.equal(spectrum.filters[0].name, 'shift2DY')
  assert.ok(Math.abs(spectrum.filters[0].value.shift - 0.8) < 1e-9)
})

test('the axis stays if the diagonal is right, the nuclei differ or only a strip is there', () => {
  assert.ok(!alignDiagonal(cosy(0)))
  assert.ok(!alignDiagonal(cosy(0.8, 0)))
  assert.ok(!alignDiagonal(cosy(0.8, 0.8, { nucleus: ['1H', '13C'] })))
  assert.ok(!alignDiagonal(cosy(0.8, 0.8, {}, { SW_p: [6000, 3000] })))
})
