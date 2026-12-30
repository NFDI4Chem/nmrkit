import { test } from 'node:test'
import assert from 'node:assert/strict'
import { correctStripShift } from '../build/parse/data/data2d/correctStripShift.js'
import { isPhaseDoubtful } from '../build/parse/data/data1D/isPhaseDoubtful.js'

function spectrum(processedWidth) {
  return {
    info: { frequencyOffset: [2700, 10500], originFrequency: [600, 150] },
    meta: { SF: [600, 150], SFO1: [600.0027, 150.0105], SW_p: [processedWidth, 25000], SW_h: [6000, 25000] },
    filters: [
      { name: 'shift2DX', value: { shift: -5.4 } },
      { name: 'shift2DY', value: { shift: 0.02 } },
    ],
  }
}

test('a strip processed on the spectrometer does not move the raw 2D spectrum', () => {
  const strip = spectrum(2400)
  correctStripShift(strip)
  assert.ok(Math.abs(strip.filters[0].value.shift) < 1e-6)
  assert.equal(strip.filters[1].value.shift, 0.02)

  const whole = spectrum(6000)
  correctStripShift(whole)
  assert.equal(whole.filters[0].value.shift, -5.4)
})

test('a default OFFSET in data that were never processed does not move the spectrum', () => {
  const unprocessed = spectrum(6000)
  unprocessed.meta.OFFSET = [4.5, 153.3]
  correctStripShift(unprocessed)
  assert.ok(Math.abs(unprocessed.filters[0].value.shift) < 1e-6)
  assert.equal(unprocessed.filters[1].value.shift, 0.02)
})

test('both axes of a homonuclear spectrum have the same middle', () => {
  const noesy = spectrum(6000)
  Object.assign(noesy.info, { isFid: true, nucleus: ['1H', '1H'], frequencyOffset: [3000, 2350], originFrequency: [500, 500] })
  noesy.meta = {}
  noesy.filters = []
  correctStripShift(noesy)
  assert.deepEqual(noesy.filters.map(f => [f.name, f.value.shift.toFixed(2)]), [['shift2DY', '1.30']])
})

test('a 1H spectrum with much signal below zero has a doubtful phase', () => {
  const re = value => Float64Array.from({ length: 100 }, (_, i) => (i === 50 ? 100 : i === 60 ? value : 0.1))
  const of = (value, experiment = '1d') => ({
    info: { nucleus: '1H', experiment },
    filters: [{ name: 'phaseCorrection' }],
    data: { re: re(value) },
  })
  assert.equal(isPhaseDoubtful(of(-50)), true)
  assert.equal(isPhaseDoubtful(of(50)), false)
  assert.equal(isPhaseDoubtful(of(-50, 'noesy')), false)
})
