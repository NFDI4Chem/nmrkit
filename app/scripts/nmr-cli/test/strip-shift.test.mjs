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
