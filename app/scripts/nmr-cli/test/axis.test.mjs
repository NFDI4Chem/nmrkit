import { test } from 'node:test'
import assert from 'node:assert/strict'
import { correctCutAxis, correctNucleus, correctVarianSense } from '../build/parse/data/correctAxis.js'

test('a processed JEOL spectrum with cut edges gets the ends that its header states', () => {
  const of = (x, file = 'a/1_13c/x.jdf') => ({
    info: { dimension: 1, isFid: false },
    meta: { dataAxisStart: 225, dataAxisStop: -25 },
    data: { x: Float64Array.from(x) },
    selector: { files: [file] },
  })
  const wide = of([-25, 131.25, 287.5])
  assert.equal(correctCutAxis(wide), true)
  assert.deepEqual([...wide.data.x], [-25, 100, 225])
  assert.equal(correctCutAxis(of([-25, 100, 225])), false)
  assert.equal(correctCutAxis(of([-25, 131.25, 287.5], 'a/1_13c/pdata/1/1r')), false)
})

test('each cut axis of a processed JEOL 2D spectrum is corrected', () => {
  const spectrum = {
    info: { dimension: 2, isFid: false },
    meta: { dataAxisStart: [10, 200], dataAxisStop: [0, 0] },
    data: { rr: { minX: 0, maxX: 12.5, minY: 0, maxY: 200 } },
    selector: { files: ['x.jdf'] },
  }
  assert.equal(correctCutAxis(spectrum), true)
  assert.deepEqual(spectrum.data.rr, { minX: 0, maxX: 10, minY: 0, maxY: 200 })
})

test('Varian signals converted to Bruker files are turned round', () => {
  const of = (files, pulseSequence = 's2pul', isFid = true) => ({
    info: { isFid, pulseSequence },
    selector: { files },
  })
  const converted = of(['a/1_1h/acqus', 'a/1_1h/fid'])
  assert.equal(correctVarianSense(converted), true)
  assert.equal(converted.info.reverse, true)
  assert.equal(correctVarianSense(of(['a/1_1h/procpar', 'a/1_1h/fid'])), false)
  assert.equal(correctVarianSense(of(['a/1_1h/acqus', 'a/1_1h/fid'], 'zg30')), false)
  assert.equal(correctVarianSense(of(['a/1_1h/acqus', 'a/1_1h/pdata/1/1r'], 's2pul', false)), false)
})

test('the nucleus is the one that was measured', () => {
  const of = (nucleus, NUC1) => ({ info: { dimension: 1, nucleus }, meta: { NUC1 } })
  const carbon = of('1H', '<13C>')
  assert.equal(correctNucleus(carbon), true)
  assert.equal(carbon.info.nucleus, '13C')
  assert.equal(correctNucleus({ ...of('11B', '1H'), meta: { NUC1: '1H', BF1: 300.13, SF: 160.46 } }), false)
  assert.equal(correctNucleus(of('1H', '1H')), false)
  assert.equal(correctNucleus(of('13C', undefined)), false)
  assert.equal(correctNucleus(of('1H', 'off')), false)
})
