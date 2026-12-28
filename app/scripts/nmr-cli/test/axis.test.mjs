import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  correctCutAxis,
  correctNucleus,
  correctSqueezedAxis,
  correctVarianSense,
  correctZero,
} from '../build/parse/data/correctAxis.js'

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

test('converted JEOL files name 1H for all; the middle of the spectrum tells', () => {
  const of = middle => ({
    info: { dimension: 1, nucleus: '1H', frequencyOffset: middle * 100, baseFrequency: 100 },
    meta: { NUC1: '<1H>', BF1: 100, SF: 100 },
  })
  const found = [100, -100, 6].map(middle => {
    const spectrum = of(middle)
    correctNucleus(spectrum)
    return spectrum.info.nucleus
  })
  assert.deepEqual(found, ['13C', '19F', '1H'])
})

test('a 13C axis made with the frequency of 1H is stretched to its real width', () => {
  const spectrum = {
    info: { dimension: 1, isFid: false, nucleus: '13C' },
    meta: { OFFSET: 218, SF: 500.13, BF1: 125.7577 },
    data: { x: Float64Array.from([158.7, 218]) },
  }
  assert.equal(correctSqueezedAxis(spectrum), true)
  assert.ok(Math.abs(spectrum.data.x[0] + 17.8) < 0.1)
  assert.equal(spectrum.data.x[1], 218)
  const proton = { info: { dimension: 1, nucleus: '1H' }, meta: { OFFSET: 13, SF: 150.9054, BF1: 600.14 }, data: { x: [-42.8, 13] } }
  assert.equal(correctSqueezedAxis(proton), true)
  assert.ok(Math.abs(proton.data.x[0] + 1.03) < 0.05)
  spectrum.meta.SF = 125.7577
  assert.equal(correctSqueezedAxis(spectrum), false)
})

test('the zero of Varian and SpinWorks files goes into the shift filter', () => {
  const varian = (meta, middle) => ({
    info: { dimension: 1, frequencyOffset: middle * 500, baseFrequency: 500 },
    meta, filters: [], selector: { files: ['a/1_1h/fid', 'a/1_1h/procpar'] },
  })
  const known = { rfl: [4634.857, NaN], rfp: [3629.097, NaN], sw: [8012.82, NaN], reffrq: [499.8756, NaN] }
  const displaced = varian(known, -9.64)
  assert.ok(Math.abs(correctZero(displaced) - 15.64) < 0.01)
  assert.equal(displaced.filters[0].name, 'shiftX')
  assert.equal(correctZero(varian(known, 6)), 0)
  // a reference line outside the spectrum is a leftover
  assert.equal(correctZero(varian({ ...known, rfl: [-19.44, NaN], rfp: [0, NaN] }, 5)), 0)
  // the listed correction already says how far the stored scale is off
  assert.equal(correctZero(varian(known, -9.64), true), 0)

  const spinworks = {
    info: { dimension: 1, isFt: true }, filters: [], selector: { files: ['a/spectrum.dx'] },
    meta: { ORIGIN: 'SpinWorks 4.2.10', SF: 150.81145, SFO1: 150.82804 },
    data: { x: [-180.1, 71.1] },
  }
  assert.ok(Math.abs(correctZero(spinworks) - 164.5) < 0.1)
})

test('the middle of a raw Magritek signal follows from BF1 and SF', () => {
  const of = middle => ({
    info: { dimension: 1, isFid: true, spectralWidth: 80.908, frequencyOffset: middle * 61.7983, baseFrequency: 61.7983 },
    meta: { '.SHIFTREFERENCE': '(INTERNAL, Benzene, 32762.25, 4.74)', '.OBSERVEFREQUENCY': 61.7982868570834, BF1: 61.7982868570834, SF: 61.7979943540246 },
    filters: [], selector: { files: ['a/1_1h/1.jdx'] },
  })
  assert.ok(Math.abs(correctZero(of(-35.7)) - 40.43) < 0.01)
  assert.ok(Math.abs(correctZero(of(-116)) - 120.73) < 0.01)
  assert.equal(correctZero(of(4.73)), 0)
})

test('a processed spectrum whose OFFSET is its middle moves by half its width', () => {
  const of = (left, file = 'pdata/1/1r') => ({
    info: { dimension: 1, isFid: false, nucleus: '13C', spectralWidth: 240, frequencyOffset: 12500, baseFrequency: 125 },
    meta: { OFFSET: 100 }, filters: [], selector: { files: [`a/1_13c/${file}`] },
    data: { x: [left - 240, left] },
  })
  assert.equal(correctZero(of(100)), 120)
  assert.equal(correctZero(of(220, 'fid')), 0) // the axis of a raw signal does not follow OFFSET
  assert.equal(correctZero({ ...of(220), meta: { OFFSET: 220 } }), 0)
})
