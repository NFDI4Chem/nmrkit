import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Filters2DManager } from 'nmr-processing'
import {
  isIndirectAxisUnknown,
  nameAcquisitionScheme,
  nameJeolScheme,
} from '../build/parse/data/data2d/nameAcquisitionScheme.js'

const SIZE = 64

/** One signal, on the indirect axis at the carrier, measured as States-TPPI: the sign changes with every pair of increments. */
function statesTppi() {
  const wave = (sign, turn) =>
    Float64Array.from({ length: SIZE }, (_, i) => sign * turn((2 * Math.PI * 8 * i) / SIZE))
  const increments = turn =>
    Array.from({ length: SIZE }, (_, i) => wave(i % 2 ? 0 : i % 4 ? -1 : 1, turn))
  const plane = z => ({ z, minX: 0, maxX: 1, minY: 0, maxY: 1 })
  return {
    info: {
      dimension: 2, isFid: true, isComplex: true, isFt: false,
      acquisitionScheme: 'States-TPPI', nucleus: ['1H', '1H'],
      baseFrequency: [100, 100], frequencyOffset: [500, 500], spectralWidth: [10, 10],
    },
    meta: {},
    zones: { values: [] },
    data: { re: plane(increments(Math.cos)), im: plane(increments(Math.sin)) },
    filters: [
      { name: 'fftDimension1', value: {}, enabled: true },
      { name: 'fftDimension2', value: {}, enabled: true },
    ],
  }
}

function strongestRow({ z }) {
  const heights = z.map(row => Math.max(...row.map(Math.abs)))
  return heights.indexOf(Math.max(...heights)) / z.length
}

test('States-TPPI data have their signal at the right place on the indirect axis', () => {
  const spectrum = statesTppi()
  spectrum.originalData = structuredClone(spectrum.data)
  spectrum.originalInfo = structuredClone(spectrum.info)
  nameAcquisitionScheme(spectrum)
  Filters2DManager.reapplyFilters(spectrum)
  assert.ok(Math.abs(strongestRow(spectrum.data.rr) - 0.5) < 0.05)
})

test('other schemes stay as they are', () => {
  const spectrum = statesTppi()
  spectrum.info.acquisitionScheme = 'Echo-antiecho'
  nameAcquisitionScheme(spectrum)
  assert.deepEqual(spectrum.filters[1].value, {})
})

test('the indirect axis of old Bruker data without FnMODE is unknown', () => {
  const of = (acquisitionScheme, file, isFid = true) => ({
    info: { acquisitionScheme, isFid },
    selector: { files: [file] },
  })
  assert.equal(isIndirectAxisUnknown(of(undefined, '2_hsqc/ser')), true)
  assert.equal(isIndirectAxisUnknown(of('States', '2_hsqc/ser')), false)
  assert.equal(isIndirectAxisUnknown(of(undefined, '2_hsqc/pdata/1/2rr', false)), false)
  assert.equal(isIndirectAxisUnknown(of(undefined, 'a.jdf')), false)
  const sparse = { ...of('TPPI', '2_noesy/ser'), meta: { nuslist: [0, 1, 5] } }
  assert.equal(isIndirectAxisUnknown(sparse), true)
  const unlisted = { ...of('Echo-antiecho', '2_hsqc/ser'), meta: { FnTYPE: [2, 0] } }
  assert.equal(isIndirectAxisUnknown(unlisted), true)
  unlisted.meta.nuslist = [0, 1, 5]
  assert.equal(isIndirectAxisUnknown(unlisted), false)
})

test('the scheme of JEOL data follows from the pulse program', () => {
  const of = (pulseSequence, sampling) => ({
    info: { pulseSequence, isFid: true, reverse: [true, false] },
    originalInfo: { pulseSequence },
    selector: { files: ['a/b.jdf'] },
    meta: { sampling },
  })
  const named = program => {
    const spectrum = of(program)
    nameJeolScheme(spectrum)
    assert.equal(spectrum.originalInfo.acquisitionScheme, spectrum.info.acquisitionScheme)
    return [spectrum.info.acquisitionScheme, spectrum.info.reverse]
  }
  assert.deepEqual(named('cosy_pfg.jxp'), ['notPhaseSensitive', [true, false]])
  assert.deepEqual(named('hsqc_dec_en.jxp'), ['Echo-antiecho', [true, true]])
  assert.deepEqual(named('noesy.jxp'), [undefined, [true, false]])
  assert.equal(isIndirectAxisUnknown(of('hsqc.jxp', 'NonUniform')), true)
  assert.equal(isIndirectAxisUnknown(of('hsqc.jxp', 'Linear')), false)
  const listed = of('hsqc.jxp', 'NonUniform')
  listed.meta.nuslist = [0, 1, 5]
  assert.equal(isIndirectAxisUnknown(listed), false)
})
