import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Filters2DManager } from 'nmr-processing'
import {
  isIndirectAxisUnknown,
  nameAcquisitionScheme,
} from '../build/parse/data/data2d/nameAcquisitionScheme.js'

const SIZE = 64

/** One signal at the carrier, measured as States-TPPI: the sign changes with every pair of increments. */
function statesTppi() {
  const row = value => new Float64Array(SIZE).fill(value)
  const zeros = () => Array.from({ length: SIZE }, () => row(0))
  const re = zeros().map((r, i) => (i % 2 ? r : row(i % 4 ? -1 : 1)))
  const plane = z => ({ z, minX: 0, maxX: 1, minY: 0, maxY: 1 })
  return {
    info: {
      dimension: 2, isFid: true, isComplex: true, isFt: false,
      acquisitionScheme: 'States-TPPI', nucleus: ['1H', '1H'],
      baseFrequency: [100, 100], frequencyOffset: [500, 500], spectralWidth: [10, 10],
    },
    meta: {},
    zones: { values: [] },
    data: { re: plane(re), im: plane(zeros()) },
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
})
