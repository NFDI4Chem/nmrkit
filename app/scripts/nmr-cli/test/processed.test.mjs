import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'

import { writeProcessed } from '../build/parse/writeProcessed.js'

const floats = file => {
  const { buffer, byteOffset, byteLength } = readFileSync(file)
  return [...new Float64Array(buffer.slice(byteOffset, byteOffset + byteLength))]
}

test('the points of transformed spectra are written, those of raw ones are not', t => {
  const folder = mkdtempSync(join(tmpdir(), 'processed-'))
  t.after(() => rmSync(folder, { recursive: true }))
  const phase = { ph0: 10, ph1: 20, absolute: false }
  const plane = z => ({ z: z.map(row => Float64Array.from(row)), minX: 1, maxX: 2, minY: 10, maxY: 20 })
  writeProcessed({
    spectra: [
      { info: { isFt: false, dimension: 1 }, data: {}, filters: [] },
      {
        info: { isFt: true, dimension: 1, nucleus: '13C' },
        data: { x: [0, 1, 2], re: Float64Array.of(1, 2, 3), im: Float64Array.of(4, 5, 6) },
        filters: [{ name: 'phaseCorrection', value: phase }],
      },
      {
        info: { isFt: true, dimension: 2, nucleus: ['1H', '13C'] },
        data: { rr: plane([[1, 2, 3], [4, 5, 6]]), ri: plane([[0, 0, 0], [0, 0, 7]]) },
        filters: [],
      },
    ],
  }, folder)
  const [one, two] = [1, 2].map(n => JSON.parse(readFileSync(join(folder, `${n}.json`), 'utf8')))
  assert.deepEqual([one.shape, one.x, one.parts, one.phase], [[3], [0, 2], ['re', 'im'], phase])
  assert.deepEqual(floats(join(folder, '1.im')), [4, 5, 6])
  assert.deepEqual([two.shape, two.x, two.y, two.parts], [[2, 3], [1, 2], [10, 20], ['rr', 'ri']])
  assert.deepEqual(floats(join(folder, '2.ri')), [0, 0, 0, 0, 0, 7])
  assert.equal(existsSync(join(folder, '3.json')), false)
})
