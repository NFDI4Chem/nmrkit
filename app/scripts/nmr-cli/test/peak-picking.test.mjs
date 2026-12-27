import { test } from 'node:test'
import assert from 'node:assert/strict'
import { detectCarbons } from '../build/parse/data/data1D/detectCarbons.js'
import { scaleProtons } from '../build/parse/data/data1D/scaleProtons.js'
import { dropNoise } from '../build/parse/data/data2d/dropNoise.js'
import { hintsFor, moveScale } from '../build/parse/hints.js'

// the same noise in every run
function noise(seed) {
  let state = seed
  return () => {
    state = (state * 1103515245 + 12345) % 2147483648
    return state / 1073741824 - 1
  }
}

/** A 13C spectrum at 100 MHz from -10 to 210 ppm with lines of 1.5 Hz: [ppm, height]. */
function carbon(lines, solvent) {
  const size = 65536
  const next = noise(7)
  const x = Float64Array.from({ length: size }, (_, i) => -10 + (220 * i) / (size - 1))
  const re = Float64Array.from({ length: size }, () => next())
  for (const [ppm, height] of lines) {
    const middle = Math.round(((ppm + 10) / 220) * (size - 1))
    for (let i = middle - 60; i <= middle + 60; i++) {
      re[i] += height / (1 + (((x[i] - x[middle]) * 100) / 0.75) ** 2)
    }
  }
  return {
    info: { nucleus: '13C', originFrequency: 100, solvent, dimension: 1 },
    data: { x, re },
    filters: [],
    ranges: { values: [], options: { sum: 100 } },
  }
}

const CHLOROFORM = [[76.84, 5000], [77.16, 5000], [77.48, 5000]]

test('weak carbons are found beside a strong solvent, which is marked', () => {
  const spectrum = carbon([...CHLOROFORM, [21, 30], [128.3, 40], [170.2, 25]], 'CDCl3')
  detectCarbons(spectrum)
  const found = spectrum.ranges.values.flatMap(r => r.signals.map(s => [Math.round(s.delta), s.kind]))
  assert.deepEqual(found, [[21, 'signal'], [77, 'nmrSolvent'], [128, 'signal'], [170, 'signal']])
})

test('the solvent is recognised with a wrong label and a scale that is off', () => {
  const spectrum = carbon([...CHLOROFORM.map(([d, h]) => [d - 1.2, h]), [40, 60]], 'DMSO')
  detectCarbons(spectrum)
  assert.deepEqual(spectrum.ranges.values.map(r => r.signals[0].kind), ['signal', 'nmrSolvent'])
})

test('noise alone gives no carbons', () => {
  const spectrum = carbon([], 'CDCl3')
  detectCarbons(spectrum)
  assert.equal(spectrum.ranges.values.length, 0)
})

function proton(ranges, solvent) {
  const values = ranges.map(([delta, absolute]) => ({
    from: delta - 0.02,
    to: delta + 0.02,
    absolute,
    integration: 0,
    signals: [{ delta, kind: 'signal', multiplicity: 's', peaks: [{ x: delta, y: absolute }] }],
  }))
  return { info: { nucleus: '1H', solvent }, ranges: { values, options: { sum: 100 } } }
}

test('integrals add up to the hydrogens that give a signal, without solvent and water', () => {
  const spectrum = proton([[1.2, 30], [3.31, 80], [3.7, 20], [4.9, 300]], 'MeOD')
  scaleProtons(spectrum, { hydrogens: 6, exchangeable: 1 })
  const { values, options } = spectrum.ranges
  assert.deepEqual(values.map(r => r.signals[0].kind), ['signal', 'nmrSolvent', 'signal', 'nmrSolvent'])
  assert.equal(options.sum, 5)
  assert.deepEqual([values[0], values[2]].map(r => Math.round(r.integration)), [3, 2])
})

test('zones in the noise and on the ridge of a strong signal are dropped', () => {
  const next = noise(3)
  const z = Array.from({ length: 200 }, () => Float64Array.from({ length: 200 }, () => next()))
  for (const row of z) row[50] *= 20 // t1 noise
  z[100][50] = 5000
  z[40][150] = 1000
  z[60][120] = 5
  z[160][50] = 200
  const zone = (r, c) => ({ signals: [{ x: { delta: c }, y: { delta: r } }] })
  const all = [zone(100, 50), zone(40, 150), zone(60, 120), zone(160, 50)]
  const spectrum = { info: { experiment: 'hsqc' }, data: { rr: { z, minX: 0, maxX: 199, minY: 0, maxY: 199 } } }
  assert.deepEqual(dropNoise(all, spectrum), all.slice(0, 2))
})

test('signals at both ends of the carbon axis are artefacts', () => {
  const z = Array.from({ length: 200 }, () => new Float64Array(200).fill(0.1))
  for (const [r, c] of [[3, 50], [195, 50], [5, 120], [80, 90]]) z[r][c] = 100
  const zone = (r, c) => ({ signals: [{ x: { delta: c }, y: { delta: r } }] })
  const all = [zone(3, 50), zone(195, 50), zone(5, 120), zone(80, 90)]
  const spectrum = { info: { experiment: 'hsqc' }, data: { rr: { z, minX: 0, maxX: 199, minY: 0, maxY: 199 } } }
  assert.deepEqual(dropNoise(all, spectrum), all.slice(2))
})

test('a scale is moved by its shift filter', () => {
  const hints = { experiments: { '2_13c': { shift: { '13C': -2 } }, '3_hsqc': { shift: { '13C': -2 } } } }
  const carbons = { selector: { files: ['data/x/2_13c/pdata/1/1r'] }, info: { nucleus: '13C', dimension: 1 }, filters: [] }
  assert.deepEqual(moveScale(carbons, hintsFor(carbons, hints).shift), ['13C by -2 ppm'])
  assert.equal(carbons.filters[0].value.shift, -2)

  const hsqc = {
    selector: { files: ['data/x/3_hsqc/ser'] },
    info: { nucleus: ['1H', '13C'], dimension: 2 },
    filters: [{ name: 'shift2DY', value: { shift: 0.5 } }],
  }
  moveScale(hsqc, hintsFor(hsqc, hints).shift)
  assert.deepEqual(hsqc.filters.map(f => f.value.shift), [-1.5])
  assert.deepEqual(hintsFor({ selector: { files: ['data/x/4_1h/fid'] } }, hints), {})
})
