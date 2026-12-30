import { test } from 'node:test'
import assert from 'node:assert/strict'
import { detectCarbons } from '../build/parse/data/data1D/detectCarbons.js'
import { correctPhase } from '../build/parse/data/data1D/correctPhase.js'
import { isPhaseDoubtful } from '../build/parse/data/data1D/isPhaseDoubtful.js'
import { detectRanges } from '../build/parse/data/data1D/detectRanges.js'
import { scaleProtons } from '../build/parse/data/data1D/scaleProtons.js'
import { isPlainProton } from '../build/parse/data/data1D/isPlainProton.js'
import { dropNoise } from '../build/parse/data/data2d/dropNoise.js'
import { detectionParts } from '../build/parse/data/data2d/detectionParts.js'
import { readAnalogueMode } from '../build/parse/prase-spectra.js'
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

const shown = spectrum =>
  spectrum.ranges.values.flatMap(r =>
    r.signals.map(s => [Math.round(s.delta), s.kind, Math.sign(s.peaks[0].y)])
  )
const pick = (lines, pulseSequence) => {
  const spectrum = carbon(lines, 'CDCl3')
  spectrum.info.pulseSequence = pulseSequence
  detectCarbons(spectrum)
  return shown(spectrum)
}

test('the downward lines of edited spectra are picked with heights below zero', () => {
  const lines = [[21, 60], [35, -50], [128.3, 40]]
  const expected = [[21, 'signal', 1], [35, 'signal', -1], [128, 'signal', 1]]
  assert.deepEqual(pick(lines, 'dept135'), expected)
  assert.deepEqual(pick(lines, 'jmod'), expected)
  // under an ordinary name one line proves nothing, two do
  assert.deepEqual(pick(lines, 'zgpg30'), expected.filter(([, , sign]) => sign > 0))
  assert.deepEqual(pick([...lines, [60, -50]], 'zgpg30'), [expected[0], expected[1], [60, 'signal', -1], expected[2]])
  // what points down in a DEPT-90 is left over
  assert.deepEqual(pick([...lines, [60, -50]], 'dept90'), expected.filter(([, , sign]) => sign > 0))
})

test('a solvent that points down is marked, and its feet are not signals', () => {
  const lines = [...CHLOROFORM.map(([ppm, height]) => [ppm, -height]), [21, 60], [35, -50]]
  assert.deepEqual(pick(lines, 'jmod'), [[21, 'signal', 1], [35, 'signal', -1], [77, 'nmrSolvent', -1]])
})

test('the feet of a very strong solvent do not turn an ordinary spectrum round', () => {
  // the solvent swings further below zero than above
  const swing = CHLOROFORM.flatMap(([ppm, height]) => [[ppm, height / 10], [ppm + 0.12, -height]])
  const found = pick([...swing, [21, 60], [128.3, 40], [170.2, 45]], 'zgpg30')
  assert.deepEqual(found.filter(([, kind]) => kind === 'signal').map(([ppm]) => ppm), [21, 128, 170])
  assert.ok(found.some(([ppm, kind, sign]) => ppm === 77 && kind === 'nmrSolvent' && sign > 0))
})

test('feet of a strong line and waves of the baseline are no downward lines', () => {
  const waves = Array.from({ length: 80 }, (_, i) => [100 + i * 0.02, -30])
  const lines = [[21, 2000], [21.7, -100], [35, 40], [35.2, -40], ...waves]
  assert.deepEqual(pick(lines, 'jmod').filter(([, , sign]) => sign < 0), [])
})

test('the solvent is recognised with a wrong label and a scale that is off', () => {
  const spectrum = carbon([...CHLOROFORM.map(([d, h]) => [d - 1.2, h]), [40, 60]], 'DMSO')
  detectCarbons(spectrum)
  assert.deepEqual(spectrum.ranges.values.map(r => r.signals[0].kind), ['signal', 'nmrSolvent'])
})

test('the C=O of acetone is marked, although it moves with water', () => {
  const methyl = [1, 3, 6, 7, 6, 3, 1].map((h, i) => [29.84 + (i - 3) * 0.194, h * 100])
  for (const carbonyl of [206.45, 207.3]) {
    const spectrum = carbon([...methyl, [carbonyl - 0.15, 60], [carbonyl, 900], [128, 40]], 'Acetone')
    detectCarbons(spectrum)
    const found = spectrum.ranges.values.flatMap(r => r.signals.map(s => [Math.round(s.delta), s.kind]))
    const compound = found.filter(([, kind]) => kind === 'signal').map(([ppm]) => ppm)
    assert.ok(compound.includes(128), `${carbonyl}: ${JSON.stringify(found)}`)
    assert.ok(found.some(([ppm, kind]) => ppm === Math.round(carbonyl) && kind === 'nmrSolvent'))
  }
})

test('a ketone far from the C=O of acetone stays a signal of the compound', () => {
  const methyl = [1, 3, 6, 7, 6, 3, 1].map((h, i) => [29.84 + (i - 3) * 0.194, h * 100])
  const spectrum = carbon([...methyl, [206.26, 600], [207.3, 300], [128, 400]], 'Acetone')
  detectCarbons(spectrum)
  const kinds = spectrum.ranges.values.map(r => r.signals[0].kind)
  assert.deepEqual(kinds, ['nmrSolvent', 'signal', 'nmrSolvent', 'signal'])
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

test('a compound without a signal gets no integrals', () => {
  const spectrum = proton([[3.31, 80], [4.9, 300]], 'MeOD')
  scaleProtons(spectrum, { hydrogens: 6 })
  assert.deepEqual(spectrum.ranges.values.map(r => r.integration), [0, 0])
  assert.equal(spectrum.ranges.options.sum, 100)
})

test('weak protons are found beside strong water', () => {
  const size = 65536
  const next = noise(5)
  const x = Float64Array.from({ length: size }, (_, i) => -2 + (14 * i) / (size - 1))
  const re = Float64Array.from({ length: size }, () => next())
  for (const [ppm, height] of [[4.87, 100000], [6.2, 1000], [7.4, 2000], [7.9, 20]]) {
    for (let i = 0; i < size; i++) re[i] += height / (1 + (((x[i] - ppm) * 400) / 0.5) ** 2)
  }
  const spectrum = {
    info: { nucleus: '1H', originFrequency: 400, solvent: 'MeOD', dimension: 1, experiment: '' },
    data: { x, re },
    filters: [],
    ranges: { values: [], options: { sum: 100 } },
  }
  detectRanges(spectrum, { hints: { hydrogens: 3 } })
  const found = spectrum.ranges.values
    .filter(r => r.signals[0].kind === 'signal')
    .map(r => [Math.round(r.signals[0].delta * 10) / 10, Math.round(r.integration)])
  assert.deepEqual(found, [[6.2, 1], [7.4, 2]])
})

test('a 1D NOESY with presaturation counts hydrogens, a selective one does not', () => {
  const is = (experiment, pulseSequence) =>
    isPlainProton({ info: { nucleus: '1H', experiment, pulseSequence } })
  assert.ok(is('noesy', 'noesypr1d') && is('noesy', 'noesygppr1d') && is('1d', 'zg30') && is('', undefined))
  assert.ok(!is('noesy', 'selnogpzs.2') && !is('dept', 'dept135'))
})

/** A 13C spectrum with a phase error, before the phase correction. */
function skewed(lines, ph0, ph1, experiment = '1d', nucleus = '13C') {
  const size = 65536
  const next = noise(9)
  const x = Float64Array.from({ length: size }, (_, i) => -10 + (220 * i) / (size - 1))
  const re = new Float64Array(size)
  const im = new Float64Array(size)
  for (let i = 0; i < size; i++) {
    let [a, b] = [next(), next()]
    for (const [ppm, height] of lines) {
      const off = ((x[i] - ppm) * 100) / 0.75
      a += height / (1 + off * off)
      b -= (height * off) / (1 + off * off)
    }
    const angle = ((ph0 + ph1 * (1 - i / size)) * Math.PI) / 180
    re[i] = a * Math.cos(angle) - b * Math.sin(angle)
    im[i] = a * Math.sin(angle) + b * Math.cos(angle)
  }
  const info = { nucleus, originFrequency: 100, dimension: 1, isComplex: true, isFid: false, isFt: true, experiment }
  const data = { x, re, im }
  return {
    info,
    originalInfo: info,
    data,
    originalData: data,
    filters: [{ id: '1', name: 'phaseCorrection', enabled: true, value: { ph0: 0, ph1: 0, absolute: false } }],
    ranges: { values: [], options: { sum: 100 } },
    peaks: { values: [], options: {} },
    integrals: { values: [], options: { sum: 100 } },
  }
}

const LINES = [[20, 300], [45, 200], [77, 3000], [110, 250], [130, 400], [170, 100]]

test('skewed and upside down 13C spectra get their phase right', () => {
  for (const [ph0, ph1] of [[180, 0], [60, 200], [-100, -300]]) {
    const spectrum = skewed(LINES, ph0, ph1)
    assert.ok(correctPhase(spectrum))
    for (const [ppm, height] of LINES) {
      const at = Math.round(((ppm + 10) / 220) * 65535)
      assert.ok(Math.max(...spectrum.data.re.slice(at - 3, at + 4)) > 0.9 * height, `${ppm} ppm with ${ph0}, ${ph1}`)
    }
  }
})

test('a 1H spectrum with much signal below zero gets its phase right', () => {
  const spectrum = skewed(LINES, 100, 60, '1d', '1H')
  assert.ok(isPhaseDoubtful(spectrum))
  assert.ok(correctPhase(spectrum))
  assert.equal(isPhaseDoubtful(spectrum), false)
  assert.equal(correctPhase(spectrum), false)
})

test('a phase that is right stays, and so does the one of a DEPT', () => {
  assert.equal(correctPhase(skewed(LINES, 5, 10)), false)
  assert.equal(correctPhase(skewed(LINES, 180, 0, 'dept')), false)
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
  assert.deepEqual(dropNoise(all, spectrum, 5), all.slice(0, 3)) // a lower limit lets the weak one in
})

test('signals at both ends of the carbon axis are artefacts', () => {
  const z = Array.from({ length: 200 }, () => new Float64Array(200).fill(0.1))
  for (const [r, c] of [[3, 50], [195, 50], [5, 120], [80, 90]]) z[r][c] = 100
  const zone = (r, c) => ({ signals: [{ x: { delta: c }, y: { delta: r } }] })
  const all = [zone(3, 50), zone(195, 50), zone(5, 120), zone(80, 90)]
  const spectrum = { info: { experiment: 'hsqc' }, data: { rr: { z, minX: 0, maxX: 199, minY: 0, maxY: 199 } } }
  assert.deepEqual(dropNoise(all, spectrum), all.slice(2))
})

test('a spectrum recorded without a digital filter can be read', async () => {
  const acqus = { name: 'acqus', text: async () => '##$DIGMOD= 0\n##$DSPFVS= -1\n##$GRPDLY= -1\n' }
  readAnalogueMode({ files: [acqus] })
  assert.equal(await acqus.text(), '##$DIGMOD= 0\n##$DSPFVS= 0\n##$GRPDLY= -1\n')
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

test('water at the ends of the carbon axis and its ridge do not hide the compound', () => {
  const spectrum = (ends, ridge) => {
    const z = Array.from({ length: 100 }, () => new Array(101).fill(0))
    z[50][30] = 10 // 3 ppm
    z[0][47] = ends // 4.7 ppm
    z[60][47] = ridge
    return { info: { nucleus: ['1H', '13C'] }, data: { rr: { z, minX: 0, maxX: 10, minY: 0, maxY: 99 } } }
  }
  const whole = { fromX: 0, toX: 10, fromY: 0, toY: 99 }
  assert.deepEqual(detectionParts(spectrum(20, 20)), [whole])
  assert.deepEqual(detectionParts(spectrum(1000, 20)), [{ ...whole, fromY: 4, toY: 95 }])
  const parts = detectionParts(spectrum(1000, 100))
  assert.deepEqual(parts.map(p => [p.fromX, p.toX, p.fromY]), [[0, 4.4, 4], [4.4, 5, 4], [5, 10, 4]])
  const same = spectrum(1000, 100)
  same.info.nucleus = ['1H', '1H']
  assert.deepEqual(detectionParts(same), [whole])
})
