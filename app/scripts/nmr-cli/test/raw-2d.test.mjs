import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readIncrements } from '../build/parse/data/data2d/readIncrements.js'
import {
  parseProcpar,
  readVarian2D,
} from '../build/parse/data/data2d/readVarian2D.js'
import { initiateDatum2D } from '../build/parse/data/data2d/initiateDatum2D.js'
import { transform2D } from '../build/parse/data/data2d/transform2D.js'

const ROWS = 64
const COLUMNS = 128
const F1 = 0.2 // of the width, from the middle of the axis
const F2 = 0.125

const turn = (frequency, time) => 2 * Math.PI * frequency * time
const range = length => Array.from({ length }, (_, i) => i)

/** Rows with one signal at F2, with these amplitudes. */
function rowsWith(amplitudes) {
  const row = f =>
    amplitudes.map(a =>
      Float64Array.from({ length: COLUMNS }, (_, i) => a * f(turn(F2, i)))
    )
  const plane = z => ({ z, minX: 0, maxX: 1, minY: 0, maxY: 1 })
  return { re: plane(row(Math.cos)), im: plane(row(Math.sin)) }
}

function rawSpectrum(acquisitionScheme, amplitudes, meta = {}) {
  return initiateDatum2D({
    info: {
      dimension: 2, isFid: true, isComplex: true, isFt: false,
      acquisitionScheme, nucleus: ['1H', '1H'],
      baseFrequency: [100, 100], frequencyOffset: [500, 500], spectralWidth: [10, 10],
    },
    meta,
    data: rowsWith(amplitudes),
    filters: [
      { name: 'fftDimension1', value: {}, enabled: true },
      { name: 'zeroFillingDimension2', value: { nbPoints: 128 }, enabled: true },
      { name: 'fftDimension2', value: {}, enabled: true },
    ],
    processingInfo: {},
    originalProcessingInfo: {},
  })
}

/** Heights along the indirect axis, by position from the middle in parts of the width. */
function profile({ z }) {
  return z.map((row, i) => ({
    at: i / z.length - 0.5,
    height: Math.max(...row.map(Math.abs)),
  }))
}

function strongest(part) {
  return profile(part).reduce((a, b) => (b.height > a.height ? b : a))
}

/** Highest signal that is farther than 0.05 from the position. */
function elsewhere(part, position) {
  return Math.max(
    ...profile(part)
      .filter(({ at }) => Math.abs(at - position) > 0.05)
      .map(({ height }) => height)
  )
}

const close = (a, b) => assert.ok(Math.abs(a - b) < 0.02, `${a} is not ${b}`)

/** States: cosine and sine for each point; every other point changes its sign in States-TPPI. */
const pairsAt = (points, sign = () => 1) =>
  points.flatMap(t => [
    sign(t) * Math.cos(turn(F1, t)),
    sign(t) * Math.sin(turn(F1, t)),
  ])

// where the same frequency is in a spectrum with all points
const expected = (() => {
  const spectrum = rawSpectrum('States', pairsAt(range(ROWS)))
  transform2D(spectrum)
  return strongest(spectrum.data.rr).at
})()

test('TPPI gives one signal, at the place it has with States', () => {
  // twice as fast, and the phase of the transmitter goes back by 90 degrees each time
  const amplitudes = range(2 * ROWS).map(k => Math.cos(turn(F1, k / 2) - (Math.PI / 2) * k))
  const spectrum = rawSpectrum('TPPI', amplitudes)
  spectrum.filters[1].value = { nbPoints: 256 }
  transform2D(spectrum)
  const { at, height } = strongest(spectrum.data.rr)
  close(at, expected)
  assert.ok(elsewhere(spectrum.data.rr, at) < 0.2 * height)
  assert.equal(spectrum.info.acquisitionScheme, 'TPPI')
  assert.deepEqual(spectrum.filters.at(-1).value, {})
})

test('TPPI: what does not evolve leaves no signal at the edge, and a sine is as good as a cosine', () => {
  const amplitudes = range(2 * ROWS).map(k => 5 + Math.sin(turn(F1, k / 2) - (Math.PI / 2) * k))
  const spectrum = rawSpectrum('TPPI', amplitudes)
  spectrum.filters[1].value = { nbPoints: 256 }
  transform2D(spectrum)
  const { at, height } = strongest(spectrum.data.rr)
  close(at, expected)
  assert.ok(elsewhere(spectrum.data.rr, at) < 0.2 * height)
})

for (const [scheme, sign] of [
  ['States', () => 1],
  ['States-TPPI', t => (t % 2 ? -1 : 1)],
]) {
  test(`${scheme} with non-uniform sampling has its signal at the right place`, () => {
    const nuslist = range(ROWS).filter(t => (t * t) % 7 < 3)
    const spectrum = rawSpectrum(scheme, pairsAt(nuslist, sign), {
      nuslist,
      NusTD: [0, 2 * ROWS],
    })
    if (scheme === 'States-TPPI') {
      spectrum.filters.at(-1).value = { acquisitionScheme: 'states-tppi' }
    }
    transform2D(spectrum)
    const { at, height } = strongest(spectrum.data.rr)
    close(at, expected)
    assert.ok(elsewhere(spectrum.data.rr, at) < 0.3 * height)
    assert.equal(spectrum.info.acquisitionScheme, scheme)
    assert.equal(spectrum.originalInfo.acquisitionScheme, scheme)
  })
}

/** A file as file-collection returns it. */
function fileOf(relativePath, content) {
  return {
    relativePath,
    name: relativePath.split('/').at(-1),
    text: async () => content,
    arrayBuffer: async () => content,
  }
}

test('old Bruker files have the scheme in proc2s', async () => {
  const read = async (text, info = {}) => {
    const spectrum = {
      info: { dimension: 2, isFid: true, ...info },
      originalInfo: {},
      selector: { files: ['a/7/acqus', 'a/7/ser'] },
    }
    const files = [fileOf('a/7/pdata/1/proc2s', text)]
    await readIncrements({ spectra: [spectrum] }, { files })
    assert.equal(spectrum.info.reverse?.[1], spectrum.originalInfo.reverse?.[1])
    return [spectrum.info.acquisitionScheme, spectrum.info.reverse?.[1]]
  }
  assert.deepEqual(await read('##$MC2= 5\n##$REVERSE= no\n'), ['Echo-antiecho', undefined])
  assert.deepEqual(await read('##$MC2= 5\n##$REVERSE= yes\n'), ['Echo-antiecho', true])
  assert.deepEqual(await read('##$MC2= 2\n'), ['TPPI', undefined])
  assert.deepEqual(await read('##$MC2= 0\n'), [undefined, undefined])
  assert.deepEqual(await read('##$MC2= 2\n', { acquisitionScheme: 'States' }), ['States', undefined])
})

test('JEOL files list the measured increments in ms, big-endian', async () => {
  const read = async times => {
    const bytes = new DataView(new ArrayBuffer(4096))
    bytes.setUint32(1220 + 4, 2048)
    bytes.setUint32(1252 + 4, 8 * times.length)
    times.forEach((time, i) => bytes.setFloat64(2048 + 8 * i, time))
    const spectrum = {
      info: { dimension: 2, isFid: true },
      meta: { sampling: 'NonUniform', y_sweep: 10_000, y_points: 4 },
      selector: { files: ['a/b.jdf'] },
    }
    await readIncrements(
      { spectra: [spectrum] },
      { files: [fileOf('a/b.jdf', bytes.buffer)] }
    )
    return spectrum.meta.nuslist
  }
  assert.deepEqual(await read([0, 0.1, 0.4, 0.7, 0, 0]), [0, 1, 4, 7])
  assert.equal(await read([0, 0, 0, 0]), undefined) // left out of an anonymised copy
  assert.equal(await read([0, 0.13, 0.4, 0.7]), undefined)
})

/** An experiment of VnmrJ with one signal: 1H at 7 ppm and 13C at 120 ppm. */
function varian({ f1coef, phases, rowOf, ...changes }) {
  const [sw, sw1, reffrq, reffrq1] = [4000, 20_000, 400, 100.58]
  const values = {
    np: 2 * COLUMNS, ni: ROWS, arraydim: ROWS * phases.length, sw, sw1, at: COLUMNS / sw,
    sfrq: 400.002, dfrq: 100.59, reffrq, reffrq1,
    rfl: 400, rfp: 0, rfl1: 1000, rfp1: 0, temp: 25, nt: 4, d1: 1, ...changes,
  }
  const texts = {
    tn: 'H1', dn: 'C13', axis: 'pd', array: phases.length > 1 ? 'phase' : '', f1coef,
    seqfil: 'gHSQC', pslabel: 'gHSQC', solvent: 'CDCl3',
  }
  const procpar = [
    ...Object.entries(values).map(([k, v]) => `${k} 1 1 0 0 0 2 1 0 1 64\n1 ${v} \n0 `),
    ...Object.entries(texts).map(([k, v]) => `${k} 2 2 0 0 0 2 1 0 1 64\n1 "${v}"\n0 `),
    `phase 7 1 8 0 1 2 1 0 1 64\n${phases.length} ${phases.join(' ')} \n0 `,
  ].join('\n')

  const blocks = ROWS * phases.length
  const perBlock = 28 + 8 * COLUMNS
  const view = new DataView(new ArrayBuffer(32 + blocks * perBlock))
  ;[blocks, 1, 2 * COLUMNS, 4, 8 * COLUMNS, perBlock].forEach((v, i) => view.setInt32(4 * i, v))
  view.setInt16(26, 0x49) // data, 32 bits, float
  const w2 = (7 * reffrq - (sw / 2 - values.rfl)) / sw
  const w1 = (120 * reffrq1 - (sw1 / 2 - values.rfl1)) / sw1
  for (let block = 0; block < blocks; block++) {
    const t1 = Math.floor(block / phases.length)
    const [a, b] = rowOf(turn(w1, t1), block % phases.length)
    for (let i = 0; i < COLUMNS; i++) {
      const [c, s] = [Math.cos(turn(w2, i)), Math.sin(turn(w2, i))]
      const at = 32 + block * perBlock + 28 + 8 * i
      view.setFloat32(at, 1000 * (a * c - b * s))
      view.setFloat32(at + 4, -1000 * (a * s + b * c))
    }
  }
  return { files: [fileOf('x/1/procpar', procpar), fileOf('x/1/fid', view.buffer)] }
}

function strongestPoint({ z, minX, maxX, minY, maxY }) {
  let best = { height: 0 }
  z.forEach((row, r) =>
    row.forEach((value, c) => {
      if (Math.abs(value) <= best.height) return
      best = {
        height: Math.abs(value),
        x: minX + (c * (maxX - minX)) / row.length,
        y: minY + (r * (maxY - minY)) / z.length,
      }
    })
  )
  return best
}

const STATES = '1 0 0 0 0 0 -1 0'
const GRADIENTS = '1 0 1 0 0 -1 0 1'

for (const [name, experiment] of Object.entries({
  States: {
    f1coef: STATES, phases: [1, 2],
    rowOf: (angle, second) => [second ? -Math.sin(angle) : Math.cos(angle), 0],
  },
  'selected by gradients': {
    f1coef: GRADIENTS, phases: [1, 2],
    rowOf: (angle, second) => [Math.cos(angle), second ? -Math.sin(angle) : Math.sin(angle)],
  },
})) {
  test(`raw 2D spectra of Varian are read: ${name}`, async () => {
    const { spectra, failed } = await readVarian2D(varian(experiment))
    assert.deepEqual(failed, [])
    const [spectrum] = spectra.map(initiateDatum2D)
    assert.deepEqual(spectrum.info.nucleus, ['1H', '13C'])
    transform2D(spectrum)
    const { x, y } = strongestPoint(spectrum.data.rr)
    assert.ok(Math.abs(x - 7) < 0.1, `1H at ${x}`)
    assert.ok(Math.abs(y - 120) < 4, `13C at ${y}`)
  })
}

test('Varian spectra that cannot be placed are not read', async () => {
  const usual = { f1coef: STATES, phases: [1, 2], rowOf: () => [1, 0] }
  const reasonOf = async changes => (await readVarian2D(varian({ ...usual, ...changes }))).failed[0]?.reason
  assert.match(await reasonOf({ arraydim: 96 }), /non-uniformly/)
  assert.match(await reasonOf({ rfl1: -1, dfrq: 400 }), /not understood/)
  assert.equal(await reasonOf({}), undefined)
})

test('one FID is no 2D spectrum', async () => {
  const { spectra, failed } = await readVarian2D(
    varian({ f1coef: '', phases: [1], rowOf: () => [1, 0], ni: 0 })
  )
  assert.deepEqual([spectra, failed], [[], []])
})

test('text of a procpar file can run over several lines', () => {
  const text = 'a 2 2 8 0 0 2 1 0 1 64\n2 "x\ny"\n"z"\n0 \nb 1 1 0 0 0 2 1 0 1 64\n2 1 2 \n0 \n'
  assert.deepEqual(parseProcpar(text), { a: ['x\ny', 'z'], b: ['1', '2'] })
})
