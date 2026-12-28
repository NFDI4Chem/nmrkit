import type { FileCollection } from 'file-collection'

/** Frequency at 0 ppm against that of 1H (IUPAC 2008, TMS; 15N on liquid ammonia as in biomolecular NMR) */
const RATIO: Record<string, number> = {
  '1H': 1,
  '13C': 0.2514502,
  '15N': 0.10132912,
  '19F': 0.94094011,
  '31P': 0.4048074,
}
const SAME_FREQUENCY = 0.005
const FARTHEST = 400 // ppm; an axis with its middle beyond this is misread

const FILE_HEADER = 32
const BLOCK_HEADER = 28
const [IS_SPECTRUM, IS_LONG, IS_FLOAT] = [0x2, 0x4, 0x8]

type File = FileCollection['files'][number]
type Procpar = Record<string, string[]>
type Row = Float64Array

interface Plane {
  re: Row[]
  im: Row[]
}

/**
 * Raw 2D spectra of Varian and Agilent spectrometers, which the reader of
 * nmrium-core-plugins refuses ("We currently do not support 2D varian spectra").
 * Returned as that reader returns other raw 2D spectra, with the usual filters.
 */
export async function readVarian2D(collection: FileCollection) {
  const spectra: any[] = []
  const failed: Array<{ name: string; reason: string }> = []
  const files = new Map(collection.files.map(f => [f.relativePath, f]))
  for (const [path, file] of files) {
    if (file.name !== 'procpar') continue

    const folder = path.slice(0, -'procpar'.length)
    const fid = files.get(`${folder}fid`)
    if (!fid) continue
    try {
      const spectrum = await readFolder(file, fid)
      if (spectrum) spectra.push(spectrum)
    } catch (e) {
      const reason = e instanceof Error ? e.message : String(e)
      failed.push({ name: folder, reason })
    }
  }
  return { spectra, failed }
}

async function readFolder(procparFile: File, fid: File) {
  const procpar = parseProcpar(await procparFile.text())
  const increments = numberOf(procpar, 'ni')
  if (!(increments > 1)) return null

  const view = new DataView(await fid.arrayBuffer())
  const status = view.getInt16(26)
  if (status & IS_SPECTRUM) throw new Error('the fid file holds a spectrum')
  if (numberOf(procpar, 'ni2') > 1) throw new Error('more than two dimensions')
  // J-resolved: the second axis holds coupling constants in Hz
  if (/2dj|jres/i.test(textOf(procpar, 'seqfil'))) {
    throw new Error('J-resolved spectra are not supported')
  }

  const perIncrement = Math.max(procpar.phase?.length ?? 1, 1)
  const arrayed = textOf(procpar, 'array')
  if (perIncrement > 2 || !(arrayed === '' || arrayed === 'phase')) {
    throw new Error(`parameters other than phase were varied: ${arrayed}`)
  }
  const planned = numberOf(procpar, 'arraydim')
  if (planned > 0 && planned !== increments * perIncrement) {
    throw new Error('sampled non-uniformly, without the list of increments')
  }

  const { re, im, isReversed } = combine(
    readRows(view, status),
    perIncrement,
    textOf(procpar, 'f1coef')
  )
  const info = describe(procpar, perIncrement, isReversed)
  const { numberOfPoints, experiment } = info
  const plane = (z: Row[]) => ({
    ...extremes(z),
    z,
    minX: 0,
    maxX: numberOf(procpar, 'at'),
    minY: 0,
    maxY: z.length,
  })
  return {
    id: crypto.randomUUID(),
    info,
    originalInfo: info,
    processingInfo: { shiftDirect: 0, shiftIndirect: 0 },
    originalProcessingInfo: { shiftDirect: 0, shiftIndirect: 0 },
    meta: Object.fromEntries(
      Object.entries(procpar).map(([k, v]) => [k, v.length > 1 ? v : v[0]])
    ),
    display: { name: info.name },
    data: { re: plane(re), im: plane(im) },
    filters: usualFilters(experiment, numberOfPoints),
    selector: { files: [fid.relativePath, procparFile.relativePath] },
  }
}

/** Name and values of each parameter; text values without their quotes. */
export function parseProcpar(text: string): Procpar {
  const lines = text.split('\n')
  const found: Procpar = {}
  let at = 0
  while (at + 1 < lines.length) {
    const [name, , basicType] = lines[at].trim().split(/\s+/)
    if (!name || basicType === undefined) {
      at++
      continue
    }
    const [, count, first] = /^\s*(\d+) ?(.*)$/.exec(lines[at + 1]) ?? []
    if (count === undefined) throw new Error('not a procpar file')
    at += 2
    if (basicType === '2') {
      const values: string[] = []
      let rest = first
      for (let n = 0; n < Number(count); n++) {
        if (n > 0) rest = lines[at++] ?? ''
        // a text value can run over several lines
        while ((rest.split('"').length - 1) % 2 === 1 && at < lines.length) {
          rest += `\n${lines[at++]}`
        }
        values.push(rest.trim().slice(1, -1))
      }
      found[name] = values
    } else {
      found[name] = first.trim().split(/\s+/)
    }
    at++ // the values that are allowed
  }
  return found
}

/** One row of complex points for each FID. The imaginary part has the sense of the 1D reader. */
function readRows(view: DataView, status: number): Plane {
  const [blocks, traces, points, size, , perBlock] = [0, 4, 8, 12, 16, 20].map(
    offset => view.getInt32(offset)
  )
  if (traces !== 1) throw new Error(`${traces} signals per block`)

  let read = (at: number) => view.getInt16(at)
  if (status & IS_FLOAT) read = at => view.getFloat32(at)
  else if (status & IS_LONG) read = at => view.getInt32(at)

  const re: Row[] = []
  const im: Row[] = []
  // a measurement that was stopped has fewer blocks than the header says
  for (let block = 0; block < blocks; block++) {
    const start = FILE_HEADER + block * perBlock + BLOCK_HEADER
    if (start + points * size > view.byteLength) break
    const [a, b] = [new Float64Array(points / 2), new Float64Array(points / 2)]
    for (let i = 0; i < points / 2; i++) {
      a[i] = read(start + 2 * i * size)
      b[i] = -read(start + (2 * i + 1) * size)
    }
    re.push(a)
    im.push(b)
  }
  return { re, im }
}

/**
 * f1coef says how VnmrJ makes the two parts of a point of the second axis from
 * the FIDs of an increment: four factors for each part, for the real and the
 * imaginary half of each spectrum. Applied to the FIDs, it leaves the pairs of
 * the States method, whatever the gradients of the sequence select.
 */
export function combine({ re, im }: Plane, perIncrement: number, f1coef: string) {
  const factors = f1coef.trim() ? f1coef.trim().split(/\s+/).map(Number) : []
  if (perIncrement === 1) return { re, im, isReversed: factors[3] < 0 }

  const [a, b, c, d, e, f, g, h] =
    factors.length === 0 ? [1, 0, 0, 0, 0, 0, -1, 0] : factors
  if (factors.length !== 0 && factors.length !== 8) {
    throw new Error(`f1coef is not understood: ${f1coef}`)
  }
  const pairs: Plane = { re: [], im: [] }
  // the imaginary half of a spectrum is the real one of i times the FID, because
  // the FIDs here are the complex conjugate of the measured ones
  const add = (first: number, [p, q, r, s]: number[]) => {
    const length = re[first].length
    const [x, y] = [new Float64Array(length), new Float64Array(length)]
    for (let i = 0; i < length; i++) {
      x[i] =
        p * re[first][i] - q * im[first][i] +
        r * re[first + 1][i] - s * im[first + 1][i]
      y[i] =
        p * im[first][i] + q * re[first][i] +
        r * im[first + 1][i] + s * re[first + 1][i]
    }
    pairs.re.push(x)
    pairs.im.push(y)
  }
  for (let row = 0; row + 1 < re.length; row += 2) {
    add(row, [a, b, c, d])
    add(row, [e, f, g, h])
  }
  return { ...pairs, isReversed: false }
}

function describe(procpar: Procpar, perIncrement: number, isReversed: boolean) {
  const program = textOf(procpar, 'seqfil') || textOf(procpar, 'pslabel')
  const experiment = experimentOf(program)
  const [observed, other] = ['tn', 'dn'].map(key => nucleusOf(textOf(procpar, key)))
  const carrier = numberOf(procpar, 'sfrq')
  const reference = numberOf(procpar, 'reffrq')
  const direct = {
    nucleus: observed,
    // some files hold the frequency of the other nucleus as reffrq
    base: isNear(reference, carrier) ? reference : carrier,
    carrier,
    width: numberOf(procpar, 'sw'),
    line: numberOf(procpar, 'rfl'),
    shift: numberOf(procpar, 'rfp') || 0,
  }
  const width = numberOf(procpar, 'sw1')
  const middle = middleOf(direct)
  let indirect = { ...direct, width, middle }

  const second = secondNucleus(procpar, observed, other, experiment)
  if (second !== observed) {
    const zero = (direct.base * RATIO[second]) / RATIO[observed]
    const reference = numberOf(procpar, 'reffrq1')
    const axis = {
      nucleus: second,
      base: isNear(reference, zero) ? reference : zero,
      carrier: numberOf(procpar, 'dfrq'),
      width,
      line: numberOf(procpar, 'rfl1'),
      shift: numberOf(procpar, 'rfp1') || 0,
    }
    indirect = { ...axis, middle: middleOf(axis) }
  }
  const axes = [{ ...direct, middle }, indirect]
  if (!axes.every(({ base, middle }) => base > 0 && Math.abs(middle) < FARTHEST)) {
    throw new Error('the frequencies of the axes are not understood')
  }

  const name = textOf(procpar, 'pslabel') || program
  return {
    name,
    title: name,
    type: 'NMR FID',
    dimension: 2,
    nucleus: axes.map(axis => axis.nucleus),
    isFid: true,
    isFt: false,
    isComplex: true,
    pulseSequence: program,
    experiment,
    solvent: textOf(procpar, 'solvent'),
    temperature: numberOf(procpar, 'temp'),
    acquisitionScheme: perIncrement === 1 ? 'notPhaseSensitive' : 'States',
    reverse: [false, isReversed],
    numberOfPoints: [
      numberOf(procpar, 'np') / 2,
      numberOf(procpar, 'ni') * perIncrement,
    ],
    numberOfScans: numberOf(procpar, 'nt'),
    acquisitionTime: numberOf(procpar, 'at'),
    relaxationTime: numberOf(procpar, 'd1'),
    originFrequency: axes.map(({ base, middle }) => base * (1 + middle / 1e6)),
    baseFrequency: axes.map(axis => axis.base),
    frequencyOffset: axes.map(({ base, middle }) => middle * base),
    spectralWidth: axes.map(axis => axis.width / axis.base),
  }
}

/** The nucleus of the indirect axis. */
function secondNucleus(
  procpar: Procpar,
  observed: string,
  other: string,
  experiment: string
) {
  // the letter of the second axis: p for the observed, d for the decoupled nucleus
  const letter = textOf(procpar, 'axis')[1]
  if (letter === 'p' || HOMONUCLEAR.has(experiment)) return observed
  if (letter === 'd' && RATIO[observed] && RATIO[other]) return other
  throw new Error('the nucleus of the second axis is unknown')
}

function isNear(frequency: number, expected: number) {
  return Math.abs(frequency / expected - 1) < SAME_FREQUENCY
}

/**
 * ppm in the middle of the axis. The line at rfl Hz from the right edge is at
 * rfp Hz from 0 ppm, as in 1D spectra. If it lies outside, the carrier is right.
 */
function middleOf(axis: {
  base: number
  carrier: number
  width: number
  line: number
  shift: number
}) {
  const { base, carrier, width, line, shift } = axis
  const byCarrier = (carrier / base - 1) * 1e6
  const isInside = line > 0 && line < width
  return isInside ? (width / 2 - line + shift) / base : byCarrier
}

const HOMONUCLEAR = new Set(['cosy', 'noesy', 'roesy', 'tocsy'])
const EXPERIMENTS = [
  'cosy', 'hsqctoxy', 'hsqc', 'hmbc', 'hmqc', 'h2bc', 'noesy', 'roesy', 'tocsy',
]

function experimentOf(program: string) {
  const found = EXPERIMENTS.find(name => program.toLowerCase().includes(name))
  return found === 'hsqctoxy' ? 'hsqctocsy' : (found ?? '2d')
}

/** The filters that nmrium-core-plugins gives a raw 2D spectrum without processing parameters. */
function usualFilters(experiment: string, [points, rows]: number[]) {
  const isCosy = experiment === 'cosy'
  const sizeFor = (length: number, most: number) =>
    Math.min(Math.max(2 ** Math.ceil(Math.log2(length)), 1024), most)
  // a COSY gets as many rows as columns, to be made symmetric
  const sizes = [sizeFor(points, isCosy ? 2048 : 4096), sizeFor(rows, 4096)]
  const offset = { cosy: 0, hmbc: 0, hsqc: 0.5 }[experiment]
  const window =
    offset === undefined
      ? {}
      : { sineBell: { apply: true, options: { offset } } }
  const filters: Array<[string, object]> = [
    ['apodizationDimension1', window],
    ['zeroFillingDimension1', { nbPoints: sizes[0] }],
    ['fftDimension1', {}],
    ['apodizationDimension2', structuredClone(window)],
    ['zeroFillingDimension2', { nbPoints: sizes[isCosy ? 0 : 1] }],
    ['fftDimension2', {}],
  ]
  if (isCosy) filters.push(['symmetrizeCosyLike', {}])
  return filters.map(([name, value]) => ({ name, value, enabled: true }))
}

function nucleusOf(name: string) {
  const [, element, mass] = /^([A-Za-z]+)(\d+)$/.exec(name) ?? []
  return element ? `${mass}${element[0].toUpperCase()}${element.slice(1).toLowerCase()}` : name
}

function textOf(procpar: Procpar, key: string) {
  return procpar[key]?.[0] ?? ''
}

function numberOf(procpar: Procpar, key: string) {
  return Number(procpar[key]?.[0] ?? Number.NaN)
}

function extremes(rows: Row[]) {
  let [minZ, maxZ] = [Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]
  for (const row of rows) {
    for (const value of row) {
      if (value < minZ) minZ = value
      if (value > maxZ) maxZ = value
    }
  }
  return { minZ, maxZ }
}
