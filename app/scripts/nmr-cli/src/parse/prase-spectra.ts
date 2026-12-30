import { randomUUID } from 'node:crypto'
import { join, isAbsolute } from 'node:path'
import {
  NmriumData,
  ParsingOptions,
  type NmriumState,
} from '@zakodium/nmrium-core'
import init from '@zakodium/nmrium-core-plugins'
import playwright, { type Browser, type Page } from 'playwright'
import { FileCollection } from 'file-collection'
import { FileOptionsArgs } from '../index.js'
import { isSpectrum2D } from './data/data2d/isSpectrum2D.js'
import { initiateDatum2D } from './data/data2d/initiateDatum2D.js'
import { initiateDatum1D } from './data/data1D/initiateDatum1D.js'
import {
  correctCutAxis,
  correctNucleus,
  correctSqueezedAxis,
  correctVarianSense,
  correctZero,
} from './data/correctAxis.js'
import { alignDiagonal } from './data/data2d/alignDiagonal.js'
import { correctAxisEnds } from './data/data2d/correctAxisEnds.js'
import { correctStripShift } from './data/data2d/correctStripShift.js'
import {
  isIndirectAxisUnknown,
  nameAcquisitionScheme,
  nameJeolScheme,
} from './data/data2d/nameAcquisitionScheme.js'
import { readIncrements } from './data/data2d/readIncrements.js'
import { readVarian2D } from './data/data2d/readVarian2D.js'
import { transform2D } from './data/data2d/transform2D.js'
import { detectZones } from './data/data2d/detectZones.js'
import { isPhaseDoubtful } from './data/data1D/isPhaseDoubtful.js'
import { correctPhase } from './data/data1D/correctPhase.js'
import { writeProcessed } from './writeProcessed.js'
import { hintsFor, moveScale, type Hints } from './hints.js'
import { detectRanges } from './data/data1D/detectRanges.js'
import { Filters1DManager } from 'nmr-processing'
import { type ArgumentsCamelCase } from 'yargs'
import { createWriteStream, readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { pipeline } from 'node:stream/promises'
import { JsonStreamStringify } from 'json-stream-stringify'
import { FifoLogger } from 'fifo-logger'

type RequiredKey<T, K extends keyof T> = Omit<T, K> & Required<Pick<T, K>>

function toMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

const parsingOptions: ParsingOptions = {
  onLoadProcessing: { autoProcessing: true },
  selector: { general: { dataSelection: 'preferFT' } },
  experimentalFeatures: true,
}

interface Snapshot {
  id: string
  image: string | null
}

const core = init()

function generateNMRiumURL() {
  const baseURL = process.env['BASE_NMRIUM_URL'] || ''
  const url = new URL(baseURL)
  url.searchParams.append('workspace', 'embedded')
  return url.toString()
}

async function launchBrowser() {
  return process.env['SNAPSHOT_BROWSER'] === 'chromium'
    ? playwright.chromium.launch()
    : playwright.firefox.launch()
}

/**
 * The spectrum as the picture needs it. Its filters are applied already; the page
 * would apply them again and turn the phase twice. The data before the filters
 * can go for the same reason. The imaginary quadrants of a
 * 2D spectrum are three quarters of its data, slow the page down and are not shown.
 */
function toDraw(spectrum: any) {
  const {
    originalData,
    originalInfo,
    processingInfo,
    originalProcessingInfo,
    ...processed
  } = spectrum
  const { data, info } = processed
  const drawn = {
    ...processed,
    filters: [],
    ranges: atHome(processed.ranges),
    zones: atHome(processed.zones),
  }
  if (info?.dimension !== 2 || info.isFid || !data?.rr) return drawn

  return { ...drawn, data: { rr: data.rr } }
}

/**
 * Peaks also hold their position before the shift filters (originalDelta beside
 * delta, originalX beside x), and the page moves them from there. As it gets no
 * filters, it would draw them in the old place.
 */
function atHome(value: any): any {
  if (Array.isArray(value)) return value.map(atHome)
  if (typeof value !== 'object' || value === null) return value

  return Object.fromEntries(
    Object.entries(value).map(([key, inner]) => {
      const now = /^original([A-Z])(.*)$/.exec(key)
      const name = now ? now[1].toLowerCase() + now[2] : ''
      return [key, name in value ? value[name] : atHome(inner)]
    })
  )
}

const PART_LENGTH = 20_000_000

async function loadIntoNMRium(page: Page, version: unknown, spectra: any[]) {
  const nmrium = JSON.stringify(
    { version, data: { spectra } },
    (key, value: unknown) =>
      ArrayBuffer.isView(value)
        ? Array.from(value as unknown as Iterable<unknown>)
        : value
  )

  // in parts and as text: the browser gives up on one message with a large 2D spectrum
  for (let start = 0; start < nmrium.length; start += PART_LENGTH) {
    await page.evaluate(
      part => {
        const state = window as unknown as { parts?: string[] }
        state.parts = [...(state.parts ?? []), part]
      },
      nmrium.slice(start, start + PART_LENGTH)
    )
  }
  await page.evaluate(() => {
    const state = window as unknown as { parts?: string[] }
    const data = JSON.parse((state.parts ?? []).join(''))
    delete state.parts
    window.postMessage(
      { type: 'nmr-wrapper:load', data: { data, type: 'nmrium' } },
      '*'
    )
  })
  await page.locator('text=Loading').waitFor({ state: 'hidden' })
}

/** NMRium in a browser. It stays open, because opening it takes longer than most pictures. */
let opened: { browser: Browser; page: Page; pictures: number } | null = null
const PICTURES_PER_BROWSER = 60 // its memory grows with each

async function openNMRium() {
  if (opened?.browser.isConnected() && opened.pictures < PICTURES_PER_BROWSER) {
    opened.pictures++
    return opened.page
  }
  await closeNMRium()

  const browser = await launchBrowser()
  try {
    const context = await browser.newContext(
      playwright.devices['Desktop Chrome HiDPI']
    )
    const page = await context.newPage()
    await page.goto(generateNMRiumURL())
    await page.locator('text=Loading').waitFor({ state: 'hidden' })
    opened = { browser, page, pictures: 1 }
    return page
  } catch (e) {
    await browser.close().catch(() => {})
    throw e
  }
}

async function closeNMRium() {
  const browser = opened?.browser
  opened = null
  await browser?.close().catch(() => {})
}

const CRASHED = /crash|closed|disconnected/i

async function drawSpectrum(version: unknown, spectrum: any) {
  const page = await openNMRium()
  const view = page.locator('#nmrSVG .container')
  await loadIntoNMRium(page, version, [toDraw(spectrum)])
  const snapshot = await view.screenshot()

  // empty the page, so that the next picture cannot show this spectrum
  await loadIntoNMRium(page, version, [])
  await view.waitFor({ state: 'detached' })
  return snapshot.toString('base64')
}

async function captureSpectraViewAsBase64(
  nmriumState: Partial<NmriumState>,
  logger: FifoLogger
): Promise<Snapshot[]> {
  const { data: { spectra } = { spectra: [] }, version } = nmriumState

  const snapshots: Snapshot[] = []
  for (const spectrum of spectra ?? []) {
    try {
      let image: string
      try {
        image = await drawSpectrum(version, spectrum)
      } catch (e) {
        await closeNMRium()
        if (!CRASHED.test(toMessage(e))) throw e

        // the computer ran out of memory, or the browser failed for another reason than this spectrum
        image = await drawSpectrum(version, spectrum)
      }
      snapshots.push({ id: spectrum.id, image })
    } catch (e) {
      logger.error(
        { id: spectrum.id, stage: 'snapshot', details: toMessage(e) },
        `Failed to capture snapshot for spectrum: ${spectrum.id}`
      )
      // the next spectrum gets a new browser
      await closeNMRium()
    }
  }
  return snapshots
}

interface ProcessSpectraOptions {
  autoDetection: boolean
  autoProcessing: boolean
  hints?: Hints
}

function processSpectra(
  data: NmriumData,
  options: ProcessSpectraOptions,
  logger: FifoLogger
) {
  const { autoDetection = false, autoProcessing = false, hints = {} } = options
  for (let index = 0; index < data.spectra.length; index++) {
    const inputSpectrum = data.spectra[index]
    const is2D = isSpectrum2D(inputSpectrum)
    let spectrum = null

    if (correctNucleus(inputSpectrum)) {
      logger.info(
        { id: inputSpectrum.id, stage: 'parsing' },
        `Corrected the nucleus for spectrum: ${inputSpectrum.id}`
      )
    }
    try {
      spectrum = is2D
        ? initiateDatum2D(inputSpectrum)
        : initiateDatum1D(inputSpectrum)
    } catch (e) {
      logger.error(
        { id: inputSpectrum.id, stage: 'parsing', details: toMessage(e) },
        `Failed to parse spectrum: ${inputSpectrum.id}`
      )
      continue
    }

    const known = hintsFor(inputSpectrum, hints)
    if (isSpectrum2D(spectrum)) nameJeolScheme(spectrum)
    const isMeasured = Boolean(known.shift?.[String(spectrum.info.nucleus)])
    const isCorrected = [
      correctCutAxis(spectrum),
      correctSqueezedAxis(spectrum),
      !isSpectrum2D(spectrum) && correctVarianSense(spectrum),
      Boolean(correctZero(spectrum, isMeasured)),
    ].some(Boolean)
    if (isCorrected) {
      logger.info(
        { id: inputSpectrum.id, stage: 'parsing' },
        `Corrected the axis for spectrum: ${inputSpectrum.id}`
      )
    }
    const isAxisUnknown =
      isSpectrum2D(spectrum) && isIndirectAxisUnknown(spectrum)
    if (isAxisUnknown) {
      logger.warn(
        { id: inputSpectrum.id, stage: 'processing' },
        `Indirect axis is doubtful for spectrum: ${inputSpectrum.id}`
      )
    }

    if (autoProcessing) {
      try {
        if (isSpectrum2D(spectrum)) {
          correctStripShift(spectrum)
          nameAcquisitionScheme(spectrum)
        }
        const moved = moveScale(spectrum, known.shift)
        if (isSpectrum2D(spectrum) && alignDiagonal(spectrum) && !isCorrected) {
          logger.info(
            { id: inputSpectrum.id, stage: 'parsing' },
            `Corrected the axis for spectrum: ${inputSpectrum.id}`
          )
        }
        if (isSpectrum2D(spectrum)) {
          const wasRaw = !spectrum.info.isFt
          transform2D(spectrum)
          if (wasRaw && spectrum.info.isFt) correctAxisEnds(spectrum)
        } else {
          Filters1DManager.reapplyFilters(spectrum)
        }
        logger.info(
          { id: inputSpectrum.id, stage: 'processing' },
          `Processed spectrum: ${inputSpectrum.id}`
        )
        if (moved.length > 0) {
          logger.info(
            { id: inputSpectrum.id, stage: 'processing' },
            `Moved the scale of ${moved.join(' and ')} for spectrum: ${inputSpectrum.id}`
          )
        }
        if (!isSpectrum2D(spectrum) && correctPhase(spectrum)) {
          logger.info(
            { id: inputSpectrum.id, stage: 'processing' },
            `Corrected the phase for spectrum: ${inputSpectrum.id}`
          )
        }
        if (!isSpectrum2D(spectrum) && isPhaseDoubtful(spectrum)) {
          logger.warn(
            { id: inputSpectrum.id, stage: 'processing' },
            `Phase is doubtful for spectrum: ${inputSpectrum.id}`
          )
        }
      } catch (e) {
        logger.error(
          { id: inputSpectrum.id, stage: 'processing', details: toMessage(e) },
          `Failed to process spectrum: ${inputSpectrum.id}`
        )
      }
    }

    if (autoDetection && spectrum.info.isFt && !isAxisUnknown) {
      try {
        isSpectrum2D(spectrum)
          ? detectZones(spectrum, hints)
          : detectRanges(spectrum, { hints, solventName: known.solvent })
        logger.info(
          { id: inputSpectrum.id, stage: 'detection' },
          `Detected peaks for spectrum: ${inputSpectrum.id}`
        )
      } catch (e) {
        logger.error(
          { id: inputSpectrum.id, stage: 'detection', details: toMessage(e) },
          `Failed to detect peaks for spectrum: ${inputSpectrum.id}`
        )
      }
    }

    if (!spectrum) continue

    data.spectra[index] = spectrum
  }
}

async function outputResult(result: any, outputPath?: string) {
  const stream = new JsonStreamStringify(result)

  if (outputPath) {
    await pipeline(stream, createWriteStream(outputPath))
    process.stderr.write(`Output written to: ${outputPath}\n`)
  } else {
    stream.pipe(process.stdout)
  }
}

async function processAndSerialize(
  nmriumState: Partial<NmriumState>,
  options: FileOptionsArgs,
  logger: FifoLogger
) {
  const {
    s: enableSnapshot = false,
    p: autoProcessing = false,
    d: autoDetection = false,
    o,
    r,
    hints: hintsPath,
    processed,
  } = options

  if (nmriumState.data) {
    const hints: Hints = hintsPath
      ? JSON.parse(readFileSync(hintsPath, 'utf8'))
      : {}
    processSpectra(
      nmriumState.data,
      { autoDetection, autoProcessing, hints },
      logger
    )
  }

  if (processed) {
    writeProcessed(nmriumState.data, processed)
    return
  }

  const images: Snapshot[] = enableSnapshot
    ? await captureSpectraViewAsBase64(nmriumState, logger)
    : []

  const { data, version } = core.serializeNmriumState(
    nmriumState as NmriumState,
    { includeData: r ? 'rawData' : 'dataSource' }
  )

  // include the meta and info object in case of serialize as dataSource
  const spectra: any = data?.spectra || []
  if (!r) {
    for (let i = 0; i < spectra.length; i++) {
      const { info = {}, meta = {} } = nmriumState.data?.spectra[i] || {}
      spectra[i] = { ...spectra[i], info, meta }
    }
  }
  const logs = logger.getLogs()
  await outputResult({ nmriumState: { data, version }, images, logs }, o)
}

function buildWebSource(url: string) {
  const { pathname: relativePath, origin: baseURL } = new URL(url)
  return {
    entries: [
      {
        relativePath,
      },
    ],
    baseURL,
  }
}

async function loadSpectrumFromURL(
  options: RequiredKey<FileOptionsArgs, 'u'>,
  logger: FifoLogger
) {
  const { u: url, include, exclude } = options

  const source = buildWebSource(url)

  const { state } = await core.readFromWebSource(source, {
    ...parsingOptions,
    fileFilter: { include, exclude },
    logger,
  })

  await processAndSerialize(state, options, logger)
}

/**
 * Spectra recorded without a digital filter note its firmware as -1, which the
 * reader does not know. 0 means the same to it: no points before the signal.
 */
export function readAnalogueMode({ files }: Pick<FileCollection, 'files'>) {
  for (const file of files) {
    if (file.name !== 'acqus' && file.name !== 'acqu2s') continue

    const text = file.text.bind(file)
    file.text = async () =>
      (await text()).replace(/^(##\$DSPFVS= *)-\d+/m, (_, key) => `${key}0`)
  }
}

async function loadFileCollection(
  path: string,
  include?: string[],
  exclude?: string[]
) {
  const dirPath = isAbsolute(path) ? path : join(process.cwd(), path)

  const collection = await FileCollection.fromPath(dirPath, {
    unzip: { zipExtensions: ['zip', 'nmredata'] },
    filter: { include, exclude },
  })
  readAnalogueMode(collection)
  return collection
}

/**
 * One Bruker experiment that the reader cannot open keeps it from opening any
 * other in the folder. Then read them one by one, and leave out only those.
 * Returns also the files without them, so that a viewer can open the result.
 */
async function readExperiments(collection: FileCollection, logger: FifoLogger) {
  const read = (files: FileCollection) =>
    core.read(files, { ...parsingOptions, logger })

  const { state } = await read(collection)
  const folders = brukerFolders(collection)
  const isComplete = state.data?.spectra.some(({ selector }) =>
    folders.some(folder => selector?.files?.[0]?.startsWith(folder))
  )
  if (isComplete || folders.length < 2) return { state, readable: collection }

  const found = state.data?.spectra ?? []
  const closed: string[] = []
  for (const folder of folders) {
    try {
      const { state: one } = await read(
        collection.filter(({ relativePath }) => relativePath.startsWith(folder))
      )
      const spectra = one.data?.spectra ?? []
      found.push(...spectra)
      if (spectra.length === 0) closed.push(folder)
    } catch (e) {
      closed.push(folder)
      logger.error(
        { stage: 'parsing', details: toMessage(e) },
        `Failed to read experiment: ${folder}`
      )
    }
  }
  if (!state.data) throw new Error('no spectrum could be read')

  state.data.spectra = found
  const readable = collection.filter(
    ({ relativePath }) =>
      !closed.some(folder => relativePath.startsWith(folder))
  )
  return { state, readable }
}

/**
 * Add what the readers of nmrium-core-plugins leave out: raw 2D spectra of Varian,
 * and how the increments of raw 2D spectra were measured. NMRium does not open
 * the Varian ones either, so the log says which they are.
 */
async function complete(
  data: NmriumData,
  collection: FileCollection,
  logger: FifoLogger
) {
  const { spectra, failed } = await readVarian2D(collection)
  for (const { id } of spectra) {
    logger.info({ id, stage: 'parsing' }, `Read by nmr-cli only: ${id}`)
  }
  for (const { name, reason } of failed) {
    logger.error(
      { stage: 'parsing', details: reason },
      `Failed to read experiment: ${name}`
    )
  }
  data.spectra.push(...spectra)
  await readIncrements(data, collection)
}

/** The folders that hold a Bruker experiment, with a slash at the end. */
function brukerFolders({ files }: FileCollection) {
  return files
    .filter(({ name }) => name === 'acqus')
    .map(({ relativePath }) => relativePath.slice(0, -'acqus'.length))
}

async function loadSpectrumFromFilePath(
  options: RequiredKey<FileOptionsArgs, 'dir'>,
  logger: FifoLogger
) {
  const { dir: path, include, exclude } = options

  const fileCollection = await loadFileCollection(path, include, exclude)

  const { state, readable } = await readExperiments(fileCollection, logger)
  if (state.data) await complete(state.data, readable, logger)

  if (state.data && !options.r) {
    linkToFiles(state.data, readable)
  }

  await processAndSerialize(state, options, logger)
}

/**
 * Describe the files of a local directory as the data source, so that the spectra
 * can be serialized without their data. The paths are relative and there is no
 * baseURL: whoever opens the result says where the files are.
 */
function linkToFiles(data: NmriumData, { files }: FileCollection) {
  const id = randomUUID()
  data.sources = [
    { id, entries: files.map(({ relativePath }) => ({ relativePath })) },
  ]
  for (const spectrum of data.spectra) {
    spectrum.selector = { ...spectrum.selector, root: id }
  }
}

async function parseSpectra(argv: ArgumentsCamelCase<FileOptionsArgs>) {
  const logger = new FifoLogger()

  const { u, dir } = argv
  try {
    // Handle parsing the spectra file logic based on argv options
    if (u) {
      await loadSpectrumFromURL({ u, ...argv }, logger)
    }

    if (dir) {
      await loadSpectrumFromFilePath({ dir, ...argv }, logger)
    }
  } finally {
    await closeNMRium()
  }
}

/**
 * Parse one folder after the other in the same process. Starting nmr-cli and a
 * browser takes longer than most folders. Reads lines of JSON from stdin with
 * the options of 'parse-spectra', for example {"dir": "...", "o": "...", "p": true},
 * and answers each with a line, {"done": true} or {"error": "..."}.
 */
async function serveSpectra() {
  // stdout is for the answers only
  console.log = console.error
  for await (const line of createInterface({ input: process.stdin })) {
    if (!line.trim()) continue

    let answer: object = { done: true }
    try {
      const options = JSON.parse(line)
      if (!options.dir || !(options.o || options.processed)) {
        throw new Error('dir and o are required')
      }
      await loadSpectrumFromFilePath(options, new FifoLogger())
    } catch (e) {
      answer = { error: toMessage(e) }
    }
    process.stdout.write(`${JSON.stringify(answer)}\n`)
  }
  await closeNMRium()
}

export {
  loadSpectrumFromFilePath,
  loadSpectrumFromURL,
  parseSpectra,
  serveSpectra,
  processSpectra,
  parsingOptions,
  core,
  buildWebSource,
  loadFileCollection,
  complete,
}
