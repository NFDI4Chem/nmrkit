import { randomUUID } from 'node:crypto'
import { join, isAbsolute } from 'node:path'
import {
  NmriumData,
  ParsingOptions,
  type NmriumState,
} from '@zakodium/nmrium-core'
import init from '@zakodium/nmrium-core-plugins'
import playwright, { type Page } from 'playwright'
import { FileCollection } from 'file-collection'
import { FileOptionsArgs } from '../index.js'
import { isSpectrum2D } from './data/data2d/isSpectrum2D.js'
import { initiateDatum2D } from './data/data2d/initiateDatum2D.js'
import { initiateDatum1D } from './data/data1D/initiateDatum1D.js'
import { correctStripShift } from './data/data2d/correctStripShift.js'
import {
  isIndirectAxisUnknown,
  nameAcquisitionScheme,
  nameJeolScheme,
} from './data/data2d/nameAcquisitionScheme.js'
import { detectZones } from './data/data2d/detectZones.js'
import { isPhaseDoubtful } from './data/data1D/isPhaseDoubtful.js'
import { detectRanges } from './data/data1D/detectRanges.js'
import { Filters1DManager, Filters2DManager } from 'nmr-processing'
import { type ArgumentsCamelCase } from 'yargs'
import { createWriteStream } from 'node:fs'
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
  const { originalData, originalInfo, ...processed } = spectrum
  const { data, info } = processed
  const drawn = { ...processed, filters: [] }
  if (info?.dimension !== 2 || info.isFid || !data?.rr) return drawn

  return { ...drawn, data: { rr: data.rr } }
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
    await page.evaluate(part => {
      const state = window as unknown as { parts?: string[] }
      state.parts = [...(state.parts ?? []), part]
    }, nmrium.slice(start, start + PART_LENGTH))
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

async function captureSpectraViewAsBase64(
  nmriumState: Partial<NmriumState>,
  logger: FifoLogger
): Promise<Snapshot[]> {
  const { data: { spectra } = { spectra: [] }, version } = nmriumState

  if (!spectra?.length) return []

  const url = generateNMRiumURL()
  const snapshots: Snapshot[] = []
  let browser = await launchBrowser()
  let page: Page | null = null

  for (const spectrum of spectra) {
    try {
      // recreate browser if it has crashed
      if (!browser.isConnected()) {
        browser = await launchBrowser()
        page = null
      }

      if (!page) {
        const context = await browser.newContext(
          playwright.devices['Desktop Chrome HiDPI']
        )
        page = await context.newPage()
        await page.goto(url)
        await page.locator('text=Loading').waitFor({ state: 'hidden' })
      }

      const view = page.locator('#nmrSVG .container')
      await loadIntoNMRium(page, version, [toDraw(spectrum)])
      const snapshot = await view.screenshot()
      snapshots.push({ id: spectrum.id, image: snapshot.toString('base64') })

      // empty the page, so that the next picture cannot show this spectrum
      await loadIntoNMRium(page, version, [])
      await view.waitFor({ state: 'detached' })
    } catch (e) {
      logger.error(
        { id: spectrum.id, stage: 'snapshot', details: toMessage(e) },
        `Failed to capture snapshot for spectrum: ${spectrum.id}`
      )
      // browser crashed — close and recreate for next spectrum
      await browser.close().catch(() => {})
      browser = await launchBrowser()
      page = null
    }
  }

  await browser.close().catch(() => {})
  return snapshots
}

interface ProcessSpectraOptions {
  autoDetection: boolean
  autoProcessing: boolean
}

function processSpectra(
  data: NmriumData,
  options: ProcessSpectraOptions,
  logger: FifoLogger
) {
  const { autoDetection = false, autoProcessing = false } = options
  for (let index = 0; index < data.spectra.length; index++) {
    const inputSpectrum = data.spectra[index]
    const is2D = isSpectrum2D(inputSpectrum)
    let spectrum = null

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

    if (isSpectrum2D(spectrum)) nameJeolScheme(spectrum)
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
        isSpectrum2D(spectrum)
          ? Filters2DManager.reapplyFilters(spectrum)
          : Filters1DManager.reapplyFilters(spectrum)
        logger.info(
          { id: inputSpectrum.id, stage: 'processing' },
          `Processed spectrum: ${inputSpectrum.id}`
        )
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
        isSpectrum2D(spectrum) ? detectZones(spectrum) : detectRanges(spectrum)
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

function outputResult(result: any, outputPath?: string) {
  const stream = new JsonStreamStringify(result)

  if (outputPath) {
    const writeStream = createWriteStream(outputPath)
    stream.pipe(writeStream)
    writeStream.on('finish', () => {
      process.stderr.write(`Output written to: ${outputPath}\n`)
    })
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
  } = options

  if (nmriumState.data) {
    processSpectra(nmriumState.data, { autoDetection, autoProcessing }, logger)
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
  outputResult({ nmriumState: { data, version }, images, logs }, o)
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

  processAndSerialize(state, options, logger)
}

function loadFileCollection(
  path: string,
  include?: string[],
  exclude?: string[]
) {
  const dirPath = isAbsolute(path) ? path : join(process.cwd(), path)

  return FileCollection.fromPath(dirPath, {
    unzip: { zipExtensions: ['zip', 'nmredata'] },
    filter: { include, exclude },
  })
}

async function loadSpectrumFromFilePath(
  options: RequiredKey<FileOptionsArgs, 'dir'>,
  logger: FifoLogger
) {
  const { dir: path, include, exclude } = options

  const fileCollection = await loadFileCollection(path, include, exclude)

  const { state } = await core.read(fileCollection, {
    ...parsingOptions,
    logger,
  })

  if (state.data && !options.r) {
    linkToFiles(state.data, fileCollection)
  }

  processAndSerialize(state, options, logger)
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

function parseSpectra(argv: ArgumentsCamelCase<FileOptionsArgs>) {
  const logger = new FifoLogger()

  const { u, dir } = argv
  // Handle parsing the spectra file logic based on argv options
  if (u) {
    loadSpectrumFromURL({ u, ...argv }, logger)
  }

  if (dir) {
    loadSpectrumFromFilePath({ dir, ...argv }, logger)
  }
}

export {
  loadSpectrumFromFilePath,
  loadSpectrumFromURL,
  parseSpectra,
  processSpectra,
  parsingOptions,
  core,
  buildWebSource,
  loadFileCollection,
}
