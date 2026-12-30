import type { NmriumData } from '@zakodium/nmrium-core'
import type { FileCollection } from 'file-collection'

type File = FileCollection['files'][number]

/** MC2 in proc2s; 0 and 1 can be a default that says nothing */
const BY_MC2: Record<string, string> = {
  2: 'TPPI',
  3: 'States',
  4: 'States-TPPI',
  5: 'Echo-antiecho',
}

/**
 * Take from the files how the increments of raw 2D spectra were measured, where
 * the readers of nmrium-core-plugins leave it out. Without it the position of
 * the peaks on the indirect axis is a guess.
 */
export async function readIncrements(
  data: NmriumData,
  collection: FileCollection
) {
  const files = new Map(collection.files.map(f => [f.relativePath, f]))
  for (const spectrum of data.spectra as any[]) {
    const { info, selector } = spectrum
    if (info?.dimension !== 2 || !info.isFid) continue

    const names: string[] = selector?.files ?? []
    const ser = names.find(name => /(^|\/)ser$/.test(name))
    const jeol = files.get(names.find(name => /\.jdf$/i.test(name)) ?? '')
    if (ser) await readMC2(spectrum, ser.slice(0, -'ser'.length), files)
    if (jeol) await readJeolList(spectrum, jeol)
  }
}

/**
 * Old versions of XWIN-NMR have no FnMODE in acqu2s, but MC2 in proc2s, which
 * names the transform for the increments. proc2s is there also if the spectrum
 * was never processed.
 */
async function readMC2(spectrum: any, folder: string, files: Map<string, File>) {
  if (spectrum.info.acquisitionScheme) return

  const path = [...files.keys()].find(
    name => name.startsWith(`${folder}pdata/`) && name.endsWith('/proc2s')
  )
  const text = (await files.get(path ?? '')?.text()) ?? ''
  const acquisitionScheme = BY_MC2[/^##\$MC2= *(\d+)/m.exec(text)?.[1] ?? '']
  if (!acquisitionScheme) return

  // REVERSE: this program turned the second axis the other way round
  const { info } = spectrum
  const isTurned = /^##\$REVERSE= *yes/m.test(text)
  const reverse = [Boolean(info.reverse?.[0]), isTurned]
  const found = { acquisitionScheme, ...(isTurned ? { reverse } : {}) }
  spectrum.info = { ...info, ...found }
  spectrum.originalInfo = { ...spectrum.originalInfo, ...found }
}

/** JEOL files hold a list for each axis: where they start, and their length in bytes */
const LIST_STARTS = 1220
const LIST_LENGTHS = 1252
const INDIRECT = 1

/**
 * With non-uniform sampling, the JEOL reader puts the measured increments side
 * by side. Which ones they are is in the list of the second axis: the time of
 * each in ms, always big-endian, whatever the header says about the data.
 */
async function readJeolList(spectrum: any, file: File) {
  const { sampling, y_sweep: width, y_points: count } = spectrum.meta ?? {}
  if (!/^(nonuniform|nus)/i.test(String(sampling ?? ''))) return

  const view = new DataView(await file.arrayBuffer())
  const start = view.getUint32(LIST_STARTS + 4 * INDIRECT)
  const length = view.getUint32(LIST_LENGTHS + 4 * INDIRECT)
  if (!(count > 0) || length < 8 * count || start + length > view.byteLength) {
    return
  }
  const list: number[] = []
  for (let i = 0; i < count; i++) {
    const position = (view.getFloat64(start + 8 * i) / 1000) * Number(width)
    const isNext = position > (list.at(-1) ?? -1) + 0.5
    if (!isNext || Math.abs(position - Math.round(position)) > 0.05) return
    list.push(Math.round(position))
  }
  spectrum.meta = { ...spectrum.meta, nuslist: list }
}
