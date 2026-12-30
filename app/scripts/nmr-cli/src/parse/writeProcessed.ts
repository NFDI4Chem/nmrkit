import type { NmriumData, Spectrum2D } from '@zakodium/nmrium-core'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { isSpectrum2D } from './data/data2d/isSpectrum2D.js'
import { isIndirectAxisUnknown } from './data/data2d/nameAcquisitionScheme.js'

/**
 * Write the spectra after the Fourier transform, for programs that need the points
 * and not the filters. Each gets `<number>.json` with its axes, and one file with
 * 64-bit floats (little-endian, row after row) for each part: re and im, or in 2D
 * rr, ri, ir and ii, as far as they exist. The axes run upwards in ppm.
 * Spectra that could not be transformed, or whose second axis is unknown, are left out.
 */
export function writeProcessed(data: NmriumData | undefined, folder: string) {
  mkdirSync(folder, { recursive: true })
  let number = 0
  for (const spectrum of data?.spectra ?? []) {
    if (!spectrum.info.isFt) continue
    if (isSpectrum2D(spectrum)) {
      const info = (spectrum as any).originalInfo ?? spectrum.info
      if (isIndirectAxisUnknown({ ...spectrum, info } as Spectrum2D)) continue
    }

    number++
    const { info, selector } = spectrum as any
    const parts: Record<string, ArrayLike<number>[]> = {}
    let axes: object
    if (isSpectrum2D(spectrum)) {
      const all = spectrum.data as unknown as Record<string, any>
      for (const name of ['rr', 'ri', 'ir', 'ii']) {
        if (all[name]?.z?.length) parts[name] = all[name].z
      }
      const { minX, maxX, minY, maxY, z } = all.rr
      axes = { shape: [z.length, z[0].length], x: [minX, maxX], y: [minY, maxY] }
    } else {
      const { x, re, im } = spectrum.data
      parts.re = [re]
      if (im?.length) parts.im = [im]
      axes = { shape: [re.length], x: [x[0], x.at(-1)] }
    }
    for (const [name, rows] of Object.entries(parts)) {
      const out = Buffer.concat(
        rows.map(row => {
          const { buffer, byteOffset, byteLength } = Float64Array.from(row)
          return Buffer.from(buffer, byteOffset, byteLength)
        })
      )
      writeFileSync(join(folder, `${number}.${name}`), out)
    }
    const { nucleus, wasRaw, acquisitionScheme, experiment, solvent } = info
    writeFileSync(
      join(folder, `${number}.json`),
      JSON.stringify({
        ...axes,
        parts: Object.keys(parts),
        nucleus,
        experiment,
        solvent,
        acquisitionScheme,
        wasRaw: wasRaw ?? spectrum.originalInfo?.isFid,
        files: selector?.files,
        phase: spectrum.filters.find(({ name }) => /^phaseCorrection/.test(name))?.value,
      })
    )
  }
}
