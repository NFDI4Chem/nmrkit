import type { Spectrum2D } from '@zakodium/nmrium-core'

import { addShift } from '../../hints.js'

const LEAST_SHIFT = 0.05 // ppm
const NEAR = 0.02 // ppm around the diagonal
const CLEARER = 2 // times more signal on the diagonal than before

/**
 * With the same nucleus on both axes, both have the same middle, because there is
 * one transmitter. In processed Bruker spectra the second axis can lie elsewhere:
 * another carrier was noted for it, or only the first one was calibrated. Move it
 * if the diagonal shows that it is wrong. Raw spectra: see correctStripShift.
 * Returns whether the axis was moved.
 */
export function alignDiagonal(spectrum: Spectrum2D): boolean {
  const { info, filters, meta } = spectrum
  const data = (spectrum.data as any)?.rr
  if (!data?.z?.length || info.isFid || !info.isFt) return false
  if (!info.nucleus?.[0] || info.nucleus[0] !== info.nucleus[1]) return false
  if (!isWhole(meta as Record<string, unknown>)) return false

  const shiftOf = (name: string) =>
    Number((filters.find(f => f.name === name)?.value as any)?.shift ?? 0)
  const x = shiftOf('shift2DX')
  const y = shiftOf('shift2DY')
  const middle = (data.minX + data.maxX) / 2 + x
  const move = middle - (data.minY + data.maxY) / 2 - y
  if (!(Math.abs(move) > LEAST_SHIFT)) return false

  const before = onDiagonal(data, y - x)
  if (!(onDiagonal(data, y - x + move) > CLEARER * before)) return false

  addShift(filters, 'shift2DY', move)
  return true
}

/** Whether the file holds the whole width that was measured, on both axes. */
function isWhole({ SW_p: processed, SW_h: acquired }: Record<string, unknown>) {
  if (!Array.isArray(processed) || !Array.isArray(acquired)) return false
  return [0, 1].every(
    axis => Math.abs(Number(processed[axis]) / Number(acquired[axis]) - 1) < 0.01
  )
}

/** The signal along the diagonal, if the second axis is moved by `move` ppm. */
function onDiagonal(
  { z, minX, maxX, minY, maxY }: any,
  move: number
) {
  const columns = z[0].length
  const perColumn = (maxX - minX) / (columns - 1)
  const perRow = (maxY - minY) / (z.length - 1)
  const reach = Math.max(1, Math.round(NEAR / perColumn))
  let sum = 0
  for (let row = 0; row < z.length; row++) {
    const at = Math.round((minY + row * perRow + move - minX) / perColumn)
    let most = 0
    for (let i = at - reach; i <= at + reach; i++) {
      const value = Math.abs(z[row][i] ?? 0)
      if (value > most) most = value
    }
    sum += most
  }
  return sum
}
