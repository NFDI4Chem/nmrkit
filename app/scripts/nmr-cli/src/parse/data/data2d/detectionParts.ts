import type { Spectrum2D } from '@zakodium/nmrium-core'

export interface Part {
  fromX: number
  toX: number
  fromY: number
  toY: number
}

const EDGE = 0.04 // of the indirect axis
const WATER = { from: 4.4, to: 5 } // ppm
const MUCH_STRONGER = 5

/**
 * The parts of a spectrum in which zones are looked for. The detection leaves
 * out what is much lower than the strongest signal, and in water that hides the
 * compound: at the ends of the carbon axis lies water that did not evolve, and
 * between them its ridge. If they are much stronger than the rest, the ends are
 * left out, and both sides of the ridge are looked at on their own.
 */
export function detectionParts(spectrum: Spectrum2D): Part[] {
  const { z, minX, maxX, minY, maxY } = (spectrum.data as any).rr
  const whole = { fromX: minX, toX: maxX, fromY: minY, toY: maxY }
  const { nucleus } = spectrum.info
  if (nucleus[0] !== '1H' || nucleus[0] === nucleus[1]) return [whole]

  const rows = z.length
  const stepX = (maxX - minX) / (z[0].length - 1)
  const stepY = (maxY - minY) / (rows - 1)
  const edge = Math.ceil(EDGE * rows)
  const heights = { ends: 0, ridge: 0, rest: 0 }
  for (let r = 0; r < rows; r++) {
    const isEnd = r < edge || r >= rows - edge
    for (let c = 0; c < z[r].length; c++) {
      const x = minX + c * stepX
      const place = isEnd
        ? 'ends'
        : x >= WATER.from && x <= WATER.to
          ? 'ridge'
          : 'rest'
      const height = Math.abs(z[r][c])
      if (height > heights[place]) heights[place] = height
    }
  }

  const { ends, ridge, rest } = heights
  const inner =
    ends > MUCH_STRONGER * rest
      ? { ...whole, fromY: minY + edge * stepY, toY: maxY - edge * stepY }
      : whole
  if (ridge <= MUCH_STRONGER * rest) return [inner]

  return [
    { ...inner, toX: WATER.from },
    { ...inner, fromX: WATER.from, toX: WATER.to },
    { ...inner, fromX: WATER.to },
  ]
}
