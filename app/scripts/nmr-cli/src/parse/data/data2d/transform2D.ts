import type { Spectrum2D } from '@zakodium/nmrium-core'
import { Filters2DManager } from 'nmr-processing'

const PAIRED = 'Echo-antiecho'
const ONE_ROW_PER_POINT = new Set(['notphasesensitive', 'qseq', 'tppi'])

/**
 * Apply the filters, with a way around two faults of nmr-processing (22.25).
 * - Non-uniform sampling: only for echo-antiecho it knows that each entry of the
 *   list stands for two rows. The other schemes with two rows are given that
 *   name, except in the Fourier transforms, which treat them differently.
 * - TPPI: one real point per increment, measured twice as fast. It takes two of
 *   them for a complex point, and every signal appears a second time, mirrored.
 */
export function transform2D(spectrum: Spectrum2D) {
  const { info } = spectrum as any
  if (!info.isFid) {
    Filters2DManager.reapplyFilters(spectrum)
    return
  }

  const scheme = String(info.acquisitionScheme ?? '').toLowerCase()
  const isTppi = scheme === 'tppi'
  const isListed = prepareList(spectrum, scheme)

  const undo: Array<() => void> = []
  if (isListed && !ONE_ROW_PER_POINT.has(scheme) && scheme !== 'echo-antiecho') {
    undo.push(
      nameScheme(spectrum, PAIRED),
      setScheme(spectrum, 'fftDimension1', scheme),
      setScheme(spectrum, 'fftDimension2', scheme)
    )
  }
  if (isTppi) {
    undo.push(removeConstant(spectrum), setScheme(spectrum, 'fftDimension2', 'SEQ'))
    // it would add the mirrored half to the spectrum before that half is cut off
    const filter = spectrum.filters.find(f => f.name === 'symmetrizeCosyLike')
    if (filter) filter.enabled = false
  }
  try {
    Filters2DManager.reapplyFilters(spectrum)
  } finally {
    for (const step of undo) step()
  }
  if (!spectrum.info.isFt) return

  // in both cases nmr-processing ignores info.reverse
  const isReversed = Boolean(info.reverse?.[1])
  if (isTppi) {
    keepHalf(spectrum)
    turnToAbsorption(spectrum)
    if (!isReversed) mirror(spectrum)
  } else if (scheme === 'notphasesensitive' && isReversed) mirror(spectrum)
}

/**
 * Returns whether the increments that were measured are listed. JEOL files only
 * have the list; add the size of the full grid and the filter that fills it.
 */
function prepareList(spectrum: Spectrum2D, scheme: string) {
  const meta = spectrum.meta as any
  const list = meta?.nuslist as number[] | undefined
  if (!list?.length) return false

  if (!meta.NusTD) {
    const rows = ONE_ROW_PER_POINT.has(scheme) ? 1 : 2
    const size = rows * (Math.max(...list) + 1)
    meta.NusTD = [0, size]
    const fill = spectrum.filters.find(f => f.name === 'zeroFillingDimension2')
    if (fill) {
      const { nbPoints = 0 } = fill.value as { nbPoints?: number }
      const least = 2 ** Math.ceil(Math.log2(size))
      fill.value = { ...fill.value, nbPoints: Math.max(nbPoints, least) } as any
    }
  }
  if (!spectrum.filters.some(f => f.name === 'nusDimension2')) {
    const after = spectrum.filters.findIndex(f => f.name === 'fftDimension1')
    spectrum.filters.splice(after + 1, 0, {
      id: crypto.randomUUID(),
      name: 'nusDimension2',
      enabled: true,
      value: {},
    } as any)
  }
  return true
}

/** Returns how to take it back. The filters start again from originalInfo. */
function nameScheme(spectrum: any, name: string) {
  const { acquisitionScheme: before } = spectrum.info
  const set = (acquisitionScheme: unknown) => {
    spectrum.info = { ...spectrum.info, acquisitionScheme }
    spectrum.originalInfo = { ...spectrum.originalInfo, acquisitionScheme }
  }
  set(name)
  return () => set(before)
}

function setScheme(spectrum: any, name: string, acquisitionScheme: string) {
  const filter = spectrum.filters.find((f: any) => f.name === name)
  if (!filter) return () => {}

  const before = filter.value
  filter.value = { ...before, acquisitionScheme }
  return () => {
    filter.value = before
  }
}

/**
 * The transform of N real points has the spectrum in its first half, with the
 * carrier in the middle, and the same mirrored in the second.
 */
function keepHalf(spectrum: Spectrum2D) {
  for (const part of Object.values(spectrum.data)) {
    part.z = part.z.slice(0, part.z.length / 2)
  }
}

/** Turn the second axis round; the first row, at the end of the width, keeps its place. */
function mirror(spectrum: Spectrum2D) {
  for (const part of Object.values(spectrum.data)) {
    const [first, ...others] = part.z
    part.z = [first, ...others.reverse()]
  }
}

/**
 * Magnetisation that did not evolve is the same in all increments. In TPPI it
 * appears at the edge of the indirect axis, where no signal is expected.
 */
function removeConstant(spectrum: any) {
  const { originalData } = spectrum
  const without = (part: { z: Float64Array[] }) => {
    const mean = new Float64Array(part.z[0].length)
    for (const row of part.z) {
      for (let i = 0; i < mean.length; i++) mean[i] += row[i] / part.z.length
    }
    return { ...part, z: part.z.map(row => row.map((v, i) => v - mean[i])) }
  }
  spectrum.originalData = {
    re: without(originalData.re),
    im: without(originalData.im),
  }
  return () => {
    spectrum.originalData = originalData
  }
}

/**
 * Whether the first increment is at the maximum or at zero depends on the pulse
 * program. In the second case the lines have their maximum in the imaginary
 * part, and the real one splits each in two. The better part has higher lines.
 */
function turnToAbsorption(spectrum: any) {
  const { rr, ri, ir, ii } = spectrum.data
  if (sharpness(ri) <= sharpness(rr)) return

  spectrum.data = { rr: ri, ri: rr, ir: ii, ii: ir }
}

function sharpness({ z }: { z: Float64Array[] }) {
  let sum = 0
  for (const row of z) for (const value of row) sum += value ** 4
  return sum
}
