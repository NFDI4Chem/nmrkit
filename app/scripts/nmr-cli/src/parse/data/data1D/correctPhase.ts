import type { Spectrum1D } from '@zakodium/nmrium-core'
import { Filters1DManager } from 'nmr-processing'

import { flatten, medianSize } from './noise.js'

const BASELINE_WINDOW = 4 // ppm
const ABOVE_NOISE = 15 // standard deviations
const BIN = 1 // ppm; one line of each multiplet is enough
const BESIDE = 0.8 // ppm; beyond the lines of a solvent
const PROMINENCE = 4
const MOST_LINES = 40
const ENOUGH_LINES = 5 // fewer fit any slope
const MAX_SLOPE = 360 // degrees across the spectrum
const STEP = 4
const SLOPE_COST = 0.05 // for MAX_SLOPE; of two slopes that fit alike the smaller one is right
const GOOD = 0.95
const MOST_ROUNDS = 3
const FITS = 0.85

interface Top {
  /** place in the spectrum, from 0 at its end to 1 at its start, as ph1 counts */
  at: number
  /** radians by which the line is out of phase */
  angle: number
}

/**
 * Correct the phase of a 13C spectrum that was processed from its FID, where the
 * automatic correction or the one noted by the spectrometer leaves lines upside
 * down or skewed. At the top of a line the angle between the real and the imaginary
 * part is its phase error, so the errors of all lines give the two angles needed.
 * Returns whether the phase was changed.
 */
export function correctPhase(spectrum: Spectrum1D): boolean {
  let round = 0
  // a large error bends the baseline, so the second look sees more
  while (round < MOST_ROUNDS && improvePhase(spectrum)) round++
  return round > 0
}

function improvePhase(spectrum: Spectrum1D): boolean {
  const { info, filters } = spectrum
  // DEPT and APT have lines of both signs by design
  if (info.nucleus !== '13C' || String(info.experiment || '1d') !== '1d') {
    return false
  }
  const filter = filters.find(({ name }) => name === 'phaseCorrection')
  if (!filter) return false

  const tops = findTops(spectrum)
  if (tops.length === 0) return false

  const before = fit(tops, 0, 0)
  if (before > GOOD) return false

  const { ph0 = 0, ph1 = 0 } = filter.value as { ph0?: number; ph1?: number }
  const slopes = tops.length < ENOUGH_LINES ? [ph1, 0] : []
  for (let s = -MAX_SLOPE; tops.length >= ENOUGH_LINES && s <= MAX_SLOPE; ) {
    slopes.push(s)
    s += STEP
  }
  let best = { score: -Infinity, quality: 0, turn: 0, slope: 0 }
  for (const slope of slopes) {
    const change = toRadians(slope - ph1)
    const turn = -meanAngle(tops, change)
    const quality = fit(tops, turn, change)
    const score = quality - (SLOPE_COST * Math.abs(slope)) / MAX_SLOPE
    if (score > best.score) best = { score, quality, turn, slope }
  }
  if (best.quality < FITS || best.quality < before + 0.05) return false

  filter.value = {
    ...filter.value,
    ph0: ph0 + (best.turn * 180) / Math.PI,
    ph1: best.slope,
    absolute: false,
  } as typeof filter.value
  Filters1DManager.reapplyFilters(spectrum)
  return true
}

/** The tops of the strongest lines, one for each ppm. */
function findTops({ data }: Spectrum1D): Top[] {
  const { x, re, im } = data
  if (!im) return []

  // a wrong first point of the FID adds a wave to the baseline, in both parts
  const window = (BASELINE_WINDOW * x.length) / Math.abs(x[x.length - 1] - x[0])
  const real = flatten(re, window)
  const imaginary = flatten(im, window)
  const limit = (ABOVE_NOISE * medianSize(real)) / 0.6745
  const bins = new Map<number, { size: number; index: number }>()
  for (let i = 0; i < x.length; i++) {
    const size = Math.hypot(real[i], imaginary[i])
    if (size <= limit) continue

    const bin = Math.floor(x[i] / BIN)
    if (size > (bins.get(bin)?.size ?? 0)) bins.set(bin, { size, index: i })
  }
  const perPpm = window / BASELINE_WINDOW
  return [...bins.values()]
    .filter(({ size, index }) =>
      // the foot of a strong line is as high beside it, and its angle says nothing
      [-1, 1].every(side => {
        const at = Math.round(index + side * BESIDE * perPpm)
        const reach = Math.ceil(perPpm / 10)
        const around: number[] = []
        for (let i = at - reach; i <= at + reach; i++) {
          if (i in real) around.push(Math.hypot(real[i], imaginary[i]))
        }
        around.sort((p, q) => p - q)
        return size > PROMINENCE * (around[around.length >> 1] ?? 0)
      })
    )
    .sort((a, b) => b.size - a.size)
    // a line at the edge of a bin reaches into the next one
    .filter(
      ({ index }, i, sorted) =>
        !sorted
          .slice(0, i)
          .some(other => Math.abs(other.index - index) < (BIN / 2) * perPpm)
    )
    .slice(0, MOST_LINES)
    .map(({ index }) => ({
      at: 1 - index / x.length,
      angle: Math.atan2(imaginary[index], real[index]),
    }))
}

/** 1 if all lines point up, -1 if all point down. */
function fit(tops: Top[], turn: number, slope: number) {
  let sum = 0
  for (const { at, angle } of tops) sum += Math.cos(angle + turn + slope * at)
  return sum / tops.length
}

function meanAngle(tops: Top[], slope: number) {
  let real = 0
  let imaginary = 0
  for (const { at, angle } of tops) {
    real += Math.cos(angle + slope * at)
    imaginary += Math.sin(angle + slope * at)
  }
  return Math.atan2(imaginary, real)
}

function toRadians(degrees: number) {
  return (degrees * Math.PI) / 180
}
