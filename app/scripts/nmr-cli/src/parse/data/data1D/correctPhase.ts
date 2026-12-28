import type { Spectrum1D } from '@zakodium/nmrium-core'
import { Filters1DManager } from 'nmr-processing'

import { isPhaseDoubtful, negativeShare } from './isPhaseDoubtful.js'
import { flatten, medianSize, quietNoise } from './noise.js'

const BASELINE_WINDOW = 4 // ppm
const ABOVE_NOISE = 15 // standard deviations
const LINES = {
  // one line for each ppm, seen from beyond the lines of a solvent
  '13C': { bin: 1, beside: 0.8, prominence: 4, most: 40, fits: 0.85 },
  // the lines of multiplets overlap, so more of them have to decide
  '1H': { bin: 0.03, beside: 0.02, prominence: 1.5, most: 80, fits: 0.8 },
}
type LineOptions = (typeof LINES)[keyof typeof LINES]
const ENOUGH_LINES = 5 // fewer fit any slope
const MAX_SLOPE = 360 // degrees across the spectrum
const STEP = 4
const SLOPE_COST = 0.05 // for MAX_SLOPE; of two slopes that fit alike the smaller one is right
const GOOD = 0.95
const MOST_ROUNDS = 3
const DOUBTFUL_SHARE = 0.03 // of the signal below zero
const MOST_POINTS = 4000
const STEEPEST = [MAX_SLOPE, 3 * MAX_SLOPE] // the second if the first is not enough
const SEARCH = [
  [10, 30],
  [2, 6],
  [0.5, 1.5],
] // steps of ph0 and ph1 in degrees, coarse to fine
const SEARCH_COST = 0.01 // like SLOPE_COST
const NEGATIVE_LEFT = 0.5 // part of the negative signal of a 1H spectrum

interface Top {
  /** place in the spectrum, from 0 at its end to 1 at its start, as ph1 counts */
  at: number
  /** radians by which the line is out of phase */
  angle: number
}

/**
 * Correct the phase of a 13C or 1H spectrum that was processed from its FID, where
 * the automatic correction or the one noted by the spectrometer leaves lines upside
 * down or skewed. A 1H spectrum is left alone unless much of it lies below zero. At the top of a line the angle between the real and the imaginary
 * part is its phase error, so the errors of all lines give the two angles needed.
 * Returns whether the phase was changed.
 */
export function correctPhase(spectrum: Spectrum1D): boolean {
  const { nucleus, experiment } = spectrum.info
  // DEPT and APT have lines of both signs by design
  if (String(experiment || '1d') !== '1d') return false
  if (nucleus === '1H') return correctProtons(spectrum)
  if (nucleus !== '13C') return false

  let round = 0
  // a large error bends the baseline, so the second look sees more
  while (round < MOST_ROUNDS && improvePhase(spectrum, LINES['13C'])) round++
  return round > 0
}

function correctProtons(spectrum: Spectrum1D): boolean {
  if (!isPhaseDoubtful(spectrum)) return false

  const filter = spectrum.filters.find(({ name }) => name === 'phaseCorrection')
  if (!filter) return false

  const noted = filter.value
  const before = negativeShare(spectrum.data.re)
  let round = 0
  while (round < MOST_ROUNDS && improvePhase(spectrum, LINES['1H'])) round++
  for (const steepest of STEEPEST) {
    if (negativeShare(spectrum.data.re) < DOUBTFUL_SHARE) break
    leaveLeastNegative(spectrum, steepest)
  }
  if (negativeShare(spectrum.data.re) < NEGATIVE_LEFT * before) return true

  filter.value = noted
  Filters1DManager.reapplyFilters(spectrum)
  return false
}

/**
 * Turn the phase so that the least signal lies below zero. This needs more time than
 * the angles of the lines, but does not depend on lines that stand alone.
 */
function leaveLeastNegative(spectrum: Spectrum1D, steepest: number) {
  const { x, re, im } = spectrum.data
  const filter = spectrum.filters.find(({ name }) => name === 'phaseCorrection')
  if (!filter || !im) return

  const limit = ABOVE_NOISE * quietNoise(re)
  const all: number[] = []
  for (let i = 0; i < x.length; i++) {
    if (Math.hypot(re[i], im[i]) > limit) all.push(i)
  }
  const step = Math.ceil(all.length / MOST_POINTS)
  const points = all.filter((_, i) => i % step === 0)
  const costOf = (turn: number, change: number) => {
    let negative = 0
    let sum = 0
    for (const i of points) {
      const angle = toRadians(turn + change * (1 - i / x.length))
      const value = re[i] * Math.cos(angle) - im[i] * Math.sin(angle)
      sum += Math.abs(value)
      if (value < 0) negative -= value
    }
    return negative / sum
  }

  const { ph0 = 0, ph1 = 0 } = filter.value as { ph0?: number; ph1?: number }
  let best = { cost: Infinity, turn: 0, slope: 0 }
  let [turnReach, slopeReach] = [180, steepest]
  for (const [turnStep, slopeStep] of SEARCH) {
    const { turn: turn0, slope: slope0 } = best
    for (let s = -slopeReach; s <= slopeReach; s += slopeStep) {
      const slope = slope0 + s
      for (let t = -turnReach; t <= turnReach; t += turnStep) {
        const cost =
          costOf(turn0 + t, slope - ph1) +
          (SEARCH_COST * Math.abs(slope)) / MAX_SLOPE
        if (cost < best.cost) best = { cost, turn: turn0 + t, slope }
      }
    }
    ;[turnReach, slopeReach] = [turnStep, slopeStep]
  }
  filter.value = {
    ...filter.value,
    ph0: ph0 + best.turn,
    ph1: best.slope,
    absolute: false,
  } as typeof filter.value
  Filters1DManager.reapplyFilters(spectrum)
}

function improvePhase(spectrum: Spectrum1D, options: LineOptions): boolean {
  const filter = spectrum.filters.find(({ name }) => name === 'phaseCorrection')
  if (!filter) return false

  const tops = findTops(spectrum, options)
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
  if (best.quality < options.fits || best.quality < before + 0.05) return false

  filter.value = {
    ...filter.value,
    ph0: ph0 + (best.turn * 180) / Math.PI,
    ph1: best.slope,
    absolute: false,
  } as typeof filter.value
  Filters1DManager.reapplyFilters(spectrum)
  return true
}

/** The tops of the strongest lines. */
function findTops(
  { data, info }: Spectrum1D,
  { bin: width, beside, prominence, most }: LineOptions
): Top[] {
  const { x, re, im } = data
  if (!im) return []

  // a wrong first point of the FID adds a wave to the baseline, in both parts
  const window = (BASELINE_WINDOW * x.length) / Math.abs(x[x.length - 1] - x[0])
  const real = flatten(re, window)
  const imaginary = flatten(im, window)
  const sigma =
    info.nucleus === '1H' ? quietNoise(re) : medianSize(real) / 0.6745
  const limit = ABOVE_NOISE * sigma
  const bins = new Map<number, { size: number; index: number }>()
  for (let i = 0; i < x.length; i++) {
    const size = Math.hypot(real[i], imaginary[i])
    if (size <= limit) continue

    const bin = Math.floor(x[i] / width)
    if (size > (bins.get(bin)?.size ?? 0)) bins.set(bin, { size, index: i })
  }
  const perPpm = window / BASELINE_WINDOW
  return [...bins.values()]
    .filter(({ size, index }) =>
      // the foot of a strong line is as high beside it, and its angle says nothing
      [-1, 1].every(side => {
        const at = Math.round(index + side * beside * perPpm)
        const reach = Math.ceil((perPpm * beside) / 8)
        const around: number[] = []
        for (let i = at - reach; i <= at + reach; i++) {
          if (i in real) around.push(Math.hypot(real[i], imaginary[i]))
        }
        around.sort((p, q) => p - q)
        return size > prominence * (around[around.length >> 1] ?? 0)
      })
    )
    .sort((a, b) => b.size - a.size)
    // a line at the edge of a bin reaches into the next one
    .filter(
      ({ index }, i, sorted) =>
        !sorted
          .slice(0, i)
          .some(other => Math.abs(other.index - index) < (width / 2) * perPpm)
    )
    .slice(0, most)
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
