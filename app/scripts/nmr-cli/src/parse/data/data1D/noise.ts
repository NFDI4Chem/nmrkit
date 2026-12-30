/** Subtract a baseline: the medians of windows, joined by straight lines. */
export function flatten(values: Float64Array, window: number) {
  const parts = Math.max(Math.round(values.length / window), 1)
  const size = values.length / parts
  const levels = Array.from({ length: parts }, (_, i) => {
    const part = values.slice(Math.floor(i * size), Math.floor((i + 1) * size))
    return part.sort()[part.length >> 1]
  })
  return values.map((value, i) => {
    const at = Math.min(Math.max(i / size - 0.5, 0), parts - 1)
    const left = Math.floor(at)
    const right = Math.min(left + 1, parts - 1)
    return value - levels[left] - (levels[right] - levels[left]) * (at - left)
  })
}

export function medianSize(values: ArrayLike<number>) {
  const sizes = Float64Array.from(values, Math.abs).sort()
  return sizes[sizes.length >> 1]
}

/** Standard deviation of the noise where the spectrum is quietest. */
export function quietNoise(values: Float64Array, parts = 40) {
  const size = Math.floor(values.length / parts)
  const flat = flatten(values, size / 4)
  const levels = Array.from({ length: parts }, (_, i) =>
    medianSize(flat.subarray(i * size, (i + 1) * size))
  )
    .filter(level => level > 0)
    .sort((a, b) => a - b)
  return (levels[levels.length >> 2] ?? 0) / 0.6745
}
