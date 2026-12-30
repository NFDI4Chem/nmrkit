import type { Spectrum2D } from '@zakodium/nmrium-core'

/**
 * After a Fourier transform of N points, the last one lies one step before the
 * end of the spectral width, because that end is the same frequency as the
 * start. nmr-processing puts the last point at the end itself, so that signals
 * are too high by up to one step. With the few rows of a raw 2D spectrum that is
 * up to 0.8 ppm in 13C. NMRium draws the spectrum with the uncorrected axis;
 * only the peaks get the right place.
 */
export function correctAxisEnds({ data }: Spectrum2D) {
  for (const part of Object.values(data)) {
    const rows = part.z.length
    const columns = part.z[0].length
    part.maxX -= (part.maxX - part.minX) / columns
    part.maxY -= (part.maxY - part.minY) / rows
  }
}
