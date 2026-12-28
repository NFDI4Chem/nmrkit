import type { Spectrum1D } from '@zakodium/nmrium-core'

// noesypr1d and its like are 1H spectra without the water signal; the reader calls them NOESY
const PRESATURATED = /noesy\w*pr|tnnoesy|presat/i

/** Whether it is an ordinary 1H spectrum, whose integrals count hydrogens. */
export function isPlainProton({ info }: Pick<Spectrum1D, 'info'>) {
  if (info.nucleus !== '1H') return false
  const { experiment, pulseSequence } = info
  return (
    String(experiment || '1d') === '1d' ||
    PRESATURATED.test(String(pulseSequence ?? ''))
  )
}
