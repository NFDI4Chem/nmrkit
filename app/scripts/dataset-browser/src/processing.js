import { Filters1DManager, Filters2DManager } from 'nmr-processing';
import { storedSpectra } from './bag.js';

const isTransformed = (spectrum) => spectrum?.filters?.some((filter) => filter.name.startsWith('fft'));

/**
 * Process a raw signal the way the bag's .nmrium says. The viewer processes it anew instead,
 * which loses corrections of the shift and phase, and the stored ranges then lie beside the peaks.
 *
 * @param {object|null} state from prepareLocalNmriumFiles, changed in place
 * @param {object|null} nmrium the archived .nmrium
 * @param {string} path of the experiment, below data/
 */
export function processAsStored(state, nmrium, path) {
    const stored = storedSpectra(nmrium, path).filter(isTransformed);
    const raw = (state?.data?.spectra ?? []).filter(isTransformed);
    if (stored.length !== 1 || raw.length !== 1) {
        return; // a spectrum processed on the spectrometer, or it is unclear which belongs to which
    }
    const [spectrum] = raw;
    const { ranges, peaks, integrals } = spectrum;
    spectrum.filters = structuredClone(stored[0].filters);
    (spectrum.info.dimension === 2 ? Filters2DManager : Filters1DManager).reapplyFilters(spectrum);
    // These are in final ppm already; the shift must not be added again.
    Object.assign(spectrum, { ...(ranges && { ranges }), ...(peaks && { peaks }), ...(integrals && { integrals }) });
}
