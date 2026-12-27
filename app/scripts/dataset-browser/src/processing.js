import { Filters1DManager, Filters2DManager } from 'nmr-processing';
import { storedSpectra } from './bag.js';

const isTransformed = (spectrum) => spectrum?.filters?.some((filter) => filter.name.startsWith('fft'));

const SIGN_CHANGING = ['states-tppi', 'tppi'];

/**
 * How the second axis of a raw 2D spectrum was measured, if nmr-processing would miss it. It looks for
 * the name in lower case, but the Bruker reader writes "States-TPPI", and the axis is then off by half
 * its width. The name in the filter goes before the one in the info; rebuilt bags have it there.
 *
 * @returns {{ filter: object, scheme: string }|null}
 */
function missedScheme(spectrum) {
    const scheme = String(spectrum?.info?.acquisitionScheme ?? '').toLowerCase();
    const filter = spectrum?.filters?.find(({ name }) => name === 'fftDimension2');

    return filter && SIGN_CHANGING.includes(scheme) && spectrum.info.acquisitionScheme !== scheme && filter.value?.acquisitionScheme !== scheme ? { filter, scheme } : null;
}

/** Whether the second axis of a spectrum stored in a bag, and so its peaks, are off by half the width. */
export const isMisplaced = (stored) => missedScheme(stored) !== null;

/** Put the second axis of raw 2D spectra where it belongs. */
export function placeSecondAxis(state) {
    for (const spectrum of state?.data?.spectra ?? []) {
        const missed = missedScheme(spectrum);
        if (missed) {
            missed.filter.value = { ...missed.filter.value, acquisitionScheme: missed.scheme };
            Filters2DManager.reapplyFilters(spectrum);
        }
    }
}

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
