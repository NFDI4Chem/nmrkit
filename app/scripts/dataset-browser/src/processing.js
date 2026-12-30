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

const JEOL_MAGNITUDE = /^(dqf_)?(cosy|hmbc|hmqc)/;
const JEOL_ECHO = /^(g?hsqc(ad)?(_dec_en)?|ghmbcad)(_auto)?\.jxp/;

/**
 * How the second axis of a raw JEOL 2D spectrum was measured. The reader does not say, and
 * nmr-processing then takes each two rows for one point, as in States. That is right for NOESY, ROESY
 * and the programs with "phase" in their name, but not for these: checked on all JEOL spectra in
 * the dataset, the diagonal of the COSY and known 13C shifts for the others.
 */
function missedJeolScheme({ info, meta, filters }) {
    if (!info || info.acquisitionScheme || meta?.y_points === undefined || !filters?.some(({ name }) => name === 'fftDimension2')) {
        return null;
    }
    const program = String(info.pulseSequence ?? '').toLowerCase();
    if (JEOL_MAGNITUDE.test(program)) {
        return { acquisitionScheme: 'notPhaseSensitive' }; // one row for each point
    }

    return JEOL_ECHO.test(program) ? { acquisitionScheme: 'Echo-antiecho', reverse: [info.reverse?.[0] ?? false, !info.reverse?.[1]] } : null;
}

/** Whether a raw JEOL spectrum has only some of the points along its second axis. The reader puts them side by side. */
const isIncomplete = ({ meta, filters }) => meta?.y_points !== undefined && /^(nus|non)/i.test(meta.sampling ?? '') && Boolean(filters?.some(({ name }) => name === 'fftDimension2'));

/** Whether the second axis of a spectrum stored in a bag, and so its peaks, are wrong. */
export const isMisplaced = (stored) => missedScheme(stored) !== null || missedJeolScheme(stored) !== null || isIncomplete(stored);

/**
 * Put the second axis of raw 2D spectra where it belongs.
 *
 * @returns {string[]} what could not be put right
 */
export function placeSecondAxis(state) {
    const spectra = state?.data?.spectra ?? [];
    for (const spectrum of spectra) {
        const missed = missedScheme(spectrum);
        const jeol = missedJeolScheme(spectrum);
        if (missed) {
            missed.filter.value = { ...missed.filter.value, acquisitionScheme: missed.scheme };
        } else if (jeol) {
            // The first transform needs it as well, and both start from originalInfo.
            Object.assign(spectrum.info, jeol);
            spectrum.originalInfo &&= { ...spectrum.originalInfo, ...jeol };
        } else {
            continue;
        }
        Filters2DManager.reapplyFilters(spectrum);
    }

    return spectra.some(isIncomplete) ? ['Only some of the points along the second axis were measured (non-uniform sampling), and they were not reconstructed: the peaks lie in the wrong place there.'] : [];
}

/**
 * Keep the noise that the reader found in processed 2D spectra. NMRium starts from originalInfo, which
 * lacks it. It then takes the noise as 1 where the median is exactly zero, and if all intensities
 * are far smaller it finds no contour and shows none of the compound's spectra.
 */
export function keepNoise(state) {
    for (const { info, originalInfo, filters } of state?.data?.spectra ?? []) {
        if (info.dimension === 2 && info.noise && originalInfo && !filters?.length) {
            originalInfo.noise = info.noise;
        }
    }
}

/**
 * Process a spectrum the way the bag's .nmrium says. The viewer processes raw signals anew instead,
 * which loses corrections of the shift and phase, and leaves out the shift of the others. The
 * stored ranges then lie beside the peaks.
 *
 * @param {object|null} state from prepareLocalNmriumFiles, changed in place
 * @param {object|null} nmrium the archived .nmrium
 * @param {string} path of the experiment, below data/
 */
export function processAsStored(state, nmrium, path) {
    // Raw signals and those processed on the spectrometer, which have at most a shift
    for (const isOne of [isTransformed, (spectrum) => !isTransformed(spectrum)]) {
        const stored = storedSpectra(nmrium, path).filter(isOne);
        const loaded = (state?.data?.spectra ?? []).filter(isOne);
        if (stored.length !== 1 || loaded.length !== 1 || !stored[0].filters?.length) {
            continue; // nothing to do, or it is unclear which belongs to which
        }
        const [spectrum] = loaded;
        const { ranges, peaks, integrals } = spectrum;
        spectrum.filters = structuredClone(stored[0].filters);
        (spectrum.info.dimension === 2 ? Filters2DManager : Filters1DManager).reapplyFilters(spectrum);
        // These are in final ppm already; the shift must not be added again.
        Object.assign(spectrum, { ...(ranges && { ranges }), ...(peaks && { peaks }), ...(integrals && { integrals }) });
    }
}
