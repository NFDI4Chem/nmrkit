/** Opens the next compound while the person still looks at this one. Everything is used once at most, because people change things. */
import { loadAssignments } from './api.js';
import { firstToCheck } from './checking.js';
import { canJoin, inOrder, loadSpectrum, openSamples } from './spectra.js';
import { SAME_PEAK } from './users.js';

let early = {}; // of one compound: { id, samples, assigned, spectrum, result }

/** The spectra whose peaks can be assigned, 1H first. */
export const assignableSpectra = (samples) => inOrder(samples.flatMap((s) => s.spectra).filter((s) => canJoin(s) && s.nuclei in SAME_PEAK));

export async function openAhead({ id, rows, doubts }) {
    if (early.id === id) {
        return;
    }
    const mine = { id, samples: openSamples(rows), assigned: loadAssignments(id) };
    early = mine;
    try {
        const [samples, assigned] = await Promise.all([mine.samples, mine.assigned]);
        const spectrum = firstToCheck(assignableSpectra(samples), assigned.check, doubts);
        if (spectrum) {
            mine.result = loadSpectrum(spectrum);
            mine.spectrum = spectrum;
            await mine.result;
        }
    } catch {
        if (early === mine) {
            early = {}; // it is loaded again when it is needed, and then the page says what is wrong
        }
    }
}

function take(name, isIt) {
    const found = isIt ? early[name] : undefined;
    delete early[name];

    return found;
}

export const samplesOf = (id, rows) => take('samples', early.id === id) ?? openSamples(rows);
export const assignmentsOf = (id) => take('assigned', early.id === id) ?? loadAssignments(id);
export const resultOf = (spectrum) => take('result', early.spectrum === spectrum) ?? loadSpectrum(spectrum);
