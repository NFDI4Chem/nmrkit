/** What the start page says about the whole dataset. */
import { choices, VERDICT_NAMES } from './filters.js';

export const NOT_CHECKED = 'not checked';

const isTwoD = (sample) => /\d*[A-Z][a-z]?-\d*[A-Z]/.test(sample.nuclei ?? '');

/**
 * @param {Array<object>} groups from groupByCompound
 * @param {Array<object>} samples rows of standardised/index.csv
 * @param {object} status from the server, by compound
 */
export function figures(groups, samples, status) {
    const known = groups.filter((g) => !g.unknown);

    return {
        compounds: known.length,
        checks: Object.fromEntries([...Object.keys(VERDICT_NAMES), NOT_CHECKED].map((verdict) => [verdict, known.filter((g) => (status[g.id]?.check || NOT_CHECKED) === verdict).length])),
        samples: samples.length,
        unknown: groups.length - known.length,
        spectra: samples.reduce((sum, s) => sum + (Number(s.experiments) || 0), 0),
        collections: new Set(samples.map((s) => s.collection).filter(Boolean)).size,
        twoD: samples.filter(isTwoD).length,
    };
}

/** The most frequent values of a column, and how many values there are. */
export function commonest(samples, column, count = 6) {
    const all = choices(samples, column);

    return { rows: all.slice(0, count), of: all.length };
}
