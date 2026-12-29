/** What the start page says about the whole dataset. */
import { choices } from './filters.js';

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
        fitting: known.filter((g) => status[g.id]?.check === 'fits').length,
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

/** The compounds worth showing first: they fit their spectra, and one of their samples has 2D spectra. */
export function examples(groups, status) {
    const known = groups.filter((g) => !g.unknown && g.samples.some((s) => !s.missing));
    const good = known.filter((g) => status[g.id]?.check === 'fits' && g.samples.some(isTwoD));

    return good.length ? good : known;
}

/** Up to `count` of the items, each at most once, in random order. */
export function draw(items, count, random = Math.random) {
    const chosen = new Set();
    while (chosen.size < Math.min(count, items.length)) {
        chosen.add(items[Math.floor(random() * items.length)]);
    }

    return [...chosen];
}
