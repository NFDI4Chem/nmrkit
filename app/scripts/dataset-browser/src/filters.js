const split = (value) => String(value || '').split(';').filter(Boolean);

/** Every value of a column that may hold several, with the number of samples, most frequent first. */
export function choices(samples, column) {
    const counts = new Map();
    for (const sample of samples) {
        for (const value of new Set(split(sample[column]))) {
            counts.set(value, (counts.get(value) || 0) + 1);
        }
    }

    return [...counts].map(([value, count]) => ({ value, count })).sort((a, b) => b.count - a.count || a.value.localeCompare(b.value));
}

/**
 * @param {Array<object>} samples rows of standardised/index.csv
 * @param {{ text: string, nuclei: string, solvent: string, described: string }} filter
 * @param {object|null} compounds only given while compound names are shown, so that a search
 *   cannot reveal a compound that is hidden
 */
export function filterSamples(samples, filter, compounds) {
    const words = filter.text.toLowerCase().split(/\s+/).filter(Boolean);

    return samples.filter((sample) => {
        const compound = compounds?.[sample.id];
        const text = [sample.id, sample.solvent, sample.nuclei, sample.pulse_programs, sample.sharing, compound?.compound_name, compound?.cas, compound?.formula]
            .join(' ')
            .toLowerCase();

        return (
            words.every((word) => text.includes(word)) &&
            (!filter.nuclei || split(sample.nuclei).includes(filter.nuclei)) &&
            (!filter.solvent || split(sample.solvent).includes(filter.solvent)) &&
            (!filter.described || sample.described === (filter.described === 'yes'))
        );
    });
}
