/** The structure searches of the server, as their results are described. */
export const MODES = {
    substructure: 'contain this structure',
    similar: 'are similar to it',
    exact: 'are exactly this compound',
    'any-stereo': 'are this compound or a stereoisomer',
};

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
 * A test for one sample.
 *
 * @param {{ text: string, collection: string, nuclei: string, solvent: string, described: string }} filter
 * @returns {(sample: object, ...known: Array<object|undefined>) => boolean} `known` is what the
 *   person may see of the compound: a search must not reveal a compound that is hidden
 */
function matcher(filter) {
    const words = filter.text.toLowerCase().split(/\s+/).filter(Boolean);

    return (sample, ...known) => {
        if (
            (filter.collection && sample.collection !== filter.collection) ||
            (filter.nuclei && !split(sample.nuclei).includes(filter.nuclei)) ||
            (filter.solvent && !split(sample.solvent).includes(filter.solvent)) ||
            (filter.described && Boolean(sample.described) !== (filter.described === 'yes'))
        ) {
            return false;
        }
        if (!words.length) {
            return true;
        }
        const text = [sample.id, sample.solvent, sample.nuclei, sample.pulse_programs, sample.sharing, ...known.flatMap((k) => Object.values(k ?? {}))]
            .join(' ')
            .toLowerCase();

        return words.every((word) => text.includes(word));
    };
}

/**
 * @param {Array<object>} samples rows of standardised/index.csv
 * @param {object} filter
 * @param {object|null} answers null while compound names are hidden
 * @param {Set<string>|null} found ids of the samples that a structure search found
 */
export function filterSamples(samples, filter, answers, found = null) {
    const matches = matcher(filter);

    return samples.filter((sample) => (!found || found.has(sample.id)) && matches(sample, answers?.samples[sample.id]));
}

/**
 * Compounds with their samples. Samples without a known compound share the id ''.
 *
 * @param {Array<{ compound: string, sample: string, collection: string }>} links
 * @param {Array<object>} samples
 * @returns {Array<{ id: string, samples: Array<object> }>} a sample without a standardised copy
 *   is marked `missing`
 */
export function groupByCompound(links, samples) {
    const known = new Map(samples.map((s) => [s.id, s]));
    const groups = new Map();
    for (const { compound, sample, collection } of links) {
        if (!groups.has(compound)) {
            groups.set(compound, []);
        }
        groups.get(compound).push(known.get(sample) ?? { id: sample, collection, missing: true });
    }

    return [...groups].map(([id, members]) => ({ id, samples: members }));
}

/**
 * The compounds that have a matching sample, with only those samples. Most samples first, then by
 * name, or by id while names are hidden; samples without a known compound come last.
 *
 * @param {Array<object>} groups from groupByCompound
 * @param {object} filter also `several`: '', 'samples' or 'collections'
 * @param {object|null} answers
 * @param {Map<string, number>|null} found compounds that a structure search found, with their
 *   place in the result, which then is the order of the list
 */
export function filterGroups(groups, filter, answers, found = null) {
    const matches = matcher(filter);
    const several = {
        samples: (group) => group.id && group.samples.length > 1,
        collections: (group) => group.id && new Set(group.samples.map((s) => s.collection)).size > 1,
    }[filter.several];
    const name = (group) => answers?.compounds[group.id]?.name || group.id;

    return groups
        .filter((group) => (!found || found.has(group.id)) && (!several || several(group)))
        .map((group) => {
            const compound = answers?.compounds[group.id];

            // Without a known compound, the label of the sample is all there is.
            return { ...group, samples: group.samples.filter((s) => matches(s, { id: group.id }, group.id ? compound : answers?.samples[s.id])) };
        })
        .filter((group) => group.samples.length)
        .sort((a, b) => !a.id - !b.id || (found ? found.get(a.id) - found.get(b.id) : 0) || b.samples.length - a.samples.length || name(a).localeCompare(name(b)));
}
