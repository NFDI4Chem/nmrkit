/** The structure searches of the server, as their results are described. */
export const MODES = {
    substructure: 'Contains it',
    similar: 'Similar',
    exact: 'Exactly this',
    'any-stereo': 'Any stereoisomer',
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
 * Compounds with their samples. A sample without a known compound stands alone, marked `unknown`.
 *
 * @param {Array<{ compound: string, sample: string, collection: string }>} links
 * @param {Array<object>} samples rows of standardised/index.csv
 * @returns {Array<{ id: string, unknown: boolean, samples: Array<object> }>} a sample without a
 *   standardised copy is marked `missing`
 */
export function groupByCompound(links, samples) {
    const known = new Map(samples.map((s) => [s.id, s]));
    const linked = new Set(links.map((l) => l.sample));
    const rest = samples.filter((s) => !linked.has(s.id)).map((s) => ({ compound: '', sample: s.id }));
    const groups = new Map();
    for (const { compound, sample, collection } of [...links, ...rest]) {
        const id = compound || sample;
        if (!groups.has(id)) {
            groups.set(id, { id, unknown: !compound, samples: [] });
        }
        groups.get(id).samples.push(known.get(sample) ?? { id: sample, collection, missing: true });
    }

    return [...groups.values()];
}

/**
 * The compounds that have a matching sample. Most samples first, then by name, or by id while
 * names are hidden; samples without a known compound come last.
 *
 * @param {Array<object>} groups from groupByCompound
 * @param {object} filter also `several`: '', 'samples' or 'collections', and `vote`: '', 'up', 'down' or 'none'
 * @param {object|null} answers null while compound names are hidden
 * @param {Map<string, number>|null} found compounds that a structure search found, with their
 *   place in the result, which then is the order of the list
 * @param {object} votes for each compound, who gave which
 */
export function filterGroups(groups, filter, answers, found = null, votes = {}) {
    const matches = matcher(filter);
    const several = {
        samples: (group) => group.samples.length > 1,
        collections: (group) => new Set(group.samples.map((s) => s.collection)).size > 1,
    }[filter.several];
    const voted = (group) =>
        !filter.vote || (!group.unknown && (filter.vote === 'none' ? !Object.keys(votes[group.id] ?? {}).length : voters(votes, group.id, filter.vote).length > 0));
    const name = (group) => answers?.compounds[group.id]?.name || group.id;
    const label = (group) => (group.unknown ? answers?.samples[group.id] : answers?.compounds[group.id]);

    return groups
        .filter((group) => (!found || found.has(group.id)) && (!several || several(group)) && voted(group))
        .filter((group) => group.samples.some((s) => matches(s, { id: group.id }, label(group))))
        .sort(
            (a, b) =>
                a.unknown - b.unknown ||
                (found ? found.get(a.id) - found.get(b.id) : 0) ||
                b.samples.length - a.samples.length ||
                name(a).localeCompare(name(b)),
        );
}

/** Who voted 'up' or 'down' for a compound. */
export const voters = (votes, id, vote) =>
    Object.entries(votes?.[id] ?? {})
        .filter(([, given]) => given.vote === vote)
        .map(([person]) => person);

/** What to call a sample without a known compound. Its label can be a placeholder. */
export function unknownName(group, answers) {
    const label = answers?.samples[group.id]?.compound_name;

    return label ? `Unknown, labelled ${label}` : 'No known compound';
}
