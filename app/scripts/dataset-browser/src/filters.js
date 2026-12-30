/** The structure searches of the server, as their results are described. */
export const MODES = {
    substructure: 'Substructure',
    similar: 'Similarity (Tanimoto ≥ 0.4)',
    exact: 'Exact structure, with stereochemistry',
    'any-stereo': 'Same connectivity, any stereochemistry',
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

export const NEW_DAYS = 30;

/** What is new, as choices of the side bar. */
export const NEWS = { added: 'New samples', identified: 'Newly identified' };

/** Whether a sample was 'added' or 'identified' in the last days; null if neither. The server sends no dates of what was there at the start. */
export function newsOf({ added = '', identified = '' }, now = Date.now()) {
    if (!added && !identified) {
        return null;
    }
    const first = new Date(now - NEW_DAYS * 24 * 3600 * 1000).toISOString().slice(0, 10);

    return added >= first ? 'added' : identified >= first ? 'identified' : null;
}

/** The sample to mark a compound with, or null: a new one, else one that was newly identified. */
export const newestOf = (group) => ['added', 'identified'].map((kind) => group.samples.find((s) => newsOf(s) === kind)).find(Boolean) ?? null;

/** The ids of all new samples: { added, identified }. A sample with several compounds counts once. */
export function newSamples(groups) {
    const found = { added: new Set(), identified: new Set() };
    for (const { samples } of groups) {
        for (const sample of samples) {
            found[newsOf(sample)]?.add(sample.id);
        }
    }

    return found;
}

const { compare } = new Intl.Collator(); // the order of localeCompare, but many times faster on a long list

const texts = new WeakMap();

/** What the words are looked for in. Kept, because it takes long to put together for all samples at each key. */
function textOf(sample, id, label) {
    const kept = texts.get(sample);
    if (kept?.id === id && kept.label === label) {
        return kept.text;
    }
    const text = [sample.id, sample.solvent, sample.nuclei, sample.pulse_programs, sample.sharing, id, ...Object.values(label ?? {})].join(' ').toLowerCase();
    texts.set(sample, { id, label, text });

    return text;
}

/**
 * A test for one sample.
 *
 * @param {{ text: string, collection: string, nuclei: string, solvent: string, described: string, news: string }} filter
 * @returns {(sample: object, id: string, label: object|undefined) => boolean} `label` is what the
 *   person may see of the compound `id`: a search must not reveal a compound that is hidden
 */
function matcher(filter) {
    const words = filter.text.toLowerCase().split(/\s+/).filter(Boolean);

    return (sample, id, label) => {
        if (
            (filter.collection && sample.collection !== filter.collection) ||
            (filter.nuclei && !split(sample.nuclei).includes(filter.nuclei)) ||
            (filter.solvent && !split(sample.solvent).includes(filter.solvent)) ||
            (filter.news && newsOf(sample) !== filter.news) ||
            (filter.described && Boolean(sample.described) !== (filter.described === 'yes'))
        ) {
            return false;
        }
        if (!words.length) {
            return true;
        }
        const text = textOf(sample, id, label);

        return words.every((word) => text.includes(word));
    };
}

/**
 * Compounds with their samples. A sample without a known compound stands alone, marked `unknown`.
 *
 * @param {Array<{ compound: string, sample: string, collection: string, identified?: string }>} links
 * @param {Array<object>} samples rows of standardised/index.csv
 * @returns {Array<{ id: string, unknown: boolean, samples: Array<object> }>} a sample without a
 *   standardised copy is marked `missing`
 */
export function groupByCompound(links, samples) {
    const known = new Map(samples.map((s) => [s.id, s]));
    const linked = new Set(links.map((l) => l.sample));
    const rest = samples.filter((s) => !linked.has(s.id)).map((s) => ({ compound: '', sample: s.id }));
    const groups = new Map();
    for (const { compound, sample, collection, identified } of [...links, ...rest]) {
        const id = compound || sample;
        if (!groups.has(id)) {
            groups.set(id, { id, unknown: !compound, samples: [] });
        }
        const row = known.get(sample) ?? { id: sample, collection, missing: true };
        groups.get(id).samples.push(identified ? { ...row, identified } : row);
    }

    return [...groups.values()];
}

/**
 * The compounds that have a matching sample. Most samples first, then by name, or by id while
 * names are hidden; samples without a known compound come last.
 *
 * @param {Array<object>} groups from groupByCompound
 * @param {object} filter also `several`: '', 'samples' or 'collections', and the names in REVIEW
 * @param {object|null} answers null while compound names are hidden
 * @param {Map<string, number>|null} found compounds that a structure search found, with their
 *   place in the result, which then is the order of the list
 * @param {{ votes: object, status: object }} review from the server
 */
export function filterGroups(groups, filter, answers, found = null, review = { votes: {}, status: {} }) {
    const matches = matcher(filter);
    const several = {
        samples: (group) => group.samples.length > 1,
        collections: (group) => new Set(group.samples.map((s) => s.collection)).size > 1,
    }[filter.several];
    const reviewed = Object.keys(REVIEW).filter((key) => filter[key]);
    const passes = (group) => reviewed.every((key) => !group.unknown && isReviewed(review, group.id, key, filter[key]));
    const name = (group) => answers?.compounds[group.id]?.name || group.id;
    const label = (group) => (group.unknown ? answers?.samples[group.id] : answers?.compounds[group.id]);

    return groups
        .filter((group) => (!found || found.has(group.id)) && (!several || several(group)) && passes(group))
        .filter((group) => group.samples.some((s) => matches(s, group.id, label(group))))
        .sort(
            (a, b) =>
                a.unknown - b.unknown ||
                (found ? found.get(a.id) - found.get(b.id) : 0) ||
                b.samples.length - a.samples.length ||
                compare(name(a), name(b)),
        );
}

/** How the verdicts of the quick check are written for people. */
export const VERDICT_NAMES = { fits: 'Consistent', 'cannot tell': 'Inconclusive', 'look at it': 'Needs review', 'does not fit': 'Inconsistent' };

/** What is known about a compound besides its spectra, as choices of the side bar: [value, label]. */
export const REVIEW = {
    check: { choices: Object.entries(VERDICT_NAMES).reverse() },
    assigned: { choices: [['none', 'Unassigned'], ['automatic', 'Automatic'], ['authors', 'Published by authors'], ['users', 'Manual, by users']] },
    calculated: { choices: [['nutmeg', 'In Nutmeg']] },
    vote: { choices: [['down', 'Thumbs down'], ['up', 'Thumbs up'], ['none', 'No vote']] },
};

/**
 * Whether a known compound has one of the choices in REVIEW.
 *
 * @param {{ votes: object, status: object }} review from the server
 */
export function isReviewed({ votes, status, nutmeg }, id, name, value) {
    if (name === 'calculated') {
        return Boolean(nutmeg?.[id]);
    }
    if (name === 'vote') {
        return value === 'none' ? !Object.keys(votes[id] ?? {}).length : voters(votes, id, value).length > 0;
    }

    if (name === 'assigned' && status[id]?.users) {
        return value === 'users'; // the best there is counts
    }

    return (status[id]?.[name] || (name === 'assigned' ? 'none' : 'cannot tell')) === value;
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
