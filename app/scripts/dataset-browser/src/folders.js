/** An upload as folders and files, as the file browser shows it. A place is a path such as ['S001', '1_13c', 'pdata', '1']; the upload itself is []. */
import { isReady, isSubmitted, megabytes, nameOf } from './uploads.js';

const { compare } = new Intl.Collator('en', { numeric: true, sensitivity: 'base' }); // 2 before 10
const total = (things) => things.reduce((sum, { bytes }) => sum + bytes, 0);

/** Whether an experiment is a folder. JEOL and JCAMP-DX files are an experiment each. */
export const isFolder = ({ form, name }) => (form ? form === 'bruker' || form === 'varian' : !/\.(jdf|jdx|dx|jcamp)$/i.test(name));
const ending = (name) => /\.([a-z\d]{1,8})$/i.exec(name)?.[1].toUpperCase();
const kindOfFile = (name) => (ending(name) ? `${ending(name)} file` : 'File');

const ofSample = (sample) => ({
    key: sample.id, type: 'sample', name: sample.name, folder: true, path: [sample.id], sample, bytes: total(sample.experiments) + total(sample.extras), kind: 'Sample',
    about: `${sample.experiments.length} ${sample.experiments.length === 1 ? 'experiment' : 'experiments'}`, rank: isSubmitted(sample) ? 2 : isReady(sample) ? 1 : 0,
});
const ofExperiment = (sample) => (experiment) => ({
    key: `${sample.id}/${experiment.name}`, type: 'experiment', name: experiment.name, folder: isFolder(experiment), path: [sample.id, experiment.name], sample, experiment, bytes: experiment.bytes,
    kind: nameOf(experiment), about: [experiment.solvent, experiment.pulse, experiment.title].filter(Boolean).join(' · '),
});
const ofExtra = (sample) => ({ name, bytes }) => ({ key: `${sample.id}/extra/${name}`, type: 'extra', name, folder: false, path: [sample.id, name], sample, bytes, kind: kindOfFile(name), about: 'Not a spectrum' });

/** What lies below one folder of an experiment: its folders, and its files. `files` are those of the sample, as { path, size }. */
function below(sample, files, [experiment, ...inside]) {
    const top = `${[experiment, ...inside].join('/')}/`;
    const found = new Map();
    for (const { path, size } of files) {
        if (path.startsWith(top)) {
            const [name, ...deeper] = path.slice(top.length).split('/');
            const old = found.get(name);
            found.set(name, {
                key: `${sample.id}/${top}${name}`, type: 'file', name, folder: deeper.length > 0, path: [sample.id, experiment, ...inside, name], sample, file: path, bytes: (old?.bytes ?? 0) + size,
                kind: deeper.length ? 'Folder' : kindOfFile(name), about: '',
            });
        }
    }

    return [...found.values()];
}

/**
 * What a folder contains. Null while the files of its sample are not there yet.
 *
 * @param {object[]} samples
 * @param {Record<string, Array<{ path: string, size: number }>>} files those of each sample that were loaded
 * @param {string[]} path
 */
export function entriesAt(samples, files, path) {
    const [id, ...inside] = path;
    if (!id) {
        return samples.map(ofSample);
    }
    const sample = samples.find((s) => s.id === id);
    if (!sample) {
        return [];
    }
    if (!inside.length) {
        return [...sample.experiments.map(ofExperiment(sample)), ...sample.extras.map(ofExtra(sample))];
    }

    return files[id] ? below(sample, files[id], inside) : null;
}

/** The nearest place that still exists: folders are moved and renamed. */
export function placeIn(samples, [id, experiment, ...rest]) {
    const sample = samples.find((s) => s.id === id);
    if (!sample) {
        return [];
    }

    return experiment && sample.experiments.some((e) => e.name === experiment) ? [id, experiment, ...rest] : [id];
}

/** Every sample, experiment and other file that is called like this, or is of this kind, wherever it lies. */
export function searchIn(samples, text) {
    const wanted = text.trim().toLowerCase();
    const has = (...texts) => texts.join(' ').toLowerCase().includes(wanted);

    return samples.flatMap((sample) => [
        ...(has(sample.name) ? [ofSample(sample)] : []),
        ...sample.experiments.filter((e) => has(e.name, nameOf(e), e.nuclei.join('-'), e.solvent, e.pulse, e.title ?? '')).map(ofExperiment(sample)),
        ...sample.extras.filter(({ name }) => has(name)).map(ofExtra(sample)),
    ]);
}

const ORDERS = {
    name: (a, b) => compare(a.name, b.name),
    kind: (a, b) => compare(a.kind, b.kind),
    size: (a, b) => a.bytes - b.bytes,
    state: (a, b) => (a.rank ?? 0) - (b.rank ?? 0),
};
/** Folders first, and then by `order`: one of name, kind, size and state. Without one they stay as they were uploaded. */
export const sorted = (entries, order, down = false) => [...entries].sort((a, b) => b.folder - a.folder || (order ? (down ? -1 : 1) * ORDERS[order](a, b) : 0) || (order ? ORDERS.name(a, b) : 0));

/** The folders on the left, one below the other, as far as they are open. */
export function treeOf(samples, files, open) {
    const rows = [];
    const add = (entries, depth) => {
        for (const entry of sorted(entries ?? [], depth > 1 ? 'name' : null)) {
            if (entry.folder) {
                rows.push({ ...entry, depth, leaf: entry.type === 'sample' && !entry.sample.experiments.some(isFolder) });
                if (open.has(entry.key)) {
                    add(entriesAt(samples, files, entry.path), depth + 1);
                }
            }
        }
    };
    add(samples.map(ofSample), 0);

    return rows;
}

const TEXT_NAMES = /^(acqu\d?s?|proc\d?s?|procpar|title|pulseprogram|text|log|auditp\.txt|audita\.txt|cpdprg\d*|uxnmr\.(info|par))$/i;
const MOST_TEXT = 300_000; // bytes that are shown
/** Whether a file can be read as text on the page. */
export const isText = ({ type, folder, name, bytes }) => !folder && (type === 'file' || type === 'experiment') && bytes > 0 && bytes <= MOST_TEXT && (TEXT_NAMES.test(name) || /\.(txt|csv|xml|json|jdx|dx)$/i.test(name));

export const sizeOf = ({ bytes }) => (bytes ? megabytes(bytes) : '–');
