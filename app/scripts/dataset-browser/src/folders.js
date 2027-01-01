/** The folders of an upload, as the file browser lists them. */
import { isReady, isSubmitted, nameOf } from './uploads.js';

export const ORDERS = { upload: 'Upload', name: 'Name', state: 'To do first' };
const { compare } = new Intl.Collator('en', { numeric: true, sensitivity: 'base' }); // 2 before 10
const rank = (sample) => (isSubmitted(sample) ? 2 : isReady(sample) ? 1 : 0);

/**
 * The folders in the order that the person wants, each with the experiments to show: all if its name is the one searched for, or else those that are.
 *
 * @param {object[]} samples
 * @param {string} wanted in small letters; empty for everything
 * @param {keyof ORDERS} order
 */
export function foldersOf(samples, wanted, order) {
    const has = (...texts) => texts.join(' ').toLowerCase().includes(wanted);
    const found = samples
        .map((sample) => ({ sample, shown: has(sample.name) ? sample.experiments : sample.experiments.filter((e) => has(e.name, nameOf(e), e.nuclei.join('-'), e.solvent, e.pulse, e.title ?? '')) }))
        .filter(({ sample, shown }) => shown.length || has(sample.name) || sample.extras.some(({ name }) => has(name)));
    if (order === 'name') {
        found.sort((a, b) => compare(a.sample.name, b.sample.name));
    } else if (order === 'state') {
        found.sort((a, b) => rank(a.sample) - rank(b.sample) || compare(a.sample.name, b.sample.name));
    }

    return found;
}

/** The files of one experiment, with their names inside it. */
export function filesIn(files, experiment) {
    const top = `${experiment}/`;

    return files
        .filter(({ path }) => path === experiment || path.startsWith(top))
        .map((file) => ({ ...file, short: file.path === experiment ? experiment : file.path.slice(top.length) }))
        .sort((a, b) => compare(a.short, b.short));
}
