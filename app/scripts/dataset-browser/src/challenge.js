/** The samples without a compound, for which people can suggest one. */
import { Molecule } from 'openchemlib';

/** The lists to work through: [name, label, whether a sample belongs to it]. */
export const QUEUES = [
    ['formula', 'With formula', (sample) => Boolean(sample.formula)],
    ['formula and 2D', 'With formula and 2D', (sample, nuclei) => Boolean(sample.formula) && hasLinks(nuclei)],
    ['no formula', 'Without formula', (sample) => !sample.formula],
    ['all', 'All', () => true],
];

export const VIEWS = { open: 'To solve', mine: 'My proposals', others: 'Proposed by others' };
export const SURE = { sure: 'Certain', likely: 'Likely', guess: 'Tentative' };
/** How often a formula of each grade was right, among 73 unnamed samples whose papers were read by hand (42 of 45, 25 of 28). */
export const RIGHT = { A: 93, B: 89 };
export const GOAL = 3; // samples a day: solving takes longer than checking

const split = (nuclei) => String(nuclei || '').split(';');
/** A 2D spectrum of 1H and 13C, which links the atoms. */
const hasLinks = (nuclei) => split(nuclei).some((n) => n === '1H-13C' || n === '13C-1H');
const hasBoth = (nuclei) => split(nuclei).includes('1H') && split(nuclei).includes('13C');

/** The number of atoms of each element, 'C2H6O' as { C: 2, H: 6, O: 1 }. */
export function atomsOf(formula) {
    const atoms = {};
    for (const [, element, count] of formula.matchAll(/([A-Z][a-z]?)(\d*)/g)) {
        atoms[element] = (atoms[element] ?? 0) + Number(count || 1);
    }

    return atoms;
}

const heavy = (formula) => Object.entries(atomsOf(formula)).reduce((sum, [element, n]) => sum + (element === 'H' ? 0 : n), 0);

/**
 * The ids of the samples in one of QUEUES, the easiest first: those with both 1H and 13C spectra, then
 * those with a formula, by the size of the molecule. Without a formula, those with 2D spectra come first.
 *
 * @param {object} challenge from the server, by sample: { formula, grade, doi, number }
 * @param {Map<string, object>} samples rows of standardised/index.csv by id
 */
export function queueOf(challenge, samples, name) {
    const belongs = QUEUES.find(([key]) => key === name)[2];

    return Object.entries(challenge)
        .flatMap(([id, sample]) => {
            const nuclei = samples.get(id)?.nuclei;

            return nuclei && belongs(sample, nuclei) ? [{ id, order: [hasBoth(nuclei) ? 0 : 1, sample.formula ? heavy(sample.formula) : 1000, hasLinks(nuclei) ? 0 : 1] }] : [];
        })
        .sort((a, b) => a.order.map((v, i) => v - b.order[i]).find(Boolean) ?? (a.id < b.id ? -1 : 1))
        .map(({ id }) => id);
}

/** Whether a sample belongs to one of VIEWS. `given` is what the server tells of its suggestions. */
export const isIn = (view, given) => (view === 'open' ? !given?.mine : view === 'mine' ? Boolean(given?.mine) : Boolean(given?.others));

/** Rings and double bonds that a formula asks for; null where the usual valences do not tell. */
export function unsaturation(formula) {
    const VALENCE = { C: 4, Si: 4, N: 3, P: 3, B: 3, O: 2, S: 2, Se: 2, H: 1, F: 1, Cl: 1, Br: 1, I: 1 };
    const atoms = Object.entries(atomsOf(formula));
    if (!atoms.length || atoms.some(([element]) => !VALENCE[element])) {
        return null;
    }
    const value = 1 + atoms.reduce((sum, [element, n]) => sum + n * (VALENCE[element] - 2), 0) / 2;

    return value >= 0 && Number.isInteger(value) ? value : null;
}

/** The formula of a drawn structure; empty if there is none, or if it cannot be read. */
export function formulaOf(smiles) {
    try {
        const molecule = Molecule.fromSmiles(smiles.trim());

        return molecule.getAllAtoms() ? molecule.getMolecularFormula().formula.replace(/[^A-Za-z0-9]/g, '') : '';
    } catch {
        return '';
    }
}

/** What a structure has more or less than the formula: [['C', 1], ['H', -2]]; empty if they are the same. */
export function difference(formula, wanted) {
    const [has, asks] = [atomsOf(formula), atomsOf(wanted)];

    return [...new Set([...Object.keys(asks), ...Object.keys(has)])].map((element) => [element, (has[element] ?? 0) - (asks[element] ?? 0)]).filter(([, n]) => n);
}

/** In the form that progressOf counts. */
export const asChecks = (samples, me) => Object.fromEntries(Object.entries(samples).flatMap(([id, { mine }]) => (mine ? [[id, { [me]: mine }]] : [])));
