/** The structures that AILSA proposed for samples without a known compound, and whether spectroscopists agree with them. */
import { Molecule } from 'openchemlib';

export const PROPOSALS = 'proposals'; // their list, in the address: ailsa/proposals

export const NEEDED = 2; // so many different people have to find a structure correct, and nobody incorrect

export const STATES = {
    open: { label: 'Awaiting confirmation', chip: 'bg-amber-100 text-amber-900' },
    partly: { label: 'Partly confirmed', chip: 'bg-teal-100 text-teal-900' },
    correct: { label: 'Confirmed', chip: 'bg-green-100 text-green-900' },
    wrong: { label: 'Rejected', chip: 'bg-red-100 text-red-900' },
    split: { label: 'Disputed', chip: 'bg-violet-100 text-violet-900' },
    unsure: { label: 'Uncertain', chip: 'bg-gray-200 text-gray-800' },
    none: { label: 'No structure', chip: 'bg-gray-200 text-gray-800' },
};

/** Where a run stands. `review` is what the server tells of it: { mine, counts, theirs }. */
export function stateOf(run, review) {
    if (!run.proposed) {
        return 'none';
    }
    const { correct = 0, wrong = 0, unsure = 0 } = review?.counts ?? {};
    if (correct && wrong) {
        return 'split';
    }

    return (correct >= NEEDED && 'correct') || (correct && 'partly') || (wrong && 'wrong') || (unsure && 'unsure') || 'open';
}

/** Such as '1 of 2 confirmations' or 'Confirmed by 2'. */
export function stateLabel(run, review) {
    const state = stateOf(run, review);
    if (state === 'partly') {
        return `${review.counts.correct} of ${NEEDED} confirmations`;
    }

    return ['correct', 'wrong'].includes(state) ? `${STATES[state].label} by ${review.counts[state]}` : STATES[state].label;
}

/** In the usual order: carbon, hydrogen, and then by the alphabet. */
const hill = (formula) => {
    const place = (element) => ['C', 'H'].indexOf(element) + 1 || 3;
    const parts = [...formula.matchAll(/([A-Z][a-z]?)(\d*)/g)].map(([text, element]) => ({ text, element }));

    return parts.sort((a, b) => place(a.element) - place(b.element) || a.element.localeCompare(b.element)).map(({ text }) => text).join('');
};

/**
 * The formula of the proposed structure, if it is not the one that AILSA was given. AILSA leaves the
 * given one only if the spectra contradict it. The charge is not compared.
 */
export function otherFormula({ proposed, formula }) {
    if (!proposed || !formula) {
        return '';
    }
    try {
        const own = hill(Molecule.fromSmiles(proposed.replace(/\[2H\]/g, '[H]')).getMolecularFormula().formula);

        return own === hill(formula) ? '' : own;
    } catch {
        return ''; // a SMILES that cannot be read
    }
}

const TODO = 'todo'; // what this person has not reviewed yet
const belongs = (run, review, filter) => !filter || (filter === TODO ? Boolean(run.proposed) && !review?.mine : stateOf(run, review) === filter);
export const chosenProposals = (runs, reviews, filter) => runs.filter((run) => belongs(run, reviews[run.case], filter));

/** The filters to offer, with how many runs each has. The first ones are offered always. */
export const filtersOf = (runs, reviews) =>
    [['', 'All'], [TODO, 'Not reviewed by you'], ...Object.entries(STATES).map(([key, { label }]) => [key, label])]
        .map(([key, label]) => ({ key, label, count: chosenProposals(runs, reviews, key).length }))
        .filter(({ key, count }) => count || !key || key === TODO || key === 'open');
