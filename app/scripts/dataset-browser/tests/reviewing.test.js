import { expect, it } from 'vitest';
import { chosenProposals, filtersOf, stateLabel, stateOf } from '../src/reviewing.js';

const runs = ['A', 'B', 'C', 'D'].map((id) => ({ case: id, proposed: id === 'D' ? '' : 'CCO' }));
const reviews = {
    B: { mine: null, counts: { correct: 2, unsure: 1 }, theirs: {} },
    C: { mine: { verdict: 'wrong' }, counts: { correct: 1, wrong: 1 }, theirs: {} },
};

it('says where each proposed structure stands', () => {
    expect(runs.map((run) => stateOf(run, reviews[run.case]))).toEqual(['open', 'correct', 'split', 'none']);
    expect(stateLabel(runs[1], reviews.B)).toBe('Confirmed by 2');
    expect(stateLabel(runs[0], undefined)).toBe('Awaiting confirmation');
    expect(stateOf(runs[0], { mine: null, counts: { unsure: 1 }, theirs: {} })).toBe('unsure');
});

it('offers those still waiting, for all and for oneself', () => {
    expect(chosenProposals(runs, reviews, 'open').map((r) => r.case)).toEqual(['A']);
    expect(chosenProposals(runs, reviews, 'todo').map((r) => r.case)).toEqual(['A', 'B']);
    expect(filtersOf(runs, reviews).map(({ key, count }) => [key, count])).toEqual([['', 4], ['todo', 2], ['open', 1], ['correct', 1], ['split', 1], ['none', 1]]);
});
