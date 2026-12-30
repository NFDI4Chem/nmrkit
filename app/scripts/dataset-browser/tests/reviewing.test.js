import { expect, it } from 'vitest';
import { chosenProposals, filtersOf, otherFormula, stateLabel, stateOf } from '../src/reviewing.js';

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

it('takes two people to confirm a structure, and one to dispute it', () => {
    const at = (counts) => [stateOf(runs[0], { counts }), stateLabel(runs[0], { counts })];
    expect(at({ correct: 1 })).toEqual(['partly', '1 of 2 confirmations']);
    expect(at({ correct: 1, unsure: 3 })).toEqual(['partly', '1 of 2 confirmations']);
    expect(at({ correct: 3 })).toEqual(['correct', 'Confirmed by 3']);
    expect(at({ correct: 2, wrong: 1 })).toEqual(['split', 'Disputed']);
    expect(at({ wrong: 1 })).toEqual(['wrong', 'Rejected by 1']);
});

it('offers those still waiting, for all and for oneself', () => {
    expect(chosenProposals(runs, reviews, 'open').map((r) => r.case)).toEqual(['A']);
    expect(chosenProposals(runs, reviews, 'todo').map((r) => r.case)).toEqual(['A', 'B']);
    expect(filtersOf(runs, reviews).map(({ key, count }) => [key, count])).toEqual([['', 4], ['todo', 2], ['open', 1], ['correct', 1], ['split', 1], ['none', 1]]);
});

it('tells when the structure does not have the formula that was given', () => {
    const of = (proposed, formula) => otherFormula({ proposed, formula });
    expect([of('CCO', 'C2H6O'), of('', 'C2H6O'), of('C[N+](C)(C)C', 'C4H12N+'), of('OCF', 'CH3FO')]).toEqual(['', '', '', '']);
    expect(of('OCF', 'CH2FO')).toBe('CH3FO');
    expect([of('notasmiles((', 'C2H6O'), of('CCO', ''), of('[2H]C([2H])([2H])O', 'CH4O')]).toEqual(['', '', '']);
    expect([of('CCO', 'C2H4O'), of('C[N+](C)(C)C', 'C4H11N')]).toEqual(['C2H6O', 'C4H12N']);
});
