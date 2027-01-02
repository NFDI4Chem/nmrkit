import { expect, it } from 'vitest';
import { chosenMatches, evidenceOf, originOf } from '../src/matches.js';

const matches = ['A', 'B', 'C'].map((sample) => ({ sample, proposed: 'CCO', where: sample === 'C' ? 'elsewhere' : 'own paper' }));
const reviews = { A: { mine: { verdict: 'correct' }, counts: { correct: 2 } }, B: { mine: null, counts: { correct: 1 } } };

it('offers what this person has not reviewed, by where the list is from', () => {
    expect(chosenMatches(matches, reviews, 'all', 'todo')).toEqual(['B', 'C']);
    expect(chosenMatches(matches, reviews, 'elsewhere', 'todo')).toEqual(['C']);
    expect(chosenMatches(matches, reviews, 'all', 'one')).toEqual(['B']);
    expect(chosenMatches(matches, reviews, 'paper', 'confirmed')).toEqual(['A']);
});

it('tells our samples from papers', () => {
    expect(originOf({ origin: 'N2345678A' }).link).toBe('#N2345678A');
    expect(originOf({ origin: '10.1021/ol303130j' }).link).toBe('https://doi.org/10.1021/ol303130j');
});

it('shows only the evidence there is', () => {
    const carbon = { listed: 10, found: 9, peaks: 11, explained: 10, deviation: 0.02, offset: 0.16 };
    expect(evidenceOf({ carbon, proton: null, predicted: null, formula_agrees: null }).map(([, value]) => value)).toEqual(['9 of 10', '10 of 11', '0.020 ppm, after an offset of 0.16']);
    expect(evidenceOf({ carbon, proton: { listed: 4, found: 4 }, predicted: { deviation: 0.7 }, formula_agrees: true })).toHaveLength(6);
});
