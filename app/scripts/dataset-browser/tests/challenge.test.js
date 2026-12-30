import { expect, it } from 'vitest';
import { asChecks, difference, formulaOf, isIn, queueOf, unsaturation } from '../src/challenge.js';

const challenge = {
    A: { formula: 'C20H22O2' },
    B: { formula: 'C8H10O' },
    C: { formula: '' },
    D: { formula: 'C6H6' },
    E: { formula: '' },
    F: { formula: 'C5H8' },
};
const samples = new Map(Object.entries({ A: '1H;13C;1H-13C', B: '13C;1H', C: '1H;13C', D: '1H', E: '1H;13C;1H-13C' }).map(([id, nuclei]) => [id, { id, nuclei }]));

it('puts the easiest first: both spectra, a formula, a small molecule', () => {
    expect(queueOf(challenge, samples, 'formula')).toEqual(['B', 'A', 'D']);
    expect(queueOf(challenge, samples, 'formula and 2D')).toEqual(['A']);
    expect(queueOf(challenge, samples, 'no formula')).toEqual(['E', 'C']);
    expect(queueOf(challenge, samples, 'all')).toEqual(['B', 'A', 'E', 'C', 'D']);
});

it('compares a drawn structure with the formula', () => {
    expect(formulaOf('CCO')).toBe('C2H6O');
    expect(formulaOf('Xx')).toBe('');
    expect(formulaOf('')).toBe('');
    expect(difference('C2H6O', 'C2H6O')).toEqual([]);
    expect(difference('C2H6O', 'C3H6Cl')).toEqual([['C', -1], ['Cl', -1], ['O', 1]]);
});

it('counts rings and double bonds', () => {
    expect(unsaturation('C6H6')).toBe(4);
    expect(unsaturation('C5H5N')).toBe(4);
    expect(unsaturation('C2H5Cl')).toBe(0);
    expect(unsaturation('C10H10Fe')).toBeNull();
    expect(unsaturation('')).toBeNull();
});

it('sorts by who has suggested something', () => {
    expect([isIn('open', undefined), isIn('open', { mine: {}, others: 1 }), isIn('mine', { mine: {}, others: 0 }), isIn('others', { mine: null, others: 2 })]).toEqual([true, false, true, true]);
    expect(asChecks({ A: { mine: { at: 'now' } }, B: { mine: null } }, 'ada')).toEqual({ A: { ada: { at: 'now' } } });
});
