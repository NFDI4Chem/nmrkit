import { expect, it } from 'vitest';
import { bySize, chosen, countResults, formulaParts, median, share } from '../src/ailsa.js';

const runs = [
    { case: 'CASE010', atoms: 7, minutes: 12, result: 'first' },
    { case: 'CASE002', atoms: 8, minutes: 30, result: 'wrong' },
    { case: 'CASE001', atoms: 40, minutes: 12, result: 'first' },
];

it('counts how the runs ended, in all and for each size', () => {
    expect(countResults(runs)).toEqual([{ key: 'first', count: 2 }, { key: 'wrong', count: 1 }]);
    expect(bySize(runs).map(({ label, count }) => [label, count])).toEqual([['Up to 7 atoms', 1], ['8 to 10', 1], ['Over 15', 1]]);
    expect(share(2, 3)).toBe('67%');
    expect(share(0, 0)).toBe('–');
    expect(median([12, 30, 12])).toBe(12);
    expect(median([10, 20])).toBe(15);
});

it('chooses and orders runs without changing the list', () => {
    expect(chosen(runs, '', 'case').map((r) => r.case)).toEqual(['CASE001', 'CASE002', 'CASE010']);
    expect(chosen(runs, 'first', 'time').map((r) => r.case)).toEqual(['CASE001', 'CASE010']);
    expect(chosen(runs, '', 'size')[0].case).toBe('CASE001');
    expect(runs[0].case).toBe('CASE010');
});

it('splits a formula to set its numbers low', () => {
    expect(formulaParts('C8H10O2')).toEqual(['C', '8', 'H', '10', 'O', '2']);
});
