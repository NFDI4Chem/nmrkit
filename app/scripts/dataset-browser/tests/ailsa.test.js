import { expect, it } from 'vitest';
import { allTokens, bySize, byWeight, chosen, clock, compareInputs, correlationsOf, countResults, dollars, duration, foundBy, meanStages, median, rulesOf, share, short, signalsOf } from '../src/ailsa.js';

const runs = [
    { case: 'CASE010', atoms: 7, minutes: 12, result: 'first' },
    { case: 'CASE002', atoms: 8, minutes: 30, result: 'wrong' },
    { case: 'CASE001', atoms: 40, minutes: 12, result: 'first' },
];

it('counts how the runs ended, in all and for each size', () => {
    expect(countResults(runs)).toEqual([{ key: 'first', count: 2 }, { key: 'wrong', count: 1 }]);
    expect(bySize(runs).map(({ label, count }) => [label, count])).toEqual([['Up to 7 atoms', 1], ['8 to 10', 1], ['Over 15', 1]]);
    expect(share(2, 3)).toBe('67%');
    expect(share(199, 200)).toBe('99.5%');
    expect(share(0, 0)).toBe('–');
    expect(median([12, 30, 12])).toBe(12);
    expect(median([10, 20])).toBe(15);
});

it('sorts the runs by molecular weight, with the empty steps between them', () => {
    const { weights, steps } = byWeight([
        { smiles: 'CCO', result: 'first' },
        { smiles: 'c1ccccc1', result: 'wrong' },
        { smiles: 'CC(C)=O', result: 'first' },
    ]);
    expect(weights.map((w) => w.toFixed(1))).toEqual(['46.1', '78.1', '58.1']);
    expect(steps.map(({ from, to, count }) => [from, to, count])).toEqual([[40, 60, 2], [60, 80, 1]]);
    expect(steps[1].results).toEqual([{ key: 'wrong', count: 1 }]);
    expect(byWeight([{ smiles: 'O', result: 'first' }, { smiles: 'c1ccccc1', result: 'first' }]).steps.map((s) => s.count)).toEqual([1, 0, 0, 1]);
    expect(byWeight([]).steps).toEqual([]);
});

it('chooses and orders runs without changing the list', () => {
    expect(chosen(runs, '', 'case').map((r) => r.case)).toEqual(['CASE001', 'CASE002', 'CASE010']);
    expect(chosen(runs, 'first', 'time').map((r) => r.case)).toEqual(['CASE001', 'CASE010']);
    expect(chosen(runs, '', 'size')[0].case).toBe('CASE001');
    expect(runs[0].case).toBe('CASE010');
});

it('says what runs took', () => {
    expect([0, 0.2, 5, 60, 245].map(duration)).toEqual(['0 s', 'under 1 s', '5 s', '1 min', '4 min 5 s']);
    expect([950, 132454, 999800, 7973628].map(short)).toEqual(['950', '132 k', '1.0 M', '8.0 M']);
    expect(dollars(1020.5)).toBe('$1,020.50');
    expect(allTokens({ tokens: { input: 1, output: 2, cache_read: 3 } })).toBe(6);
    expect(chosen([{ case: 'A', cost: { usd: 1 } }, { case: 'B', cost: null }, { case: 'C', cost: { usd: 2 } }], '', 'cost').map((r) => r.case)).toEqual(['C', 'A', 'B']);
    expect(meanStages([{ stages: { search: 10 } }, { stages: { search: 20, check: 4 } }]).filter((s) => s.seconds).map(({ stage, seconds }) => [stage, seconds])).toEqual([['search', 15], ['check', 2]]);
});

it('shows what AILSA assigned and used like the rest of the browser', () => {
    // ethanol without its oxygen's hydrogen
    const molfile = '\n\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0\n    1.0000    0.0000    0.0000 C   0  0\n    2.0000    0.0000    0.0000 O   0  0\n  1  2  1  0\n  2  3  1  0\nM  END\n';
    const signals = signalsOf({ signals: [{ nucleus: '13C', atoms: [1], shift: 58.3 }, { nucleus: '1H', atoms: [0], shift: 1.2 }] }, 'S1');
    expect(signals[0]).toMatchObject({ sample: 'S1', origin: 'ailsa', status: 'good' });
    const correlations = [
        { type: 'HMBC', from: [0], to: [1], at: [null, 58.3] },
        { type: 'HMBC', from: [1], to: [0, 1], at: [3.6, 18] },
    ];
    const { sure, ambiguous } = correlationsOf({ correlations, molfile }, signals, 'S1');
    expect(sure).toMatchObject([{ type: 'HMBC', pairs: [{ from: [0], to: [1], bonds: 2 }], peaks: [{ sample: 'S1', at: [1.2, 58.3] }] }]);
    expect(ambiguous[0].pairs.map((p) => p.bonds)).toEqual([2, 1]);
    expect(correlationsOf({ correlations, molfile: '' }, signals, 'S1').sure).toEqual([]);
});

it('says what the structure generator was told besides correlations', () => {
    const input = ['MULT 1 C 2 0 ; 194.4', 'MULT 2 O 2 0', 'HMBC 1 2', 'BOND 1 2 ; carbonyl', 'DEFF F1 "ring3"', 'FEXP "NOT F1"', 'EXIT'];
    const assumptions = [{ what: 'Bond C1–O2 fixed (BOND 1 2)', basis: 'C=O' }, { what: 'No 3-membered rings', basis: 'standard' }];
    const { rules, assumed } = rulesOf({ searches: [{ name: 'it01', input }, { name: 'it02', input: [] }], assumptions, answerFrom: 'it01' });
    expect(rules.map((r) => [r.line, r.basis])).toEqual([['MULT × 2', undefined], ['BOND 1 2', 'C=O'], ['DEFF F1 "ring3"; FEXP "NOT F1"', undefined]]);
    expect(assumed).toEqual([assumptions[1]]);
});

it('compares an input with the one before', () => {
    expect(compareInputs(['; about', 'A 1 ; new note', 'B 2'], ['A 1', 'C 3'])).toEqual([{ text: 'A 1 ; new note', change: '' }, { text: 'B 2', change: '+' }, { text: 'C 3', change: '-' }]);
    expect(foundBy({ count: 1, outcome: 'solutions' })).toBe('1 structure');
    expect(foundBy({ count: 0, outcome: 'failed', seconds: null })).toBe('unknown, stopped before it finished');
    expect(foundBy({ count: 20000, outcome: 'limit_reached' })).toBe('20,000 or more, stopped at the limit');
    expect(foundBy({ count: 0, outcome: 'no_solution' })).toBe('no structures');
    expect(compareInputs(['A 1'], null)).toEqual([{ text: 'A 1', change: '' }]);
});

it('begins the time of a run at zero', () => {
    expect([-0.4, -1, 0, 59.6, 185].map(clock)).toEqual(['0:00', '0:00', '0:00', '1:00', '3:05']);
});
