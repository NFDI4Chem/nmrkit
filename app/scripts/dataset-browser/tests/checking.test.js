import { expect, it } from 'vitest';
import { firstToCheck, nextOpen, peopleOf, progressOf, queueOf, verdictOn } from '../src/checking.js';

const status = {
    A: { check: 'look at it', worst: 0.4 },
    B: { check: 'look at it', worst: 1.2 },
    C: { check: 'does not fit', worst: 0.9 },
    D: { check: 'fits', worst: 0, doubts: [{ rank: 5 }] },
    E: { check: 'look at it', worst: 0.1, doubts: [{ rank: 2 }, { rank: 9 }] },
    F: { check: 'fits', worst: 0 },
};
const groups = [...Object.keys(status).map((id) => ({ id })), { id: 'G' }, { id: 'N1', unknown: true }];

it('puts the doubtful samples first, then what does not fit, then the worst', () => {
    expect(queueOf(groups, status, 'all')).toEqual(['E', 'D', 'C', 'B', 'A']);
    expect(queueOf(groups, status, 'look at it')).toEqual(['E', 'B', 'A']);
    expect(queueOf(groups, status, 'doubtful')).toEqual(['E', 'D']);
});

it('counts your own verdict first, and none for an earlier structure', () => {
    const checks = { A: { ada: { verdict: 'correct', inchikey: 'K1' }, bob: { verdict: 'wrong', inchikey: 'K2' } } };
    expect(verdictOn(checks, 'ada', 'A', 'K1')).toBe('correct');
    expect(verdictOn(checks, 'eve', 'A', 'K2')).toBe('wrong');
    expect(verdictOn(checks, 'ada', 'A', 'K3')).toBe('open');
    expect(verdictOn(checks, 'ada', 'B', 'K1')).toBe('open');
    const newcomer = { A: { '0000-0002-1825-0097': { verdict: 'wrong' } } };
    expect(verdictOn(newcomer, 'ada', 'A', 'K1')).toBe('open');
    expect(verdictOn(newcomer, '0000-0002-1825-0097', 'A', 'K1')).toBe('wrong');
});

it('goes on with the next compound that is open, and starts over at the end', () => {
    const open = (id) => id !== 'B';
    expect(nextOpen(['A', 'B', 'C'], 'A', open)).toBe('C');
    expect(nextOpen(['A', 'B', 'C'], 'C', open)).toBe('A');
    expect(nextOpen(['B'], 'B', open)).toBe(undefined);
});

it('opens the spectrum that is in doubt', () => {
    const [proton, carbon, other] = [{ sample: 'S1', nuclei: '1H' }, { sample: 'S1', nuclei: '13C' }, { sample: 'S2', nuclei: '1H' }];
    const check = { samples: [{ sample: 'S1', results: [{ nucleus: '1H', verdict: 'fits' }, { nucleus: '13C', verdict: 'look at it' }] }] };
    expect(firstToCheck([proton, other, carbon], check)).toBe(carbon);
    expect(firstToCheck([proton, other, carbon], check, [{ sample: 'S2' }])).toBe(other);
    expect(firstToCheck([proton, other], null)).toBe(proton);
    expect(firstToCheck([], null)).toBe(undefined);
});

it('counts what a person did today, on days in a row and in all', () => {
    const on = (day) => new Date(2026, 11, day, 9).toISOString();
    const checks = { A: { ada: { at: on(28) } }, B: { ada: { at: on(27) }, bob: { at: on(20) } }, C: { ada: { at: on(26) } }, D: { ada: { at: on(24) } } };
    expect(progressOf(checks, 'ada', new Date(2026, 11, 28, 23))).toEqual({ total: 4, today: 1, streak: 3, level: 'Singlet', next: ['Doublet', 10] });
    expect(progressOf(checks, 'ada', new Date(2026, 11, 29, 1))).toMatchObject({ today: 0, streak: 3 }); // the day has only begun
    expect(progressOf(checks, 'ada', new Date(2026, 11, 30, 1)).streak).toBe(0);
    expect(progressOf({}, 'ada')).toMatchObject({ total: 0, streak: 0 });
    expect(peopleOf(checks)).toEqual([{ name: 'ada', count: 4 }, { name: 'bob', count: 1 }]);
});
