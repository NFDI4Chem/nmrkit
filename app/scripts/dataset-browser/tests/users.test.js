import { expect, it } from 'vitest';
import { Molecule } from 'openchemlib';
import { peakRows } from '../src/assignments.js';
import { assignable, peaksToAssign, toggled, topBetween, withUsers } from '../src/users.js';

const auto = (atoms, shift, more) => ({ sample: 'N1', nucleus: '13C', atoms, shift, origin: 'quick check', status: 'good', predicted: 50, off: 1, ...more });
const own = (atoms, shift, more) => ({ spectrum: 'N1/2', nucleus: '13C', atoms, shift, confirms: '', ...more });
const by = (person, ...assignments) => ({ sample: 'N1', person, updated: 'x', lost: 0, assignments });

it('puts what people assigned before what the program did', () => {
    const signals = [auto([0], 51), auto([1], 60), auto([2], 70), auto([3], 80), auto([0], 51, { sample: 'N2' }), auto([1], 61, { origin: 'author' })];
    const users = [by('ada', own([1], 51.1), own([], 70))];
    const check = { samples: [{ sample: 'N1', results: [{ nucleus: '13C', moved: 2 }] }] };
    const merged = withUsers({ signals, users, check });
    // 51 is the same peak, 60 had the same atom, 70 was called wrong
    expect(merged.filter((s) => s.origin === 'quick check').map((s) => s.shift)).toEqual([null, null, null, 80, 51]);
    expect(merged.filter((s) => s.origin === 'author')).toHaveLength(1);
    const given = merged.filter((s) => s.origin === 'user');
    expect(given).toHaveLength(1); // nothing is drawn for the one called wrong
    expect(given[0]).toMatchObject({ atoms: [1], shift: 51.1, person: 'ada', predicted: 50 });
    const row = peakRows(merged).find((r) => String(r.atoms) === '1');
    expect(row.user).toMatchObject({ shift: 51.1, count: 1 });
    expect(row.off).toBeCloseTo(3.1); // against the prediction, with the scale put right
});

it('lists the peaks of one spectrum with their assignments', () => {
    const spectrum = { sample: 'N1', path: 'N1/2', nuclei: '13C' };
    const mine = [own([1], 60.05), own([2], 30, { spectrum: 'N1/9' })];
    const rows = peaksToAssign(spectrum, [20, 51, 60], mine, [auto([0], 51.1), auto([4], 51), auto([1], 60), auto([5], 99), auto([5], 20, { sample: 'N2' })]);
    expect(rows.map((r) => [r.shift, r.mine?.atoms ?? null, r.automatic])).toEqual([
        [99, null, [5]],
        [60.05, [1], [1]],
        [51, null, [0, 4]],
        [20, null, []],
    ]);
});

it('takes equivalent atoms together, or one alone', () => {
    const groups = [0, 1, 2, 2];
    expect(toggled([], 2, groups)).toEqual([2, 3]);
    expect(toggled([0, 2, 3], 3, groups)).toEqual([0]);
    expect(toggled([], 2, groups, true)).toEqual([2]);
    expect(toggled([2, 3], 2, groups, true)).toEqual([3]);
});

it('knows which atoms can have a signal', () => {
    const molfile = Molecule.fromSmiles('CC(=O)O').toMolfile();
    expect([...assignable(molfile, '13C')]).toEqual([0, 1]);
    expect([...assignable(molfile, '1H')]).toEqual([0, 3]);
});

it('finds the top of the peak that was clicked, also a negative one', () => {
    const spectrum = { data: { x: [1, 2, 3, 4, 5], re: [9, 1, -5, 2, 8] } };
    expect(topBetween(spectrum, 4.5, 1.5)).toBe(3);
    expect(topBetween(spectrum, 4.2, 4.4)).toBeCloseTo(4.3);
});
