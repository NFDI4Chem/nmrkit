import { expect, it } from 'vitest';
import { Molecule } from 'openchemlib';
import { atomsAround, isJoined, networkNames, predictedRows, reportedBy, splittingOf, supportOf, tellingSignal } from '../src/prediction.js';
import { predictedSignals, predictedState } from '../src/predictedSpectra.js';

it('takes the signal on which the table and the network differ most as the example', () => {
    const signal = (table, csp5) => ({ table_shift: table, csp5_shift: csp5 });
    expect(tellingSignal({ signals: { '13C': [signal(20, 20.5), signal(138, 137), { shift: 5 }] } }).table_shift).toBe(138);
    expect(tellingSignal({ signals: { '13C': [{ shift: 5 }] } })).toBeUndefined();
});

it('names the network of each nucleus', () => {
    expect(networkNames({ '13C': 'CSP5', '1H': 'our own' })).toBe('CSP5 for ¹³C and our own for ¹H');
});

it('marks predicted shifts as predicted and tells what they rest on', () => {
    const signal = { shift: 160.7, atoms: [6], compounds: 26, origins: { dataset: 2, nmrshiftdb2: 25 } };
    const [row, proton] = predictedRows({ hydrogens: [[], [], [], [], [7], [8], []], signals: { '13C': [signal], '1H': [{ ...signal, shift: 6.8, atoms: [4, 5] }] } });
    expect(row.signals[0]).toMatchObject({ nucleus: '13C', atoms: [6], shift: 160.7, origin: 'predicted' });
    expect(proton.atoms).toEqual([4, 5]); // the carbons, as the table names them
    expect(proton.signals[0].atoms).toEqual([7, 8]); // the hydrogens, as the drawing lights them up
    expect([row.key, proton.key]).toEqual(['13C 0', '1H 0']);
    expect(supportOf(row)).toBe('26 compounds: 2 of ours, 25 in nmrshiftdb2 (some in more than one source)');
    expect(supportOf({ compounds: 9, origins: { nmrexp: 9 } })).toBe('9 compounds: 9 in NMRexp');
    expect(supportOf({ compounds: 1, origins: {}, origin: 'dft8k' })).toBe('1 compound in DFT8K, whose shifts are calculated');
    expect(supportOf({ compounds: 3, origins: {}, origin: 'coconut' })).toBe('3 natural products in COCONUT, whose shifts are predicted');
    expect(supportOf({ compounds: 1, origins: { dataset: 1 } })).toBe('1 compound: 1 of ours');
});

it('splits a hydrogen signal by the hydrogens next to it, with assumed couplings', () => {
    const molfile = Molecule.fromSmiles('CCOc1ccccc1').toMolfile();
    const found = {
        molfile,
        signals: {
            '1H': [
                { shift: 1.4, atoms: [0], hydrogens: 3 },
                { shift: 4.0, atoms: [1], hydrogens: 2 },
                { shift: 7.27, atoms: [5, 7], hydrogens: 2 },
            ],
            '13C': [{ shift: 14.8, atoms: [0] }],
        },
    };
    const of = (nucleus) => predictedSignals(found, nucleus).map(({ nbAtoms, js }) => [nbAtoms, ...js.map((j) => `${j.multiplicity}${j.coupling ?? ''}`)]);
    expect(of('1H')).toEqual([[3, 't7'], [2, 'q7'], [2, 'd8', 'd8']]);
    expect(of('13C')).toEqual([[1]]);
    const { state, owners } = predictedState(found, 400);
    expect(state.data.spectra.map(({ info, ranges, data }) => [info.nucleus, ranges.values.length, data.x.length])).toEqual([['1H', 3, 131072], ['13C', 1, 131072]]);
    expect([state, predictedState(found, 400, '13C').state].map((s) => s.view.spectra.activeTab)).toEqual(['1H', '13C']);
    expect([...owners.values()].every((o) => o.sample === 'prediction')).toBe(true);
    const { ranges } = state.data.spectra[0];
    const area = ranges.values.reduce((sum, r) => sum + r.absolute, 0);
    const integrals = ranges.values.map((r) => [r.signals[0].delta, Math.round((r.absolute / area) * ranges.options.sum * 20) / 20]);
    expect(integrals.sort((a, b) => a[0] - b[0])).toEqual([[1.4, 3], [4, 2], [7.27, 2]]);
});

it('draws each hydrogen with the same area, however its signal is split', () => {
    const shifts = [[0.9, [0, 2], 6], [1.86, [1], 1], [2.45, [3], 2], [3.7, [10], 1], [1.5, [11], 3]];
    const found = { molfile: Molecule.fromSmiles('CC(C)Cc1ccc(cc1)C(C)C(=O)O').toMolfile(), signals: { '1H': shifts.map(([shift, atoms, hydrogens]) => ({ shift, atoms, hydrogens })), '13C': [] } };
    const { ranges } = predictedState(found, 400).state.data.spectra[0];
    const area = ranges.values.reduce((sum, r) => sum + r.absolute, 0);
    for (const range of ranges.values) {
        const hydrogens = range.signals[0].nbAtoms;
        expect(Math.abs((range.absolute / area) * ranges.options.sum - hydrogens)).toBeLessThan(0.03 * hydrogens);
    }
});

it('offers a solvent only where a network took part', () => {
    const signal = { shift: 20.1, atoms: [0] };
    expect(isJoined({ signals: { '13C': [signal], '1H': [] } })).toBe(false);
    expect(isJoined({ signals: { '13C': [signal, { ...signal, csp5_shift: 21 }], '1H': [] } })).toBe(true);
});

it('shows how papers report the splitting of a signal', () => {
    const multiplet = { pattern: 'dd', share: 0.91, couplings: [8.1, 2], compounds: 11, spheres: 6 };
    expect([splittingOf(multiplet), splittingOf({ ...multiplet, pattern: 's', couplings: [] }), splittingOf(undefined)]).toEqual(['dd, 8.1, 2.0', 's', '']);
    expect([reportedBy(multiplet), reportedBy(undefined)]).toEqual(['Reported for 91% of 11 compounds, 6 spheres', undefined]);
});

it('finds the atoms that a HOSE code with so many spheres describes', () => {
    const molfile = Molecule.fromSmiles('CCCCO').toMolfile();
    expect(atomsAround(molfile, 1, 1).sort()).toEqual([0, 1, 2]);
    expect(atomsAround(molfile, 0, 3).sort()).toEqual([0, 1, 2, 3]);
    expect(atomsAround(molfile, 0, 6)).toHaveLength(5);
});
