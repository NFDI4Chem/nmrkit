import { expect, it } from 'vitest';
import { Molecule } from 'openchemlib';
import { arrowPath } from '../src/arrows.js';
import { peakRows } from '../src/assignments.js';
import { arrowsOf, chosen, correlate, focusOf, isBeyond, isDirect, matrixOf, peaksOf } from '../src/correlations.js';

const molfile = Molecule.fromSmiles('CCC(=O)C').toMolfile(); // butanone: C1 C2 C3(=O4) C5
const signal = (nucleus, atoms, shift, more) => ({ sample: 'N1', nucleus, atoms, shift, origin: 'author', status: 'good', ...more });
const signals = [signal('1H', [0], 1.05), signal('1H', [1], 2.45), signal('1H', [4], 2.13), signal('13C', [0], 7.9), signal('13C', [1], 36.9), signal('13C', [2], 209.3), signal('13C', [4], 29.4)];
const peak = (type, x, y, sample = 'N1') => ({ type, sample, at: [x, y] });

it('connects the atoms whose shifts a peak has', () => {
    const { sure, ambiguous, unmatched } = correlate(
        [peak('HMBC', 1.06, 209.0), peak('HMBC', 2.13, 209.3), peak('COSY', 2.45, 1.05), peak('COSY', 1.05, 2.45), peak('COSY', 1.05, 1.06), peak('HSQC', 1.05, 7.9), peak('HSQC', 1.05, 36.9), peak('HMBC', 1.05, 8.1)],
        signals,
        molfile,
    );
    expect(sure.map((c) => [c.type, c.pairs[0].from, c.pairs[0].to, c.pairs[0].bonds, c.peaks.length])).toEqual([
        ['COSY', [0], [1], 3, 2], // once for both sides of the diagonal
        ['HMBC', [4], [2], 2, 1],
        ['HMBC', [0], [2], 3, 1],
        ['HMBC', [0], [0], 1, 1],
        ['HSQC', [0], [0], 1, 1],
    ]);
    expect(sure.filter(isDirect)).toHaveLength(1);
    expect(ambiguous).toEqual([]);
    expect(unmatched).toEqual([peak('HSQC', 1.05, 36.9)]); // an HSQC peak connects an atom with its own hydrogen only
});

it('uses only shifts of the same sample that are certain', () => {
    const peaks = [peak('HMBC', 1.05, 209.3, 'N2')];
    expect(correlate(peaks, signals, molfile).unmatched).toHaveLength(1);
    const doubtful = signals.map((s) => ({ ...s, sample: 'N2', status: 'far' }));
    expect(correlate(peaks, doubtful, molfile).unmatched).toHaveLength(1);
});

it('leaves a peak that fits several atoms ambiguous', () => {
    const close = [...signals, signal('1H', [4], 1.07)];
    const { sure, ambiguous } = correlate([peak('HMBC', 1.06, 209.3)], close, molfile);
    expect(sure).toEqual([]);
    expect(ambiguous[0].pairs.map((p) => p.from)).toEqual([[0], [4]]);
    expect(arrowsOf(ambiguous, null)).toEqual([]);
    const arrows = arrowsOf(ambiguous, focusOf(ambiguous[0]));
    expect(arrows.map((a) => [a.from, a.to, a.dashed])).toEqual([[0, 2, true], [4, 2, true]]);
});

it('fills the matrix, with a COSY peak on both sides', () => {
    const found = correlate([peak('COSY', 2.45, 1.05), peak('HMBC', 1.05, 29.4)], signals, molfile);
    const { carbons, protons, at } = matrixOf(chosen(found, 'all'), peakRows(signals));
    const filled = carbons.flatMap((c) => protons.flatMap((h) => at(c, h).map(({ type }) => [type, c.atoms[0], h.atoms[0]])));
    expect(filled).toEqual([['COSY', 1, 0], ['HMBC', 4, 0], ['COSY', 0, 1]]);
    expect(chosen(found, 'beyond').every(isBeyond)).toBe(true);
    expect(chosen(found, 'beyond')).toHaveLength(1); // four bonds from the methyl to the other one
});

it('reads the peaks of an experiment and puts 1H first', () => {
    const zones = { values: [{ signals: [{ x: { delta: 77 }, y: { delta: 3.5 } }, { x: { delta: 70 }, y: {} }] }] };
    const spectrum = { info: { nucleus: ['13C', '1H'] }, zones, selector: { files: ['N1/4/pdata/1/2rr'] } };
    const nmrium = { nmriumState: { data: { spectra: [spectrum] } } };
    const samples = [{ id: 'N1', spectra: [{ technique: 'HMQC', path: 'N1/4', nmrium }, { technique: 'NOESY', path: 'N1/4', nmrium }] }];
    expect(peaksOf(samples)).toEqual([{ type: 'HSQC', sample: 'N1', at: [3.5, 77] }]);
});

it('ends an arrow before the atom', () => {
    const { path, head } = arrowPath({ x: 0, y: 0 }, { x: 100, y: 0 }, 'HMBC');
    expect(path).toMatch(/^M4\.\d .*Q50 18 /);
    expect(head.split(' ')).toHaveLength(3);
    expect(arrowPath({ x: 0, y: 0 }, { x: 10, y: 0 }, 'COSY').head).toBeNull();
});
