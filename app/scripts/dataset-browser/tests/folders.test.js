import { describe, expect, it } from 'vitest';
import { filesIn, foldersOf } from '../src/folders.js';
import { asksForPeaks, assignedOf } from '../src/uploads.js';

const experiment = (name, nuclei = ['1H'], more = {}) => ({ name, nuclei, dimension: nuclei.length, pulse: '', kind: '', solvent: 'CDCl3', title: '', ...more });
const folder = (name, experiments, more = {}) => ({ id: name, name, experiments, extras: [], obstacle: '', submission: null, ...more });

describe('foldersOf', () => {
    const samples = [folder('S10', [experiment('1'), experiment('2', ['13C'])]), folder('S2', [experiment('7', ['1H'], { title: 'Crude, tube 3' })], { obstacle: 'Structure missing' }), folder('S1', [], { extras: [{ name: 'report.pdf' }] })];
    const names = (...given) => foldersOf(samples, ...given).map(({ sample, shown }) => [sample.name, shown.map((e) => e.name)]);

    it('sorts numbers as people do', () => {
        expect(names('', 'upload').map(([name]) => name)).toEqual(['S10', 'S2', 'S1']);
        expect(names('', 'name').map(([name]) => name)).toEqual(['S1', 'S2', 'S10']);
        expect(names('', 'state').map(([name]) => name)).toEqual(['S2', 'S1', 'S10']);
    });
    it('finds folders, experiments and other files', () => {
        expect(names('s10', 'upload')).toEqual([['S10', ['1', '2']]]);
        expect(names('13c', 'upload')).toEqual([['S10', ['2']]]);
        expect(names('tube 3', 'upload')).toEqual([['S2', ['7']]]);
        expect(names('report', 'upload')).toEqual([['S1', []]]);
    });
});

it('lists the files of one experiment', () => {
    const files = ['1/pdata/1/1r', '1/acqus', '10/fid', 'x.jdx'].map((path) => ({ path, size: 1 }));
    expect(filesIn(files, '1').map((f) => f.short)).toEqual(['acqus', 'pdata/1/1r']);
    expect(filesIn(files, 'x.jdx').map((f) => f.short)).toEqual(['x.jdx']);
});

it('asks for assignments only when a checked sample has none', () => {
    expect(asksForPeaks({ verdict: 'fits', assigned: { '13C': [0, 7] } })).toBe(true);
    expect(asksForPeaks({ verdict: '', assigned: { '13C': [0, 7] } })).toBe(false);
    expect(asksForPeaks({ verdict: 'fits', assigned: { '13C': [0, 7], '1H': [2, 5] } })).toBe(false);
    expect(asksForPeaks({ verdict: 'fits', assigned: {} })).toBe(false);
    expect(assignedOf({ assigned: { '13C': [5, 7] } })).toBe('Assigned: ¹³C 5 of 7 carbon atoms');
});
