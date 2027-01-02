import { describe, expect, it } from 'vitest';
import { entriesAt, isText, placeIn, searchIn, sorted, treeOf } from '../src/folders.js';
import { asksForPeaks, assignedOf } from '../src/uploads.js';

const experiment = (name, nuclei = ['1H'], more = {}) => ({ name, nuclei, dimension: nuclei.length, pulse: '', kind: '', solvent: 'CDCl3', title: '', form: 'bruker', bytes: 10, ...more });
const folder = (name, experiments, more = {}) => ({ id: name, name, experiments, extras: [], obstacle: '', submission: null, ...more });

const samples = [
    folder('S10', [experiment('1'), experiment('2', ['13C']), experiment('x.jdx', ['1H'], { form: 'jcamp' })]),
    folder('S2', [experiment('7', ['1H'], { title: 'Crude, tube 3' })], { obstacle: 'Structure missing' }),
    folder('S1', [], { extras: [{ name: 'report.pdf', bytes: 5 }] }),
];
const files = { S10: ['1/pdata/1/1r', '1/pdata/1/title', '1/acqus', '10/fid', 'x.jdx'].map((path) => ({ path, size: 1 })) };
const names = (entries) => entries.map((e) => e.name);

describe('the file browser', () => {
    it('lists samples, experiments, folders and files', () => {
        expect(entriesAt(samples, files, []).map((e) => [e.name, e.bytes, e.folder])).toEqual([['S10', 30, true], ['S2', 10, true], ['S1', 5, true]]);
        expect(entriesAt(samples, files, ['S10']).map((e) => [e.name, e.type, e.folder])).toEqual([['1', 'experiment', true], ['2', 'experiment', true], ['x.jdx', 'experiment', false]]);
        expect(entriesAt(samples, files, ['S1']).map((e) => [e.name, e.type, e.kind])).toEqual([['report.pdf', 'extra', 'PDF file']]);
        expect(entriesAt(samples, files, ['S10', '1']).map((e) => [e.name, e.folder, e.bytes])).toEqual([['pdata', true, 2], ['acqus', false, 1]]);
        expect(entriesAt(samples, files, ['S10', '1', 'pdata', '1']).map((e) => [e.file, isText(e)])).toEqual([['1/pdata/1/1r', false], ['1/pdata/1/title', true]]);
        expect(entriesAt(samples, files, ['S2', '7'])).toBeNull(); // not loaded yet
    });
    it('sorts folders first, and numbers as people do', () => {
        const all = entriesAt(samples, files, []);
        expect(names(sorted(all, null))).toEqual(['S10', 'S2', 'S1']);
        expect(names(sorted(all, 'name'))).toEqual(['S1', 'S2', 'S10']);
        expect(names(sorted(all, 'size', true))).toEqual(['S10', 'S2', 'S1']);
        expect(names(sorted(all, 'state'))).toEqual(['S2', 'S1', 'S10']);
        expect(names(sorted(entriesAt(samples, files, ['S10']), 'name', true))).toEqual(['2', '1', 'x.jdx']);
    });
    it('finds samples, experiments and other files', () => {
        expect(searchIn(samples, 's10').map((e) => e.key)).toEqual(['S10']);
        expect(searchIn(samples, '13c').map((e) => e.key)).toEqual(['S10/2']);
        expect(searchIn(samples, ' Tube 3').map((e) => e.key)).toEqual(['S2/7']);
        expect(searchIn(samples, 'report').map((e) => e.name)).toEqual(['report.pdf']);
    });
    it('shows the open folders as a tree', () => {
        const rows = (...open) => treeOf(samples, files, new Set(open)).map((row) => [row.key, row.depth]);
        expect(rows()).toEqual([['S10', 0], ['S2', 0], ['S1', 0]]);
        expect(rows('S10', 'S10/1', 'S10/1/pdata').slice(0, 5)).toEqual([['S10', 0], ['S10/1', 1], ['S10/1/pdata', 2], ['S10/1/pdata/1', 3], ['S10/2', 1]]);
    });
    it('goes to the nearest folder when one is gone', () => {
        expect(placeIn(samples, ['S10', '1', 'pdata'])).toEqual(['S10', '1', 'pdata']);
        expect(placeIn(samples, ['S10', 'gone', 'pdata'])).toEqual(['S10']);
        expect(placeIn(samples, ['S3', '1'])).toEqual([]);
    });
});

it('asks for assignments only when a checked sample has none', () => {
    expect(asksForPeaks({ verdict: 'fits', assigned: { '13C': [0, 7] } })).toBe(true);
    expect(asksForPeaks({ verdict: '', assigned: { '13C': [0, 7] } })).toBe(false);
    expect(asksForPeaks({ verdict: 'fits', assigned: { '13C': [0, 7], '1H': [2, 5] } })).toBe(false);
    expect(asksForPeaks({ verdict: 'fits', assigned: {} })).toBe(false);
    expect(assignedOf({ assigned: { '13C': [5, 7] } })).toBe('Assigned: ¹³C 5 of 7 carbon atoms');
});
