import { describe, expect, it } from 'vitest';
import { choices, filterGroups, filterSamples, groupByCompound } from '../src/filters.js';

const samples = [
    { id: 'N2345678A', nuclei: '1H;13C', collection: 'lab', solvent: 'CDCl3', pulse_programs: 'zg30', described: true },
    { id: 'N2345678B', nuclei: '1H', collection: 'nmrxiv', solvent: 'DMSO', pulse_programs: 'zgpg30', described: false },
];
const answers = {
    samples: { N2345678A: { compound_name: 'menthol' }, N2345678C: { compound_name: 'fraction 7' } },
    compounds: { C1: { name: 'menthol', cas: '89-78-1' }, C2: { name: 'anisole', cas: '100-66-3' } },
};
const none = { text: '', collection: '', several: '', nuclei: '', solvent: '', described: '' };
const ids = (filter, shown) => filterSamples(samples, { ...none, ...filter }, shown).map((s) => s.id);

it('filters samples', () => {
    expect(ids({})).toHaveLength(2);
    expect(ids({ text: 'dmso zgpg' })).toEqual(['N2345678B']);
    expect(ids({ collection: 'nmrxiv' })).toEqual(['N2345678B']);
    expect(ids({ nuclei: '13C' })).toEqual(['N2345678A']);
    expect(ids({ solvent: 'DMSO', described: 'yes' })).toEqual([]);
    expect(ids({ described: 'no' })).toEqual(['N2345678B']);
});

it('searches compound names only while they are shown', () => {
    expect(ids({ text: 'menthol' }, answers)).toEqual(['N2345678A']);
    expect(ids({ text: 'menthol' }, null)).toEqual([]);
});

it('counts samples per value', () => {
    expect(choices(samples, 'nuclei')).toEqual([{ value: '1H', count: 2 }, { value: '13C', count: 1 }]);
});

describe('compounds', () => {
    const link = (compound, sample, collection) => ({ compound, sample, collection });
    const groups = groupByCompound(
        [
            link('', 'N2345678C', 'lab'),
            link('C1', 'N2345678A', 'lab'),
            link('C2', 'N2345678A', 'lab'), // a mixture
            link('C2', 'N2345678B', 'nmrxiv'),
            link('C3', 'N2345678D', 'lab'),
        ],
        samples,
    );
    const found = (filter, shown = null) => filterGroups(groups, { ...none, ...filter }, shown).map((g) => [g.id, ...g.samples.map((s) => s.id)]);

    it('lists each with its samples, unknown ones last', () => {
        expect(found({})).toEqual([
            ['C2', 'N2345678A', 'N2345678B'],
            ['C1', 'N2345678A'],
            ['C3', 'N2345678D'],
            ['', 'N2345678C'],
        ]);
        expect(groups.find((g) => g.id === 'C3').samples[0].missing).toBe(true);
    });

    it('keeps only the samples that match', () => {
        expect(found({ solvent: 'DMSO' })).toEqual([['C2', 'N2345678B']]);
        expect(found({ several: 'samples' })).toEqual([['C2', 'N2345678A', 'N2345678B']]);
        expect(found({ several: 'collections', solvent: 'DMSO' })).toEqual([['C2', 'N2345678B']]);
        expect(found({ text: 'c3' })).toEqual([['C3', 'N2345678D']]);
    });

    it('finds a name only while names are shown, and not the other compound of a mixture', () => {
        expect(found({ text: 'menthol' })).toEqual([]);
        expect(found({ text: 'menthol' }, answers)).toEqual([['C1', 'N2345678A']]);
        expect(found({ text: 'fraction' }, answers)).toEqual([['', 'N2345678C']]);
    });

    it('keeps the order of a structure search', () => {
        const order = (ids) => filterGroups(groups, none, null, new Map(ids.map((id, index) => [id, index]))).map((g) => g.id);
        expect(order(['C1', 'C2'])).toEqual(['C1', 'C2']);
        expect(order([])).toEqual([]);
        expect(filterSamples(samples, none, null, new Set(['N2345678B'])).map((s) => s.id)).toEqual(['N2345678B']);
    });
});
