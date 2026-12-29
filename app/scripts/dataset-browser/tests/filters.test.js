import { describe, expect, it } from 'vitest';
import { choices, filterGroups, groupByCompound, newestOf, newSamples, newsOf } from '../src/filters.js';

const samples = [
    { id: 'N2345678A', nuclei: '1H;13C', collection: 'lab', solvent: 'CDCl3', pulse_programs: 'zg30', described: true },
    { id: 'N2345678B', nuclei: '1H', collection: 'nmrxiv', solvent: 'DMSO', pulse_programs: 'zgpg30', described: false },
];
const answers = {
    samples: { N2345678A: { compound_name: 'menthol' }, N2345678C: { compound_name: 'fraction 7' } },
    compounds: { C1: { name: 'menthol', cas: '89-78-1' }, C2: { name: 'anisole', cas: '100-66-3' } },
};
const none = { text: '', collection: '', several: '', nuclei: '', solvent: '', described: '' };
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

    it('finds the compounds that anybody voted down, and those without a vote', () => {
        const votes = { C1: { ada: { vote: 'up' }, bob: { vote: 'down' } }, C2: { ada: { vote: 'up' } }, C3: {} };
        const voted = (vote) => filterGroups(groups, { ...none, vote }, null, null, { votes, status: {} }).map((g) => g.id);
        expect(voted('down')).toEqual(['C1']);
        expect(voted('up')).toEqual(['C2', 'C1']);
        expect(voted('none')).toEqual(['C3']);
        expect(voted('')).toHaveLength(4);
    });

    it('finds compounds by verdict and by who assigned their peaks', () => {
        const status = { C1: { check: 'does not fit', assigned: 'automatic' }, C2: { check: 'fits', assigned: 'authors' } };
        const review = (filter) => filterGroups(groups, { ...none, ...filter }, null, null, { votes: {}, status }).map((g) => g.id);
        expect(review({ check: 'does not fit' })).toEqual(['C1']);
        expect(review({ assigned: 'authors' })).toEqual(['C2']);
        expect(review({ assigned: 'none' })).toEqual(['C3']);
        expect(review({ assigned: 'automatic', check: 'fits' })).toEqual([]);
        expect(review({ assigned: 'automatic', collection: 'lab' })).toEqual(['C1']);
    });

    it('lists each with its samples, and samples without a known compound last', () => {
        expect(found({})).toEqual([
            ['C2', 'N2345678A', 'N2345678B'],
            ['C1', 'N2345678A'],
            ['C3', 'N2345678D'],
            ['N2345678C', 'N2345678C'],
        ]);
        expect(groups.find((g) => g.id === 'C3').samples[0].missing).toBe(true);
    });

    it('finds compounds by any of their samples, and keeps all samples', () => {
        expect(found({ solvent: 'DMSO' })).toEqual([['C2', 'N2345678A', 'N2345678B']]);
        expect(found({ solvent: 'DMSO', described: 'yes' })).toEqual([]);
        expect(found({ text: 'dmso zgpg' })).toEqual([['C2', 'N2345678A', 'N2345678B']]);
        expect(found({ text: 'n2345678c' })).toEqual([['N2345678C', 'N2345678C']]);
        expect(found({ several: 'samples' })).toEqual([['C2', 'N2345678A', 'N2345678B']]);
        expect(found({ several: 'collections', nuclei: '13C' })).toEqual([['C2', 'N2345678A', 'N2345678B']]);
        expect(found({ text: 'c3' })).toEqual([['C3', 'N2345678D']]);
    });

    it('finds a name only while names are shown, and not the other compound of a mixture', () => {
        expect(found({ text: 'menthol' })).toEqual([]);
        expect(found({ text: 'menthol' }, answers)).toEqual([['C1', 'N2345678A']]);
        expect(found({ text: 'fraction' }, answers)).toEqual([['N2345678C', 'N2345678C']]);
    });

    it('keeps the order of a structure search', () => {
        const order = (ids) => filterGroups(groups, none, null, new Map(ids.map((id, index) => [id, index]))).map((g) => g.id);
        expect(order(['C1', 'C2'])).toEqual(['C1', 'C2']);
        expect(order([])).toEqual([]);
    });
});

it('keeps a sample that no table mentions', () => {
    expect(groupByCompound([], samples).map((g) => [g.id, g.unknown])).toEqual([['N2345678A', true], ['N2345678B', true]]);
});

describe('what is new', () => {
    const day = (ago) => new Date(Date.now() - ago * 24 * 3600 * 1000).toISOString().slice(0, 10);
    const groups = groupByCompound(
        [
            { compound: 'C1', sample: 'N1', identified: day(3) },
            { compound: 'C1', sample: 'N2' },
            { compound: 'C2', sample: 'N2' }, // a mixture
            { compound: 'C3', sample: 'N3' },
        ],
        [{ id: 'N1' }, { id: 'N2', added: day(30) }, { id: 'N3', added: day(31) }],
    );

    it('stays new for 30 days', () => {
        expect([newsOf({ added: day(30) }), newsOf({ added: day(31) }), newsOf({}), newsOf({ added: day(40), identified: day(1) })]).toEqual(['added', null, null, 'identified']);
    });

    it('counts each sample once', () => {
        expect(newSamples(groups)).toEqual({ added: new Set(['N2']), identified: new Set(['N1']) });
    });

    it('marks and filters compounds', () => {
        expect(groups.map((g) => newestOf(g)?.id)).toEqual(['N2', 'N2', undefined]);
        const ids = (news) => filterGroups(groups, { ...none, news }, null).map((g) => g.id);
        expect([ids('added'), ids('identified')]).toEqual([['C1', 'C2'], ['C1']]);
    });
});
