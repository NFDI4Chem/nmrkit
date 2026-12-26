import { expect, it } from 'vitest';
import { choices, filterSamples } from '../src/filters.js';

const samples = [
    { id: 'N2345678A', nuclei: '1H;13C', solvent: 'CDCl3', pulse_programs: 'zg30', described: true },
    { id: 'N2345678B', nuclei: '1H', solvent: 'DMSO', pulse_programs: 'zgpg30', described: false },
];
const compounds = { N2345678A: { compound_name: 'menthol', cas: '89-78-1', formula: 'C10H20O' } };
const none = { text: '', nuclei: '', solvent: '', described: '' };
const ids = (filter, shown) => filterSamples(samples, { ...none, ...filter }, shown).map((s) => s.id);

it('filters samples', () => {
    expect(ids({})).toHaveLength(2);
    expect(ids({ text: 'dmso zgpg' })).toEqual(['N2345678B']);
    expect(ids({ nuclei: '13C' })).toEqual(['N2345678A']);
    expect(ids({ solvent: 'DMSO', described: 'yes' })).toEqual([]);
    expect(ids({ described: 'no' })).toEqual(['N2345678B']);
});

it('searches compound names only while they are shown', () => {
    expect(ids({ text: 'menthol' }, compounds)).toEqual(['N2345678A']);
    expect(ids({ text: 'menthol' }, null)).toEqual([]);
});

it('counts samples per value', () => {
    expect(choices(samples, 'nuclei')).toEqual([{ value: '1H', count: 2 }, { value: '13C', count: 1 }]);
});
