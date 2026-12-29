import { describe, expect, it } from 'vitest';
import { groupByCompound } from '../src/filters.js';
import { commonest, draw, examples, figures } from '../src/overview.js';

const samples = [
    { id: 'N1', nuclei: '1H;13C;1H-13C', experiments: '3', collection: 'a', solvent: 'CDCl3' },
    { id: 'N2', nuclei: '1H', experiments: '1', collection: 'b', solvent: 'CDCl3' },
    { id: 'N3', nuclei: '1H;13C', experiments: '', collection: 'b', solvent: 'D2O' },
];
const groups = groupByCompound([{ compound: 'C1', sample: 'N1' }, { compound: 'C2', sample: 'N2' }, { compound: 'C3', sample: 'N9' }], samples);
const status = { C1: { check: 'fits' }, C2: { check: 'look at it' } };

describe('start page', () => {
    it('counts what the dataset holds', () => {
        expect(figures(groups, samples, status)).toEqual({ compounds: 3, fitting: 1, samples: 3, unknown: 1, spectra: 4, collections: 2, twoD: 1 });
    });

    it('names the commonest values and how many there are', () => {
        expect(commonest(samples, 'nuclei', 2)).toEqual({ rows: [{ value: '1H', count: 3 }, { value: '13C', count: 2 }], of: 3 });
    });

    it('offers compounds that fit and have 2D spectra, or any with spectra', () => {
        expect(examples(groups, status).map((g) => g.id)).toEqual(['C1']);
        expect(examples(groups, {}).map((g) => g.id)).toEqual(['C1', 'C2']);
    });

    it('draws each compound once', () => {
        expect(draw([1, 2, 3], 8).sort()).toEqual([1, 2, 3]);
        expect(draw([1, 2, 3, 4], 2)).toHaveLength(2);
        expect(draw([], 8)).toEqual([]);
    });
});
