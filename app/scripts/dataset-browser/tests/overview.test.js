import { describe, expect, it } from 'vitest';
import { groupByCompound } from '../src/filters.js';
import { commonest, figures } from '../src/overview.js';

const samples = [
    { id: 'N1', nuclei: '1H;13C;1H-13C', experiments: '3', collection: 'a', solvent: 'CDCl3' },
    { id: 'N2', nuclei: '1H', experiments: '1', collection: 'b', solvent: 'CDCl3' },
    { id: 'N3', nuclei: '1H;13C', experiments: '', collection: 'b', solvent: 'D2O' },
];
const groups = groupByCompound([{ compound: 'C1', sample: 'N1' }, { compound: 'C2', sample: 'N2' }, { compound: 'C3', sample: 'N9' }], samples);
const status = { C1: { check: 'fits' }, C2: { check: 'look at it' } };

describe('start page', () => {
    it('counts what the dataset holds', () => {
        expect(figures(groups, samples, status)).toEqual({ compounds: 3, checks: { fits: 1, 'cannot tell': 0, 'look at it': 1, 'does not fit': 0, 'not checked': 1 }, samples: 3, unknown: 1, spectra: 4, collections: 2, twoD: 1 });
    });

    it('names the commonest values and how many there are', () => {
        expect(commonest(samples, 'nuclei', 2)).toEqual({ rows: [{ value: '1H', count: 3 }, { value: '13C', count: 2 }], of: 3 });
    });
});
