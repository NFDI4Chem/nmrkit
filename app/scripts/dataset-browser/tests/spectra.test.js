import { expect, it } from 'vitest';
import { combine, eachOf, inOrder, sampleFacts, typesOf, withinBudget } from '../src/spectra.js';

const spectrum = (nuclei, size = 1) => ({ nuclei, files: { entries: [{ path: 'data/a/1/fid', size }] } });

it('starts with 1H, and 2D comes last', () => {
    const order = inOrder(['1H-13C', '19F', '13C', '1H'].map((n) => spectrum(n))).map((s) => s.nuclei);
    expect(order).toEqual(['1H', '13C', '19F', '1H-13C']);
});

it('leaves large spectra for later, but opens at least one', () => {
    const [now, later] = withinBudget([spectrum('1H', 50), spectrum('1H-13C', 80), spectrum('13C', 40)], 100);
    expect(now.map((s) => s.nuclei)).toEqual(['1H', '13C']);
    expect(later.map((s) => s.nuclei)).toEqual(['1H-13C']);
    expect(withinBudget([spectrum('1H', 500)], 100)[0]).toHaveLength(1);
});

it('works through every item once', async () => {
    const seen = [];
    await eachOf([...Array(12).keys()], async (item) => seen.push(item));
    expect(seen.sort((a, b) => a - b)).toEqual([...Array(12).keys()]);
});

it('brings spectra together, with another colour for each of one nucleus', () => {
    const result = (id, nucleus) => ({ state: { version: 1, data: { spectra: [{ id, info: { nucleus, dimension: 1 }, display: {} }] } } });
    const { spectra } = combine([result('a', '1H'), result('b', '1H'), result('c', '13C')]).state.data;
    expect(spectra.map((s) => s.id)).toEqual(['a', 'b', 'c']);
    expect(spectra[0].display.color).not.toBe(spectra[1].display.color);
    expect(spectra[0].display.color).toBe(spectra[2].display.color);
    expect(combine([result('a', '1H')]).state.view.spectra.activeTab).toBe('1H');
    expect(combine([])).toBeNull();
});

it('sorts the spectra into types and samples', () => {
    const of = (sample, nuclei, technique = '') => ({ sample, nuclei, technique, title: [nuclei, technique].filter(Boolean).join(' ') });
    const types = typesOf([of('N1', '1H-13C', 'HSQC'), of('N1', '1H'), of('N2', '1H'), of('N1', '1H')]);
    expect(types.map((t) => [t.name, t.nuclei, t.spectra.length])).toEqual([['¹H', '', 3], ['HSQC', '¹H-¹³C', 1]]);
    expect(types[0].bySample.get('N1')).toHaveLength(2);
    expect(types[1].bySample.get('N2')).toBeUndefined();
});

it('says how a sample was measured', () => {
    expect(sampleFacts({ collection: 'nmrxiv', solvent: 'CDCl3;D2O', proton_mhz: '600' })).toBe('nmrXiv, CDCl3 and D2O, 600 MHz');
    expect(sampleFacts({ collection: '', solvent: '' })).toBe('');
});
