import { expect, it } from 'vitest';
import { combine, eachOf, inOrder, licencesOf, withinBudget } from '../src/spectra.js';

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

it('says which samples each licence covers', () => {
    const cc0 = { licenseName: 'CC0', license: 'https://creativecommons.org/publicdomain/zero/1.0/' };
    const samples = [{ id: 'N1', metadata: cc0 }, { id: 'N2', metadata: null }, { id: 'N3', metadata: cc0 }];
    expect(licencesOf(samples).map((l) => [l.name, l.samples])).toEqual([['CC0', ['N1', 'N3']], ['Not recorded', ['N2']]]);
});
