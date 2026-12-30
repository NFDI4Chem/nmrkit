import { describe, expect, it } from 'vitest';
import { combine, eachOf, firstLook, groupSamples, inOrder, sampleFacts, showing, typesOf, withinBudget } from '../src/spectra.js';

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

it('puts spectra of one kind together, named as short as is clear, and shows one kind alone', () => {
    const result = (id, nucleus, ...names) => ({ names, state: { version: 1, data: { spectra: [{ id, info: { nucleus, dimension: Array.isArray(nucleus) ? 2 : 1 }, display: {} }] } } });
    const all = combine([
        result('a', '1H', '¹H', '¹H'),
        result('b', '13C', '¹³C', '¹³C'),
        result('c', '1H', '¹H', '¹H'),
        result('d', ['1H', '13C'], 'HSQC', 'HSQC ¹H-¹³C'),
        result('e', ['1H', '13C'], 'HMBC', 'HMBC ¹H-¹³C'),
        result('f', ['1H', '15N'], 'HMBC', 'HMBC ¹H-¹⁵N'),
        result('g', ['1H', '13C'], 'HMBC', 'HMBC ¹H-¹³C'),
    ]);
    expect(all.groups.map(({ name, ids }) => [name, ids.join()])).toEqual([['¹H', 'a,c'], ['¹³C', 'b'], ['HSQC', 'd'], ['HMBC ¹H-¹³C', 'e,g'], ['HMBC ¹H-¹⁵N', 'f']]);
    expect(all.state.data.spectra.filter((s) => s.display.positiveColor).map((s) => s.id)).toEqual(['g']);

    const { data, view } = showing(all.state, ['e', 'g']);
    expect(view.spectra.activeTab).toBe('1H,13C');
    expect(data.spectra.map((s) => s.id)).toEqual(['e', 'g', 'a', 'b', 'c', 'd', 'f']);
    expect(data.spectra.map((s) => s.display.isPositiveVisible)).toEqual([true, true, undefined, undefined, undefined, false, undefined]);
    expect(showing(all.state, ['a', 'c']).data.spectra.map((s) => s.display.isVisible)).toEqual([true, true, undefined, undefined, undefined, undefined, undefined]);
});

describe('groupSamples', () => {
    it('puts the largest group first and samples without a value last', () => {
        const samples = [{}, { row: { collection: 'a' } }, { row: { collection: '' } }, { row: { collection: 'b' } }, { row: { collection: 'b' } }];
        expect(groupSamples(samples, 'collection').map((g) => [g.key, g.samples.length])).toEqual([['b', 2], ['a', 1], ['', 2]]);
    });
});

it('sorts the spectra of a file that holds several kinds by what they are', () => {
    const one = (id, nucleus) => ({ id, info: { nucleus, dimension: 1 }, display: {} });
    const plain = { names: ['¹H', '¹H'], named: new Map(), state: { data: { spectra: [one('a', '1H')] } } };
    const bundle = { names: ['¹H', '¹H'], named: new Map([['b', ['¹H', '¹H']], ['c', ['¹³C', '¹³C']]]), state: { data: { spectra: [one('b', '1H'), one('c', '13C')] } } };
    expect(combine([plain, bundle]).groups).toEqual([{ name: '¹H', ids: ['a', 'b'] }, { name: '¹³C', ids: ['c'] }]);
});

it('shows a few small spectra of the first kind before the others', () => {
    const of = (name, title, size, doubtful = false) => ({ name, title, nuclei: title, doubtful, files: { entries: [{ path: 'data/a/1/pdata/1/1r', size }] } });
    const names = (spectra) => firstLook(spectra).map((s) => s.name);
    expect(names([of('c', '13C', 1), of('large', '1H', 3e6), of('doubt', '1H', 1, true), of('small', '1H', 2e6), of('huge', '1H', 9e6)])).toEqual(['small', 'large', 'doubt']);
    expect(names([of('huge', '1H', 9e9), of('c', '13C', 1)])).toEqual(['huge']);
    expect(names([of('c', '13C', 1)])).toEqual(['c']);
    expect(firstLook(Array.from({ length: 40 }, (_, i) => of(i, '1H', 1)))).toHaveLength(12);
    expect(firstLook([])).toEqual([]);
});
