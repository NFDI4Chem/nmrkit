import { expect, it } from 'vitest';
import { describe as describeSignals, peakRows, scaleOf, signalsAt, viewOf } from '../src/assignments.js';
import { missOf } from '../src/origins.js';
import { atomPlaces, closeUp, numbered, structureSvg } from '../src/structure.js';

const signal = (more) => ({ sample: 'N1', nucleus: '13C', atoms: [0], shift: 55.23, origin: 'quick check', status: 'good', ...more });

it('finds the signals of an atom, the first one included', () => {
    const signals = [signal(), signal({ atoms: [2, 4] })];
    expect(signalsAt(signals, 0)).toEqual([signals[0]]);
    expect(signalsAt(signals, 4)).toEqual([signals[1]]);
    expect(signalsAt(signals, null)).toEqual([]);
});

it('knows which axes and samples are on the screen', () => {
    const spectrum = (id, nucleus, isVisible = true) => ({ id, info: { nucleus }, display: { isVisible } });
    const state = {
        view: { spectra: { activeTab: '1H,13C' } },
        data: { spectra: [spectrum('a', ['1H', '13C']), spectrum('b', '1H'), spectrum('c', ['1H', '13C'], false)] },
    };
    const owners = new Map([['a', { sample: 'N1', solvent: 'CDCl3' }], ['b', { sample: 'N2' }], ['c', { sample: 'N3' }]]);
    expect(viewOf(state, owners)).toEqual({ nuclei: ['1H', '13C'], spectra: [{ sample: 'N1', solvent: 'CDCl3' }], samples: new Set(['N1']) });
});

it('reads the scale off the ticks', () => {
    const scale = scaleOf([[10, 100], [0, 300], [5, 200]]);
    expect(scale(7.5)).toBe(150);
    expect(scaleOf([[1, 1]])).toBeNull();
});

it('says where a shift comes from and what is missing', () => {
    const lines = describeSignals([
        signal(),
        signal({ sample: 'N2', shift: 60, status: 'far' }),
        signal({ origin: 'author', shift: 55 }),
        signal({ nucleus: '1H', shift: null, status: 'under solvent' }),
    ]);
    expect(lines.map((l) => [l.key, l.text])).toEqual([
        ['13C quick check', '55.2 ppm (N1), 60.0 ppm (N2, uncertain)'],
        ['13C author', '55.0 ppm (N1)'],
        ['1H quick check', 'may lie under the solvent'],
    ]);
});

it('knows where the atoms of a drawing lie', () => {
    const places = atomPlaces(structureSvg('COC', 200, 100));
    expect(places.map((p) => p.n)).toEqual([0, 1, 2]);
    expect(places.every((p) => p.x > 0 && p.x < 200 && p.y > 0 && p.y < 100)).toBe(true);
});

it('enlarges a small drawing, but not without end', () => {
    expect(closeUp([{ x: 150, y: 100 }], 300, 200)).toBe('75 50 150 100');
    expect(closeUp([{ x: 10, y: 100 }, { x: 290, y: 100 }], 300, 200)).toBe('0 0 300 200');
    expect(closeUp([], 300, 200)).toBe('0 0 300 200');
});

it('draws a double bond without E or Z like any other', () => {
    const molfile = (stereo) =>
        ['', '', '', '  2  1  0  0  0  0  0  0  0  0999 V2000', ...[0, 1.5].map((x) => `${x.toFixed(4).padStart(10)}    0.0000    0.0000 C   0  0`), `  1  2  2  ${stereo}`, 'M  END'].join('\n');
    const draw = (stereo) => structureSvg(molfile(stereo), 200, 100).replace(/mol\d+/g, 'mol');
    expect(draw(3)).toBe(draw(0));
    expect(draw(0)).toContain(':Atom:1');
});

it('makes one row for each signal, with the middle of all samples', () => {
    const rows = peakRows([
        signal({ predicted: 60, off: 4.8, shift: 55.2 }),
        signal({ sample: 'N2', predicted: 60, off: 4, shift: 56 }),
        signal({ origin: 'author', shift: 55 }),
        signal({ atoms: [3], predicted: 120, off: null, shift: null, status: 'not found' }),
        signal({ nucleus: '1H', atoms: [0], predicted: 3.8, off: 0.1, shift: 3.9 }),
    ]);
    expect(rows.map((r) => [r.key, r.check.shift, r.check.count, r.author.shift, r.off])).toEqual([
        ['13C 3', null, 0, null, null],
        ['13C 0', 55.6, 2, 55, 4.4],
        ['1H 0', 3.9, 1, null, 0.1],
    ]);
    expect([missOf(null), missOf(2.9), missOf(3)?.from, missOf(41)?.from]).toEqual([undefined, undefined, 3, 10]);
});

it('puts the number of an atom away from its bonds', () => {
    const { atoms } = numbered('CCO', 300, 200);
    expect(atoms).toHaveLength(3);
    for (const { x, y, labelX, labelY } of atoms) {
        expect(atoms.every((other) => Math.hypot(other.x - labelX, other.y - labelY) > 8.9)).toBe(true);
        expect(Math.hypot(x - labelX, y - labelY)).toBeLessThan(13);
    }
});

it('keeps the wedges of a molfile from RDKit', () => {
    const molfile = `
     RDKit          2D

  7  6  0  0  0  0  0  0  0  0999 V2000
    1.5086    1.6381    0.0000 C   0  0
    1.1803    0.1745    0.0000 C   0  0
    2.2837   -0.8417    0.0000 O   0  0
   -0.2514   -0.2730    0.0000 C   0  0
   -0.5797   -1.7367    0.0000 C   0  0
   -1.3548    0.7431    0.0000 C   0  0
   -2.7865    0.2956    0.0000 O   0  0
  1  2  1  0
  2  3  1  0
  2  4  1  0
  4  5  1  1
  4  6  1  0
  6  7  1  0
M  END
`;
    expect(structureSvg(molfile, 200, 200)).toContain('<polygon');
});
