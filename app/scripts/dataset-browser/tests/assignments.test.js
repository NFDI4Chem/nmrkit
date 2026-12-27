import { expect, it } from 'vitest';
import { describe as describeSignals, scaleOf, signalsAt, viewOf } from '../src/assignments.js';
import { atomPlaces, closeUp, structureSvg } from '../src/structure.js';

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
    const owners = new Map([['a', 'N1'], ['b', 'N2'], ['c', 'N3']]);
    expect(viewOf(state, owners)).toEqual({ nuclei: ['1H', '13C'], samples: new Set(['N1']) });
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
