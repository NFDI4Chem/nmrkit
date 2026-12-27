import { expect, it, vi } from 'vitest';
import { Filters2DManager } from 'nmr-processing';
import { peaksOf } from '../src/correlations.js';
import { isMisplaced, placeSecondAxis } from '../src/processing.js';

vi.mock('nmr-processing', async (original) => ({ ...(await original()), Filters2DManager: { reapplyFilters: vi.fn() } }));

const raw = (acquisitionScheme, value) => ({ info: { dimension: 2, acquisitionScheme, nucleus: ['1H', '1H'] }, filters: [{ name: 'fftDimension1' }, { name: 'fftDimension2', value }] });

it('names the scheme of a raw 2D spectrum so that its second axis is right', () => {
    const spectra = [
        raw('States-TPPI', { mode: 'x' }),
        raw('TPPI'),
        raw('States-TPPI', { acquisitionScheme: 'states-tppi' }), // from a rebuilt bag
        raw('Echo-antiecho'),
        { info: { acquisitionScheme: 'States-TPPI' }, filters: [] }, // processed on the spectrometer
    ];
    expect(spectra.map(isMisplaced)).toEqual([true, true, false, false, false]);
    placeSecondAxis({ data: { spectra } });
    expect(Filters2DManager.reapplyFilters).toHaveBeenCalledTimes(2);
    expect(spectra[0].filters[1].value).toEqual({ mode: 'x', acquisitionScheme: 'states-tppi' });
    expect(spectra[1].filters[1].value).toEqual({ acquisitionScheme: 'tppi' });
    expect(spectra.some(isMisplaced)).toBe(false);
    placeSecondAxis(null);
});

it('takes no correlations from peaks that were stored in the wrong place', () => {
    const zones = { values: [{ signals: [{ x: { delta: 1 }, y: { delta: 2 } }] }] };
    const sample = (spectrum) => ({ id: 'N1', spectra: [{ technique: 'COSY', path: 'a/1', nmrium: { nmriumState: { data: { spectra: [{ ...spectrum, zones, selector: { files: ['a/1/ser'] } }] } } } }] });
    expect(peaksOf([sample(raw('States-TPPI'))])).toEqual([]);
    expect(peaksOf([sample(raw('States-TPPI', { acquisitionScheme: 'states-tppi' }))])).toEqual([{ type: 'COSY', sample: 'N1', at: [1, 2] }]);
});
