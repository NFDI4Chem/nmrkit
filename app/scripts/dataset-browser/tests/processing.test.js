import { expect, it, vi } from 'vitest';
import { Filters1DManager, Filters2DManager } from 'nmr-processing';
import { peaksOf } from '../src/correlations.js';
import { isMisplaced, keepNoise, placeSecondAxis, processAsStored } from '../src/processing.js';

vi.mock('nmr-processing', async (original) => ({ ...(await original()), Filters1DManager: { reapplyFilters: vi.fn() }, Filters2DManager: { reapplyFilters: vi.fn() } }));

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

const jeol = (pulseSequence, sampling) => ({ ...raw('', {}), info: { dimension: 2, pulseSequence, reverse: [true, true], nucleus: ['1H', '1H'] }, originalInfo: { reverse: [true, true] }, meta: { y_points: 256, sampling } });

it('processes raw JEOL 2D spectra the way they were measured', () => {
    const spectra = ['cosy_pfg.jxp', 'hmbc.jxp', 'hsqc_dec_en.jxp', 'ghmbcad.jxp', 'noesy.jxp', 'hsqc_edit_dec_ph'].map((name) => jeol(name));
    expect(spectra.map(isMisplaced)).toEqual([true, true, true, true, false, false]);
    expect(placeSecondAxis({ data: { spectra } })).toEqual([]);
    expect(spectra.map(({ originalInfo }) => originalInfo.acquisitionScheme)).toEqual(['notPhaseSensitive', 'notPhaseSensitive', 'Echo-antiecho', 'Echo-antiecho', undefined, undefined]);
    expect(spectra[2].info.reverse).toEqual([true, false]);
    expect(spectra.some(isMisplaced)).toBe(false);
});

it('says when points along the second axis are missing', () => {
    const spectrum = jeol('hsqcad_auto.jxp', 'NonUniform');
    expect(placeSecondAxis({ data: { spectra: [spectrum] } })).toHaveLength(1);
    expect(isMisplaced(spectrum)).toBe(true);
});

it('keeps the noise of processed 2D spectra where NMRium looks for it', () => {
    const noise = { positive: 1e-6, negative: 1e-6 };
    const spectra = [[], [{ name: 'fftDimension2' }]].map((filters) => ({ info: { dimension: 2, noise }, originalInfo: {}, filters }));
    keepNoise({ data: { spectra } });
    expect(spectra.map(({ originalInfo }) => originalInfo.noise)).toEqual([noise, undefined]);
    keepNoise(null);
});

it('applies the stored shift to a spectrum that was processed on the spectrometer', () => {
    const filters = [{ name: 'shiftX', value: { shift: 1.84 }, enabled: true }];
    const ranges = { values: [{ from: 48, to: 50 }] };
    const spectrum = { info: { dimension: 1 }, filters: [], ranges };
    const nmrium = (own) => ({ nmriumState: { data: { spectra: [{ filters: own, selector: { files: ['a/2_13c/pdata/1/1r'] } }] } } });
    processAsStored({ data: { spectra: [spectrum] } }, nmrium([]), 'a/2_13c');
    expect(Filters1DManager.reapplyFilters).not.toHaveBeenCalled();
    processAsStored({ data: { spectra: [spectrum] } }, nmrium(filters), 'a/2_13c');
    expect(Filters1DManager.reapplyFilters).toHaveBeenCalledTimes(1);
    expect(spectrum.filters).toEqual(filters);
    expect(spectrum.ranges).toBe(ranges);
});
