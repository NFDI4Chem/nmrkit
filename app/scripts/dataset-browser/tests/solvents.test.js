import { expect, it } from 'vitest';
import { bySolvent, inSolvent, NOT_RECORDED, solventBands, solventOf, solventsOf } from '../src/solvents.js';

it('gives one name to each solvent', () => {
    expect(['DMSO', 'DMSO-d6', '(CD3)2SO', 'MeOD', 'CD3OD_SPE', 'Acetone', 'Pyr', 'H2O+D2O_salt', 'D2O', 'CH3OH+D2O'].map(solventOf)).toEqual([
        'DMSO-d6', 'DMSO-d6', 'DMSO-d6', 'CD3OD', 'CD3OD', 'Acetone-d6', 'Pyridine-d5', 'H2O + D2O', 'D2O', 'CH3OH + D2O',
    ]);
    expect(['', undefined, 'None', 'EtOD', 'Dioxane'].map(solventOf)).toEqual([NOT_RECORDED, NOT_RECORDED, NOT_RECORDED, 'EtOD', 'Dioxane']);
});

it('counts spectra and keeps those in the chosen solvent, one without a solvent included', () => {
    const samples = [
        { id: 'N1', spectra: [{ solvent: 'CDCl3' }, { solvent: 'CDCl3' }, { solvent: 'D2O' }] },
        { id: 'N2', spectra: [{ solvent: 'CDCl3' }] },
        { id: 'N3', spectra: [{ solvent: NOT_RECORDED }] },
    ];
    expect(solventsOf(samples)).toEqual([{ name: 'CDCl3', spectra: 3 }, { name: 'D2O', spectra: 1 }, { name: NOT_RECORDED, spectra: 1 }]);
    expect(inSolvent(samples, 'D2O')).toEqual([{ id: 'N1', spectra: [{ solvent: 'D2O' }] }]);
    expect(inSolvent(samples, NOT_RECORDED).map((s) => s.id)).toEqual(['N3']);
    expect(inSolvent(samples, null)).toBe(samples);
});

it('moves the solvent along with a scale that is off', () => {
    const spectra = [{ sample: 'N1', solvent: 'CDCl3' }, { sample: 'N2', solvent: 'CDCl3' }, { sample: 'N3', solvent: 'EtOD' }];
    const bands = solventBands(spectra, ['1H', '13C'], (sample, nucleus) => (sample === 'N2' && nucleus === '13C' ? 2 : 0));
    expect(bands.map((b) => [b.nucleus, b.name, b.from])).toEqual([['13C', 'Solvent (CDCl₃) (shifted)', 74.3], ['13C', 'Solvent (CDCl₃)', 76.3], ['1H', 'Residual water (H₂O)', 1.5], ['1H', 'Solvent (CDCl₃)', 7.2]]);
});

it('names water by what it is in the solvent', () => {
    const named = (solvent) => solventBands([{ sample: 'N1', solvent }], ['1H'], () => 0).map((b) => b.name);
    expect(named('D2O')).toEqual(['Residual water (HDO)']);
    expect(named('H2O')).toEqual(['Solvent (H₂O)']);
    expect(named('DMSO-d6')).toEqual(['Solvent (DMSO-d₆)', 'Residual water (H₂O)']);
});

it('lists calculations in a measured solvent first', () => {
    const jobs = [['a', 'C6D6', 'B3LYP'], ['b', 'CDCl3', 'B3LYP'], ['c', 'CDCl3', 'PBE0']].map(([job, solvent, method]) => ({ job, solvent, method }));
    expect(bySolvent(jobs, new Set(['CDCl3'])).map((row) => [row.solvent, row.here, row.jobs.map((j) => j.job).join('')])).toEqual([['CDCl3', true, 'cb'], ['C6D6', false, 'a']]);
});

it('draws one band where those of several solvents or samples overlap', () => {
    const spectra = [['N1', 'CD3OD'], ['N2', 'DMSO-d6'], ['N3', 'CD3OD'], ['N4', 'CDCl3'], ['N5', 'CDCl3']].map(([sample, solvent]) => ({ sample, solvent }));
    const bands = solventBands(spectra, ['1H'], (sample) => (sample === 'N5' ? 0.05 : 0));
    expect(bands.map((b) => b.name)).toEqual(['H₂O in CDCl₃', 'DMSO-d₆', 'H₂O in DMSO-d₆ / CD₃OD', 'HDO in CD₃OD', 'CDCl₃']);
});

it('names water in several solvents once', () => {
    const spectra = ['D2O', 'CD3OD'].map((solvent) => ({ sample: solvent, solvent }));
    expect(solventBands(spectra, ['1H'], () => 0).map((b) => b.name)).toEqual(['CD₃OD', 'HDO in D₂O, CD₃OD']);
});
