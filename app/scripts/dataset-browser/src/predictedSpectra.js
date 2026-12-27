/**
 * Draws predicted shifts as spectra, with nmr-processing as nmr-cli's prediction does. Its own
 * predict() is not used: that sends the structure to a service on the internet.
 */
import { markRaw } from 'vue';
import { FileCollection } from 'file-collection';
import { getRelativeFrequency, mapRanges, signalsToRanges, signalsToXY } from 'nmr-processing';
import { Molecule } from 'openchemlib';
import { getNmriumCore } from '@viewer/nmrium/loadLocal.js';
import { PREDICTION } from './prediction.js';

/** Assumed, in Hz: the table of shifts knows no couplings. */
export const COUPLINGS = { single: 7, aromatic: 8, double: 12 };
const LINE_WIDTH = 1; // Hz
const POINTS = 2 ** 17;
const WINDOWS = { '1H': { from: -0.5, to: 10, spare: 0.5 }, '13C': { from: -5, to: 200, spare: 5 } };
const LETTERS = ['', 'd', 't', 'q'];

/** The splitting of a hydrogen signal by the hydrogens on the neighbouring carbons. */
function splitting(molecule, atoms) {
    const [atom] = atoms;
    const js = [];
    if (molecule.getAtomicNo(atom) !== 6) {
        return js; // hydrogens on O and N exchange
    }
    for (let i = 0; i < molecule.getConnAtoms(atom); i++) {
        const next = molecule.getConnAtom(atom, i);
        const hydrogens = molecule.getAtomicNo(next) === 6 ? molecule.getAllHydrogens(next) : 0;
        if (hydrogens && !atoms.includes(next)) {
            const bond = molecule.getConnBond(atom, i);
            const kind = molecule.isAromaticBond(bond) ? 'aromatic' : molecule.getBondOrder(bond) === 2 ? 'double' : 'single';
            js.push({ coupling: COUPLINGS[kind], multiplicity: LETTERS[Math.min(hydrogens, 3)] });
        }
    }

    return js.sort((a, b) => b.coupling - a.coupling);
}

/** The signals of one nucleus in the form of nmr-processing. */
export function predictedSignals(found, nucleus) {
    const molecule = Molecule.fromMolfile(found.molfile);
    molecule.ensureHelperArrays(Molecule.cHelperRings);

    return found.signals[nucleus].map(({ shift, atoms, hydrogens }) => {
        const js = nucleus === '1H' ? splitting(molecule, atoms) : [];

        return { delta: shift, nbAtoms: nucleus === '1H' ? hydrogens : atoms.length, multiplicity: js.length ? undefined : 's', js };
    });
}

function spectrumOf(found, nucleus, proton, word) {
    const signals = predictedSignals(found, nucleus);
    if (!signals.length) {
        return [];
    }
    const { from, to, spare } = WINDOWS[nucleus];
    const shifts = signals.map((s) => s.delta);
    const window = { from: Math.min(from, ...shifts.map((s) => s - spare)), to: Math.max(to, ...shifts.map((s) => s + spare)) };
    const frequency = getRelativeFrequency(nucleus, { frequency: proton, nucleus: '1H' });
    const { x, y } = signalsToXY(signals, { ...window, frequency, nbPoints: POINTS, lineWidth: LINE_WIDTH });
    const name = `${word} ${nucleus}, ${Math.round(frequency)} MHz`;
    const data = { x: Float64Array.from(x), re: Float64Array.from(y), im: null };
    const info = {
        nucleus, dimension: 1, isFid: false, isFt: true, isComplex: false, name, title: name, solvent: '', experiment: '1d', pulseSequence: 'prediction',
        originFrequency: frequency, baseFrequency: frequency, spectralWidth: window.to - window.from, frequencyOffset: ((window.from + window.to) / 2) * frequency,
    };
    const spectrum = {
        id: crypto.randomUUID(),
        data,
        info,
        display: { isVisible: true, isRealSpectrumVisible: true, color: nucleus === '1H' ? '#0f766e' : '#7c3aed' },
        filters: [],
        peaks: { values: [], options: {} },
        integrals: { values: [], options: {} },
        ranges: { values: [], options: {} },
    };
    spectrum.ranges.values = mapRanges(signalsToRanges(signals, { frequency }), spectrum);

    return [spectrum];
}

/** What SpectrumViewer needs to show the predicted 1H and 13C spectra, with the one of `nucleus` in front. `word` and `sample` say where they come from. */
export function predictedState(found, proton, nucleus = '1H', { word = 'Predicted', sample = PREDICTION } = {}) {
    const spectra = ['1H', '13C'].flatMap((each) => spectrumOf(found, each, proton, word));
    if (!spectra.length) {
        return null;
    }

    const core = getNmriumCore();

    return markRaw({
        core,
        aggregator: markRaw(new FileCollection()), // NMRium ignores a state without one
        owners: new Map(spectra.map(({ id }) => [id, { sample, solvent: '' }])),
        state: markRaw({ version: core.version, data: { spectra }, view: { spectra: { activeTab: (spectra.find((s) => s.info.nucleus === nucleus) ?? spectra[0]).info.nucleus } } }),
    });
}
