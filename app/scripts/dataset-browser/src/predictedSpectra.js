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
const HIGHEST = 1e8;
const WINDOWS = { '1H': { from: -0.5, to: 10, spare: 0.5 }, '13C': { from: -5, to: 200, spare: 5 } };
const LETTERS = ['', 'd', 't', 'q'];

/** The splitting of a hydrogen signal by the hydrogens on the neighbouring carbons. */
function splitting(molecule, atoms) {
    const [atom] = atoms;
    const js = [];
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

/** The spectrum of the signals, each with an area as its number of atoms. What signalsToXY gives depends on the splitting instead. */
function drawn(signals, options) {
    const total = { x: [], y: new Float64Array(options.nbPoints) };
    for (const signal of signals) {
        const { x, y } = signalsToXY([signal], { ...options, maxValue: 0 });
        const area = y.reduce((a, b) => a + b, 0);
        total.x = Float64Array.from(x);
        if (area) {
            y.forEach((value, i) => (total.y[i] += (value / area) * signal.nbAtoms));
        }
    }
    const highest = total.y.reduce((a, b) => Math.max(a, b), 0);

    return { x: total.x, y: highest ? total.y.map((value) => (value / highest) * HIGHEST) : total.y };
}

function spectrumOf(found, nucleus, proton) {
    const signals = predictedSignals(found, nucleus);
    if (!signals.length) {
        return [];
    }
    const { from, to, spare } = WINDOWS[nucleus];
    const shifts = signals.map((s) => s.delta);
    const window = { from: Math.min(from, ...shifts.map((s) => s - spare)), to: Math.max(to, ...shifts.map((s) => s + spare)) };
    const frequency = getRelativeFrequency(nucleus, { frequency: proton, nucleus: '1H' });
    const { x, y } = drawn(signals, { ...window, frequency, nbPoints: POINTS, lineWidth: LINE_WIDTH });
    const name = `Predicted ${nucleus}, ${Math.round(frequency)} MHz`;
    const data = { x, re: y, im: null };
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
        // The integrals add up to the hydrogens; NMRium takes 100 otherwise.
        ranges: { values: [], options: nucleus === '1H' ? { sum: signals.reduce((sum, s) => sum + s.nbAtoms, 0), isSumConstant: true } : {} },
    };
    spectrum.ranges.values = mapRanges(signalsToRanges(signals, { frequency }), spectrum);

    return [spectrum];
}

/** What SpectrumViewer needs to show the predicted 1H and 13C spectra, with the one of `nucleus` in front. */
export function predictedState(found, proton, nucleus = '1H') {
    const spectra = ['1H', '13C'].flatMap((each) => spectrumOf(found, each, proton));
    if (!spectra.length) {
        return null;
    }

    const core = getNmriumCore();

    return markRaw({
        core,
        aggregator: markRaw(new FileCollection()), // NMRium ignores a state without one
        owners: new Map(spectra.map(({ id }) => [id, { sample: PREDICTION, solvent: '' }])),
        state: markRaw({ version: core.version, data: { spectra }, view: { spectra: { activeTab: (spectra.find((s) => s.info.nucleus === nucleus) ?? spectra[0]).info.nucleus } } }),
    });
}
