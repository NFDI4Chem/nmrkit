/** In words, what the quick check says about the authors' assignments. The kinds of faults are those of nmrXiv's check. */
import { isotopes } from './spectra.js';

const ISSUES = {
    unknown_atom: { '1H': 'The atom carries no hydrogen', '13C': 'The atom is not a carbon' },
    prediction_impossible: 'No shift can be predicted for this atom',
    accidental_overlap: 'One shift for different atoms: do these signals really overlap?',
    equivalence_violation: 'Equivalent atoms have different shifts',
    missing_signal: 'No shift assigned',
    solvent_assigned: 'The shift is that of the solvent',
};

/** [{ text, nucleus, atoms, swap }], possible exchanges first. */
export function remarksOf({ swaps = [], issues = [], offset = {} }) {
    const numbers = (atoms) => atoms.map((n) => n + 1).join(', ');
    const digits = (nucleus) => (nucleus === '1H' ? 2 : 1);

    return [
        ...swaps.map(({ nucleus, atoms, gain }) => ({ nucleus, atoms: atoms.flat(), swap: true, text: `${isotopes(nucleus)} ${atoms.map(numbers).join(' and ')} may be exchanged: the other way round they are ${gain.toFixed(digits(nucleus))} ppm closer to the prediction` })),
        ...Object.entries(offset ?? {})
            .filter(([, by]) => by)
            .map(([nucleus, by]) => ({ nucleus, atoms: [], swap: false, text: `All ${isotopes(nucleus)} shifts are off by about ${by.toFixed(digits(nucleus))} ppm: check the shift reference` })),
        ...issues.map(({ type, nucleus, atoms }) => ({ nucleus, atoms, swap: false, text: `${isotopes(nucleus)}${atoms.length ? ` ${numbers(atoms)}` : ''}: ${ISSUES[type]?.[nucleus] ?? ISSUES[type] ?? type.replaceAll('_', ' ')}` })),
    ];
}
