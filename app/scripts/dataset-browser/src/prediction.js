import { Molecule } from 'openchemlib';

/** Brings predicted shifts into the form that the drawing of a structure takes. */

export const PREDICTION = 'prediction'; // where a measured signal names its sample

/** The solvents that CSP5 knows. Without a name it predicts for an unknown one. */
export const SOLVENTS = ['CDCl3', 'DMSO-d6', 'CD3OD', 'D2O', 'Acetone-d6', 'CD3CN', 'CD2Cl2', 'C6D6', 'THF-d8', 'Toluene-d8', 'DMF-d7'];

/** Whether the shifts are those of a neural network, with those of the table beside them. The server may lack the network. */
export const isJoined = (found) => Object.values(found.signals).some((signals) => signals.some((s) => s.csp5_shift != null));

/**
 * The rows of the table. A row has the atoms as they are numbered, and `lit`, those to light up in the
 * drawing: for a hydrogen signal the hydrogens themselves.
 *
 * @param {object} found the server's answer to /predict
 */
export function predictedRows(found) {
    return ['13C', '1H'].flatMap((nucleus) =>
        found.signals[nucleus].map((signal, index) => {
            const lit = nucleus === '1H' ? signal.atoms.flatMap((n) => found.hydrogens[n]) : signal.atoms;
            const row = { ...signal, key: `${nucleus} ${index}`, nucleus, lit };

            return { ...row, signals: [{ nucleus, atoms: lit, shift: signal.shift, sample: PREDICTION, origin: 'predicted', status: 'good' }] };
        }),
    );
}

/** A known molecule, to show how a shift is predicted. */
export const EXAMPLE = { name: 'ibuprofen', smiles: 'CC(C)Cc1ccc(cc1)C(C)C(=O)O', solvent: 'CDCl3' };

/** Which network predicts which nucleus, such as "CSP5 for ¹³C and our own for ¹H". */
export const networkNames = (networks) => Object.entries(networks).map(([nucleus, name]) => `${name} for ${{ '13C': '¹³C', '1H': '¹H' }[nucleus]}`).join(' and ');

/** The carbon signal that is the best example: the table and the network are farthest apart. Undefined without the network. */
export const tellingSignal = (found) =>
    found.signals['13C'].filter((s) => s.csp5_shift != null).sort((a, b) => Math.abs(b.table_shift - b.csp5_shift) - Math.abs(a.table_shift - a.csp5_shift))[0];

/** What a prediction rests on, such as "26 compounds: 2 of ours, 25 in nmrshiftdb2". */
export function supportOf({ compounds, origins, origin }) {
    if (origin === 'coconut') {
        return `${compounds} ${compounds === 1 ? 'natural product' : 'natural products'} in COCONUT, whose shifts are predicted`;
    }
    if (origin === 'dft8k') {
        return `${compounds} ${compounds === 1 ? 'compound' : 'compounds'} in DFT8K, whose shifts are calculated`;
    }
    const known = [origins.dataset && `${origins.dataset} of ours`, origins.nmrshiftdb2 && `${origins.nmrshiftdb2} in nmrshiftdb2`, origins.nmrexp && `${origins.nmrexp} in NMRexp`].filter(Boolean);
    const shared = (origins.dataset ?? 0) + (origins.nmrshiftdb2 ?? 0) + (origins.nmrexp ?? 0) > compounds ? (compounds === 1 ? ' (the same one)' : ' (some in more than one source)') : '';

    return `${compounds} ${compounds === 1 ? 'compound' : 'compounds'}${known.length ? `: ${known.join(', ')}${shared}` : ''}`;
}

/** How a hydrogen signal is probably split, such as "dd, 8.1, 2.0". Empty where the table does not know. */
export const splittingOf = (multiplet) => (multiplet ? [multiplet.pattern, ...multiplet.couplings.map((j) => j.toFixed(1))].join(', ') : '');

/** What that rests on, such as "Reported for 91% of 11 compounds, 6 spheres". */
export const reportedBy = (multiplet) =>
    multiplet ? `Reported for ${Math.round(100 * multiplet.share)}% of ${multiplet.compounds} ${multiplet.compounds === 1 ? 'compound' : 'compounds'}, ${multiplet.spheres} spheres` : undefined;

/** The atoms that lie at most so many bonds away from one, itself included: what a HOSE code with as many spheres describes. */
export function atomsAround(molfile, atom, spheres) {
    const molecule = Molecule.fromMolfile(molfile);
    const found = new Set([atom]);
    for (let n = 0, edge = [atom]; n < spheres; n++) {
        edge = edge.flatMap((a) => Array.from({ length: molecule.getAllConnAtoms(a) }, (_, i) => molecule.getConnAtom(a, i))).filter((a) => !found.has(a));
        edge.forEach((a) => found.add(a));
    }

    return [...found];
}
