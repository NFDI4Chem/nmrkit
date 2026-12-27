/** What people assign themselves: how it fits in with the other assignments, and which peaks there are to assign. */
import { xyAutoRangesPicking } from 'nmr-processing';
import { Molecule } from 'openchemlib';

/** Two shifts within this many ppm are the same peak. */
export const SAME_PEAK = { '1H': 0.02, '13C': 0.15 };
const isSame = (nucleus, a, b) => Math.abs(a - b) <= SAME_PEAK[nucleus];

/**
 * The signals together with what people assigned, which goes before what the program did: an
 * automatic assignment of the same peak or the same atoms loses its shift.
 *
 * @param {object} assigned from the server: { signals, users, check }
 */
export function withUsers({ signals, users = [], check }) {
    const given = users.flatMap(({ sample, person, assignments }) => assignments.map((a) => ({ ...a, sample, person })));
    const here = (s, a) => s.sample === a.sample && s.nucleus === a.nucleus;
    const moved = (a) => check?.samples.find((s) => s.sample === a.sample)?.results.find((r) => r.nucleus === a.nucleus)?.moved ?? 0;
    const isReplaced = (s) => s.origin === 'quick check' && s.shift !== null && given.some((a) => here(s, a) && (isSame(s.nucleus, s.shift, a.shift) || a.atoms.some((n) => s.atoms.includes(n))));
    const own = given
        .filter((a) => a.atoms.length)
        .map((a) => {
            const predicted = signals.find((s) => s.nucleus === a.nucleus && s.predicted !== undefined && String(s.atoms) === String(a.atoms))?.predicted;

            return {
                sample: a.sample,
                nucleus: a.nucleus,
                atoms: a.atoms,
                shift: a.shift,
                origin: 'user',
                person: a.person,
                status: 'good',
                ...(predicted !== undefined && { predicted, off: Math.abs(a.shift + moved(a) - predicted) }),
            };
        });

    return [...signals.map((s) => (isReplaced(s) ? { ...s, shift: null, off: null, status: 'replaced' } : s)), ...own];
}

/**
 * The peaks of one spectrum, from high to low shift, with who assigned them.
 *
 * @param {{ sample: string, path: string, nuclei: string }} spectrum
 * @param {number[]} peaks picked from the spectrum, or pointed at
 * @param {object[]} mine the person's own assignments in this sample
 * @param {object[]} signals from the server, without what people assigned
 */
export function peaksToAssign({ sample, path, nuclei: nucleus }, peaks, mine, signals) {
    const rows = [];
    const at = (shift) => {
        const near = rows.filter((row) => isSame(nucleus, row.shift, shift)).sort((a, b) => Math.abs(a.shift - shift) - Math.abs(b.shift - shift))[0];
        const row = near ?? { shift, mine: null, automatic: [] };
        if (!near) {
            rows.push(row);
        }

        return row;
    };
    // The person's own first: their rows must keep the shift that was saved.
    for (const own of mine.filter((a) => a.spectrum === path && a.nucleus === nucleus)) {
        rows.push({ shift: own.shift, mine: own, automatic: [] });
    }
    peaks.forEach(at);
    for (const s of signals) {
        if (s.origin === 'quick check' && s.sample === sample && s.nucleus === nucleus && s.shift !== null) {
            const row = at(s.shift);
            row.automatic = [...new Set([...row.automatic, ...s.atoms])].sort((a, b) => a - b);
        }
    }

    return rows.sort((a, b) => b.shift - a.shift);
}

/** The atoms that can have a signal of this nucleus. For 1H those are the atoms that carry the hydrogens. */
export function assignable(molfile, nucleus) {
    const molecule = Molecule.fromMolfile(molfile);

    return new Set([...Array(molecule.getAllAtoms()).keys()].filter((n) => (nucleus === '1H' ? molecule.getAllHydrogens(n) > 0 : molecule.getAtomicNo(n) === 6)));
}

/** The atoms after a click on one of them: with those that are equivalent to it, or alone. */
export function toggled(atoms, atom, groups, alone = false) {
    const clicked = alone ? [atom] : groups.flatMap((group, n) => (group === groups[atom] ? [n] : []));

    return atoms.includes(atom) ? atoms.filter((n) => !clicked.includes(n)) : [...new Set([...atoms, ...clicked])].sort((a, b) => a - b);
}

/** The middle of each signal that a program finds in a 1D spectrum of NMRium, with the settings of nmr-cli, which the quick check uses. */
export function pickPeaks({ data: { x, re }, info: { nucleus, solvent, originFrequency: frequency } }) {
    const isProton = nucleus === '1H';
    try {
        const ranges = xyAutoRangesPicking(
            { x, y: re },
            {
                impurities: isProton ? undefined : { solvent: solvent || '' },
                peakPicking: { frequency, minMaxRatio: 0.05, shape: { kind: 'lorentzian' }, realTopDetection: true, maxCriteria: true, sensitivity: 100, broadWidth: 0.05, broadRatio: 0.0025, thresholdFactor: 8, direction: isProton ? 'positive' : 'both' },
                ranges: { nucleus, frequency, compile: isProton, integrationSum: 100, frequencyCluster: isProton ? 16 : 0, clean: 0.5, joinOverlapRanges: isProton },
            },
        );

        return ranges.flatMap((range) => range.signals.map((s) => s.delta)).filter(Number.isFinite);
    } catch {
        return []; // the person can still point at the peaks
    }
}

/** The highest point of a spectrum between two shifts. */
export function topBetween({ data: { x, re } }, a, b) {
    const [from, to] = [Math.min(a, b), Math.max(a, b)];
    let best = -1;
    for (let i = 0; i < x.length; i++) {
        if (x[i] >= from && x[i] <= to && (best < 0 || Math.abs(re[i]) > Math.abs(re[best]))) {
            best = i;
        }
    }

    return best < 0 ? (from + to) / 2 : x[best];
}
