/**
 * Which atoms the measured 2D peaks connect.
 *
 * The peaks are those stored in the bags, picked by a program. A peak is matched with the shifts
 * that the authors or the quick check assigned to atoms in the same sample. Nothing is
 * predicted here: a correlation without a measured peak does not appear, and a peak that fits
 * several atoms stays ambiguous.
 */
import { Molecule } from 'openchemlib';
import { storedSpectra } from './bag.js';
import { isMisplaced } from './processing.js';

export const TYPES = {
    HMBC: { name: 'HMBC', color: '#7c3aed', nominal: 3, mark: '●' },
    COSY: { name: 'COSY', color: '#dc2626', nominal: 3, mark: '▲' },
    HSQC: { name: 'HSQC', color: '#0369a1', nominal: 1, mark: '■' },
};
const TYPE_OF = { HMBC: 'HMBC', COSY: 'COSY', HSQC: 'HSQC', HMQC: 'HSQC' };

/** How far a 2D peak may lie from the shift of an atom, in ppm. 2D spectra have a coarse 13C axis. */
export const TOLERANCE = { '1H': 0.05, '13C': 0.8 };

export const hasCorrelations = (spectra) => spectra.some(({ technique }) => TYPE_OF[technique]);

/** The peaks of the COSY, HSQC and HMBC spectra of samples, from the .nmrium in each bag. */
export function peaksOf(samples) {
    return samples.flatMap(({ id, spectra }) =>
        spectra
            .filter(({ technique, path }) => TYPE_OF[technique] && path)
            .flatMap(({ technique, nmrium, path }) =>
                storedSpectra(nmrium, path).filter((stored) => !isMisplaced(stored)).flatMap(({ info, zones }) => {
                    const signals = (zones?.values ?? []).flatMap((zone) => zone.signals ?? []);
                    const points = signals.map(({ x, y }) => [x?.delta, y?.delta]).filter((p) => p.every(Number.isFinite));

                    return orient(TYPE_OF[technique], [info?.nucleus].flat(), points).map((at) => ({ type: TYPE_OF[technique], sample: id, at }));
                }),
            ),
    );
}

/** The 1H shift first. */
function orient(type, nuclei, points) {
    const wanted = type === 'COSY' ? '1H,1H' : '1H,13C';
    if (nuclei.join(',') === wanted) {
        return points;
    }

    return [...nuclei].reverse().join(',') === wanted ? points.map(([x, y]) => [y, x]) : [];
}

const same = (a, b) => a.atoms.some((n) => b.atoms.includes(n));

/** The assigned shifts of one sample, one entry for each group of equivalent atoms. */
function shiftsOf(signals, sample, nucleus) {
    const groups = new Map();
    for (const s of signals) {
        // The quick check calls a match "far" when it is not sure of it.
        if (s.sample === sample && s.nucleus === nucleus && s.shift !== null && s.status === 'good') {
            const key = s.atoms.join(' ');
            groups.set(key, { atoms: s.atoms, found: [...(groups.get(key)?.found ?? []), s] });
        }
    }

    return [...groups.values()];
}

const near = (groups, ppm, nucleus) =>
    groups
        .map(({ atoms, found }) => ({ atoms, origins: [...new Set(found.filter((s) => Math.abs(s.shift - ppm) <= TOLERANCE[nucleus]).map((s) => s.origin))] }))
        .filter(({ origins }) => origins.length);

/** The pairs of atom groups that a peak can mean, or null for a peak that connects nothing. */
function pairsAt({ type, at: [x, y] }, protons, carbons) {
    if (type === 'COSY') {
        if (Math.abs(x - y) <= TOLERANCE['1H']) {
            return null; // the diagonal
        }
        const [from, to] = [near(protons, x, '1H'), near(protons, y, '1H')];

        return from.flatMap((a) => to.filter((b) => !same(a, b)).map((b) => (a.atoms[0] < b.atoms[0] ? [a, b] : [b, a])));
    }
    const [from, to] = [near(protons, x, '1H'), near(carbons, y, '13C')];

    return from.flatMap((h) => to.filter((c) => type === 'HMBC' || same(h, c)).map((c) => [h, c]));
}

/** The bonds between the atoms, counted from the hydrogen, and which of the equivalent atoms are that close. */
export function closest(molecule, type, from, to) {
    const extra = { COSY: 2, HMBC: 1, HSQC: 1 }[type];
    const paths = from.flatMap((a) => to.map((b) => ({ a, b, length: a === b ? 0 : molecule.getPathLength(a, b) }))).filter(({ length }) => length >= 0);
    const length = Math.min(...paths.map((p) => p.length));

    return { bonds: Number.isFinite(length) ? length + extra : null, links: paths.filter((p) => p.length === length).map(({ a, b }) => [a, b]) };
}

/**
 * @param {Array<{ type: string, sample: string, at: [number, number] }>} peaks from peaksOf
 * @param {Array<object>} signals the assigned shifts, from the server
 * @param {string} molfile
 * @returns {{ sure: object[], ambiguous: object[], unmatched: object[] }} `sure` has one entry for
 *   each pair of atom groups, `ambiguous` one for each set of possible pairs
 */
export function correlate(peaks, signals, molfile) {
    const molecule = Molecule.fromMolfile(molfile);
    const shifts = new Map();
    const inSample = (sample, nucleus) => {
        const key = `${sample} ${nucleus}`;
        if (!shifts.has(key)) {
            shifts.set(key, shiftsOf(signals, sample, nucleus));
        }

        return shifts.get(key);
    };
    const found = new Map();
    const unmatched = [];
    for (const peak of peaks) {
        const pairs = pairsAt(peak, inSample(peak.sample, '1H'), inSample(peak.sample, '13C'));
        if (pairs === null) {
            continue;
        }
        if (!pairs.length) {
            unmatched.push(peak);
            continue;
        }
        const options = [...new Map(pairs.map((pair) => [pair.map((p) => p.atoms.join(' ')).join(' > '), pair])).entries()].sort(([a], [b]) => a.localeCompare(b));
        const key = `${peak.type} ${options.map(([name]) => name).join(' | ')}`;
        const entry = found.get(key) ?? {
            key,
            type: peak.type,
            pairs: options.map(([, [from, to]]) => ({ from: from.atoms, to: to.atoms, ...closest(molecule, peak.type, from.atoms, to.atoms) })),
            origins: new Set(),
            peaks: [],
        };
        entry.peaks.push(peak);
        options.forEach(([, pair]) => pair.forEach((p) => p.origins.forEach((origin) => entry.origins.add(origin))));
        found.set(key, entry);
    }
    const all = [...found.values()].sort((a, b) => a.type.localeCompare(b.type) || b.peaks[0].at[0] - a.peaks[0].at[0]);

    return { sure: all.filter((c) => c.pairs.length === 1), ambiguous: all.filter((c) => c.pairs.length > 1), unmatched };
}

/** An HMBC also shows some peaks over one bond, which say nothing about the neighbours. */
export const isDirect = ({ type, pairs }) => type === 'HMBC' && pairs.length === 1 && pairs[0].bonds === 1;
export const isBeyond = ({ type, pairs }) => pairs.every(({ bonds }) => bonds === null || bonds > TYPES[type].nominal);

export const FILTERS = [
    { key: 'all', name: 'All', keep: () => true },
    ...Object.keys(TYPES).map((type) => ({ key: type, name: type, keep: (c) => c.type === type })),
    { key: 'beyond', name: '> 3 bonds', keep: (c) => c.type !== 'HSQC' && isBeyond(c) },
    { key: 'ambiguous', name: 'Ambiguous', keep: (c) => c.pairs.length > 1 },
];
export const chosen = ({ sure, ambiguous }, filter) => [...sure, ...ambiguous].filter(FILTERS.find(({ key }) => key === filter).keep);

/** What lights up with a correlation: its atoms, and its peaks in the spectra. */
export const focusOf = (correlation) => ({
    key: `link ${correlation.key}`,
    atoms: [...new Set(correlation.pairs.flatMap(({ from, to }) => [...from, ...to]))],
    signals: correlation.peaks.flatMap(({ type, sample, at: [x, y] }) =>
        [['1H', x], [type === 'COSY' ? '1H' : '13C', y]].map(([nucleus, shift]) => ({ sample, nucleus, shift, atoms: [], origin: 'correlation', status: 'good' })).filter((s) => s.shift !== null),
    ),
});

/** Whether something lights up a correlation: itself, or one of its atoms. */
export function isLit(correlation, focus) {
    if (focus?.key.startsWith('atom')) {
        return correlation.pairs.some(({ from, to }) => [...from, ...to].some((n) => focus.atoms.includes(n)));
    }

    return focus?.key === `link ${correlation.key}`;
}

/** The arrows on the structure. Those that fit several atoms appear only when they are lit up. */
export function arrowsOf(correlations, focus) {
    const someLit = correlations.some((c) => isLit(c, focus));

    return correlations
        .filter((c) => c.type !== 'HSQC' && !isDirect(c) && (c.pairs.length === 1 || isLit(c, focus)))
        .flatMap((c) =>
            c.pairs.flatMap(({ links }) =>
                links.map(([from, to]) => ({
                    key: `${c.key} ${from} ${to}`,
                    type: c.type,
                    from,
                    to,
                    dashed: c.pairs.length > 1,
                    opacity: isLit(c, focus) ? 1 : someLit ? 0.08 : 0.55,
                })),
            ),
        );
}

/**
 * Carbons against hydrogens, as in Sherlock. A COSY peak stands where the carbon that carries one
 * hydrogen meets the other hydrogen.
 *
 * @param {Array<object>} rows from peakRows
 */
export function matrixOf(correlations, rows) {
    const shift = (row) => row.user.shift ?? row.check.shift ?? row.ailsa.shift ?? row.author.shift;
    const of = (nucleus) => rows.filter((row) => row.nucleus === nucleus && shift(row) !== null).map((row) => ({ atoms: row.atoms, shift: shift(row) }));
    const cells = new Map();
    const put = (carbon, proton, c) => {
        const key = `${carbon.atoms} ${proton.atoms}`;
        cells.set(key, [...(cells.get(key) ?? []), c]);
    };
    const carbons = of('13C');
    const protons = of('1H');
    for (const c of correlations) {
        for (const { from, to } of c.pairs) {
            const places = c.type === 'COSY' ? [[from, to], [to, from]] : [[to, from]];
            for (const [atCarbon, atProton] of places) {
                const row = carbons.find(({ atoms }) => same({ atoms }, { atoms: atCarbon }));
                const column = protons.find(({ atoms }) => String(atoms) === String(atProton));
                if (row && column) {
                    put(row, column, c);
                }
            }
        }
    }

    return { carbons, protons, at: (carbon, proton) => cells.get(`${carbon.atoms} ${proton.atoms}`) ?? [] };
}
