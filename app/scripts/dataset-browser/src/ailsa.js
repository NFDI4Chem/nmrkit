/** The blind runs of AILSA: how they ended, what they took, and how to choose among them. */
import { Molecule } from 'openchemlib';
import { closest } from './correlations.js';

export const RESULTS = {
    first: { label: 'Correct', color: '#0f766e', chip: 'bg-green-100 text-green-900' },
    lower: { label: 'Correct, not ranked first', color: '#d97706', chip: 'bg-amber-100 text-amber-900' },
    wrong: { label: 'Incorrect', color: '#b91c1c', chip: 'bg-red-100 text-red-900' },
    none: { label: 'No structure', color: '#6b7280', chip: 'bg-gray-200 text-gray-800' },
};

const SIZES = [
    { label: 'Up to 7 atoms', to: 7 },
    { label: '8 to 10', to: 10 },
    { label: '11 to 15', to: 15 },
    { label: 'Over 15', to: Infinity },
];

/** How many runs ended in which way; those without any are left out. */
export const countResults = (runs) =>
    Object.keys(RESULTS)
        .map((key) => ({ key, count: runs.filter((run) => run.result === key).length }))
        .filter(({ count }) => count);

/** The same for each size, in heavy atoms. */
export function bySize(runs) {
    return SIZES.map(({ label, to }, i) => {
        const those = runs.filter((run) => run.atoms <= to && run.atoms > (SIZES[i - 1]?.to ?? 0));

        return { label, count: those.length, results: countResults(those) };
    }).filter(({ count }) => count);
}

const STEP = 20;

/** Molecular weight in g/mol. */
export const weightOf = ({ smiles }) => Molecule.fromSmiles(smiles).getMolecularFormula().relativeWeight;

/** The runs in steps of molecular weight, from the lightest to the heaviest compound, also the steps without any. */
export function byWeight(runs) {
    const weights = runs.map(weightOf);
    const steps = weights.map((weight) => Math.floor(weight / STEP));
    const first = Math.min(...steps);
    const groups = runs.length ? Array.from({ length: Math.max(...steps) - first + 1 }, (_, i) => runs.filter((_, j) => steps[j] === first + i)) : [];

    return {
        weights,
        steps: groups.map((those, i) => ({ from: (first + i) * STEP, to: (first + i + 1) * STEP, count: those.length, results: countResults(those) })),
    };
}

/** Never 100% of what is not all. */
export function share(count, all) {
    if (!all) {
        return '–';
    }
    const percent = (100 * count) / all;

    return percent > 99 && percent < 100 ? `${(Math.floor(percent * 10) / 10).toFixed(1)}%` : `${Math.round(percent)}%`;
}

export function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = sorted.length >> 1;

    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

const ORDERS = {
    case: (a, b) => a.case.localeCompare(b.case, 'en', { numeric: true }),
    size: (a, b) => b.atoms - a.atoms,
    time: (a, b) => b.minutes - a.minutes,
    cost: (a, b) => (b.cost?.usd ?? 0) - (a.cost?.usd ?? 0),
};

export const chosen = (runs, result, order) => runs.filter((run) => !result || run.result === result).sort((a, b) => ORDERS[order](a, b) || ORDERS.case(a, b));


export const labelOf = ({ result, rank }) => (result === 'lower' ? `Correct, rank ${rank}` : RESULTS[result].label);

/** The stages of a run, in order, as app/modules/ailsa_record.py names them. */
export const STAGES = {
    start: { label: 'Preparation', color: '#9ca3af' },
    spectra: { label: 'Spectral analysis', color: '#257de0' },
    search: { label: 'Structure generation', color: '#f47230' },
    ranking: { label: 'Ranking', color: '#00b894' },
    check: { label: 'Validation', color: '#f2a600' },
    end: { label: 'Completion', color: '#d1d5db' },
};
export const stageName = ({ stage, round }) => (round ? `Structure generation, iteration ${round}` : STAGES[stage].label);

export const TOKENS = { input: 'Input', cache_write: 'Cache write', cache_read: 'Cache read', output: 'Output' };

export const mean = (values) => (values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0);

/** How long each stage took on average, in seconds. */
export const meanStages = (runs) => Object.keys(STAGES).map((stage) => ({ stage, round: '', seconds: mean(runs.map((run) => run.stages?.[stage] ?? 0)) }));

export const dollars = (value) => `$${value.toLocaleString('en', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
export const allTokens = ({ tokens }) => Object.values(tokens).reduce((sum, value) => sum + value, 0);

/** 7973618 as "8.0 M". */
export function short(value) {
    if (value < 1e3) {
        return String(value);
    }

    return value < 999.5e3 ? `${Math.round(value / 1e3)} k` : `${(value / 1e6).toFixed(1)} M`;
}

/** "4 min 5 s" */
export function duration(seconds) {
    if (seconds < 1) {
        return seconds > 0 ? 'under 1 s' : '0 s';
    }
    const whole = Math.round(seconds);
    const [minutes, rest] = [Math.floor(whole / 60), whole % 60];

    return [minutes && `${minutes} min`, (rest || !minutes) && `${rest} s`].filter(Boolean).join(' ');
}

/** 185 as "3:05" */
export function clock(seconds) {
    const whole = Math.max(0, Math.round(seconds)); // a record can begin a moment before the run

    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

/** The agents, side by side as on AILSA's own pages. */
export const LANES = ['NMR chemist', 'LSD engineer', 'Coordinator', "Devil's advocate", 'Solution analyst'];

const command = (line) => line.split(';')[0].trim();
const MEANINGS = [
    [/^BOND\b/, 'Bond between these two atoms'],
    [/^(DEFF|FEXP)\b/, 'Substructures required or excluded, such as three- and four-membered rings'],
    [/^(PROP|LIST|ELEM|QUAT|CH|CH2|CH3|FULL|DIFF|UNIO|INTE)\b/, 'Allowed neighbours of a set of atoms'],
    [/^ELIM\b/, 'Number of correlations that may exceed the usual coupling range, and the longest range allowed'],
    [/^DUPL\b/, 'Handling of duplicate structures'],
    [/^MAXS\b/, 'Maximum number of structures'],
    [/^MAXT\b/, 'Time limit'],
    [/^(SHIX|SHIH)\b/, 'Chemical shifts of the atoms'],
];

/** What the last input told the structure generator besides correlations, with AILSA's reasons, and what else it assumed. */
export function rulesOf({ searches, assumptions, answerFrom }) {
    const last = (searches.find((s) => s.name === answerFrom) ?? searches.at(-1))?.input.map(command) ?? [];
    const count = (kind) => last.filter((line) => line.startsWith(`${kind} `)).length;
    const reasons = new Set();
    const groups = new Map(); // the lines of one meaning together, but each bond alone
    for (const line of last) {
        const means = MEANINGS.find(([pattern]) => pattern.test(line))?.[1];
        if (!means) {
            continue;
        }
        const reason = line.startsWith('BOND') && assumptions.find((a) => a.what.includes(`(${line})`));
        if (reason) {
            reasons.add(reason);
        }
        const key = line.startsWith('BOND') ? line : means;
        const group = groups.get(key) ?? { means, basis: reason?.basis, lines: [] };
        group.lines.push(line);
        groups.set(key, group);
    }
    const atoms = [
        { line: `MULT × ${count('MULT')}`, means: 'Element, hybridisation and multiplicity (attached hydrogens) of each atom' },
        { line: `HSQC × ${count('HSQC')}`, means: 'One-bond C–H connectivities' },
    ].filter(({ line }) => !line.endsWith(' 0'));

    return { rules: [...atoms, ...[...groups.values()].map(({ lines, ...rest }) => ({ ...rest, line: lines.join('; ') }))], assumed: assumptions.filter((a) => !reasons.has(a)) };
}

const LIMITS = { limit_reached: 'or more, stopped at the limit', timeout: 'stopped at the time limit', failed: 'failed' };

/** How many structures a run or a round found. */
export function foundBy({ count, outcome, seconds }) {
    if (seconds === null) {
        return 'unknown, stopped before it finished';
    }
    if (outcome === 'failed' || (outcome === 'timeout' && !count)) {
        return `unknown, ${LIMITS[outcome]}`;
    }

    return [count ? count.toLocaleString('en') : 'no', LIMITS[outcome] ?? (count === 1 ? 'structure' : 'structures')].join(' ');
}

/** The lines of an input, marked with + if new and followed by those taken out since `before`. Changed comments do not count, and lines with nothing but a comment are left out. */
export function compareInputs(input, previous) {
    const [lines, before] = [input, previous].map((all) => all?.filter(command));
    if (!before) {
        return lines.map((text) => ({ text, change: '' }));
    }
    const [now, then] = [lines, before].map((all) => new Set(all.map(command)));

    return [...lines.map((text) => ({ text, change: then.has(command(text)) ? '' : '+' })), ...before.filter((text) => !now.has(command(text))).map((text) => ({ text, change: '-' }))];
}

/** The shifts that AILSA gave to the atoms, in the form of the browser's other signals. */
export const signalsOf = ({ signals }, sample) => signals.map((signal) => ({ ...signal, sample, origin: 'ailsa', status: 'good' }));

/** The correlations that AILSA used, in the form of `correlate`. The hydrogen shift is not always noted; then it is that of the atom, if it has only one. */
export function correlationsOf({ correlations, molfile }, signals, sample) {
    if (!molfile) {
        return { sure: [], ambiguous: [], unmatched: [] };
    }
    const molecule = Molecule.fromMolfile(molfile);
    const shift = (atoms) => {
        const shifts = signals.filter((s) => s.nucleus === '1H' && atoms.some((n) => s.atoms.includes(n))).map((s) => s.shift);

        return shifts.length === 1 ? shifts[0] : null;
    };
    const all = correlations.map(({ type, from, to, at: [x, y] }, index) => ({
        key: `${type} ${index}`,
        type,
        pairs: from.flatMap((a) => to.map((b) => ({ from: [a], to: [b], ...closest(molecule, type, [a], [b]) }))),
        origins: new Set(['ailsa']),
        peaks: [{ type, sample, at: [x ?? shift(from), y ?? (type === 'COSY' ? shift(to) : null)] }],
    }));

    return { sure: all.filter((c) => c.pairs.length === 1), ambiguous: all.filter((c) => c.pairs.length > 1), unmatched: [] };
}
