/** What the quick check compared in one spectrum: numbers, and where its lines stand on one ppm axis. */

const LEAST = { '13C': 25, '1H': 1.5 }; // ppm on the axis
const STEPS = { '13C': [5, 10, 20, 50], '1H': [0.5, 1, 2, 5] };

/** The worst first, then those whose authors' assignments are doubtful. */
const ORDER = ['does not fit', 'look at it', 'fits', 'cannot tell'];
export const isDoubtful = ({ authors }) => ['review', 'inconsistent'].includes(authors?.result);
export const worstFirst = (samples) => [...samples].sort((a, b) => ORDER.indexOf(a.verdict) - ORDER.indexOf(b.verdict) || isDoubtful(b) - isDoubtful(a));

/** How well a signal agrees with its prediction, as the check says it. */
export const MATCHES = {
    match: { name: 'match', color: '#16a34a' },
    borderline: { name: 'borderline', color: '#f59e0b' },
    mismatch: { name: 'mismatch', color: '#dc2626' },
    missing: { name: 'not found', color: '#6b7280' },
    impossible: { name: 'not predicted', color: '#d1d5db' },
};

/** { match: 8, borderline: 1 } as "8 of 9 atoms match, 1 borderline", with the parts of a bar. */
export function sharesOf(counts) {
    const parts = Object.entries(MATCHES).flatMap(([key, look]) => (counts[key] ? [{ key, ...look, count: counts[key] }] : []));
    const total = parts.reduce((sum, { count }) => sum + count, 0);

    return {
        parts: parts.map((part) => ({ ...part, width: `${(100 * part.count) / total}%` })),
        text: [`${counts.match ?? 0} of ${total} atoms match`, ...parts.filter(({ key }) => key !== 'match').map(({ count, name }) => `${count} ${name}`)].join(', '),
    };
}

const WORST = ['mismatch', 'missing', 'borderline'];

/** Colours for the atoms that do not match: the worst that is said of an atom, or of its hydrogens. */
export function discsOf(signals) {
    const of = [...WORST].reverse().flatMap((match) => signals.filter((s) => s.match === match).flatMap(({ atoms }) => atoms.map((n) => [n, `${MATCHES[match].color}73`])));

    return new Map(of);
}

/** Why the program decided so, beyond the numbers, which stand beside it: "too few peaks: 3 of 9 expected signals found, …" as "Too few peaks". */
export function remarkOf(reason) {
    const text = reason.replace(/\d+ of \d+ expected signals found, \d+ of \d+ peaks unexplained(, but on average [\d.]+ ppm away)?/, (_, off) => (off ? 'the mean deviation is high' : '')).replace(/[:.\s]+$/, '');

    return text && `${text[0].toUpperCase()}${text.slice(1)}`;
}

/**
 * The lines of one result, from the left edge (0) to the right edge (100), high shifts on the left.
 *
 * @param {object} result { nucleus, moved, peaks, unexplained }, shifts as the spectrum shows them
 * @param {object[]} signals those the check looked for in this spectrum
 */
export function plotOf({ nucleus, moved, peaks, unexplained }, signals) {
    const corrected = (shift) => shift + moved; // the predictions are on the right scale
    const shifts = [...peaks, ...signals.flatMap((s) => (s.shift === null ? [] : [s.shift]))].map(corrected).concat(signals.map((s) => s.predicted));
    if (!shifts.length) {
        return null;
    }
    const [low, high] = [Math.min(...shifts), Math.max(...shifts)];
    const room = Math.max((high - low) * 0.06, (LEAST[nucleus] - (high - low)) / 2);
    const [from, to] = [low - room, high + room];
    const x = (ppm) => Math.round(((to - ppm) / (to - from)) * 10_000) / 100;
    const step = STEPS[nucleus].find((s) => (to - from) / s <= 9) ?? STEPS[nucleus].at(-1);
    const ticks = Array.from({ length: Math.floor(to / step) - Math.ceil(from / step) + 1 }, (_, i) => (Math.ceil(from / step) + i) * step);
    const odd = new Set(unexplained);

    return {
        ticks: ticks.map((ppm) => ({ ppm, x: x(ppm) })).filter((tick) => tick.x > 3 && tick.x < 97), // the numbers need room
        observed: [...new Set([...peaks, ...signals.flatMap((s) => (s.shift === null ? [] : [s.shift]))])].map((shift) => ({ shift, x: x(corrected(shift)), odd: odd.has(shift) })),
        predicted: signals.map((signal) => ({ signal, x: x(signal.predicted), to: signal.shift === null ? null : x(corrected(signal.shift)) })),
    };
}
