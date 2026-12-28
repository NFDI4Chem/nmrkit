/** The blind runs of AILSA: how they ended, and how to choose among them. */

export const RESULTS = {
    first: { label: 'Right', color: '#0f766e', chip: 'bg-green-100 text-green-900' },
    lower: { label: 'Right, not first', color: '#d97706', chip: 'bg-amber-100 text-amber-900' },
    wrong: { label: 'Wrong', color: '#b91c1c', chip: 'bg-red-100 text-red-900' },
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

export const share = (count, all) => (all ? `${Math.round((100 * count) / all)}%` : '–');

export function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = sorted.length >> 1;

    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

const ORDERS = {
    case: (a, b) => a.case.localeCompare(b.case, 'en', { numeric: true }),
    size: (a, b) => b.atoms - a.atoms,
    time: (a, b) => b.minutes - a.minutes,
};

export const chosen = (runs, result, order) => runs.filter((run) => !result || run.result === result).sort((a, b) => ORDERS[order](a, b) || ORDERS.case(a, b));

/** "C8H10O2" in parts, to set the numbers low. */
export const formulaParts = (formula) => formula.match(/\d+|\D+/g) ?? [];
