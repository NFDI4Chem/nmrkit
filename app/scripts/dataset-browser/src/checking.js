/** The compounds that a person should compare with their spectra, and what people found. */

import { isNewcomer } from './account.js';
import { VERDICT_NAMES } from './filters.js';

/** The lists to work through: [name, label, whether a compound's status belongs to it]. */
export const QUEUES = [
    ['all', 'All to review', (status) => Boolean(status.doubts) || status.check === 'does not fit' || status.check === 'look at it'],
    ['doubtful', 'Questionable samples', (status) => Boolean(status.doubts)],
    ['does not fit', VERDICT_NAMES['does not fit'], (status) => status.check === 'does not fit'],
    ['look at it', VERDICT_NAMES['look at it'], (status) => status.check === 'look at it'],
];

export const VERDICTS = { correct: 'Correct', wrong: 'Incorrect', unsure: 'Uncertain' };

const rankOf = (status) => status.doubts?.[0].rank ?? Infinity;

/**
 * The ids of the compounds in one of QUEUES: doubtful samples in the order of their list, then what
 * does not fit, then the rest, the worst first.
 *
 * @param {Array<{ id: string, unknown: boolean }>} groups from groupByCompound
 * @param {object} status from the server, by compound
 */
export function queueOf(groups, status, name) {
    const belongs = QUEUES.find(([key]) => key === name)[2];
    const mismatch = (s) => s.check === 'does not fit';

    return groups
        .filter((g) => !g.unknown && status[g.id] && belongs(status[g.id]))
        .map((g) => [g.id, status[g.id]])
        .sort(([a, s], [b, t]) => (rankOf(s) === rankOf(t) ? 0 : rankOf(s) - rankOf(t)) || mismatch(t) - mismatch(s) || t.worst - s.worst || (a < b ? -1 : 1))
        .map(([id]) => id);
}

/** Whether a check was made for another structure than the compound has now. */
export const isOutdated = (check, inchikey) => Boolean(check.inchikey && inchikey && check.inchikey !== inchikey);

/** The verdict on a compound: your own, or else what others found, without newcomers; 'open' if nobody has checked its present structure. */
export function verdictOn(checks, me, id, inchikey) {
    const { [me]: mine, ...others } = checks[id] ?? {};
    const valid = [mine, ...Object.entries(others).flatMap(([person, check]) => (isNewcomer(person) ? [] : [check]))].filter((check) => check && !isOutdated(check, inchikey));

    return valid[0]?.verdict ?? 'open';
}

/** The next id that nobody has checked, after `id` and then from the start; undefined if there is none. */
export function nextOpen(ids, id, isOpen) {
    const at = ids.indexOf(id);

    return [...ids.slice(at + 1), ...ids.slice(0, Math.max(at, 0))].find(isOpen);
}

/**
 * The 1D spectrum to look at first: of a doubtful sample, with a nucleus that does not fit.
 *
 * @param {Array<object>} spectra in the order to offer them
 * @param {object|null} check the conclusion of the quick check, with its samples
 * @param {Array<{ sample: string }>} doubts
 */
export function firstToCheck(spectra, check, doubts = []) {
    const misfits = ({ sample, nuclei }) => check?.samples.some((s) => s.sample === sample && s.results.some((r) => r.nucleus === nuclei && !['fits', 'cannot tell'].includes(r.verdict)));
    const doubted = ({ sample }) => doubts.some((d) => d.sample === sample);
    const points = (spectrum) => (doubted(spectrum) ? 2 : 0) + (misfits(spectrum) ? 1 : 0);

    return spectra.reduce((best, spectrum) => (best && points(best) >= points(spectrum) ? best : spectrum), undefined);
}

export const GOAL = 20; // compounds a day
/** Names of the levels, and how many checked compounds they take. */
export const LEVELS = [
    ['Singlet', 0],
    ['Doublet', 10],
    ['Triplet', 50],
    ['Quartet', 150],
    ['Quintet', 400],
    ['Sextet', 1000],
    ['Septet', 2500],
    ['Multiplet', 5000],
];

const dayOf = (date) => `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`; // where the person is

/** What a person has done. Every verdict counts the same, so that nobody has a reason to guess. */
export function progressOf(checks, me, now = new Date()) {
    const mine = Object.values(checks).flatMap((people) => (people[me] ? [dayOf(new Date(people[me].at))] : []));
    const days = new Set(mine);
    const day = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 12);
    const today = mine.filter((d) => d === dayOf(day)).length;
    let streak = 0;
    if (!today) {
        day.setDate(day.getDate() - 1); // today can still be added
    }
    while (days.has(dayOf(day))) {
        streak += 1;
        day.setDate(day.getDate() - 1);
    }
    const level = LEVELS.findLastIndex(([, from]) => mine.length >= from);

    return { total: mine.length, today, streak, level: LEVELS[level][0], next: LEVELS[level + 1] ?? null };
}

/** How many compounds each person has checked, the most first. */
export function peopleOf(checks) {
    const counts = new Map();
    for (const person of Object.values(checks).flatMap(Object.keys)) {
        counts.set(person, (counts.get(person) ?? 0) + 1);
    }

    return [...counts].map(([name, count]) => ({ name, count })).sort((a, b) => b.count - a.count || (a.name < b.name ? -1 : 1));
}
