/** Compounds proposed for samples by comparing their peaks with lists of known compounds, and what people make of them. */
import { stateOf } from './reviewing.js';

export const OWN_PAPER = 'own paper';

/** The lists to work through: [name, label, whether a match belongs to it]. */
export const QUEUES = [
    ['all', 'All', () => true],
    ['paper', 'From the sample’s own paper', (match) => match.where === OWN_PAPER],
    ['elsewhere', 'From other papers or samples', (match) => match.where !== OWN_PAPER],
];

export const VIEWS = {
    todo: ['Not reviewed by you', (match, review) => !review?.mine],
    one: ['Waiting for a second confirmation', (match, review) => !review?.mine && stateOf(match, review) === 'partly'],
    mine: ['Reviewed by you', (match, review) => Boolean(review?.mine)],
    confirmed: ['Confirmed', (match, review) => stateOf(match, review) === 'correct'],
    disputed: ['Disputed', (match, review) => stateOf(match, review) === 'split'],
};

/** The samples of a list in one view, in the order of the server: the safest first. */
export function chosenMatches(matches, reviews, queue, view) {
    const belongs = QUEUES.find(([name]) => name === queue)[2];

    return matches.filter((match) => belongs(match) && VIEWS[view][1](match, reviews[match.sample])).map(({ sample }) => sample);
}

/** Where the list comes from: { text, link }. Our samples have ids such as N2345678A, papers have DOIs. */
export const originOf = ({ origin }) =>
    /^N[0-9A-Z]{8}$/.test(origin) ? { text: `our sample ${origin}`, link: `#${origin}`, outside: false } : { text: origin, link: `https://doi.org/${origin}`, outside: true };

/** The evidence in rows: [what, value]. */
export function evidenceOf({ carbon, proton, predicted, formula_agrees: agrees }) {
    return [
        ['¹³C shifts of the list found', `${carbon.found} of ${carbon.listed}`],
        ['¹³C peaks of the sample explained', `${carbon.explained} of ${carbon.peaks}`],
        ['Mean ¹³C deviation', `${carbon.deviation.toFixed(3)} ppm${Math.abs(carbon.offset) >= 0.05 ? `, after an offset of ${carbon.offset.toFixed(2)}` : ''}`],
        ...(proton ? [['¹H signals of the list found', `${proton.found} of ${proton.listed}`]] : []),
        ...(predicted ? [['Mean deviation from predicted ¹³C shifts', `${predicted.deviation} ppm`]] : []),
        ...(agrees === null || agrees === undefined ? [] : [['Formula read from the paper', agrees ? 'agrees' : 'differs']]),
    ];
}
