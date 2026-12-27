/** Peaks of atoms, and where they lie in what NMRium shows. */

/** The signals of one atom, counted from 0. */
export const signalsAt = (signals, atom) => (atom === null ? [] : (signals ?? []).filter((s) => s.atoms.includes(atom)));

/**
 * What NMRium shows: the nuclei of its axes, and the samples of the visible spectra.
 *
 * @param {object} state from NMRium's onChange
 * @param {Map<string, string>} owners from the id of a spectrum to its sample
 */
export function viewOf(state, owners) {
    const tab = state.view?.spectra?.activeTab ?? '';
    const visible = (state.data?.spectra ?? []).filter((s) => [s.info.nucleus].flat().join(',') === tab && s.display?.isVisible !== false);

    return { nuclei: tab.split(',').filter(Boolean), samples: new Set(visible.map((s) => owners.get(s.id))) };
}

/**
 * From ppm to pixels, read off the ticks of an axis. That follows every zoom.
 *
 * @param {Array<[number, number]>} ticks ppm and pixel
 * @returns {((ppm: number) => number)|null}
 */
export function scaleOf(ticks) {
    if (ticks.length < 2) {
        return null;
    }
    const sorted = [...ticks].sort((a, b) => a[0] - b[0]);
    const [ppm, pixel] = sorted[0];
    const [ppmEnd, pixelEnd] = sorted.at(-1);

    return ppmEnd === ppm ? null : (value) => pixel + ((value - ppm) * (pixelEnd - pixel)) / (ppmEnd - ppm);
}

const LISTED = 3;

/** One line for each nucleus and origin, such as "13C 158.58 ppm (NPQEPTJ34)". */
export function describe(signals) {
    const groups = new Map();
    for (const signal of signals) {
        const key = `${signal.nucleus}|${signal.origin}`;
        groups.set(key, [...(groups.get(key) ?? []), signal]);
    }

    return [...groups.values()].map((group) => {
        const [{ nucleus, origin }] = group;
        const placed = group.filter((s) => s.shift !== null);
        const shown = placed.slice(0, LISTED).map((s) => {
            const value = s.shift.toFixed(nucleus === '1H' ? 2 : 1);

            return `${value} ppm (${s.sample}${s.status === 'far' ? ', uncertain' : ''})`;
        });
        const more = placed.length > LISTED ? ` and ${placed.length - LISTED} more` : '';
        const hidden = group.some((s) => s.status === 'under solvent') ? 'may lie under the solvent' : 'no peak found';

        return { key: `${nucleus} ${origin}`, nucleus, origin, text: shown.length ? shown.join(', ') + more : hidden };
    });
}
