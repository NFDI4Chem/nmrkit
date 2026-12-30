/** Brings what Nutmeg calculated together with what was measured. */
import { markRaw } from 'vue';
import { predictedState } from './predictedSpectra.js';
import { isotopes } from './spectra.js';

export const CALCULATION = 'Nutmeg'; // where a measured signal names its sample

/** The solvent to offer first: Nutmeg's name for the one that was measured in, else for CDCl3. */
export function solventFor(solvents, measured) {
    const names = Object.entries(solvents);

    return measured.flatMap((name) => names.filter(([, theirs]) => theirs === name || (theirs === 'D2O' && name.includes('2O')))).map(([key]) => key)[0] ?? 'chcl3';
}

const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    const half = (sorted.length - 1) / 2;

    return sorted.length ? (sorted[Math.floor(half)] + sorted[Math.ceil(half)]) / 2 : null;
};

/** The measured shift for the `index`th of `count` calculated signals on the same atoms, from high to low. */
function measuredFor(signals, index, count) {
    const best = ['user', 'author', 'quick check'].map((origin) => signals.filter((s) => s.origin === origin)).find((found) => found.length) ?? [];
    const samples = Map.groupBy(best, (s) => s.sample);

    return median(
        [...samples.values()].map((found) => {
            const shifts = found.map((s) => s.shift).sort((a, b) => b - a);

            return shifts.length === count ? shifts[index] : shifts.reduce((sum, shift) => sum + shift, 0) / shifts.length;
        }),
    );
}

/**
 * The rows of the table, 13C first and from high to low shift.
 *
 * @param {object} calculation finished, from the server
 * @param {Array<object>} measured the signals of the page, only those to compare with
 */
export function calculatedRows(calculation, measured) {
    const { signals, on_page: onPage } = calculation;

    return ['13C', '1H'].flatMap((nucleus) =>
        signals[nucleus].map((signal, index) => {
            const atoms = signal.atoms.map((n) => onPage[n]).filter((n) => n !== undefined);
            const same = signals[nucleus].filter((other) => String(other.atoms) === String(signal.atoms));
            const found = measured.filter((s) => s.nucleus === nucleus && s.shift !== null && s.status !== 'replaced' && s.atoms.some((n) => atoms.includes(n)));
            const shift = measuredFor(found, same.indexOf(signal), same.length);
            const own = { nucleus, atoms, shift: signal.shift, sample: CALCULATION, origin: 'calculated', status: 'good' };

            return { key: `${nucleus} ${index}`, nucleus, atoms, members: signal.members, calculated: signal.shift, measured: shift, off: shift === null ? null : signal.shift - shift, signals: [own, ...found] };
        }),
    );
}

/** The mean of the differences, whatever their sign. Null if there is nothing to compare. */
export function meanOff(rows, nucleus) {
    const off = rows.filter((row) => row.nucleus === nucleus && row.off !== null).map((row) => Math.abs(row.off));

    return off.length ? off.reduce((sum, value) => sum + value, 0) / off.length : null;
}

/** The spectra on the page in this solvent, or all of them if there are none. */
export const inThisSolvent = (things, solvent) => {
    const found = things.filter((thing) => thing.solvent === solvent);

    return found.length ? found : things;
};

/**
 * The calculated spectra above the measured 1D ones, for SpectrumViewer.
 *
 * @param {object} calculation finished, from the server
 * @param {string} solvent as the page names it
 * @param {object|null} prepared what the page shows, from combine
 */
export function besideMeasured(calculation, solvent, prepared) {
    const flat = (prepared?.state.data.spectra ?? []).filter((s) => s.info.dimension === 1);
    const shown = new Set(inThisSolvent(flat.map(({ id }) => ({ id, solvent: prepared.owners.get(id)?.solvent })), solvent).map(({ id }) => id));
    const measured = flat.filter(({ id }) => shown.has(id));
    const proton = measured.find((s) => s.info.nucleus === '1H')?.info.originFrequency ?? 400;
    const own = predictedState(calculation, proton, '1H', { word: 'Calculated', sample: CALCULATION });
    if (!own) {
        return null;
    }
    const spectra = [...measured, ...own.state.data.spectra];
    // the buttons above the spectra, one for each nucleus, 1H first
    const groups = [...new Set(['1H', '13C', ...spectra.map((s) => s.info.nucleus)])]
        .map((nucleus) => ({ name: isotopes(nucleus), ids: spectra.filter((s) => s.info.nucleus === nucleus).map(({ id }) => id) }))
        .filter(({ ids }) => ids.length);
    if (!measured.length) {
        return markRaw({ ...own, groups });
    }

    return markRaw({ ...prepared, owners: new Map([...prepared.owners, ...own.owners]), groups, state: markRaw({ ...prepared.state, data: { ...prepared.state.data, spectra } }) });
}
