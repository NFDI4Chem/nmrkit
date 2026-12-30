/** Peaks of atoms, and where they lie in what NMRium shows. */

/** The signals of one atom, counted from 0. */
export const signalsAt = (signals, atom) => (atom === null ? [] : (signals ?? []).filter((s) => s.atoms.includes(atom)));

/**
 * What NMRium shows: the nuclei of its axes, and the visible spectra with their samples and solvents.
 *
 * @param {object} state from NMRium's onChange
 * @param {Map<string, { sample: string, solvent: string }>} owners from the id of a spectrum
 */
export function viewOf(state, owners) {
    const tab = state.view?.spectra?.activeTab ?? '';
    const visible = (state.data?.spectra ?? []).filter((s) => [s.info.nucleus].flat().join(',') === tab && s.display?.isVisible !== false);

    const spectra = visible.map((s) => owners.get(s.id)).filter(Boolean);

    return { nuclei: tab.split(',').filter(Boolean), spectra, samples: new Set(spectra.map((s) => s.sample)) };
}

/** The ids of the spectra on the screen: the visible 1D ones, but one of the 2D ones. */
export function shownIn(state) {
    const { activeTab = '', activeSpectra = {} } = state.view?.spectra ?? {};
    if (activeTab.includes(',')) {
        return new Set((activeSpectra[activeTab] ?? []).filter((s) => s.selected).map((s) => s.id));
    }

    return new Set((state.data?.spectra ?? []).filter((s) => s.info.nucleus === activeTab && s.display?.isVisible !== false).map((s) => s.id));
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

const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    const half = (sorted.length - 1) / 2;

    return sorted.length ? (sorted[Math.floor(half)] + sorted[Math.ceil(half)]) / 2 : null;
};

/**
 * The axes of the spectrum on the screen: where their ticks lie, relative to the element that NMRium fills.
 *
 * @param {HTMLElement} host
 */
export function axesOf(host) {
    const origin = host.getBoundingClientRect();
    const found = new Map();
    for (const label of host.querySelectorAll('[data-testid=axis-primary-tick-label]')) {
        const axis = label.closest('.axis');
        const { e, f } = label.getScreenCTM();
        found.set(axis, [...(found.get(axis) ?? []), { ppm: Number(label.textContent.replace('\u2212', '-')), x: e - origin.x, y: f - origin.y }]);
    }

    return [...found].map(([axis, ticks]) => {
        const chart = axis.ownerSVGElement.getBoundingClientRect();
        const across = Math.abs(ticks[0].x - ticks.at(-1).x) > Math.abs(ticks[0].y - ticks.at(-1).y);

        return {
            across,
            ticks: ticks.map((t) => [t.ppm, across ? t.x : t.y]),
            scale: scaleOf(ticks.map((t) => [t.ppm, across ? t.x : t.y])),
            box: { left: chart.left - origin.x, top: chart.top - origin.y, right: chart.right - origin.x, bottom: chart.bottom - origin.y },
        };
    });
}

/**
 * One row for each signal of the structure: the same atoms and nucleus, over all samples.
 * 13C first, and from high to low shift.
 */
export function peakRows(signals) {
    const place = (row) => row.predicted ?? row.author.shift ?? row.user.shift ?? row.ailsa.shift;
    const rows = new Map();
    for (const signal of signals) {
        const key = `${signal.nucleus} ${signal.atoms.join(' ')}`;
        if (!rows.has(key)) {
            rows.set(key, { key, nucleus: signal.nucleus, atoms: signal.atoms, predicted: null, signals: [] });
        }
        const row = rows.get(key);
        row.predicted ??= signal.predicted ?? null;
        row.signals.push(signal);
    }
    const of = (row, origin) => {
        const found = row.signals.filter((s) => s.origin === origin && s.shift !== null);

        return { shift: median(found.map((s) => s.shift)), count: found.length, off: median(found.map((s) => s.off ?? Math.abs(s.shift - row.predicted))) };
    };

    return [...rows.values()]
        .map((row) => {
            const author = of(row, 'author');
            const check = of(row, 'quick check');
            const user = of(row, 'user');
            const ailsa = of(row, 'ailsa');

            return { ...row, author, check, user, ailsa, off: row.predicted === null ? null : (user.off ?? check.off ?? ailsa.off ?? author.off) };
        })
        .sort((a, b) => a.nucleus.localeCompare(b.nucleus) || place(b) - place(a));
}

const LISTED = 3;

/** One line for each nucleus and origin, such as "13C 158.58 ppm (NPQEPTJ34)". */
export function describe(signals) {
    const groups = new Map();
    for (const signal of signals.filter((s) => s.status !== 'replaced')) {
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
