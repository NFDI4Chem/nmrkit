/** Brings predicted shifts into the form that the drawing of a structure takes. */

export const PREDICTION = 'prediction'; // where a measured signal names its sample

/** @param {object} found the server's answer to /predict */
export function predictedRows(found) {
    return ['13C', '1H'].flatMap((nucleus) =>
        found.signals[nucleus].map((signal, index) => {
            const row = { ...signal, key: `${nucleus} ${index}`, nucleus };

            return { ...row, signals: [{ nucleus, atoms: signal.atoms, shift: signal.shift, sample: PREDICTION, origin: 'predicted', status: 'good' }] };
        }),
    );
}

/** What a prediction rests on, such as "26 compounds: 2 of ours, 25 in nmrshiftdb2". */
export function supportOf({ compounds, origins }) {
    const known = [origins.dataset && `${origins.dataset} of ours`, origins.nmrshiftdb2 && `${origins.nmrshiftdb2} in nmrshiftdb2`].filter(Boolean);

    return `${compounds} ${compounds === 1 ? 'compound' : 'compounds'}${known.length ? `: ${known.join(', ')}` : ''}`;
}
