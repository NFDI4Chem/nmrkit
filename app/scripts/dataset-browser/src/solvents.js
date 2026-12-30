/** Which solvent a spectrum was measured in, and where the solvent's own signals lie. */
import { ref } from 'vue';

export const NOT_RECORDED = 'Not recorded';

/**
 * Spectrometers write the same solvent in many ways, and TopSpin's list says "DMSO" for DMSO-d6.
 * The ranges are those of the quick check, in ppm: [from, to, what]. Water moves with the
 * temperature and with what is dissolved.
 */
const SOLVENTS = [
    // Mixtures with water first: their names also contain the name of a single solvent.
    ['H2O + D2O', /h2o.*d2o|d2o.*h2o/, { '1H': [[4.6, 4.9, 'water']] }],
    ['CH3OH + D2O', /(ch3oh|meoh|methanol).*d2o/, { '1H': [[3.26, 3.36], [4.6, 5, 'water']], '13C': [[47.8, 50.2]] }],
    ['CDCl3', /cdcl3|chloroform/, { '1H': [[7.2, 7.32], [1.5, 1.66, 'water']], '13C': [[76.3, 78]] }],
    ['DMSO-d6', /dmso|dimethylsul|\(cd3\)2so/, { '1H': [[2.44, 2.58], [3.25, 3.45, 'water']], '13C': [[38.6, 41]] }],
    ['CD3OD', /cd3od|meod|meoh|methanol/, { '1H': [[3.26, 3.36], [4.7, 5, 'water']], '13C': [[47.8, 50.2]] }],
    ['CD2Cl2', /cd2cl2|dichloromethane|methylenechlorid/, { '1H': [[5.28, 5.36], [1.48, 1.58, 'water']], '13C': [[53, 54.7]] }],
    ['CD3CN', /cd3cn|acetonitril/, { '1H': [[1.9, 1.98], [2.08, 2.18, 'water']], '13C': [[0.4, 2.2], [117.6, 119]] }],
    ['Acetone-d6', /aceton/, { '1H': [[2, 2.12], [2.78, 2.9, 'water']], '13C': [[28.6, 31], [205, 207.5]] }],
    ['Pyridine-d5', /pyr|c5d5n/, { '1H': [[8.65, 8.8], [7.5, 7.65], [7.15, 7.28], [4.8, 5.1, 'water']], '13C': [[122.5, 125], [134.6, 137], [148.9, 151]] }],
    ['C6D6', /c6d6$|benzene/, { '1H': [[7.1, 7.22], [0.36, 0.46, 'water']], '13C': [[127.2, 129]] }],
    ['THF-d8', /thf|tetrahydrofuran/, { '1H': [[1.68, 1.8], [3.54, 3.64], [2.4, 2.52, 'water']], '13C': [[24.2, 26.2], [66.2, 68.3]] }],
    ['Toluene-d8', /^tol/, { '1H': [[2.04, 2.14], [6.9, 7.14]], '13C': [[19.6, 21.2], [124.8, 129.6], [137, 138.2]] }],
    ['DMF-d7', /dmf|dimethylformamid/, { '1H': [[2.7, 2.98], [7.98, 8.08], [3.4, 3.55, 'water']], '13C': [[29, 30.6], [34, 35.8], [162.2, 164]] }],
    ['D2O', /d2o|deuteriumoxide|^water/, { '1H': [[4.6, 4.9, 'water']] }],
    ['H2O', /^h2o/, { '1H': [[4.6, 4.9, 'water']] }],
];

/** In these the water exchanges its hydrogens for deuterium. */
const EXCHANGING = new Set(['D2O', 'CD3OD', 'CH3OH + D2O']);

/** The name with small numbers: CDCl₃, DMSO-d₆. */
export const written = (solvent) => solvent.replace(/(?<=[A-Za-z])\d/g, (digit) => String.fromCharCode(0x2080 + Number(digit)));

/** One name for each solvent, however the spectrometer wrote it. */
export function solventOf(recorded) {
    const plain = String(recorded ?? '').toLowerCase().replace(/[\s_<>-]/g, '');
    if (!plain || plain === 'none') {
        return NOT_RECORDED;
    }

    return SOLVENTS.find(([, pattern]) => pattern.test(plain))?.[0] ?? String(recorded).trim();
}

/** The solvents of a compound's spectra with the number of spectra in each, the most frequent first. */
export function solventsOf(samples) {
    const found = new Map();
    for (const { spectra } of samples) {
        for (const { solvent } of spectra) {
            found.set(solvent, (found.get(solvent) ?? 0) + 1);
        }
    }

    return [...found].map(([name, spectra]) => ({ name, spectra })).sort((a, b) => b.spectra - a.spectra || a.name.localeCompare(b.name));
}

/** The samples with only their spectra in one solvent; all of them if there is no choice. */
export const inSolvent = (samples, solvent) =>
    solvent ? samples.map((s) => ({ ...s, spectra: s.spectra.filter((spectrum) => spectrum.solvent === solvent) })).filter((s) => s.spectra.length) : samples;

/**
 * Where to expect the solvent in the spectra on the screen.
 *
 * @param {Array<{ sample: string, solvent: string }>} spectra
 * @param {string[]} nuclei of the axes
 * @param {(sample: string, nucleus: string) => number} moved what has to be added to the
 *   sample's scale to put its solvent in the right place
 */
export function solventBands(spectra, nuclei, moved) {
    const several = new Set(spectra.map(({ solvent }) => solvent).filter((name) => SOLVENTS.some(([known]) => known === name))).size > 1;
    const found = new Map();
    for (const { sample, solvent } of spectra) {
        const ranges = SOLVENTS.find(([name]) => name === solvent)?.[2] ?? {};
        for (const nucleus of new Set(nuclei)) {
            for (const [low, high, what] of ranges[nucleus] ?? []) {
                const off = moved(sample, nucleus);
                const band = { nucleus, from: low - off, to: high - off, what, solvent, off };
                found.set(`${nucleus} ${solvent} ${low} ${off}`, band);
            }
        }
    }

    // Where the bands of several solvents or samples overlap, one band stands for all of them.
    const joined = [];
    for (const band of [...found.values()].sort((a, b) => a.nucleus.localeCompare(b.nucleus) || a.from - b.from)) {
        const last = joined.at(-1);
        if (last?.nucleus === band.nucleus && band.from <= last.to) {
            last.to = Math.max(last.to, band.to);
            last.of.push(band);
        } else {
            joined.push({ nucleus: band.nucleus, from: band.from, to: band.to, of: [band] });
        }
    }

    return joined.map(({ nucleus, from, to, of }) => ({
        key: `${nucleus} ${from}`,
        nucleus,
        from,
        to,
        name: namesIn(of, several ? shortName : fullName),
        off: of.map(({ off }) => off).find(Boolean) ?? 0,
    }));
}

/** What a band stands for. Only what is nowhere at its usual place counts as shifted. */
const namesIn = (bands, nameOf) => [...new Set(bands.map(nameOf))].map((name) => (bands.some((b) => nameOf(b) === name && !b.off) ? name : `${name} (shifted)`)).join(' / ').replace(/(?<=(HDO|H₂O) in [^/]*) \/ \1 in /g, ', ');
const isOwn = ({ what, solvent }) => !what || solvent === 'H2O' || solvent === 'H2O + D2O';
const waterIn = (solvent) => (EXCHANGING.has(solvent) ? 'HDO' : 'H₂O');
const fullName = (band) => (isOwn(band) ? `Solvent (${band.what ? 'H₂O' : written(band.solvent)})` : `Residual water (${waterIn(band.solvent)})`);
/** With spectra in several solvents on the screen, water has to say in which solvent it is. */
const shortName = (band) => `${isOwn(band) ? (band.what ? 'H₂O' : written(band.solvent)) : `${waterIn(band.solvent)} in ${written(band.solvent)}`}`;

/** Whether to highlight the solvent; stays as chosen from one compound to the next. */
export const highlighting = ref(false);

/** Calculations by solvent, those in a solvent of the measured spectra first. */
export function bySolvent(jobs, measured) {
    const rows = new Map();
    for (const job of jobs) {
        rows.set(job.solvent, [...(rows.get(job.solvent) ?? []), job]);
    }

    return [...rows]
        .map(([solvent, found]) => ({ solvent, here: measured.has(solvent), jobs: found.sort((a, b) => b.method.localeCompare(a.method)) }))
        .sort((a, b) => b.here - a.here || a.solvent.localeCompare(b.solvent));
}
