/** Opens the samples of a compound and brings their spectra together for NMRium. */
import { markRaw } from 'vue';
import { loadBagMetadata } from '@viewer/bag/metadata.js';
import { prepareLocalNmriumFiles } from '@viewer/nmrium/loadLocal.js';
import { loadFile, loadFiles } from './api.js';
import { experimentsOf, onlyExperiment, onlyStored, remoteBag, withoutPictures, withoutRaw } from './bag.js';
import { collectionName } from './collections.js';
import { processAsStored } from './processing.js';
import { solventOf } from './solvents.js';

const AT_ONCE = 5; // requests or spectra in progress together
const BUDGET = 300e6; // bytes of spectra that open without asking
const COLORS = ['#c10020', '#0b5fa5', '#2e7d32', '#e07000', '#6a3d9a', '#00838f', '#ad1457', '#5d4037', '#558b2f', '#283593'];

/** Run `work` for every item, a few at a time. */
export async function eachOf(items, work) {
    let next = 0;
    await Promise.all(
        Array.from({ length: Math.min(AT_ONCE, items.length) }, async () => {
            while (next < items.length) {
                const index = next;
                next += 1;
                await work(items[index], index);
            }
        }),
    );
}

export const sizeOf = (thing) => (thing.files ?? thing).entries.reduce((sum, entry) => sum + entry.size, 0);

const recordedSolvent = ({ variables }) => [variables.find((v) => v.name?.toLowerCase() === 'nmr solvent')?.value].flat()[0];

/** A sample with its bag and spectra. One that cannot be read must not stop the others. */
export async function openSample(row) {
    const { id } = row;
    try {
        const bag = remoteBag(id, await loadFiles(id), (path) => loadFile(id, path));
        const metadata = await loadBagMetadata(withoutPictures(bag));
        const spectra = experimentsOf(bag, metadata.datasets, row.not_in_viewer, row.doubtful_phase).map((experiment) => ({
            ...experiment,
            sample: id,
            solvent: solventOf(recordedSolvent(experiment) || (row.solvent.includes(';') ? '' : row.solvent)),
            files: onlyExperiment(bag, experiment.path),
            nmrium: metadata.nmriumParsed,
        }));

        return { id, row, bag, metadata, spectra };
    } catch (e) {
        return { id, row, bag: null, metadata: null, spectra: [], error: e.message };
    }
}

/** 1D before 2D, and 1H before 13C before the rest, so that NMRium starts with the 1H spectra. */
export function inOrder(spectra) {
    const rank = ({ nuclei }) => (nuclei.includes('-') ? 3 : ['1H', '13C'].indexOf(nuclei) + 1 || 2.5);

    return [...spectra].sort((a, b) => rank(a) - rank(b));
}

/** Split into what opens at once and what is too much. The first spectrum always opens. */
export function withinBudget(spectra, budget = BUDGET) {
    let used = 0;
    const now = [];
    const later = [];
    for (const spectrum of spectra) {
        const size = sizeOf(withoutRaw(spectrum.files));
        if (now.length && used + size > budget) {
            later.push(spectrum);
        } else {
            used += size;
            now.push(spectrum);
        }
    }

    return [now, later];
}

export async function loadSpectrum({ files, nmrium, path, sample, solvent, title, label }, withRaw = false) {
    const result = await prepareLocalNmriumFiles(withRaw ? files : withoutRaw(files), onlyStored(nmrium, path));
    processAsStored(result.state, nmrium, path);
    for (const spectrum of result.state?.data?.spectra ?? []) {
        const name = `${sample} ${title} ${label}`;
        spectrum.info = { ...spectrum.info, name };
        spectrum.originalInfo &&= { ...spectrum.originalInfo, name }; // NMRium starts from this one
    }

    return { ...result, sample, solvent };
}

/**
 * One NMRium state with the spectra of several results.
 *
 * @param {Array<object>} results from loadSpectrum, each with a state
 * @returns {object|null} also `owners`, from the id of a spectrum to its sample and solvent
 */
export function combine(results) {
    if (!results.length) {
        return null;
    }
    const [first] = results;
    const spectra = results.flatMap((r) => r.state.data.spectra);
    const used = new Map(); // spectra with the same axes lie on top of each other, so number the colours by axes
    const coloured = spectra.map((spectrum) => {
        if (spectrum.info.dimension === 2) {
            return spectrum;
        }
        const index = used.get(spectrum.info.nucleus) ?? 0;
        used.set(spectrum.info.nucleus, index + 1);

        return { ...spectrum, display: { ...spectrum.display, color: COLORS[index % COLORS.length] } };
    });

    const owners = new Map(results.flatMap((r) => r.state.data.spectra.map(({ id }) => [id, { sample: r.sample, solvent: r.solvent }])));

    return markRaw({ ...first, owners, state: markRaw({ ...first.state, data: { ...first.state.data, spectra: coloured }, view: { spectra: { activeTab: first.state.data.spectra[0].info.nucleus } } }) });
}

/** Whether NMRium can show the spectrum next to others. */
export const canJoin = ({ path, closed, unsplit }) => Boolean(path) && !closed && !unsplit;

const RAISED = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

/** "1H-13C" as "¹H-¹³C". */
export const isotopes = (nuclei) => nuclei.replace(/\d/g, (digit) => RAISED[digit]);

/** The kinds of spectra, 1H first, each with its spectra by sample. */
export function typesOf(spectra) {
    const types = new Map();
    for (const spectrum of inOrder(spectra)) {
        const { title, technique, nuclei, sample } = spectrum;
        if (!types.has(title)) {
            const name = technique || isotopes(nuclei) || title;
            types.set(title, { title, name, nuclei: technique ? isotopes(nuclei) : '', spectra: [], bySample: new Map() });
        }
        const type = types.get(title);
        type.spectra.push(spectrum);
        type.bySample.set(sample, [...(type.bySample.get(sample) ?? []), spectrum]);
    }

    return [...types.values()];
}

/** Where a sample comes from and how it was measured, such as "nmrXiv, CDCl3, 600 MHz". */
export function sampleFacts({ collection, solvent, proton_mhz: mhz }) {
    const list = (value) => String(value || '').split(';').filter(Boolean).join(' and ');

    return [collectionName(collection), list(solvent), mhz && `${list(mhz)} MHz`].filter(Boolean).join(', ');
}
