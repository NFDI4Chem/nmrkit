/** Opens the samples of a compound and brings their spectra together for NMRium. */
import { markRaw } from 'vue';
import { loadBagMetadata } from '@viewer/bag/metadata.js';
import { getNmriumCore } from '@viewer/nmrium/loadLocal.js';
import { fileFromPayloadEntry, payloadFileRelativePath } from '@viewer/nmrium/payloadFiles.js';
import { FileCollection } from 'file-collection';
import { loadFile, loadFileLists, loadSeveral } from './api.js';
import { descriptionOf, experimentsOf, fetchTogether, kindOfInfo, onlyExperiment, remoteBag, withoutPictures, storedSpectra, withoutRaw, withoutTuning, withoutUnread } from './bag.js';
import { collectionName } from './collections.js';
import { read } from './readers.js';
import { solventOf } from './solvents.js';

const TOGETHER = 8; // samples whose descriptions come in one request
const AT_ONCE = 6; // requests or spectra in progress together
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

/** The samples with their bags and spectra, in the order of the rows. */
export async function openSamples(rows) {
    if (!rows.length) {
        return [];
    }
    const lists = await loadFileLists(rows.map(({ id }) => id));
    const bags = rows.map(({ id }) => remoteBag(id, lists[id], (path) => loadFile(id, path)));
    const groups = Array.from({ length: Math.ceil(rows.length / TOGETHER) }, (_, i) => bags.slice(i * TOGETHER, (i + 1) * TOGETHER));
    // If this fails, each sample asks for its own files and says what is wrong with them.
    await eachOf(groups, (group) => fetchTogether(group.flatMap((bag) => descriptionOf(bag).entries), loadSeveral).catch(() => {}));

    return Promise.all(rows.map((row, index) => openSample(row, bags[index])));
}

/** A sample with its bag and spectra. One that cannot be read must not stop the others. */
async function openSample(row, bag) {
    const { id } = row;
    try {
        if (!bag.entries.length) {
            throw new Error('There is no bag for this sample');
        }
        const metadata = await loadBagMetadata(withoutPictures(bag));
        const spectra = experimentsOf(bag, metadata.datasets, row.not_in_viewer, row.doubtful_phase, row.doubtful_axis, metadata.nmriumParsed).map((experiment) => ({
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

const LOOK = { bytes: 6e6, spectra: 12 };

/** Those to show before the others are there: some of the first kind, 1H if there is any, small ones before large ones and doubtful ones last. */
export function firstLook(spectra) {
    const kind = inOrder(spectra)[0]?.title;
    const sized = spectra.filter((s) => s.title === kind).map((spectrum) => ({ spectrum, size: sizeOf(withoutRaw(withoutTuning(spectrum.files))) }));
    sized.sort((a, b) => Boolean(a.spectrum.doubtful) - Boolean(b.spectrum.doubtful) || a.size - b.size);
    const chosen = [];
    let used = 0;
    for (const { spectrum, size } of sized) {
        if (!chosen.length || (chosen.length < LOOK.spectra && used + size <= LOOK.bytes)) {
            chosen.push(spectrum);
            used += size;
        }
    }

    return chosen;
}

/** Split into what opens at once and what is too much. The first spectrum always opens. */
export function withinBudget(spectra, budget = BUDGET) {
    let used = 0;
    const now = [];
    const later = [];
    for (const spectrum of spectra) {
        const size = sizeOf(withoutRaw(withoutTuning(spectrum.files)));
        if (now.length && used + size > budget) {
            later.push(spectrum);
        } else {
            used += size;
            now.push(spectrum);
        }
    }

    return [now, later];
}

/** With `fetchSeveral`, the files come from elsewhere than the dataset. */
export async function loadSpectrum({ files, nmrium, path, sample, solvent, title, label, technique, nuclei, fetchSeveral = loadSeveral }, withRaw = false) {
    const measured = withoutTuning(files);
    const wanted = withoutUnread(withRaw ? measured : withoutRaw(measured));
    await fetchTogether(wanted.entries, fetchSeveral);
    const blobs = await Promise.all(wanted.entries.map(async (entry) => ({ path: entry.path, blob: await entry.getBlob() })));
    const own = { nmriumState: { data: { spectra: storedSpectra(nmrium, path) } } }; // the whole file can be large
    const result = await read({ files: blobs, nmrium: own, path });
    const aggregator = new FileCollection();
    await aggregator.appendFileList(blobs.map(({ path: name, blob }) => fileFromPayloadEntry(blob, payloadFileRelativePath(name) ?? name)));
    const spectra = result.state?.data?.spectra ?? [];
    const kinds = spectra.map(({ info }) => kindOfInfo(info));
    // One file can hold all spectra of a sample. Each then goes by what it is, not by what the file is called.
    const isMixed = new Set(kinds.map((kind) => kind.title)).size > 1;
    const named = new Map(isMixed ? spectra.map(({ id }, index) => [id, namesOf(kinds[index])]) : []);
    for (const [index, spectrum] of spectra.entries()) {
        const name = `${sample} ${isMixed ? kinds[index].title : title} ${label}`;
        spectrum.info = { ...spectrum.info, name };
        spectrum.originalInfo &&= { ...spectrum.originalInfo, name }; // NMRium starts from this one
    }

    return { ...result, core: getNmriumCore(), aggregator: markRaw(aggregator), sample, solvent, names: namesOf({ technique, nuclei, title }), named };
}

/** The name of a kind of spectrum, short and with its nuclei. */
const namesOf = ({ technique, nuclei, title }) => [technique || isotopes(nuclei ?? '') || title, `${technique ? `${technique} ` : ''}${isotopes(nuclei ?? '')}`.trim() || title];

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

    // Spectra of one kind belong together, so one button shows them all. Those with other axes cannot be shown together.
    const kinds = new Map();
    for (const { names = [], named, state } of results) {
        for (const spectrum of state.data.spectra) {
            const [short = '', long = short] = named?.get(spectrum.id) ?? names;
            const key = `${long} ${axes(spectrum)}`;
            const kind = kinds.get(key) ?? { short, long, ids: [] };
            kind.ids.push(spectrum.id);
            kinds.set(key, kind);
        }
    }
    const groups = [...kinds.values()].map(({ short, long, ids }, _, all) => {
        const name = all.filter((other) => other.short === short).length > 1 ? long : short;

        return { name, ids };
    });

    // 2D spectra keep NMRium's colours, except the second and later ones of a kind.
    const repeated = new Map(groups.flatMap(({ ids }) => ids.slice(1).map((id, index) => [id, COLORS[index % COLORS.length]])));
    const distinct = coloured.map((spectrum) => {
        const color = spectrum.info.dimension === 2 && repeated.get(spectrum.id);

        return color ? { ...spectrum, display: { ...spectrum.display, positiveColor: color, negativeColor: `${color}80` } } : spectrum;
    });

    const owners = new Map(results.flatMap((r) => r.state.data.spectra.map(({ id }) => [id, { sample: r.sample, solvent: r.solvent }])));

    return markRaw({ ...first, owners, groups, state: markRaw({ ...first.state, data: { ...first.state.data, spectra: distinct }, view: { spectra: { activeTab: first.state.data.spectra[0].info.nucleus } } }) });
}

const axes = ({ info }) => [info.nucleus].flat().join(',');

/** What NMRium shows with only the spectra `ids` on their axes. NMRium draws all visible spectra of its axes, and selects the first of the 2D ones. */
export function showing(state, ids) {
    const chosen = state.data.spectra.filter((s) => ids.includes(s.id));
    const others = state.data.spectra.filter((s) => !ids.includes(s.id));
    const tab = axes(chosen[0]);
    const seen = (spectrum, visible) => ({ ...spectrum, display: { ...spectrum.display, isVisible: visible, ...(spectrum.info.dimension === 2 && { isPositiveVisible: visible, isNegativeVisible: visible }) } });

    return markRaw({
        ...state,
        data: { ...state.data, spectra: [...chosen.map((s) => seen(s, true)), ...others.map((s) => (axes(s) === tab ? seen(s, false) : s))] },
        view: { spectra: { activeTab: tab } },
    });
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

/** The samples by a column of their rows, the largest group first; those without a value come last. */
export function groupSamples(samples, column) {
    const groups = new Map();
    for (const sample of samples) {
        const key = sample.row?.[column] ?? '';
        groups.set(key, [...(groups.get(key) ?? []), sample]);
    }

    return [...groups].map(([key, those]) => ({ key, samples: those })).sort((a, b) => !a.key - !b.key || b.samples.length - a.samples.length);
}
