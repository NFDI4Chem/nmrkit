/** Connects bags that lie unpacked in storage to nmrXiv's BagIt viewer. */
import { indexEntries, normalizePath } from '@viewer/bag/sources.js';

/**
 * A bag in the form the viewer works with. A file is fetched when it is first read.
 *
 * @param {string} id
 * @param {Array<{ path: string, size: number }>} files
 * @param {(path: string) => Promise<Blob>} fetchFile
 */
export function remoteBag(id, files, fetchFile) {
    const entries = files.map(({ path, size }) => {
        let blob = null;
        const keep = (coming) => {
            blob = coming.catch((error) => {
                blob = null; // so that the next attempt asks again
                throw error;
            });

            return blob;
        };

        return { path, size, keep, address: `${id}/${path}`, isFetched: () => blob !== null, getBlob: () => blob ?? keep(fetchFile(path)) };
    });

    return bagOf(id, entries);
}

/**
 * Fetch files in one request. One by one, the many small files of a spectrum take long.
 *
 * @param {Array<object>} entries of one or more bags from remoteBag
 * @param {(addresses: string[]) => Promise<Blob[]>} fetchSeveral
 */
export async function fetchTogether(entries, fetchSeveral) {
    const missing = entries.filter((e) => !e.isFetched());
    if (missing.length) {
        const coming = fetchSeveral(missing.map((e) => e.address));
        await Promise.all(missing.map((entry, index) => entry.keep(coming.then((blobs) => blobs[index]))));
    }
}

function bagOf(id, entries) {
    return { id, label: id, rootPath: '', kind: 'folder', zipName: null, entries, byPath: indexEntries(entries) };
}

/** Whether a path below data/ is the experiment itself or a file in it. */
const isIn = (path, experiment) => path === experiment || path.startsWith(`${experiment}/`);

/**
 * The experiment's path below data/. nmrXiv's own bags give only the folder name ("14"),
 * without the sample folder around it.
 */
export function experimentPath(bag, name) {
    const paths = bag.entries.map((e) => normalizePath(e.path)).filter((p) => p.startsWith('data/')).map((p) => p.slice(5));
    if (!name || paths.some((p) => isIn(p, name))) {
        return name || null;
    }
    const tops = [...new Set(paths.map((p) => p.split('/')[0]))];

    return tops.map((top) => `${top}/${name}`).find((full) => paths.some((p) => isIn(p, full))) ?? null;
}

/**
 * The bag with the files of one experiment only. The viewer itself looks for "/1/" anywhere in
 * a path, which also finds every pdata/1.
 */
export function onlyExperiment(bag, path) {
    return bagOf(bag.id, bag.entries.filter((e) => isIn(normalizePath(e.path), `data/${path}`)));
}

/** The bag without its preview pictures, which the viewer would all fetch before it shows anything. */
export function withoutPictures(bag) {
    return bagOf(bag.id, bag.entries.filter((e) => !/\/nmrxiv-meta\/images\//.test(e.path)));
}

/** The files that describe the sample, without its spectra. */
export function descriptionOf(bag) {
    return bagOf(bag.id, withoutPictures(bag).entries.filter((e) => /(^|\/)bag-info\.txt$|\/nmrxiv-meta\/[^/]+\.(json|nmrium|cff)$/.test(e.path)));
}

/** A link from a bag, if it leads to a web page: bags come from many people. */
export function webLink(value) {
    return typeof value === 'string' && /^https?:\/\//i.test(value) ? value : null;
}

const RAW = /(^|\/)(fid|ser)$/;
const PROCESSED = /\/pdata\/[^/]+\/(1r|2rr)$/;

/** Whether a Bruker experiment holds the raw signal and a processed spectrum. */
export function hasBoth(bag) {
    return bag.entries.some((e) => RAW.test(e.path)) && bag.entries.some((e) => PROCESSED.test(e.path));
}

/** Leave out the raw signal if there is a processed spectrum, or NMRium shows the spectrum twice. */
export function withoutRaw(bag) {
    return hasBoth(bag) ? bagOf(bag.id, bag.entries.filter((e) => !RAW.test(e.path))) : bag;
}

// What NMRium's reader looks at in a Bruker experiment, and the types of file it reads anywhere.
const READ = /\/(fid|ser|acqus|acqu2s|nuslist|vdlist|difflist|QuantFactorSample\.xml|1r|1i|2rr|2ri|2ir|2ii|procs|proc2s|title|integrals\.txt)$/;
const READ_ANYWHERE = /\.(jcamp|jdx|dx|jdf|mol|sdf|smi|smiles)$/i;

const TUNING = /\/pdata\/7\d\d\//;

/** Leave out the curves of the probe's tuning, which TopSpin stores as processed spectra 700 and up, if there is anything else in the experiment. */
export function withoutTuning(bag) {
    const others = bag.entries.filter((e) => !TUNING.test(e.path));

    return others.length < bag.entries.length && others.some((e) => RAW.test(e.path) || PROCESSED.test(e.path)) ? bagOf(bag.id, others) : bag;
}

const PDATA = /^(.*\/pdata\/[^/]+\/)[^/]+$/;

/**
 * Leave out the files in Bruker experiments that NMRium does not read, such as pulse programs: they are most of the files.
 * Also what is left of a processed spectrum that is not there, or NMRium takes that for the spectrum and does not read the raw signal.
 */
export function withoutUnread(bag) {
    const experiments = bag.entries.filter((e) => /\/acqus$/.test(e.path)).map((e) => e.path.slice(0, -'acqus'.length));
    const processed = new Set(bag.entries.filter((e) => /\/pdata\/[^/]+\/(1r|2rr)$/.test(e.path)).map((e) => PDATA.exec(e.path)[1]));
    const isEmpty = (path) => PDATA.test(path) && !processed.has(PDATA.exec(path)[1]);

    return bagOf(
        bag.id,
        bag.entries.filter(({ path }) => (READ.test(path) || READ_ANYWHERE.test(path) || !experiments.some((e) => path.startsWith(e))) && !isEmpty(path)),
    );
}

/** The spectra of one experiment in the archived .nmrium. */
export function storedSpectra(nmrium, path) {
    const spectra = nmrium?.nmriumState?.data?.spectra;

    return Array.isArray(spectra)
        ? spectra.filter((s) => s?.selector?.files?.some((file) => `/${normalizePath(file)}/`.includes(`/${path}/`)))
        : [];
}

/**
 * The archived .nmrium with the spectra of one experiment only. The viewer matches peaks and
 * ranges by file name, and every Bruker spectrum is called 1r.
 */
export function onlyStored(nmrium, path) {
    const own = storedSpectra(nmrium, path);
    // Without any peaks there is nothing to take over, and the viewer would warn about it.
    if (!own.some((s) => s.ranges?.values?.length || s.peaks?.values?.length || s.integrals?.values?.length)) {
        return null;
    }

    return { ...nmrium, nmriumState: { ...nmrium.nmriumState, data: { ...nmrium.nmriumState.data, spectra: own } } };
}

const NEUTRAL = /^(\d+(_(\d{1,3}[a-z]{1,2}|[12]d|dept\d*|cosy|hsqc|hmqc|hmbc|noesy|roesy|tocsy|inadequate|jres|noah))?(_\d+)?|\d+\.\w{2,4}|jcamp|jeol|varian|bruker)$/i;

/** Whether a folder name is safe to show while the names of compounds are hidden: some samples have them in their folders. */
export const isNeutral = (place) => place.split('/').every((part) => NEUTRAL.test(part));

const TECHNIQUES = [
    [/noah/i, 'NOAH'],
    [/hsqc/i, 'HSQC'],
    [/hmqc/i, 'HMQC'],
    [/hmbc/i, 'HMBC'],
    [/cosy/i, 'COSY'],
    [/roesy/i, 'ROESY'],
    [/noesy/i, 'NOESY'],
    [/tocsy|mlev|dipsi/i, 'TOCSY'],
    [/inad/i, 'INADEQUATE'],
    [/jres/i, 'J-resolved'],
];

/** What kind of spectrum it is: { nuclei, technique, title }. */
export function kindOf(nuclei, pulse, dimension) {
    // A 1D spectrum measured with noesypr1d is no NOESY: that only suppresses the solvent.
    const technique = dimension >= 2 ? TECHNIQUES.find(([pattern]) => pattern.test(pulse))?.[1] ?? '2D' : /dept/i.test(pulse) ? 'DEPT' : '';

    return { nuclei, technique, title: [nuclei, technique].filter(Boolean).join(' ') || 'Spectrum' };
}

/** The same from the `info` of a spectrum in NMRium. */
export const kindOfInfo = ({ nucleus, pulseSequence, experiment, dimension }) => kindOf([nucleus ?? []].flat().join('-'), `${pulseSequence ?? ''} ${experiment ?? ''}`, dimension);

const storedKind = (nmrium, path) => kindOfInfo((path && storedSpectra(nmrium, path)[0]?.info) || {});

/**
 * The spectra of a bag, as listed in its bio-schema.json.
 *
 * @param {object} bag
 * @param {Array<object>} datasets metadata.datasets from the viewer's loadBagMetadata
 * @param {string} [notInViewer] not_in_viewer of standardised/index.csv: the experiments that
 *   NMRium cannot open, for example "2;3"
 * @param {string} [doubtfulPhase] doubtful_phase of the same table, in the same form
 * @param {string} [doubtfulAxis] doubtful_axis: the 2D spectra whose second axis is not known
 * @param {object} [nmrium] the parsed .nmrium of the bag
 */
export function experimentsOf(bag, datasets, notInViewer = '', doubtfulPhase = '', doubtfulAxis = '', nmrium = null) {
    const listed = (value) => new Set(String(value).split(';').filter(Boolean));
    const closed = listed(notInViewer);
    const doubtful = listed(doubtfulPhase);
    const unknownAxis = listed(doubtfulAxis);

    return datasets.map((dataset, index) => {
        const value = (name) => {
            const found = dataset.variables.find((v) => v.name?.toLowerCase() === name)?.value;

            return Array.isArray(found) ? found : found == null ? [] : [found];
        };
        const nuclei = value('acquisition nucleus').join('-');
        const pulse = String(value('nuclear magnetic resonance pulse sequence')[0] ?? '');
        const dimension = Number(value('nmr spectrum by dimensionality')[0]);
        const path = experimentPath(bag, dataset.folder);
        const place = path?.split('/').slice(1).join('/') || dataset.folder || '';

        return {
            key: `${index}`,
            path,
            // Some published bags do not say what was measured, but the signal itself does.
            ...((nuclei || pulse) ? kindOf(nuclei, pulse, dimension) : storedKind(nmrium, path)),
            place,
            label: isNeutral(place) ? place : `no. ${index + 1}`,
            closed: closed.has(place),
            doubtful: doubtful.has(place),
            unknownAxis: unknownAxis.has(place),
            // Several experiments in one signal. Without its processed parts it shows only stripes.
            unsplit: /noah/i.test(pulse) && !bag.entries.some((e) => PROCESSED.test(e.path) && isIn(normalizePath(e.path), `data/${path}`)),
            variables: dataset.variables,
        };
    });
}
