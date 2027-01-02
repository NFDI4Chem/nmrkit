/** Sends folders with spectra to the server, and says how the samples are doing. */
import { onlyExperiment, remoteBag, kindOf } from './bag.js';
import { beginPart, finishPart, loadSeveral, loadUploadedFiles, sendPiece, uploadedFiles } from './api.js';
import { isotopes } from './spectra.js';
import { solventOf } from './solvents.js';

const HEAD = 16; // digits, the same as in the server, app/modules/uploads/files.py
const SMALL = 900_000; // bytes: many servers take 1 MB at most
const PAUSES = [1, 2, 5, 10, 20, 30, 30, 30, 30, 30, 60, 60]; // seconds. The server is away for a while when it is updated
const PASSING = new Set([undefined, 408, 429, 500, 502, 503, 504]); // no answer, or one that can be different soon
const JUNK = /(^|\/)(\.[^/]*|__MACOSX|Thumbs\.db|desktop\.ini)(\/|$)/i;

export const isZip = (name) => /\.zip$/i.test(name);
export const megabytes = (bytes) => (bytes < 1e6 ? `${Math.ceil(bytes / 1e3)} kB` : `${Math.round(bytes / 1e6).toLocaleString('en-GB')} MB`);
export const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** nmrXiv, or which test site of it. */
export function siteName(address) {
    const { host } = new URL(address);

    return host === 'nmrxiv.org' || host === 'www.nmrxiv.org' ? 'nmrXiv' : `the nmrXiv test site ${host}`;
}

/** What was dropped: every file below the folders, as { path, file }. Must be called before the event ends. */
export async function droppedFiles(transfer) {
    const entries = [...transfer.items].map((item) => item.webkitGetAsEntry?.()).filter(Boolean);
    if (!entries.length) {
        return chosenFiles(transfer.files);
    }
    const found = [];
    const walk = async (entry) => {
        const path = entry.fullPath.replace(/^\//, '');
        if (JUNK.test(path)) {
            return;
        }
        if (entry.isFile) {
            found.push({ path, file: await new Promise((done, failed) => entry.file(done, failed)) });

            return;
        }
        const reader = entry.createReader();
        for (;;) {
            const some = await new Promise((done, failed) => reader.readEntries(done, failed)); // at most 100 at a time
            if (!some.length) {
                return;
            }
            await Promise.all(some.map(walk));
        }
    };
    await Promise.all(entries.map(walk));

    return found.sort((a, b) => (a.path < b.path ? -1 : 1));
}

export const chosenFiles = (files) => [...files].map((file) => ({ path: file.webkitRelativePath || file.name, file })).filter(({ path }) => !JUNK.test(path));

const folderOf = (path) => path.slice(0, path.lastIndexOf('/') + 1);
const EXPERIMENT = /^([^/]+\/(fid|ser|acqus|procpar)|[^/]+\.(jdf|jdx|dx|jcamp))$/i; // as seen from the folder of the sample

/** The zip files among the spectra of a sample, which are exports of them. */
export function exportsIn(files) {
    const loose = files.filter(({ path }) => !isZip(path));

    return files.filter(({ path }) => isZip(path) && (/\.nmredata\.zip$/i.test(path) || (path.includes('/') && loose.some((other) => other.path.startsWith(folderOf(path)) && EXPERIMENT.test(other.path.slice(folderOf(path).length))))));
}

/**
 * What to send: each zip file as it is, and then all other files as one bundle, so that a table
 * in it finds the samples of the zip files. Exports are left out. The bundle is the
 * length of the list, the list of paths and sizes, and then the files. They are read while they are sent.
 */
export function partsOf(files) {
    const loose = files.filter(({ path }) => !isZip(path));
    const left = new Set(exportsIn(files));
    const zips = files.filter((given) => isZip(given.path) && !left.has(given)).map(({ path, file }) => ({ name: path.split('/').pop(), body: file }));
    if (!loose.length) {
        return zips;
    }
    const list = new TextEncoder().encode(JSON.stringify(loose.map(({ path, file }) => [path, file.size])));
    const tops = [...new Set(loose.map(({ path }) => path.split('/')[0]))];

    return [...zips, { name: tops.length === 1 ? tops[0] : `${tops[0]} and ${tops.length - 1} more`, body: new Blob([String(list.length).padStart(HEAD, '0'), list, ...loose.map(({ file }) => file)]) }];
}

const API = { beginPart, sendPiece, finishPart };
const seconds = (n) => new Promise((done) => setTimeout(done, n * 1000));

/** Try again while the server is away. `again` is whether it was tried before, so that the answer may be lost. */
async function patiently(work, { signal, onWait, wait }) {
    for (let failed = 0; ; failed += 1) {
        signal?.throwIfAborted();
        try {
            const answer = await work(failed > 0);
            onWait?.(false);

            return answer;
        } catch (e) {
            if (!PASSING.has(e.status) || failed >= PAUSES.length) {
                throw e;
            }
            onWait?.(true);
            await wait(PAUSES[failed]);
        }
    }
}

/**
 * Send one part in pieces, and go on where it stopped if the connection breaks.
 *
 * @param {string} batch
 * @param {{ name: string, body: Blob }} part
 * @param {{ piece: number, onSent?: (bytes: number) => void, onWait?: (waiting: boolean) => void, onBegun?: (part: number) => void, signal?: AbortSignal, api?: object, wait?: (seconds: number) => Promise }} options
 */
export async function sendPart(batch, { name, body }, { piece, onSent, onWait, onBegun, signal, api = API, wait = seconds }) {
    const again = { signal, onWait, wait };
    const { part } = await patiently(() => api.beginPart(batch, name.slice(-300), body.size), again);
    onBegun?.(part);
    let size = piece;
    let at = 0;
    while (at < body.size) {
        try {
            at = (await patiently(() => api.sendPiece(batch, part, at, body.slice(at, at + size)), again)).have;
        } catch (e) {
            if (e.status === 413 && size > SMALL) {
                size = SMALL;
            } else if (e.status === 409 && e.body?.have < at) {
                at = e.body.have;
            } else {
                throw e;
            }
        }
        onSent?.(at);
    }
    await patiently(async (before) => {
        try {
            await api.finishPart(batch, part);
        } catch (e) {
            if (!(before && e.status === 404)) { // it was finished already, only the answer was lost
                throw e;
            }
        }
    }, again);
}

const waitsForNmrXiv = ({ submission }) => ['queued', 'sent'].includes(submission?.state);

/** What a sample is waiting for on our side: null if nothing. */
export function working(sample) {
    if (sample.left_out || sample.error || !sample.experiments.length) {
        return null;
    }
    if (!sample.has_peaks) {
        return 'Reading…';
    }

    return sample.structure && !sample.verdict ? 'Checking…' : null;
}

/** Whether something can change without the person. */
export const isBusy = ({ parts, samples }) => parts.some((p) => p.state === 'waiting') || samples.some((s) => working(s) || waitsForNmrXiv(s));

/** Whether the samples are being compared with each other, which begins when all are checked. */
export const isComparing = (batch) => batch.ours === null && !batch.not_compared && batch.samples.length > 0 && !batch.parts.some((p) => p.state === 'waiting') && !batch.samples.some(working);

/** What became of the comparison with the samples that the dataset has from the same article. */
export function comparisonOf(batch) {
    if (isComparing(batch)) {
        return 'Comparing the samples…';
    }
    if (batch.not_compared) {
        return 'The samples could not be compared with each other. This is tried again.';
    }
    if (!batch.doi || batch.ours === null) {
        return '';
    }

    return batch.ours ? `Compared with ${count(batch.ours, 'sample')} of the dataset` : 'The dataset has no checked samples from this article';
}

export const isReady = (sample) => !sample.obstacle;
export const isSubmitted = (sample) => Boolean(sample.submission) && sample.submission.state !== 'failed';
export const needsReason = ({ verdict }) => verdict === 'look at it' || verdict === 'cannot tell';

/** The lists of samples: [key, name, which]. */
export const LISTS = [
    ['all', 'All', () => true],
    ['ready', 'Ready', isReady],
    ['open', 'To do', (s) => Boolean(s.obstacle) && !isSubmitted(s) && !s.left_out && !working(s)],
    ['submitted', 'Submitted', isSubmitted],
];

/** Which atoms have an assigned peak, for example "Assigned: ¹³C 5 of 7 carbon atoms". */
export const assignedOf = ({ assigned = {} }) => {
    const parts = Object.entries(assigned).map(([nucleus, [have, could]]) => `${isotopes(nucleus)} ${have} of ${could}`);

    return parts.length ? `Assigned: ${parts.join(', ')} carbon atoms` : '';
};
/** Whether to ask for assignments: there is a 1D spectrum, and nothing is assigned in any. */
export const asksForPeaks = ({ verdict, assigned = {} }) => Boolean(verdict) && Object.keys(assigned).length > 0 && Object.values(assigned).every(([have]) => !have);

const nucleiOf = ({ nuclei }) => nuclei.join('-');
/** What an experiment is called, for example HSQC or ¹³C DEPT. */
export function nameOf(experiment) {
    const { technique, title } = kindOf(nucleiOf(experiment), `${experiment.pulse} ${experiment.kind}`, experiment.dimension);

    return technique && technique !== 'DEPT' && technique !== '2D' ? technique : title.replace(nucleiOf(experiment), isotopes(nucleiOf(experiment)));
}

/** Without the raw signals that lie next to their transformed spectrum: x.fid.dx beside x.dx. */
function eachOnce(experiments) {
    const names = new Set(experiments.map((e) => e.name.toLowerCase()));

    return experiments.filter(({ name }) => !/\.fid\.j?dx$/i.test(name) || !names.has(name.toLowerCase().replace('.fid.', '.')));
}

/** The kinds of spectra of a sample, each once, with how many there are of it. */
export function kindsOf({ experiments }) {
    const kinds = new Map();
    for (const experiment of eachOnce(experiments)) {
        const name = nameOf(experiment);
        kinds.set(name, (kinds.get(name) ?? 0) + 1);
    }

    return [...kinds].map(([name, n]) => (n > 1 ? `${name} ×${n}` : name));
}

/** The spectra of an uploaded sample, in the form that loadSpectrum takes. */
export async function spectraOf(batch, sample) {
    const { id, experiments } = sample;
    const from = uploadedFiles(batch, id);
    const inUpload = (address) => address.slice(`${id}/data/${id}/`.length);
    const fetchSeveral = (addresses) => loadSeveral(addresses.map(inUpload), from);
    const files = await loadUploadedFiles(batch, id);
    const bag = remoteBag(id, files.map(({ path, size }) => ({ path: `data/${id}/${path}`, size })), async (path) => (await fetchSeveral([`${id}/${path}`]))[0]);

    return eachOnce(experiments).map((experiment) => {
        const path = `${id}/${experiment.name}`;

        return {
            ...kindOf(nucleiOf(experiment), `${experiment.pulse} ${experiment.kind}`, experiment.dimension),
            path,
            sample: id,
            label: experiment.name,
            solvent: solventOf(experiment.solvent),
            files: onlyExperiment(bag, path),
            nmrium: null,
            fetchSeveral,
        };
    });
}

/** "Jane Marie Doe" becomes given name and family name. The person can correct it. */
export function nameParts(name) {
    const parts = name.trim().split(/\s+/).filter(Boolean);

    return { given: parts.slice(0, -1).join(' '), family: parts.at(-1) ?? '' };
}

const ORCID = /^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$/;
/** The digits of an ORCID iD, also from its web address. Null if it cannot be one: its last digit is a checksum. */
export function orcidOf(text) {
    const id = text.trim().replace(/^https?:\/\/orcid\.org\//i, '').toUpperCase();
    if (!id) {
        return '';
    }
    if (!ORCID.test(id)) {
        return null;
    }
    const digits = id.replace(/-/g, '');
    const sum = [...digits.slice(0, -1)].reduce((total, digit) => (total + Number(digit)) * 2, 0);
    const last = (12 - (sum % 11)) % 11;

    return digits.at(-1) === (last === 10 ? 'X' : String(last)) ? id : null;
}

/** A DOI, also from its web address. Null if it is none. */
export function doiOf(text) {
    const doi = text.trim().replace(/^(https?:\/\/(dx\.)?doi\.org\/|doi:\s*)/i, '');

    return !doi || /^10\.\d{4,9}\/\S+$/.test(doi) ? doi : null;
}

/** The words of a list with commas between them, each once. */
export const wordsOf = (text) => [...new Map(text.split(/[,;\n]/).map((word) => word.trim()).filter(Boolean).map((word) => [word.toLowerCase(), word])).values()];

/** Tomorrow, the first day for an embargo, as a date field takes it. */
export const tomorrow = (now = new Date()) => new Date(now.getTime() + 24 * 3600 * 1000).toISOString().slice(0, 10);

const SUMMARY = 20; // letters that nmrXiv wants in the description of a publication
/** What is still missing in a submission, in words. */
export function lackingOf(form, { account, terms = true, now = new Date() }) {
    const together = form.publish_as === 'project';
    const later = together && form.embargo;

    return [
        !account && 'your nmrXiv account',
        together && !form.name.trim() && 'a title',
        together && form.description.trim().length < SUMMARY && `a description of at least ${SUMMARY} letters`,
        together && !wordsOf(form.keywords).length && 'a keyword',
        !form.authors.every((a) => a.given.trim() && a.family.trim()) && 'the names of the authors',
        form.authors.some((a) => orcidOf(a.orcid) === null) && 'a valid ORCID iD',
        form.authors.some((a) => a.email.trim() && !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(a.email.trim())) && 'a valid email address',
        together && !form.citations.length && 'a citation',
        form.citations.some((c) => !c.title.trim() || !c.authors.trim()) && 'title and authors of each citation',
        form.citations.some((c) => doiOf(c.doi) === null) && 'a valid DOI',
        together && !later && form.citations.some((c) => !c.doi.trim()) && 'the DOI of each citation, or an embargo',
        later && !(form.release_date >= tomorrow(now)) && 'a release date in the future',
        !form.licence && 'a licence',
        !terms && 'your agreement to both statements',
    ].filter(Boolean);
}

/** A submission as the server takes it. */
export function submissionOf(form, samples) {
    const together = form.publish_as === 'project';

    return {
        samples,
        publish_as: form.publish_as,
        name: together ? form.name : '',
        licence: form.licence,
        authors: form.authors.map((a) => ({ ...a, orcid: orcidOf(a.orcid) })),
        description: form.description,
        keywords: wordsOf(form.keywords),
        citations: form.citations.map((c) => ({ ...c, doi: doiOf(c.doi) })),
        release_date: together && form.embargo ? form.release_date : null,
        extras: form.extras,
        confirmed: true,
        terms: true,
    };
}

export const GUIDES = 'https://docs.nmrxiv.org/submission-guides/';
export const blankAuthor = () => ({ title: '', given: '', family: '', email: '', orcid: '', role: 'Researcher', affiliation: '', ror: '' });
/** CC BY 4.0, from the name that ends with it in brackets. */
export const shortLicence = ({ name }) => /\(([^()]+)\)$/.exec(name)?.[1] ?? name;
