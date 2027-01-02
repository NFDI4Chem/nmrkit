export async function request(path, options) {
    let response;
    try {
        response = await fetch(`/api${path}`, options);
    } catch {
        throw new Error('The server is not running. Start `dataset browse` again.');
    }
    if (!response.ok) {
        const body = await response.json().catch(() => null);
        const detail = body?.detail;
        const error = new Error(typeof detail === 'string' ? detail : `The request failed (${response.status})`);
        error.body = body;
        error.status = response.status;
        throw error;
    }

    return response;
}

const json = async (path, options) => (await request(path, options)).json();
const send = (method, path, body) => json(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const encodePath = (path) => path.split('/').map(encodeURIComponent).join('/');

export const loadSettings = () => json('/settings');
/** For each compound that Nutmeg has calculated: [{ job, solvent, method }]. */
export const loadNutmeg = () => json('/nutmeg');
export const loadSamples = () => json('/samples');
export const loadGroups = () => json('/groups');
export const loadAnswers = () => json('/answers');
export const loadAssignments = (compound) => json(`/compounds/${compound}/assignments`);
export const loadFileLists = (samples) =>
    json('/bags', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ samples }),
    });
export const loadFile = async (id, path) => (await request(`/samples/${id}/files/${encodePath(path)}`)).blob();

const SIZE_DIGITS = 16; // the same as in the server, app/modules/dataset_browser.py

/** Several files in one request, as blobs in the order of the paths, which are <sample id>/<path in the bag>. Those of an upload come from an address of their own. */
export async function loadSeveral(paths, from = '/files') {
    const response = await request(from, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paths }),
    });
    const all = await response.blob();
    const sizes = (await all.slice(0, paths.length * SIZE_DIGITS).text()).match(/\d{16}/g)?.map(Number) ?? [];
    let start = paths.length * SIZE_DIGITS;
    if (sizes.length !== paths.length || all.size !== sizes.reduce((sum, size) => sum + size, start)) {
        throw new Error('The files did not arrive completely');
    }

    return sizes.map((size) => {
        start += size;

        return all.slice(start - size, start);
    });
}
export const searchStructure = (structure, mode) =>
    json('/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ structure, mode }),
    });
export const predictShifts = (smiles, solvent) =>
    json('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ smiles, solvent }),
    });
export const loadAboutPrediction = () => json('/prediction');
export const loadStatus = () => json('/status');
export const saveAssignments = (compound, sample, edit) =>
    json(`/compounds/${compound}/samples/${sample}/assignments`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(edit),
    });
export const loadVotes = () => json('/votes');
export const saveVote = (compound, vote) =>
    json(`/compounds/${compound}/vote`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ vote }),
    });
export const loadAilsa = () => json('/ailsa');
export const loadAilsaRun = (id) => json(`/ailsa/${id}`);
export const loadProposals = () => json('/ailsa/proposals');
export const loadReviews = () => json('/ailsa/reviews');
export const saveReview = (id, review) =>
    json(`/ailsa/${id}/review`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(review),
    });
export const loadMatches = () => json('/matches');
export const saveMatchReview = (id, review) =>
    json(`/matches/${id}/review`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(review),
    });
export const loadChecks = () => json('/checks');
export const saveCheck = (compound, check) =>
    json(`/compounds/${compound}/check`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(check),
    });
export const loadMetadata = (id) => json(`/samples/${id}/metadata`);
export const saveMetadata = (id, revision, fields) =>
    json(`/samples/${id}/metadata`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision, fields }),
    });
export const loadHistory = (id, compound) => json(`/samples/${id}/history?compound=${compound}`);
export const loadIssues = () => json('/issues');
export const reportIssue = (issue) =>
    json('/issues', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(issue),
    });
export const settleIssue = (person, id, done) =>
    json(`/issues/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ person, done }),
    });
export const loadChallenge = () => json('/challenge');
export const loadSuggestions = () => json('/suggestions');
export const saveSuggestion = (sample, suggestion) =>
    json(`/samples/${sample}/suggestion`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(suggestion),
    });

const ofUpload = (batch, sample) => `/uploads/${batch}/samples/${sample}`;
export const loadUploads = () => json('/uploads');
export const loadUpload = (batch) => json(`/uploads/${batch}`);
export const createUpload = () => json('/uploads', { method: 'POST' });
export const deleteUpload = (batch) => json(`/uploads/${batch}`, { method: 'DELETE' });
export const beginPart = (batch, name, size) => send('POST', `/uploads/${batch}/parts`, { name, size });
export const sendPiece = (batch, part, at, piece) => json(`/uploads/${batch}/parts/${part}?at=${at}`, { method: 'PUT', body: piece });
export const finishPart = (batch, part) => json(`/uploads/${batch}/parts/${part}`, { method: 'POST' });
export const cancelPart = (batch, part) => json(`/uploads/${batch}/parts/${part}`, { method: 'DELETE' });
export const saveStructureTable = (batch, text) => send('PUT', `/uploads/${batch}/table`, { text });
export const saveArticle = (batch, doi) => send('PUT', `/uploads/${batch}/doi`, { doi });
export const saveUploaded = (batch, sample, change) => send('PUT', ofUpload(batch, sample), change);
export const mergeUploaded = (batch, sample, samples) => send('POST', `${ofUpload(batch, sample)}/merge`, { samples });
export const splitUploaded = (batch, sample) => json(`${ofUpload(batch, sample)}/split`, { method: 'POST' });
export async function loadUploadedCheck(batch, sample) {
    const found = await json(`${ofUpload(batch, sample)}/check`);

    return { ...found, users: found.users.map((u) => ({ ...u, assignments: u.assignments.map((a) => ({ ...a, spectrum: `${sample}/${a.spectrum}` })) })) };
}
/** The assignments name their experiment, which the page knows by its path <sample>/<experiment>. */
export const saveUploadedAssignments = (batch, sample, edit) => send('PUT', `${ofUpload(batch, sample)}/assignments`, { ...edit, assignments: edit.assignments.map((a) => ({ ...a, spectrum: a.spectrum.slice(sample.length + 1) })) });
export const addFolder = (batch, name) => send('POST', `/uploads/${batch}/folders`, { name });
/** Each item is { sample, experiment }. Without an experiment it is the whole sample. */
export const moveUploaded = (batch, items, to) => send('POST', `/uploads/${batch}/move`, { items, to });
export const removeUploaded = (batch, items) => send('POST', `/uploads/${batch}/remove`, { items });
export const restoreUploaded = (batch, ids) => send('POST', `/uploads/${batch}/restore`, { ids });
export const emptyRemoved = (batch) => json(`/uploads/${batch}/removed`, { method: 'DELETE' });
export const renameExperiment = (batch, sample, experiment, name) => send('PUT', `${ofUpload(batch, sample)}/experiments`, { experiment, name });
export const zipOf = (batch, items) => `/api/uploads/${batch}/zip?${new URLSearchParams(items.map(({ sample, experiment }) => ['item', experiment ? `${sample}/${experiment}` : sample]))}`;
export const extraOf = (batch, sample, name) => `/api${ofUpload(batch, sample)}/extras/${encodePath(name)}`;
export const uploadedFiles = (batch, sample) => `${ofUpload(batch, sample)}/files`;
export const loadUploadedFiles = (batch, sample) => json(uploadedFiles(batch, sample));
/** Where nmrXiv asks the person whether this site may publish for them. It sends them back to the page `back` of the uploads. */
export const leaveForNmrXiv = (back) => send('POST', '/uploads/account/connect', { back });
const lookUp = async (what, query) => (await json(`/uploads/lookup/${what}?${new URLSearchParams(query)}`)).found;
const TOLD = ['title', 'author', 'issued', 'container-title', 'volume', 'issue', 'page', 'article-number']; // what the server reads of Crossref's answer
/** What is known about a DOI. Where our server cannot reach Crossref, this page asks there itself, as nmrXiv's pages do. */
export async function findArticle(doi) {
    try {
        return await lookUp('article', { doi });
    } catch (e) {
        if (e.status !== 503) {
            throw e;
        }
        const answer = await fetch(`https://api.crossref.org/works/${encodeURIComponent(doi)}`, { credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(12_000) }).catch(() => null);
        if (answer?.status === 404) {
            return lookUp('article', { doi, crossref: false });
        }
        if (!answer?.ok) {
            throw e;
        }
        const { message } = await answer.json();

        return (await send('POST', '/uploads/lookup/article', { doi, message: Object.fromEntries(TOLD.filter((key) => key in message).map((key) => [key, message[key]])) })).found;
    }
}
export const findPerson = (orcid) => lookUp('person', { orcid });
export const findOrganisations = (name) => lookUp('organisations', { name });
/** The token is for nmrXiv. The server keeps it encrypted and never sends it back. */
export const connectNmrXiv = (token) => send('PUT', '/uploads/account', { token });
export const disconnectNmrXiv = () => json('/uploads/account', { method: 'DELETE' });
export const submitUploaded = (batch, submission) => send('POST', `/uploads/${batch}/submit`, submission);
