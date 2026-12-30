async function request(path, options) {
    let response;
    try {
        response = await fetch(`/api${path}`, options);
    } catch {
        throw new Error('The server is not running. Start `dataset browse` again.');
    }
    if (!response.ok) {
        const detail = await response.json().then((body) => body.detail, () => null);
        const error = new Error(typeof detail === 'string' ? detail : `The request failed (${response.status})`);
        error.status = response.status;
        throw error;
    }

    return response;
}

const json = async (path, options) => (await request(path, options)).json();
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

/** Several files in one request, as blobs in the order of the paths, which are <sample id>/<path in the bag>. */
export async function loadSeveral(paths) {
    const response = await request('/files', {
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
