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
export const loadSamples = () => json('/samples');
export const loadGroups = () => json('/groups');
export const loadAnswers = () => json('/answers');
export const loadAssignments = (compound) => json(`/compounds/${compound}/assignments`);
export const loadFiles = (id) => json(`/samples/${id}/files`);
export const loadFile = async (id, path) => (await request(`/samples/${id}/files/${encodePath(path)}`)).blob();
export const searchStructure = (structure, mode) =>
    json('/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ structure, mode }),
    });
export const predictShifts = (smiles) =>
    json('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ smiles }),
    });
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
export const loadMetadata = (id) => json(`/samples/${id}/metadata`);
export const saveMetadata = (id, revision, fields) =>
    json(`/samples/${id}/metadata`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision, fields }),
    });
