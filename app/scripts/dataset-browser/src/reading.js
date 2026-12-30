/** Reads and processes the files of one experiment: NMRium's reader, then the processing that the bag's .nmrium says. */
import { prepareLocalNmriumFiles } from '@viewer/nmrium/loadLocal.js';
import { onlyStored } from './bag.js';
import { keepNoise, placeSecondAxis, processAsStored } from './processing.js';

/**
 * @param {{ files: Array<{ path: string, blob: Blob }>, nmrium: object|null, path: string }} job
 * @returns {Promise<{ state: object|null, warnings: string[] }>}
 */
export async function readSpectrum({ files, nmrium, path }) {
    const entries = files.map(({ path: name, blob }) => ({ path: name, size: blob.size, getBlob: async () => blob }));
    const { state, warnings } = await prepareLocalNmriumFiles({ entries }, onlyStored(nmrium, path));
    processAsStored(state, nmrium, path);
    const axis = placeSecondAxis(state);
    keepNoise(state);

    return { state, warnings: [...warnings, ...axis] };
}
