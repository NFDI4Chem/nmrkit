/** What is on its way to the server. It goes on while the person looks at other pages. */
import { computed, reactive } from 'vue';
import { cancelPart, createUpload } from './api.js';
import { exportsIn, megabytes, partsOf, sendPart } from './uploads.js';

export const sending = reactive({ batch: '', parts: [], waiting: false, leftOut: [] });
export const isSending = computed(() => sending.parts.some((p) => !p.done && !p.error));
export const share = computed(() => {
    const all = sending.parts.filter((p) => !p.error);

    return all.reduce((sum, p) => sum + p.sent, 0) / Math.max(1, all.reduce((sum, p) => sum + p.size, 0));
});
let stopper = null;

const warn = (event) => event.preventDefault(); // the browser then asks before it closes the page

/**
 * Send files to a new upload, or to `batch`. Gives its id as soon as there is one.
 *
 * @param {Array<{ path: string, file: File }>} files
 * @param {{ piece: number, mostBatch: number }} limits from the server
 */
export async function begin(files, limits, batch = '') {
    if (isSending.value) {
        throw new Error('Another upload is still running.');
    }
    if (!files.length) {
        throw new Error('There are no files in it.');
    }
    const parts = partsOf(files);
    const leftOut = exportsIn(files).map(({ path }) => path.split('/').pop());
    if (!parts.length) {
        throw new Error(`${leftOut.join(', ')}: this is an export. Please upload the folder with the original spectra.`);
    }
    const size = parts.reduce((sum, { body }) => sum + body.size, 0);
    if (size > limits.mostBatch) {
        throw new Error(`These files have ${megabytes(size)}. At most ${megabytes(limits.mostBatch)} can be uploaded at once.`);
    }
    const id = batch || (await createUpload()).id;
    stopper = new AbortController();
    Object.assign(sending, { batch: id, waiting: false, leftOut, parts: parts.map(({ name, body }) => ({ name, size: body.size, sent: 0, done: false, error: '' })) });
    void sendAll(id, parts, limits, stopper.signal);

    return id;
}

async function sendAll(id, parts, { piece }, signal) {
    window.addEventListener('beforeunload', warn);
    for (const [index, part] of parts.entries()) {
        const shown = sending.parts[index];
        let number = null;
        try {
            await sendPart(id, part, { piece, signal, onBegun: (n) => (number = n), onSent: (at) => (shown.sent = at), onWait: (waiting) => (sending.waiting = waiting) });
            shown.done = true;
        } catch (e) {
            shown.error = signal.aborted ? 'Stopped' : e.message;
            if (number !== null) {
                await cancelPart(id, number).catch(() => {});
            }
        }
    }
    sending.waiting = false;
    window.removeEventListener('beforeunload', warn);
}

export const stop = () => stopper?.abort();
