import { readSpectrum } from './reading.js';

self.onmessage = async ({ data }) => {
    try {
        self.postMessage({ result: await readSpectrum(data) });
    } catch (e) {
        self.postMessage({ error: e.message });
    }
};
