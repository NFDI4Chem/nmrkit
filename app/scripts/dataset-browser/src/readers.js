/**
 * Reads several spectra at the same time, away from the page: the transformation of a raw 2D
 * signal takes a second or more, and the page would stand still for that long.
 */
import { readSpectrum } from './reading.js';

const MOST = 4; // each holds its own copy of the reader in memory
const idle = [];
const queue = [];
let started = 0;

function next() {
    while (queue.length) {
        if (!idle.length && started < Math.min(MOST, Math.max(1, (navigator.hardwareConcurrency || 2) - 1))) {
            idle.push(new Worker(new URL('./reader.worker.js', import.meta.url), { type: 'module' }));
            started += 1;
        }
        const worker = idle.pop();
        if (!worker) {
            return;
        }
        const { job, resolve, reject } = queue.shift();
        worker.onmessage = ({ data }) => {
            idle.push(worker);
            data.error ? reject(new Error(data.error)) : resolve(data.result);
            next();
        };
        worker.onerror = (event) => {
            worker.terminate();
            started -= 1;
            reject(new Error(event.message || 'The reader of spectra did not start'));
            next();
        };
        worker.postMessage(job);
    }
}

/** @param {object} job see readSpectrum */
export function read(job) {
    if (typeof Worker === 'undefined') {
        return readSpectrum(job);
    }

    return new Promise((resolve, reject) => {
        queue.push({ job, resolve, reject });
        next();
    });
}
