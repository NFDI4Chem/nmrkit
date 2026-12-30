import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vue from '@vitejs/plugin-vue';
import { defineConfig } from 'vite';

const here = path.dirname(fileURLToPath(import.meta.url));
const api = 'http://localhost:8765';

export default defineConfig({
    plugins: [vue()],
    resolve: {
        alias: { '@viewer': path.resolve(here, 'viewer/src') },
        dedupe: ['react', 'react-dom', 'openchemlib'],
    },
    server: {
        // The server refuses writes that come from another address, so send its own.
        proxy: { '/api': { target: api, changeOrigin: true, headers: { origin: api } } },
    },
    worker: { format: 'es' },
    build: { chunkSizeWarningLimit: 30000 },
    test: { environment: 'node', include: ['tests/**/*.test.js'] },
});
