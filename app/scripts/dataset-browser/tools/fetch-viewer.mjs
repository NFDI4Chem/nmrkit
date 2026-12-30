/**
 * Get the source of nmrXiv's BagIt viewer, which this app is built from.
 * It is not published as a package, so it is taken from a fixed commit.
 * To update it, change COMMIT and run `npm test`.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPOSITORY = 'https://github.com/NFDI4Chem/nmrxiv';
const COMMIT = '63cefbfce5bdde956d612710609e0efc5d48cc5c';
const FOLDER = 'resources/bagit-viewer';

const target = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../viewer');
const stamp = path.join(target, '.commit');

if (!fs.existsSync(stamp) || fs.readFileSync(stamp, 'utf8') !== COMMIT) {
    const clone = `${target}.tmp`;
    const git = (...args) => execFileSync('git', ['-C', clone, ...args], { stdio: ['ignore', 'ignore', 'inherit'] });
    fs.rmSync(clone, { recursive: true, force: true });
    fs.mkdirSync(clone);
    git('init', '--quiet');
    git('remote', 'add', 'origin', REPOSITORY);
    git('config', 'core.autocrlf', 'false');
    git('sparse-checkout', 'set', FOLDER);
    git('fetch', '--quiet', '--depth', '1', '--filter=blob:none', 'origin', COMMIT);
    git('checkout', '--quiet', 'FETCH_HEAD');
    fs.rmSync(target, { recursive: true, force: true });
    fs.mkdirSync(target);
    fs.cpSync(path.join(clone, FOLDER, 'src'), path.join(target, 'src'), { recursive: true });
    fs.copyFileSync(path.join(clone, FOLDER, 'tailwind.config.js'), path.join(target, 'tailwind.config.js'));
    fs.copyFileSync(path.join(clone, 'LICENSE'), path.join(target, 'LICENSE'));
    fs.rmSync(clone, { recursive: true, force: true });
    fs.writeFileSync(stamp, COMMIT);
    console.log(`Fetched the BagIt viewer from ${REPOSITORY} at ${COMMIT.slice(0, 8)}`);
}
