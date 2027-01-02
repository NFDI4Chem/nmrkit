/** The examples of the guide about uploads. */
const bruker = (name, kind) => ({ name, role: 'experiment', kind, children: ['acqus', 'fid', 'pdata'].map((file) => ({ name: file, role: 'file', ...(file === 'pdata' && { children: [] }) })) });
const mol = { name: 'structure.mol', role: 'structure' };

/** Folders as they should be, by format. `one` is what counts as one experiment. */
export const FORMATS = [
    { name: 'Bruker', one: 'One folder per experiment', needs: 'With acqus and fid or ser. Keep pdata: it holds the processed spectrum.', tree: { name: 'compound-7', role: 'sample', children: [bruker('1', '¹H'), bruker('2', '¹³C'), bruker('3', 'HSQC'), mol] } },
    {
        name: 'Varian', one: 'One folder per experiment', needs: 'With fid, procpar, log and text.',
        tree: { name: 'compound-7', role: 'sample', children: ['proton.fid', 'carbon.fid'].map((name, n) => ({ name, role: 'experiment', kind: n ? '¹³C' : '¹H', children: ['fid', 'procpar', 'log', 'text'].map((file) => ({ name: file, role: 'file' })) })).concat(mol) },
    },
    { name: 'JEOL', one: 'One file per experiment', needs: 'With the ending .jdf.', tree: { name: 'compound-7', role: 'sample', children: [{ name: 'proton.jdf', role: 'experiment', kind: '¹H' }, { name: 'carbon.jdf', role: 'experiment', kind: '¹³C' }, mol] } },
    { name: 'JCAMP-DX', one: 'One file per experiment', needs: 'With the ending .jdx or .dx.', tree: { name: 'compound-7', role: 'sample', children: [{ name: '1h.dx', role: 'experiment', kind: '¹H' }, { name: '13c.dx', role: 'experiment', kind: '¹³C' }, { name: 'hmbc.dx', role: 'experiment', kind: 'HMBC' }, mol] } },
    {
        name: 'Several samples', one: 'One folder per sample', needs: 'All in one folder. A table can hold the structures of all.',
        tree: { name: 'my-article', role: 'group', children: [{ name: 'compound-7', role: 'sample', children: [bruker('1', '¹H'), bruker('2', '¹³C')] }, { name: 'compound-8', role: 'sample', children: [bruker('1', '¹H'), bruker('2', '¹³C')] }, { name: 'structures.csv', role: 'structure' }] },
    },
];
export const ROLES = {
    group: 'A folder around your samples. Its name is not used.',
    sample: 'One sample. All spectra of one compound belong in this folder.',
    experiment: 'One experiment.',
    file: 'A file of the experiment. It is published unchanged.',
    structure: 'The structure. It is read automatically.',
};

/** An exercise: where does a spectrum belong? Each of `loose` names the folder that is right for it. */
export const PUZZLE = [
    { name: '1h.dx', from: 'compound-7', goes: 'compound-7' },
    { name: '13c of compound 7.dx', from: 'new folder', goes: 'compound-7' },
    { name: '1h.dx', from: 'compound-8', goes: 'compound-8' },
    { name: '13c of compound 8.dx', from: 'compound-7', goes: 'compound-8' },
];

// Anisole in CDCl3. Atoms are counted from 0 as in the SMILES.
export const ANISOLE = 'COc1ccccc1';
export const PEAKS = [
    { shift: 159.6, atoms: [2], hint: 'The carbon that carries the oxygen is far to the left.' },
    { shift: 129.5, atoms: [4, 6], hint: 'These two carbons are not influenced by the oxygen. They are next but one to the C–O carbon.' },
    { shift: 120.7, atoms: [5], hint: 'This peak is half as high as its neighbours: a single carbon, opposite to the oxygen.' },
    { shift: 113.9, atoms: [3, 7], hint: 'The oxygen pushes electrons to the two carbons beside the C–O carbon.' },
    { shift: 55.2, atoms: [0], hint: 'A carbon with oxygen that is not in the ring.' },
];

const expected = PEAKS.map(({ shift }) => shift + 0.4);
/** What the quick check says for four examples. All are made up from the spectrum of anisole. */
export const CASES = [
    { verdict: 'fits', title: 'The right structure', peaks: PEAKS.map((p) => p.shift), expected, why: 'Every expected signal has a peak, and every peak is explained.', then: 'You can submit it.' },
    { verdict: 'look at it', title: 'An impurity in the sample', peaks: [...PEAKS.map((p) => p.shift), 31.6, 22.7, 14.1], expected, why: 'All signals are there, but three peaks belong to something else.', then: 'Say in one sentence why the structure is right. Then you can submit it.' },
    { verdict: 'does not fit', title: 'The structure of another compound', peaks: PEAKS.map((p) => p.shift), expected: [140.9, 128.5, 127.6, 127.0, 65.2], why: 'The structure is benzyl alcohol, the spectrum is that of anisole. Most signals have no peak.', then: 'It cannot be submitted. Correct the structure, or move the spectrum to its sample.' },
    { verdict: 'cannot tell', title: 'A weak spectrum', peaks: [129.5], expected, why: 'One peak for five signals is too little to judge.', then: 'Say in one sentence why the structure is right. Then you can submit it.' },
];
const CLOSE = 4; // ppm, as in app/modules/quickcheck/compare.py
/** Which of the expected signals have a peak of their own, the closest pairs first, and how many peaks are left over. */
export function matched({ peaks, expected: signals }) {
    const pairs = signals.flatMap((s, i) => peaks.map((p, j) => [Math.abs(s - p), i, j])).filter(([off]) => off <= CLOSE).sort((a, b) => a[0] - b[0]);
    const found = new Map();
    const used = new Set();
    for (const [, i, j] of pairs) {
        if (!found.has(i) && !used.has(j)) {
            found.set(i, j);
            used.add(j);
        }
    }

    return { found, used, left: peaks.length - used.size };
}
