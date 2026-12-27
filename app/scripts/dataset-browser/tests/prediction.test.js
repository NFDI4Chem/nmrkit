import { expect, it } from 'vitest';
import { predictedRows, supportOf } from '../src/prediction.js';

it('marks predicted shifts as predicted and tells what they rest on', () => {
    const signal = { shift: 160.7, atoms: [6], compounds: 26, origins: { dataset: 2, nmrshiftdb2: 25 } };
    const [row, proton] = predictedRows({ signals: { '13C': [signal], '1H': [{ ...signal, shift: 6.8, atoms: [4, 5] }] } });
    expect(row.signals[0]).toMatchObject({ nucleus: '13C', atoms: [6], shift: 160.7, origin: 'predicted' });
    expect([row.key, proton.key]).toEqual(['13C 0', '1H 0']);
    expect(supportOf(row)).toBe('26 compounds: 2 of ours, 25 in nmrshiftdb2');
    expect(supportOf({ compounds: 1, origins: { dataset: 1 } })).toBe('1 compound: 1 of ours');
});
