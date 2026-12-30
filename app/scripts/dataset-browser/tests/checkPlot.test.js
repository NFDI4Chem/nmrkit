import { expect, it } from 'vitest';
import { remarksOf } from '../src/authorCheck.js';
import { discsOf, plotOf, remarkOf, sharesOf, worstFirst } from '../src/checkPlot.js';

it('leaves out of the reason what stands beside it as numbers', () => {
    const counts = '3 of 9 expected signals found, 1 of 4 peaks unexplained';
    expect([counts, `too few peaks: ${counts}`, `${counts}, but on average 4.1 ppm away`, 'no peaks found apart from the solvent'].map(remarkOf)).toEqual([
        '',
        'Too few peaks',
        'The mean deviation is high',
        'No peaks found apart from the solvent',
    ]);
});

it('puts observed and predicted shifts on one axis, high shifts on the left', () => {
    const signals = [{ shift: 100, predicted: 111, atoms: [0], status: 'good' }, { shift: null, predicted: 50, atoms: [1], status: 'not found' }];
    const plot = plotOf({ nucleus: '13C', moved: 10, peaks: [100, 30], unexplained: [30] }, signals);
    expect(plot.observed.map((p) => [p.shift, p.odd])).toEqual([[100, false], [30, true]]);
    expect(plot.predicted[1].to).toBeNull();
    expect(plot.predicted[0].x).toBeLessThan(plot.predicted[0].to);
    expect(plot.predicted[0].to).toBeCloseTo(plot.observed[0].x);
    expect(plotOf({ nucleus: '1H', moved: 0, peaks: [], unexplained: [] }, [])).toBeNull();
});

it('starts with the sample that agrees least', () => {
    expect(worstFirst(['fits', 'does not fit', 'cannot tell'].map((verdict) => ({ verdict }))).map((s) => s.verdict)).toEqual(['does not fit', 'fits', 'cannot tell']);
    expect(worstFirst([{ verdict: 'fits' }, { verdict: 'fits', authors: { result: 'inconsistent' } }])[0].authors).toBeDefined();
});

it('counts the atoms that match', () => {
    const { parts, text } = sharesOf({ match: 8, borderline: 1, mismatch: 0, missing: 1 });
    expect(text).toBe('8 of 10 atoms match, 1 borderline, 1 not found');
    expect(parts.map((p) => p.width)).toEqual(['80%', '10%', '10%']);
});

it('marks an atom with the worst that is said of it', () => {
    const discs = discsOf([{ match: 'mismatch', atoms: [1] }, { match: 'borderline', atoms: [1, 2] }, { match: 'match', atoms: [3] }]);
    expect([...discs.keys()].sort()).toEqual([1, 2]);
    expect(discs.get(1)).not.toBe(discs.get(2));
});

it("says in words what is doubtful in the authors' assignments", () => {
    const found = remarksOf({ swaps: [{ nucleus: '13C', atoms: [[0], [4, 5]], gain: 12.34 }], issues: [{ type: 'missing_signal', nucleus: '1H', atoms: [2] }], offset: { '13C': 2.1, '1H': null } });
    expect(found.map((r) => r.text)).toEqual([
        '¹³C 1 and 5, 6 may be exchanged: the other way round they are 12.3 ppm closer to the prediction',
        'All ¹³C shifts are off by about 2.1 ppm: check the shift reference',
        '¹H 3: No shift assigned',
    ]);
    expect(found[0].atoms).toEqual([0, 4, 5]);
});
