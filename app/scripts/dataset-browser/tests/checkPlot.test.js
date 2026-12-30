import { expect, it } from 'vitest';
import { plotOf, remarkOf, worstFirst } from '../src/checkPlot.js';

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
    expect(worstFirst(['fits', 'does not fit', 'cannot tell'].map((verdict) => ({ verdict }))).map((s) => s.verdict)).toEqual(['does not fit', 'cannot tell', 'fits']);
});
