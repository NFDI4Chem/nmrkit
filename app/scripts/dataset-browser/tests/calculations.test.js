import { expect, it } from 'vitest';
import { calculatedRows, inThisSolvent, meanOff, solventFor } from '../src/calculations.js';

const signal = (shift, atoms, members = atoms) => ({ shift, atoms, members });
const measured = (shift, atoms, more = {}) => ({ nucleus: '13C', shift, atoms, sample: 'N1', origin: 'quick check', status: 'good', ...more });
const calculation = { on_page: [2, 1, 0], signals: { '13C': [signal(60, [1]), signal(20, [0])], '1H': [signal(3.9, [1], [6]), signal(3.5, [1], [7])] } };

it('offers the solvent of the measurement', () => {
    const solvents = { chcl3: 'CDCl3', dmso: 'DMSO-d6', water: 'D2O' };
    expect(solventFor(solvents, ['Not recorded', 'DMSO-d6', 'CDCl3'])).toBe('dmso');
    expect(solventFor(solvents, ['H2O/D2O'])).toBe('water');
    expect(solventFor(solvents, [])).toBe('chcl3');
});

it('compares with the measured shifts of the same atoms, in the numbers of the page', () => {
    const rows = calculatedRows(calculation, [measured(58, [1]), measured(21, [2]), measured(50, [0])]);
    expect(rows.map((r) => [r.nucleus, r.atoms, r.calculated, r.measured])).toEqual([
        ['13C', [1], 60, 58],
        ['13C', [2], 20, 21],
        ['1H', [1], 3.9, null],
        ['1H', [1], 3.5, null],
    ]);
    expect(rows[0].signals[0].origin).toBe('calculated');
    expect(meanOff(rows, '13C')).toBe(1.5);
    expect(meanOff(rows, '1H')).toBe(null);
});

it('prefers what users assigned, and pairs the two hydrogens of a CH2 group by size', () => {
    const user = { origin: 'user' };
    expect(calculatedRows(calculation, [measured(58, [1]), measured(61, [1], user)])[0].measured).toBe(61);
    expect(calculatedRows(calculation, [measured(99, [1], { status: 'replaced' })])[0].measured).toBe(null);
    const proton = { nucleus: '1H' };
    const pair = (...found) => calculatedRows(calculation, found).slice(2).map((r) => r.measured);
    expect(pair(measured(3.4, [1], proton), measured(4, [1], proton))).toEqual([4, 3.4]);
    expect(pair(measured(3.6, [1], proton))).toEqual([3.6, 3.6]);
});

it('compares within the solvent if it was measured', () => {
    const things = [{ solvent: 'CDCl3' }, { solvent: 'D2O' }];
    expect(inThisSolvent(things, 'D2O')).toEqual([things[1]]);
    expect(inThisSolvent(things, 'THF-d8')).toEqual(things);
});
