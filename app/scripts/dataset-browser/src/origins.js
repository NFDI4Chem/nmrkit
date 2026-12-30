/** How to tell the authors' assignments from the ones a program made. */
export const COLORS = { user: '#c2410c', author: '#7e22ce', 'quick check': '#1c5cab', unexplained: '#b45309', predicted: '#0f766e', calculated: '#0f766e', ailsa: '#0f766e', correlation: '#be185d' };
export const LABELS = { user: 'users', author: 'authors', 'quick check': 'automatic', unexplained: 'unexplained', predicted: 'predicted', calculated: 'calculated', ailsa: 'AILSA', correlation: '2D peak' };

export const SOLVENT = '#15803d';

/** How far a 13C shift is from the predicted one, with the limits and colours of the AILSA benchmark explorer. */
export const MISSES = [
    { from: 10, label: '≥ 10', color: 'rgba(204, 41, 41, 0.62)' },
    { from: 6, label: '6–10', color: 'rgba(235, 104, 52, 0.62)' },
    { from: 3, label: '3–6 ppm', color: 'rgba(242, 177, 52, 0.55)' },
];
export const missOf = (off) => (off === null ? undefined : MISSES.find(({ from }) => off >= from));
