/** Where a correlation is drawn between two atoms, in the units of the drawing. */

const GAP = 5; // free space around an atom
const HEAD = 4.5;
const round = (value) => Math.round(value * 10) / 10;

/** HMBC: a bent arrow from the hydrogen's atom to the carbon. COSY: a broad band, because it has no direction. */
export function arrowPath(from, to, type) {
    const length = Math.hypot(to.x - from.x, to.y - from.y) || 1;
    const [ux, uy] = [(to.x - from.x) / length, (to.y - from.y) / length];
    if (type === 'COSY') {
        return { path: `M${round(from.x)} ${round(from.y)}L${round(to.x)} ${round(to.y)}`, width: 3, head: null };
    }
    const bend = Math.min(18, 0.22 * length);
    const [cx, cy] = [(from.x + to.x) / 2 - uy * bend, (from.y + to.y) / 2 + ux * bend];
    const toward = (a, b, distance) => {
        const span = Math.hypot(b.x - a.x, b.y - a.y) || 1;

        return { x: a.x + ((b.x - a.x) * distance) / span, y: a.y + ((b.y - a.y) * distance) / span };
    };
    const start = toward(from, { x: cx, y: cy }, GAP);
    const tip = toward(to, { x: cx, y: cy }, GAP);
    const end = toward(to, { x: cx, y: cy }, GAP + HEAD);
    const [sx, sy] = [((tip.y - end.y) / HEAD) * 1.8, ((end.x - tip.x) / HEAD) * 1.8];

    return {
        path: `M${round(start.x)} ${round(start.y)}Q${round(cx)} ${round(cy)} ${round(end.x)} ${round(end.y)}`,
        width: 1.2,
        head: [tip, { x: end.x + sx, y: end.y + sy }, { x: end.x - sx, y: end.y - sy }].map(({ x, y }) => `${round(x)},${round(y)}`).join(' '),
    };
}
