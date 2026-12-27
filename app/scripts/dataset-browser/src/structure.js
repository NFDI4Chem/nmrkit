import { Molecule } from 'openchemlib';

// The viewer's moleculeSvg writes notes such as "this enantiomer" and "S abs" into the picture.
const PLAIN = { suppressChiralText: true, suppressCIPParity: true, suppressESR: true };

// RDKit marks double bonds without E or Z this way, also where there is none, as in =C(CH3)2. They would be drawn crossed.
const CROSSED = /^((?: *\d+){2}  2)  3/gm;
// RDKit leaves the chiral flag at 0, and the picture would then lose its wedges.
const CHIRAL_FLAG = /^((?:[ \d]{3}){4})  0(?=.*V2000)/m;

/** The structure (SMILES or molfile) as SVG, or '' if it cannot be drawn, as with a SMARTS. */
export function structureSvg(structure, width, height) {
    try {
        if (!structure) {
            return '';
        }
        const molecule = structure.includes('\n') ? Molecule.fromMolfile(structure.replace(CROSSED, '$1  0').replace(CHIRAL_FLAG, '$1  1')) : Molecule.fromSmiles(structure);

        return molecule.toSVG(width, height, undefined, PLAIN);
    } catch {
        return '';
    }
}

/** Where the atoms lie in such a picture. */
export const atomPlaces = (svg) =>
    [...svg.matchAll(/:Atom:(\d+)" class="event" cx="([\d.-]+)" cy="([\d.-]+)"/g)].map(([, n, x, y]) => ({ n: Number(n), x: Number(x), y: Number(y) }));

/** The viewBox that shows the atoms as large as they fit, but at most twice as large as drawn. */
export const closeUp = (places, width, height) => frame(places, width, height).join(' ');

function frame(places, width, height) {
    if (!places.length) {
        return [0, 0, width, height];
    }
    const range = (values) => [Math.min(...values), Math.max(...values)];
    const [left, right] = range(places.map((p) => p.x));
    const [top, bottom] = range(places.map((p) => p.y));
    const room = 40; // for the letters, numbers and rings at the edge
    const scale = Math.min(1, Math.max(0.5, (right - left + room) / width, (bottom - top + room) / height));

    return [(left + right - width * scale) / 2, (top + bottom - height * scale) / 2, width * scale, height * scale].map((v) => Math.round(v * 10) / 10);
}

const small = new Map();

/** A drawing for a list: kept, because a list draws it again after every keystroke, and without the parts for the mouse. */
export function thumbnail(smiles) {
    if (!small.has(smiles)) {
        const svg = structureSvg(smiles, 240, 160);
        const view = closeUp(atomPlaces(svg), 240, 160);
        const plain = svg.replace(/ *<(line|circle) id="[^"]*" class="event"[^>]*>\n?/g, '');
        small.set(smiles, plain.replace(/width="[^"]*" height="[^"]*" viewBox="[^"]*"/, `width="96" height="64" viewBox="${view}"`));
    }

    return small.get(smiles);
}

/**
 * The structure, enlarged to fit, with the place of each atom and of the number beside it.
 * Numbers lie where the atom has no bonds.
 */
export function numbered(structure, width, height) {
    const drawing = structureSvg(structure, width, height);
    const places = atomPlaces(drawing);
    const view = frame(places, width, height);
    const unit = view[2] / width; // of the drawing, for one pixel on the screen
    const bonds = [...drawing.matchAll(/:Bond:\d+" class="event" x1="([\d.-]+)" y1="([\d.-]+)" x2="([\d.-]+)" y2="([\d.-]+)"/g)].map((b) => b.slice(1).map(Number));
    const lettered = [...drawing.matchAll(/<text x="([\d.-]+)" y="([\d.-]+)"/g)].map((t) => [Number(t[1]) + 5, Number(t[2]) - 5]);
    const near = (x, y, a, b) => Math.hypot(x - a, y - b) < 1;
    const atoms = places.map(({ n, x, y }) => {
        const directions = bonds.flatMap(([x1, y1, x2, y2]) => (near(x, y, x1, y1) ? [Math.atan2(y2 - y, x2 - x)] : near(x, y, x2, y2) ? [Math.atan2(y1 - y, x1 - x)] : [])).sort((a, b) => a - b);
        // The middle of the widest gap between the bonds.
        const gaps = directions.map((d, i) => [(directions[i + 1] ?? directions[0] + 2 * Math.PI) - d, d]);
        const [gap, start] = gaps.sort((a, b) => b[0] - a[0])[0] ?? [0, -Math.PI / 2];
        const away = lettered.some(([a, b]) => Math.hypot(a - x, b - y) < 8) ? 12 : 9;

        return { n, x, y, labelX: x + away * Math.cos(start + gap / 2), labelY: y + away * Math.sin(start + gap / 2) };
    });

    return { svg: drawing.replace(/viewBox="[^"]*"/, `viewBox="${view.join(' ')}"`), viewBox: view.join(' '), atoms, fontSize: Math.min(7, 11 * unit) };
}
