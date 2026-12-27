import { Molecule } from 'openchemlib';

// The viewer's moleculeSvg writes notes such as "this enantiomer" and "S abs" into the picture.
const PLAIN = { suppressChiralText: true, suppressCIPParity: true, suppressESR: true };

// RDKit marks double bonds without E or Z this way, also where there is none, as in =C(CH3)2. They would be drawn crossed.
const CROSSED = /^((?: *\d+){2}  2)  3/gm;

/** The structure (SMILES or molfile) as SVG, or '' if it cannot be drawn, as with a SMARTS. */
export function structureSvg(structure, width, height) {
    try {
        if (!structure) {
            return '';
        }
        const molecule = structure.includes('\n') ? Molecule.fromMolfile(structure.replace(CROSSED, '$1  0')) : Molecule.fromSmiles(structure);

        return molecule.toSVG(width, height, undefined, PLAIN);
    } catch {
        return '';
    }
}

/** Where the atoms lie in such a picture. */
export const atomPlaces = (svg) =>
    [...svg.matchAll(/:Atom:(\d+)" class="event" cx="([\d.-]+)" cy="([\d.-]+)"/g)].map(([, n, x, y]) => ({ n: Number(n), x: Number(x), y: Number(y) }));

/** The viewBox that shows the atoms as large as they fit, but at most twice as large as drawn. */
export function closeUp(places, width, height) {
    if (!places.length) {
        return `0 0 ${width} ${height}`;
    }
    const range = (values) => [Math.min(...values), Math.max(...values)];
    const [left, right] = range(places.map((p) => p.x));
    const [top, bottom] = range(places.map((p) => p.y));
    const room = 32; // for the letters and rings at the edge
    const scale = Math.min(1, Math.max(0.5, (right - left + room) / width, (bottom - top + room) / height));

    return [(left + right - width * scale) / 2, (top + bottom - height * scale) / 2, width * scale, height * scale].map((v) => Math.round(v * 10) / 10).join(' ');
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

/** A drawing that fills the window, for structures too large to read in a small one. */
export function wholeSvg(structure) {
    const width = 1200;
    const height = 700;
    const svg = structureSvg(structure, width, height);

    return svg.replace(/width="[^"]*" height="[^"]*" viewBox="[^"]*"/, `viewBox="${closeUp(atomPlaces(svg), width, height)}"`);
}
