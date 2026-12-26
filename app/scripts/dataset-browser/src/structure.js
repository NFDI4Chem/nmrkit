import { Molecule } from 'openchemlib';

// The viewer's moleculeSvg writes notes such as "this enantiomer" and "S abs" into the picture.
const PLAIN = { suppressChiralText: true, suppressCIPParity: true, suppressESR: true };

/** The structure as SVG, or '' if there is none that can be drawn, as with a SMARTS. */
export function structureSvg(smiles, width, height) {
    try {
        return smiles ? Molecule.fromSmiles(smiles).toSVG(width, height, undefined, PLAIN) : '';
    } catch {
        return '';
    }
}
