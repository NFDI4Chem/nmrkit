/** What a deuterated solvent looks like. Shifts after Fulmer et al., Organometallics 2010, 29, 2176. */
export interface Solvent {
  name: string
  pattern: RegExp
  /** 13C lines: ppm of the middle one, Hz between them, and their heights */
  carbon: Array<{ ppm: number; coupling: number; heights: number[] }>
  /** residual 1H signals and the water in this solvent, ppm */
  proton: number[]
  water?: number
  /** OH and NH protons are exchanged for deuterium, and give no signal */
  exchanges?: boolean
}

const TRIPLET = [1, 1, 1]
const QUINTET = [1, 2, 3, 2, 1]
const SEPTET = [1, 3, 6, 7, 6, 3, 1]

export const SOLVENTS: Solvent[] = [
  {
    name: 'CDCl3',
    pattern: /cdcl3|chloroform/,
    carbon: [{ ppm: 77.16, coupling: 32, heights: TRIPLET }],
    proton: [7.26],
    water: 1.56,
  },
  {
    name: 'DMSO-d6',
    pattern: /dmso|dimethylsul|\(cd3\)2so/,
    carbon: [{ ppm: 39.52, coupling: 21, heights: SEPTET }],
    proton: [2.5],
    water: 3.33,
  },
  {
    name: 'CD3OD',
    pattern: /cd3od|meod|methanol/,
    carbon: [{ ppm: 49, coupling: 21.4, heights: SEPTET }],
    proton: [3.31],
    water: 4.87,
    exchanges: true,
  },
  {
    name: 'acetone-d6',
    pattern: /aceton(?!it)/,
    carbon: [
      { ppm: 29.84, coupling: 19.4, heights: SEPTET },
      { ppm: 206.26, coupling: 0, heights: [1] },
    ],
    proton: [2.05],
    water: 2.84,
  },
  {
    name: 'C6D6',
    pattern: /c6d6|benzene/,
    carbon: [{ ppm: 128.06, coupling: 24.3, heights: TRIPLET }],
    proton: [7.16],
    water: 0.4,
  },
  {
    name: 'CD2Cl2',
    pattern: /cd2cl2|dichloromethan|methylenechl/,
    carbon: [{ ppm: 53.84, coupling: 27.2, heights: QUINTET }],
    proton: [5.32],
    water: 1.52,
  },
  {
    name: 'CD3CN',
    pattern: /cd3cn|acetonit/,
    carbon: [
      { ppm: 1.32, coupling: 20.7, heights: SEPTET },
      { ppm: 118.26, coupling: 0, heights: [1] },
    ],
    proton: [1.94],
    water: 2.13,
  },
  {
    name: 'THF-d8',
    pattern: /thf|tetrahydrofuran/,
    carbon: [
      { ppm: 67.21, coupling: 22.2, heights: QUINTET },
      { ppm: 25.31, coupling: 20.2, heights: QUINTET },
    ],
    proton: [1.72, 3.58],
    water: 2.46,
  },
  {
    name: 'pyridine-d5',
    pattern: /pyr|c5d5n/,
    carbon: [
      { ppm: 123.44, coupling: 25, heights: TRIPLET },
      { ppm: 135.43, coupling: 24.5, heights: TRIPLET },
      { ppm: 149.84, coupling: 27.5, heights: TRIPLET },
    ],
    proton: [7.2, 7.57, 8.72],
    water: 4.96,
  },
  {
    name: 'toluene-d8',
    pattern: /^tol/,
    carbon: [{ ppm: 20.43, coupling: 19.2, heights: SEPTET }],
    proton: [2.08, 6.97, 7.01, 7.09],
    water: 0.43,
  },
  {
    name: 'D2O',
    pattern: /d2o|deuteriumoxide|^water/,
    carbon: [],
    proton: [4.79],
    exchanges: true,
  },
]

export function findSolvent(label: unknown): Solvent | undefined {
  const plain = String(label ?? '')
    .toLowerCase()
    .replaceAll(/[\s_-]/g, '')
  return SOLVENTS.find(({ pattern }) => pattern.test(plain))
}
