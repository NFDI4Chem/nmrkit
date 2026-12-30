# Diversity analysis

`hose diversity` shows how different the compounds of a dataset are, how different the surroundings of their
carbons are, and for which part of chemical space the dataset can predict ¹³C shifts. It reads what
[`hose build`](./hose) wrote and makes one interactive page.

```bash
python -m app.cli hose diversity --bucket my-bucket --database work/corpus.sqlt --root work \
    --coconut coconut-2026-12-shiftpred-1.2.0.parquet --geometries      # add --upload to store it in the bucket
```

The compounds come from the compound table (`original/compounds.csv`), so new ones are included even if `hose build` has not
run since. Their HOSE codes are made here and kept in `codes.sqlt` in the `--root` folder; copy that file into the folder of the next
`hose build` to save it the time. Shifts only come from `corpus.sqlt`: the page names the collections whose spectra are missing in it.

It needs what `hose build` needs, `umap-learn`, and `duckdb` for `--coconut`. Structures are only compared on your
computer; nothing is sent to a service.

| Result | Content |
|--------|---------|
| `hose/diversity.html` | The page. One file, works offline. It needs its own scripts, so a server must not block them |
| `hose/diversity.json` | Its numbers |
| `calculated/geometries/mmff94.sdf.gz` | With `--geometries`: the calculated 3D structures |

They name the compounds. Never copy them into `anonymised/`.

## Compared with

- **nmrshiftdb2**: compounds with measured, assigned shifts.
- **COCONUT**: natural products, a random sample of constitutions with up to 120 heavy atoms (`--coconut-sample`, 5,000 by default).
  Use the Parquet file of [10.5281/zenodo.24872451](https://doi.org/10.5281/zenodo.24872451). Only its structures are read,
  not its predicted shifts. The first run makes their HOSE codes, about 20 minutes on 2 cores.

With `--nmrexp nmrexp-codes.parquet`, the file that `hose cumulative` stores in `hose/`, the shifts of NMRexp count as known too. They
are peak lists from papers, matched with atoms by a program. The file has 2D codes only, so the stereo-aware section leaves them out.

## Structures

- **Classes and functional groups** are substructure rules in `app/modules/diversity/groups.py`. A compound has exactly one
  class, the first that fits, and any number of functional groups. They are not those of ClassyFire or NPClassifier.
- **Similarity** is Tanimoto on Morgan fingerprints (radius 2, 2048 bits).
- **The map** is made with UMAP. Close points are similar; distances between far groups mean nothing.

## Surroundings of the carbons

Shown separately for 2D and for stereo-aware HOSE codes ([what they contain](./hose#_2d-and-3d-codes)).

For each carbon to predict, the analysis counts how many spheres it shares with an atom of *another* constitution whose
shift is known. The expected error combines these counts with the errors measured on nmrshiftdb2 for the same number of
spheres. It is an estimate: it assumes that atoms with as many known spheres are predicted equally well.

## 3D structures

With `--geometries`, RDKit proposes conformers (ETKDGv3) and minimises each one with MMFF94, in vacuum. UFF is used where MMFF94 has no
parameters. Up to 40 heavy atoms 20 conformers are tried, up to 70 atoms 10, up to 100 atoms 5; larger compounds are left out.
Conformers up to 5 kcal/mol above the lowest are kept.

They are calculated, not measured. For flexible molecules the lowest conformer is uncertain.
Where a structure leaves stereochemistry open, one isomer is chosen and marked with `guessed_stereo`. Planar
chirality is not in a SMILES, so its hand is always arbitrary, also without that mark. Of salts and solvates only the largest part is calculated.

Each record of the SD file has the fields `compound_id`, `smiles`, `method`, `conformer`, `energy_kcal_mol` (above the lowest),
`guessed_stereo` and `atoms`. The heavy atoms are in the order of `smiles`; `atoms` lists their numbers in it, which
matters for salts. The hydrogens follow. The first record of a compound is its lowest conformer.

The first run takes hours; `--geometries ready` only uses the structures calculated before. The conformers are kept in `conformers.sqlt` in the `--root` folder, so an interrupted run
continues where it stopped.
