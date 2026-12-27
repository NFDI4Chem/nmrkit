# HOSE codes and shift lookup

`hose build` registers the compounds of a dataset bucket, describes every carbon by its HOSE codes,
connects measured shifts with the atoms, and builds the table from HOSE code to shift.
`hose predict` predicts a spectrum from that table.

```bash
python -m app.cli dataset compounds --bucket my-bucket                  # first, lists the compounds
python -m app.cli hose build --bucket my-bucket --root work             # add --upload to store it in the bucket
python -m app.cli hose predict "CC(=O)Oc1ccccc1C(O)=O" --database work/corpus.sqlt
```

It needs RDKit, Java, `jpype1`, `pystow`, [lwreg](https://github.com/rinikerlab/lightweight-registration)
and the `AWS_` variables. The first run downloads nmrshiftdb2's generator and its assigned spectra
(200 MB) and makes all codes, which takes about an hour on 4 cores. The codes are kept in the
`--root` folder, so the next runs take a few minutes. Plan for 8 GB of memory.

Nothing is sent to a service: all structures stay on your computer and in the bucket.

## Results

| File in `hose/` | Content |
|------|---------|
| `compounds.csv` | One row per compound: registry number, how many shifts are assigned, similarity group, scaffold, closest compound, its atom surroundings |
| `shifts.csv.gz` | One row per assigned signal: compound, sample, atom, shift, solvent, origin, 3D and 2D code |
| `corpus.sqlt.gz` | SQLite file with the registry, atoms, shifts and lookup table |
| `report.html`, `summary.json` | The numbers of the build |

They name the compounds. Never copy them into `anonymised/`.

Tables in `corpus.sqlt`, beside those of lwreg:

| Table | Content |
|-------|---------|
| `compounds` | Compound id, registry number (`molregno`), InChIKey, SMILES. Atom numbers count from 0 in this SMILES |
| `atoms` | Every carbon with both codes, its hydrogens and the number of equivalent atoms |
| `shifts` | Every measured value with its origin, compound (or nmrshiftdb2 entry), atom and codes |
| `lookup` | Code to shift for 1 to 6 spheres: number of constitutions behind it, median, quartiles, range |

Stereoisomers have their own numbers, also where only the column `stereo` tells them apart: planar chirality,
for example, is not in the SMILES or InChIKey. Such isomers share all their codes.
The registry is written anew by each build, so registry numbers can change. Refer to compounds by `compound_id`. To browse the registry with
`/registration`, set `REGISTRATION_FILE` to a copy of the file (see [Registration](./registration)).

## Where the shifts come from

| Origin | Meaning |
|--------|---------|
| `author` | Assigned by the people who measured the sample: NMReData files, and SD files exported from MestReNova |
| `automatic` | Peaks from the [quick check](./quickcheck), matched with the atoms by this program. No person checked them |
| `nmrshiftdb2` | Assigned spectra of nmrshiftdb2. Calculated spectra and automatic assignments are left out |

All are measured shifts; predicted ones never enter the table. The lookup is made three times (`basis`):
from `nmrshiftdb2`, from the `dataset`, and from `all`. Use `--without-nmrshiftdb2` to leave nmrshiftdb2 out.

An automatic match is only used if the sample fits its structure, the peak is close to the prediction,
the atom has at least 4 spheres in common with a known one, and no other pairing of peaks and atoms is
about as good. ¹³C spectra in water are left out, because nothing in them shows whether the scale is right.
It therefore favours what the reference already knows. Filter by `origin` if you need values set by people only.

Assignments inside `.mnova` files are not read, because the format is closed. Export the
spectrum from MestReNova as NMReData or SD file.

## 2D and 3D codes

- **2D** codes contain the constitution. They are those of the CDK, as `/chem/hosecode` returns them.
- **3D** codes also contain double bond geometry and stereocentres
  ([Kuhn and Johnson 2019](https://doi.org/10.1021/acsomega.9b00488)). They come from the drawn structure,
  not from conformers. Mirror images get the same code, because their shifts are the same.

¹H shifts are stored with the code of the carbon that carries the hydrogen. The two hydrogens of a CH₂
are not told apart, and OH, NH and SH are left out.

## How a shift is predicted

The table is asked for the 3D code with 6 spheres, then the 2D code with 6, then both with 5, and so on,
until there is a value. The prediction is the median, with every constitution counted once. nmrshiftdb2 and Sherlock
work the same way; nmrshiftdb2 uses the mean, Sherlock the median.
With 3 spheres or fewer the shift is marked as rough. `--json` gives the result as data, marked `"predicted": true`.
Do not store it among the measured spectra.
