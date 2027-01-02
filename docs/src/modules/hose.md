# HOSE codes and shift lookup

`hose build` registers the compounds of a dataset bucket, describes every carbon by its HOSE codes,
connects measured shifts with the atoms, and builds the table from HOSE code to shift.
`hose predict` predicts a spectrum from that table.

```bash
python -m app.cli dataset compounds --bucket my-bucket                  # first, lists the compounds
python -m app.cli hose build --bucket my-bucket --root work             # add --upload to store it in the bucket
python -m app.cli hose cumulative --bucket my-bucket --root work        # adds the COCONUT natural products
python -m app.cli hose predict "CC(=O)Oc1ccccc1C(O)=O" --database work/cumulative.sqlt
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
| `shifts.csv.gz` | One row per assigned signal: compound, sample, atom, shift, solvent, origin, use in tests, 3D and 2D code |
| `corpus.sqlt.gz` | SQLite file with the registry, atoms, shifts and lookup table |
| `contradictions.csv` | Shifts that contradict others, of the dataset and of nmrshiftdb2 |
| `report.html`, `summary.json` | The numbers of the build |
| `cumulative.sqlt.gz`, `cumulative.json` | The [cumulative table](#the-cumulative-table) and its numbers: codes, sources, errors |
| `lookup.html` | A page about the table that can be opened by itself. `hose cumulative` writes it from the two JSON files. The dataset browser shows the article on the prediction instead |

They name the compounds. Never copy them into `anonymised/`.

Tables in `corpus.sqlt`, beside those of lwreg:

| Table | Content |
|-------|---------|
| `compounds` | Compound id, registry number (`molregno`), InChIKey, SMILES. Atom numbers count from 0 in this SMILES |
| `atoms` | Every carbon with both codes, its hybridisation, its hydrogens and the number of equivalent atoms |
| `shifts` | Every measured value with its origin, compound (or nmrshiftdb2 entry), atom and codes |
| `lookup` | Code to shift for 1 to 6 spheres: hybridisation, number of constitutions behind it, median, quartiles, range |

`hybridisation` is `sp3`, `sp2`, `aromatic` or `sp`, in `atoms`, `shifts`, `lookup` and the cumulative table, there also for
COCONUT. It is read from the code: the first sphere shows the number of neighbours and aromatic bonds. So a row never mixes
hybridisations, not even with one sphere. It agrees with RDKit for all but 0.02% of 1.3 million carbons, mostly isonitriles, carbanions
and metal complexes. In rows of 3D codes, 3% of the aromatic carbons count as `sp2`, because nmrshiftdb2's generator does not see some
heterocycles as aromatic.

Stereoisomers have their own numbers, also where only the column `stereo` tells them apart: planar chirality,
for example, is not in the SMILES or InChIKey. Such isomers share all their codes.
The registry is written anew by each build, so registry numbers can change. Refer to compounds by `compound_id`. To browse the registry with
`/registration`, set `REGISTRATION_FILE` to a copy of the file (see [Registration](./registration)).

## Where the shifts come from

| Origin | Meaning |
|--------|---------|
| `author` | Assigned by the people who measured the sample: NMReData files, SD files exported from MestReNova, MestReNova documents, and BMRB entries |
| `automatic` | Peaks from the [quick check](./quickcheck), matched with the atoms by this program. No person checked them |
| `nmrshiftdb2` | Assigned spectra of nmrshiftdb2. Calculated spectra and automatic assignments are left out |

All are measured shifts; predicted ones never enter this table. The lookup is made three times (`basis`):
from `nmrshiftdb2`, from the `dataset`, and from `all`. Use `--without-nmrshiftdb2` to leave nmrshiftdb2 out.

An automatic match is only used if the sample fits its structure, the peak is close to the prediction,
the atom has at least 3 spheres in common with a known one, and no other pairing of peaks and atoms is
about as good. Besides the shifts, the pairing uses:

- **The number of hydrogens** on the carbon, from DEPT-90, DEPT-135 and edited HSQC. CH₂ points down in a
  DEPT-135; files without any negative peak say little about it. A plain HSQC tells carbons with hydrogens from those without.
- **The ¹H shift at the other end of an HSQC peak**, compared with the one expected for the carbon. Once the carbon is matched,
  its ¹H peak is found the same way.

No such observation is certain, so each counts by how often it was seen for CH₃, CH₂, CH and C in samples whose authors assigned
the spectra. On 1,280 samples with authors' assignments:

| | Matches ¹³C | Same as the author | Matches ¹H | Same as the author |
|---|---|---|---|---|
| Shifts only | 2,758 | 89% | 1,453 | 82% |
| With DEPT and HSQC | 3,684 | 92% | 2,458 | 86% |

Same means within 0.5 ppm (¹³C) or 0.05 ppm (¹H), after removing a constant difference in scale. Part of the rest are mistakes of
the authors.

### With CSP5

`hose build --csp5` pairs peaks and atoms by the shifts that [CSP5](https://github.com/Goodman-lab/CSP5) expects, instead of those in
the table. CSP5 is a neural network (Rowlands et al., Digital Discovery 2026, [10.1039/D6DD00524A](https://doi.org/10.1039/D6DD00524A),
MIT licence). Install it with `pip install csp5`; it runs on this computer and needs no GPU. The first run takes about an hour for
30,000 compounds on 4 cores, later ones use `csp5.sqlt` in the `--root` folder.

It also expects shifts for surroundings that the table does not know, and says how sure it is. So a pairing is judged by its
likelihood, and counts only if every other pairing is clearly less likely. DEPT and HSQC count in the same way. A match is
held back if the whole spectrum lies beside the expected shifts, if the table knows the surroundings to 4 spheres and disagrees,
or if another sample of the compound contradicts it. **Only measured peaks are stored, never CSP5's shifts.**

On the same peaks of about 36,000 samples (December 2026):

| | Matches ¹³C | Matches ¹H | Same as the author ¹³C | Same as the author ¹H |
|---|---|---|---|---|
| By the table | 71,026 | 31,828 | 97% of 547, BMRB 92% of 2,510 | 94% of 343, BMRB 89% of 1,514 |
| `--csp5` | 178,525 | 57,037 | 99% of 846, BMRB 93% of 2,996 | 98% of 490, BMRB 93% of 1,574 |

What this does to predictions depends on the compounds, with mean errors in ppm, own constitution or whole papers left out:

| Tested on | ¹³C by the table | ¹³C `--csp5` | ¹H by the table | ¹H `--csp5` |
|---|---|---|---|---|
| nmrshiftdb2 | 2.30 | 2.30 | 0.206 | 0.207 |
| Signals that authors assigned, without BMRB | 2.12 | 2.14 | 0.160 | 0.172 |
| Left-out papers, signals the table rule matches | 0.68 | 0.73 | 0.086 | 0.092 |
| Left-out papers, signals CSP5 matches with great certainty | 3.14 | 2.49 | 0.298 | 0.235 |

So the table gets broader, not better where it was good already. The last row favours CSP5, as it chose the signals.
CSP5 learned from nmrshiftdb2 and from peak lists in papers, so agreement with these is not independent evidence for it.

#### HMBC and COSY

With `--csp5`, HMBC and COSY spectra help where two atoms are expected at nearly the same shift. Atoms matched beyond doubt are the
starting points: a peak that links such an atom with an open one speaks for the atoms near it. A link is evidence, not proof. Each
one, and each that is missing, counts by how often it was seen between matched atoms of 4,849 samples:

| Bonds between the two | 1 | 2 | 3 | 4 | 5 | 6 or more |
|---|---|---|---|---|---|---|
| HMBC peak seen | 13% | 40% | 52% | 6% | 3% | 2% |
| COSY peak seen | | 18% | 50% | 8% | 2% | 1% |

The links of a pairing count at 60% together, as they are not independent, and can never outweigh a large difference in shift. An HMBC
or COSY that shows hardly any of the links expected between matched atoms is not used, nor are spectra with a doubtful axis.
Before that, a 2D spectrum (HSQC too) is moved onto the scale of the 1D spectrum if it clearly fits better then, as many were
referenced on their own.

| | Matches ¹³C | Matches ¹H | Same as the author ¹³C | Same as the author ¹H |
|---|---|---|---|---|
| 4,849 samples without authors' assignments, before | 23,455 | 9,177 | | |
| with HMBC and COSY | 24,896 | 10,664 | | |
| 1,279 samples with authors' assignments, before | 4,185 | 2,382 | 98.6% of 846, BMRB 93.0% of 2,999 | 97.8% of 494, BMRB 93.0% of 1,589 |
| with HMBC and COSY | 4,369 | 2,597 | 98.9% of 853, BMRB 92.7% of 3,125 | 97.7% of 530, BMRB 92.7% of 1,726 |

So they add matches of about the same quality. Even if all other atoms were known, they would settle little more: carbons closer than about
0.5 ppm are not told apart in an HMBC either.

The column `method` in `shifts` says by whose expected shifts a peak was matched: `CSP5` or `HOSE`.

### Scales and what is left out

Before matching, every spectrum is brought onto the TMS scale, and moved only once:

- Spectra in `review/scales.csv` with `certain` = `yes` are moved by `add_ppm`. Those with `no` are left out.
- ¹³C spectra that the review does not read (JCAMP-DX, Varian) are moved by their own solvent signal, if that is at
  least 0.3 ppm off.
- Other ¹³C spectra in water are left out, because nothing in them shows whether the scale is right.
- Samples in `hose/left-out.csv` (columns `id` and `reason`) are left out. The list is kept by hand, for samples whose spectra
  belong to another compound.
- Spectra in `review/disputed.csv` and their JCAMP-DX copies are left out, because they sit under two compounds. So are the author's
  assignments of such samples.

[`dataset review`](./review) writes both lists. Each build reads them again, and changes no spectrum. Assignments made
by authors stay on the author's scale, except those of BMRB, which states the scale: ¹³C shifts against DSS are lowered by 2.66 ppm.
Left out are BMRB shifts that may belong to another atom (ambiguity code 4 and higher), unless these atoms have about the same shift. Atoms with several different shifts in one list are
  left out too: BMRB repeats each shift that a set of atoms may have for all of them.

A file with an author's assignment is not used if more than a tenth of its shifts are further than 20 ppm (¹³C) or 2 ppm (¹H)
from what nmrshiftdb2 has for the same surroundings (4 spheres or more, in other compounds). Then atoms must be mixed up.

Automatic matching favours what the reference already knows. Filter by `origin` if you need values set by people only.

Assignments inside `.mnova` files come from the tables that `dataset mnova` stores in `mnova/`. They are used for samples without an SD file
of the author, if the drawing is the sample's compound and MestReNova did not assign the spectrum by itself.

## Contradictions

A shift is flagged if it is at least 15 ppm (¹³C) or 2 ppm (¹H) from what other compounds have for the same surroundings, to 4 spheres
or more, and these agree among themselves. If only one other compound is known, less similar ones decide which of the two is
flagged; if they cannot, both are. A ¹³C shift outside the usual range of its hybridisation is flagged too, if the table expects one
inside. nmrshiftdb2's entries are checked in the same way.

With `--csp5`, an author's assignment is also flagged if it is more than 3 ppm (¹³C) or 0.3 ppm (¹H) from what CSP5 expects and from what
nmrshiftdb2 has for the most similar surroundings. A constant difference in a whole file counts as another scale, not as a mistake.

Flagged shifts stay in `shifts` with the reason in the column `flag`, and are listed in `contradictions.csv` with the shift that was
expected. They are not in the lookup table. The errors below are still measured on them.

## 2D and 3D codes

- **2D** codes contain the constitution. They are those of the CDK, as `/chem/hosecode` returns them.
- **3D** codes also contain double bond geometry and stereocentres
  ([Kuhn and Johnson 2019](https://doi.org/10.1021/acsomega.9b00488)). They come from the drawn structure,
  not from conformers. Mirror images get the same code, because their shifts are the same.

¹H shifts are stored with the code of the carbon that carries the hydrogen. The two hydrogens of a CH₂
are not told apart, and OH, NH and SH are left out.

## The cumulative table

`hose cumulative` joins the measured shifts with those of
[1,075,213 COCONUT natural products](https://doi.org/10.5281/zenodo.24872451), and writes `cumulative.sqlt`
(`hose/cumulative.sqlt.gz` in the bucket). It needs `duckdb`, the `corpus.sqlt` of `hose build` in the `--root` folder,
and the first time about 40 minutes on 4 cores for the codes.

::: warning The COCONUT shifts are predicted
They come from [shiftpred](https://github.com/steinbeck/shiftpred), a neural network trained on nmrshiftdb2 and NMRexp.
They are for ¹³C only. Use them to predict, never as data: they do not belong into `original/`, `standardised/` or `anonymised/`.
:::

The table `cumulative` has one row for each code of 1 to 6 spheres, and the numbers of each origin side by side:

| Columns | From |
|---------|------|
| `nmrshiftdb2_compounds`, `nmrshiftdb2_shift` | nmrshiftdb2, measured |
| `dataset_compounds`, `dataset_shift` | The dataset, measured |
| `measured_…` | All measured shifts together, with quartiles and range |
| `nmrexp_compounds`, `nmrexp_shift` | NMRexp, measured, matched with atoms by a program |
| `dft8k_…` | DFT8K, calculated, with quartiles and range |
| `coconut_…` | COCONUT, predicted, with quartiles and range |
| `multiplet_compounds`, `multiplets` | How the ¹H signal is split, see [Multiplets](#multiplets) |

COCONUT has 2D codes only, because 3D codes of a million compounds take days. Entries written as imidic acids instead of
amides are left out.

A prediction uses the measured shifts if they know at least 4 spheres of the atom's surroundings. Otherwise it uses
COCONUT where that knows more spheres. `origin` in the output says which it was.

### Shifts that CSP5 was trained on

Two more origins can be added from the [data of CSP5](https://doi.org/10.5281/zenodo.23668018), as Parquet files with
assigned shifts:

- `--nmrexp`: NMRexp, peak lists read from the text of papers. They are
  measured, but have no atoms: a program matched them by what CSP5 expects. They count among the measured shifts, and
  the columns `nmrexp_…` also show them alone.
- `--dft8k`: ¹H shifts calculated with DFT. They are used only where the measured ones know fewer than 3 spheres.

The third set of CSP5, Exp22K, is nmrshiftdb2 itself. Mean and median errors on the test group with all of
NMRexp (1,095,164 constitutions with matched peaks), in ppm:

| Tested on | ¹³C without | ¹³C with | ¹H without | ¹H with |
|---|---|---|---|---|
| nmrshiftdb2 | 2.413, 0.809 | 2.217, 0.711 | 0.220, 0.090 | 0.210, 0.082 |
| Dataset, assigned by authors | 2.433, 0.878 | 2.316, 0.847 | 0.189, 0.101 | 0.180, 0.093 |
| Dataset, matched by program | 1.975, 0.722 | 1.382, 0.478 | 0.204, 0.090 | 0.151, 0.069 |

The last row looks better than it is, because CSP5 helped to match both the tested signals and NMRexp. DFT8K changes the ¹H
errors by 0.002 ppm at most.

¹³C errors in ppm, on signals whose own compound (and its stereoisomers) was left out of every origin, build of 2026-12-28:

| Tested on | Measured only | Cumulative |
|---|---|---|
| nmrshiftdb2, 40,000 signals | mean 2.25, median 0.80 | mean 1.96, median 0.72 |
| Dataset, assigned by authors, 10,405 signals | 2.41, 0.96 | 2.14, 0.88 |
| The same, compounds that nmrshiftdb2 does not have, 2,065 signals | 2.83, 1.00 | 2.50, 0.88 |

shiftpred has learned from nmrshiftdb2, so it may have seen the tested spectra, and the first row looks better than it is.
The last row is the fairest, but NMRexp may still hold some of those compounds. Later builds report the fixed test group instead.

The codes and shifts of COCONUT alone are in `coconut-codes.parquet`: skeleton (first block of the InChIKey), 2D code with
six spheres, shift.

### Multiplets

NMRexp also states the pattern (d, dd, t …) and the J couplings of most ¹H signals. With `--nmrexp-lists` the table keeps them:

```bash
python -m app.cli hose cumulative --bucket my-bucket --root work --nmrexp work/nmrexp/*.parquet --nmrexp-lists NMRexp_with_ids.parquet
```

`multiplet_compounds` is the number of constitutions with a known pattern. `multiplets` has the three commonest patterns as JSON, each with
its number of constitutions and the median couplings in Hz: `[["d",12,8.1],["dd",3,8.0,2.0]]`. The letters stand in the order of
their couplings, large to small, so `td` and `dt` differ. Signals called `m` tell nothing and are left out. The columns are filled for ¹H and 2D codes only.

The signals were matched with atoms by their shifts alone, so the splitting is independent of the matching. Wide signals are missing, as their
shift is not exact. This adds about 50 MB of text and 3.6 million filled rows.

`hose predict` shows the pattern of the longest code that has one, with 2 spheres or more. `share` says how many of the constitutions have it.
On 6,592 signals of compounds that were left out with their papers:

| | Right |
|---|---|
| Pattern, order of the letters ignored | 83% |
| Pattern, where `share` is 80% or more (80% of the signals) | 90% |
| Couplings, where the pattern is right | median error 0.1 Hz, mean 0.3 Hz |

Each build judges the patterns again on 4,000 constitutions left out of the counts (not their papers), and writes the result to
`multiplets` in `cumulative.json`. The article in the dataset browser shows it with an example, and the prediction page of the dataset browser has a column for pattern and J.

In a test that ranked 954 compounds against about 24 isomers each, patterns and couplings put the right one first in 70% of cases, instead of 62%
with ¹H shifts alone. With ¹³C shifts too it was 89% instead of 88%, no better than with the n+1 rule. Couplings depend on the 3D shape, which 2D codes do not show.

## Predicted by neural networks

`hose predict --csp5` and the prediction page take the shifts from the neural network [CSP5](https://github.com/Goodman-lab/CSP5), and show that of
the table beside them:

```bash
python -m app.cli hose predict "CC(=O)Oc1ccccc1C(O)=O" --database work/cumulative.sqlt --csp5 --solvent CDCl3
```

Ten 3D structures of the molecule are made. The network predicts the five lowest in energy, and their shifts are averaged by their Boltzmann shares at
25 °C. `FAR APART` marks atoms where network and table differ by more than 2 ppm (¹³C) or 0.2 ppm (¹H). It needs the `csp5` package, runs on
your computer, and works without a graphics card. Most molecules take less than 4 seconds.

The dataset browser has one article on nmrXiv prediction, the networks and the table together: methods, experiments, benchmark, limits (menu *About the data*, address `#prediction-method`; `#lookup` leads there too). Its text is `app/scripts/dataset-browser/src/article/prediction.md`, the results behind its figures are in `results.js` beside it. What the table holds and how it does on the test group comes from `cumulative.json`, so these figures follow the current table. Change the text when a network, the averaging or the table changes.
The mean errors on the prediction page are in `app/modules/shift_prediction.py`.

For ¹H our own network is used if its file is there: CSP5 trained further with `hose shiftmodel`. Put the `model.pt` of a ¹H run
into the cache of nmrkit (`NMRKIT_CACHE`, else `~/.cache/nmrkit`) as `shift-model-1H.pt`, or name it in `SHIFT_MODEL_1H`.

Mean errors in ppm on compounds from papers of July 2025 to December 2026, which neither the networks nor the table had seen:

| | ¹³C | ¹H |
|---|---|---|
| Table | 1.25 | 0.146 |
| CSP5, one 3D structure | 0.739 | 0.0891 |
| CSP5, averaged | **0.718** | 0.0865 |
| Our network, averaged | | **0.0846** |

All were tested on the same lists. The papers do not say which peak belongs to which atom, so each shift was compared with the
peak that fits it best; true errors are somewhat larger.

Until January 2027 the shift was a weighted mean of network and table. On about 600 of these compounds, that made the averaged network worse: 0.748 instead of 0.702 ppm for
¹³C and 0.0924 instead of 0.0866 ppm for ¹H (both with CSP5). The table is the better source only for a compound that it has itself.

The quick check of the dataset still joins both. `hose cumulative` learns how much CSP5 counts there, and the ranges, and stores them in the tables `csp5_weights` and
`csp5_ranges` of `cumulative.sqlt`. For that it needs `csp5.sqlt` in the `--root` folder, which `hose build --csp5` writes. It learns from the
shifts that authors assigned, without the test group. The ranges were learned with CSP5 and one 3D structure, and are made for 90%.

They held 83% of the ¹³C and 84% of the ¹H shifts that authors assigned in the test group, with the joined shift of then. With the shifts of the prediction page:

| Within ± | ¹³C | ¹H |
|---|---|---|
| Compounds from recent papers (1,600 of them) | 96% | 95% |
| Our own compounds in no training data | 97% | 86% |

Both compare with the best fitting peak of a list, which makes the shares look a little too good. Part of the misses are lists that lack peaks, above all for ¹H.

## Peak lists from papers (NMRexp)

[NMRexp](https://doi.org/10.5281/zenodo.23668018) holds 2.6 million ¹³C and ¹H peak lists that were read from the text of papers, for
1.3 million compounds. It does not say which peak belongs to which atom. `hose nmrexp` matches them, by the shifts that CSP5 expects:

```bash
python -m app.cli hose nmrexp --source NMRexp_with_ids.parquet --root work --without test-group.csv
```

It needs `csp5`, `pandas` and `pyarrow` (`pip install csp5 pandas pyarrow`; with NumPy 1, take a `pyarrow` below 20). It writes one Parquet file for each 10,240 compounds to `work/nmrexp/`, with a `.json` that counts what became of the lists. The
compounds come in a random order, so the first parts are a fair sample. A part takes about 4 minutes on 4 cores, all 127 about
8 hours. Finished parts are not made again. The shifts are those of the papers, never CSP5's.

A list is used only as a whole: not if it has more ¹³C peaks than the compound has different carbons, if its hydrogens do not add up,
or if it lies beside the expected shifts. Then each match has a `margin`, which says how much less likely every other pairing is
(-log likelihood). Matches below 2 are left out.

On 600 compounds that people assigned in nmrshiftdb2 and whose assignment CSP5 has not learned, wherever the person's shift is in the list:

| `margin` at least | Same peak ¹³C | Same peak ¹H |
|---|---|---|
| 2 | 90% | 96% |
| 3 | 91% | 97% |
| 6 | 92% | 98% |
| 9 | 93% | 99% |

Some of the differences are mistakes in nmrshiftdb2. CSP5 did learn from the lists themselves, but without atoms, so agreement with
CSP5 says nothing about these matches.

## The fixed test group

Every build is judged on the same compounds. `hose testgroup --upload` chose them once and stored the list as
`hose/test-group.csv`; it refuses to do so again. Spectra from one paper resemble each other, so whole papers and whole
constitutions are taken:

- 5% of the papers (all samples of an nmrXiv project count as one paper), 61 in all.
- For databases of single compounds, 5% of the constitutions, but 20% of those that authors assigned, as there are few.
- 4% of the constitutions of nmrshiftdb2.
- Samples with the same raw signals (BMRB and NP-MRD share some) are kept together.

That makes 3,420 constitutions and 2,317 samples. The judged tables, and anything trained for this project, must have no
shift of these constitutions from any source, and nothing from these papers. In `shifts`, the column `test` says `tested`
or `left out`. The lookup table itself uses all shifts, so judge with `hose build`, not with the finished table.

## The range of a prediction

Each prediction has a range (`within` in the JSON, `±` in the text) that should hold the true shift in 90% of cases. The
lowest and highest known shift do not do that: on the test group they held 51%, and the quartiles 25%. So known shifts are
predicted without their own constitution, and sorted by nucleus, number of spheres, number of compounds and spread. Each
class gets the distance that 90% of its predictions stay within. The table `ranges` holds these distances.

On the test group the ranges held 91% of the shifts, for ¹³C and for ¹H. For ¹³C signals assigned by authors it was 84%, or 90%
without the signals that contradict other sources. The range is for all signals of a class together: for the narrowest
ranges it was 84% to 85%.

## Solvents

Every shift keeps its solvent, under one name (`CDCl3`, `DMSO-d6`); mixtures stay as written. nmrshiftdb2 gives a solvent
for only one in seven of its shifts. Predictions do not use it, because it did not help on the test group. These are mean and
median errors in ppm, for signals with a known solvent:

| Signals | All solvents together | Same solvent if 3 compounds have it |
|---|---|---|
| ¹³C, 15,420 signals | 2.120, 0.786 | 2.127, 0.786 |
| ¹³C, not in CDCl₃, 4,643 | 2.481, 1.081 | 2.448, 1.076 |
| ¹H on carbon, 5,808 | 0.207, 0.095 | 0.212, 0.097 |

OH and NH depend much more on the solvent, but only about 700 such shifts have a known one. They are too few for the
test group; with each constitution left out in turn, the error goes from 1.52, 0.94 to 1.47, 0.83 with the solvent.

## How a shift is predicted

The table is asked for the 3D code with 6 spheres, then the 2D code with 6, then both with 5, and so on,
until there is a value. With the cumulative table, the origin is chosen as described above. The prediction is the median, with every constitution counted once. nmrshiftdb2 and Sherlock
work the same way; nmrshiftdb2 uses the mean, Sherlock the median.
With 3 spheres or fewer the shift is marked as rough. `--json` gives the result as data, marked `"predicted": true`.
Do not store it among the measured spectra.

## Test: a network on 3D surroundings

`hose learn` tests whether a neural network learns shifts from the surroundings of atoms, and what it has to be told about them.
It is an experiment. It does not predict for other commands, and it writes nothing to the bucket.

```bash
python -m app.cli hose learn --database corpus.sqlt --root WORK --geometries conformers.sqlt --csp5 csp5.sqlt
```

It needs `torch`, and with `--csp5` the package `csp5`. The same small network (300,000 parameters) is trained with different inputs:

| Name | What it is told |
|---|---|
| `flat` | elements, charges, hybridisation, rings, bonds, and neighbours up to three bonds away; four rounds pass this on along the bonds |
| `3D` | also the distances in one calculated 3D structure, and neighbours up to 5 Å away in space |
| `3D and solvent` | also the solvent, if it is stated |
| `3D, without automatic matches` | as `3D`, but trained only on what people assigned, because the automatic matches lean on CSP5 |

- Shifts come from `corpus.sqlt`. Nothing of the test group is learned from, nor any flagged shift, as in the judged lookup table.
- Automatic matches count half. Temperature and field are not stored with the shifts, so they are not used.
- 3D structures come from `conformers.sqlt` of `hose diversity` (the lowest conformer). Missing ones are calculated from three attempts;
  for nmrshiftdb2 this takes about half an hour on 4 cores.
- `--seeds 2` trains every network twice and averages the predictions. Every finished training is kept in `WORK/runs`, so a second call goes on from there.
- Results: `learn.json` has the errors on the signals that all methods predict, with the difference to the other methods and its 95% range
  over compounds. `learn.sqlt` has every predicted signal; `row` is the rowid in `shifts`.

CSP5 learned from nmrshiftdb2 and from peak lists in papers, so it may have seen compounds of the test group. The automatic matches were made
with its help, so its errors on them mean little.

Results of 2026-12-28, 10 passes over 889,000 shifts of 77,000 structures. Mean / median error in ppm on the test group; for the first three
networks two trainings were averaged:

| | Assigned by people ¹³C | ¹H | nmrshiftdb2 ¹³C | ¹H |
|---|---|---|---|---|
| Signals | 1,694 | 977 | 20,336 | 5,454 |
| Lookup table | 2.43 / 0.88 | 0.191 / 0.104 | 2.42 / 0.82 | 0.224 / 0.090 |
| `flat` | 2.02 / 1.04 | 0.153 / 0.079 | 1.72 / 0.80 | 0.196 / 0.100 |
| `3D` | 1.90 / 0.89 | 0.152 / 0.081 | 1.66 / 0.77 | 0.188 / 0.095 |
| `3D and solvent` | 1.90 / 0.93 | 0.131 / 0.066 | 1.73 / 0.83 | 0.188 / 0.092 |
| `3D, without automatic matches` (one training) | 2.09 / 1.08 | 0.160 / 0.094 | 1.84 / 0.92 | 0.200 / 0.106 |
| CSP5 | 1.79 / 0.65 | 0.136 / 0.060 | 1.38 / 0.40 | 0.217 / 0.090 |

- 3D lowers the ¹³C error by 3 to 6%, in both trainings. For ¹H it is 4% on nmrshiftdb2 and nothing on the dataset's own spectra.
- The solvent helps ¹H outside CDCl₃ (0.225 to 0.190 ppm), and not ¹³C. Most nmrshiftdb2 entries do not state it.
- With 4 spheres or more the table has mostly the smaller error; with fewer, the network is far better.
- Averaging the predictions over up to 10 conformers changed nothing clearly.

## Training a shift network on a cluster

`python -m app.modules.hose.shiftmodel` trains the network of [CSP5](https://github.com/Goodman-lab/CSP5) further on the dataset's own spectra,
or the same network from zero. 3D structures are made as CSP5 makes them, one for each compound or several conformers.

| Command | What it does |
|---|---|
| `prepare` | writes `entries.parquet` (what is learned from) and `test.parquet`; reads the bucket and writes nothing there |
| `more` | writes `entries-more.parquet`: peak lists of the full [NMRexp](https://zenodo.org/records/17296666) for structures that CSP5's copy lacks, nearly all with two or more stereocentres |
| `papers` | a second test, in a folder of its own: peak lists from open papers (CC BY) newer than all training data. Names are read by OPSIN and must give the formula that the paper states. Needs `py2opsin` and Java |
| `shapes` | 3D structures, on processors, can be shared by several jobs; with `--conformers 10` the 5 lowest in energy are kept |
| `doubts` | writes `doubts.parquet`: training lists that are shifted as a whole or lack a peak that CSP5 expects; on a graphics card |
| `faults` | writes `faults.parquet`: which of these are faults of the list, because the lookup table agrees with CSP5. Needs Java. `train --cleaned` leaves them out |
| `train` | one training on a graphics card; stores its state after every pass and when its time is up, and goes on from there |
| `test` | errors of all trainings, CSP5 and the lookup table on the same lists, with 95% ranges over compounds |

- **Learned from:** shifts assigned by people (authors, nmrshiftdb2), and peak lists without atoms: the dataset's own and those of NMRexp.
  A list is paired with the prediction of the moment and counts 0.2. Matches made by the program are left out, because they lean on CSP5.
- **Conformers:** the test averages the shifts over them by Boltzmann shares at 25 °C, from force field energies. In training, each pass takes one conformer, drawn by its share.
  With 10 conformers instead of one, the published CSP5 is 5.6% better for ¹³C and 1.6% for ¹H on the test.
- **Structures read from drawings** can be wrong, so lists from `more` are learned from only if they fit CSP5 as well as 95% of the dataset's own do.
- **Weak spots:** `train --weak 4` counts kinds of atoms with many large errors four times: C=N, C=S, alkene carbons on O or N, acetals, and N-CH of amides.
- **Left out:** the constitutions and papers of the fixed test group, samples that do not fit their structure or have several compounds,
  and licences that are missing or do not allow changed copies.
- **Test:** compounds of the fixed test group that are neither in nmrshiftdb2 nor in NMRexp, so CSP5 has not seen them. The test compares lists:
  each signal takes the peak that makes the whole pairing cheapest; one without a peak counts 10 ppm (¹³C) or 1 ppm (¹H).
- `ops/shiftmodel/slurm.sh` submits the jobs on a SLURM cluster. It refuses a job that could take the total above `CAP` card hours (40).
