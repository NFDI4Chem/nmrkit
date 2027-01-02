# Quick check

`dataset quickcheck` compares the measured 1D spectra of each compound with the shifts its
structure should give, and stores a report. It finds samples that are worth a look, such as
swapped files, wrong structures, impure samples and shifted ppm scales. It does not prove a structure.

```bash
python -m app.cli dataset compounds  --bucket my-bucket                       # first, lists the compounds
python -m app.cli dataset review     --bucket my-bucket --all                 # finds shifted scales and disputed spectra
python -m app.cli dataset quickcheck --bucket my-bucket --root work --tables hose --all
python -m app.cli dataset quickcheck --bucket my-bucket --root work --tables hose C1234ABCD  # or --source nmrxiv, --limit 20
```

It needs RDKit, DuckDB, nmr-cli (see `NMR_CLI` under [Dataset](./dataset)) and the `AWS_` variables.
`--tables` names a folder with the files of the [HOSE table](./hose): `corpus.sqlt`, `cumulative.sqlt` and the
three `*-codes.parquet` from `hose/` in the bucket, unpacked, and `csp5.sqlt`, which `hose build --csp5` keeps.
The first run works out `left-out.sqlt` there in about 4 minutes, and again whenever one of the files, or which compounds a paper describes, changed.

::: tip Nothing leaves your computer
The shifts are predicted locally, with our own HOSE table and the neural network CSP5.
No structure and no shift is sent to a service. `POST /validate/assignments` does use the
nmrshiftdb2 website, and needs assigned shifts.
:::

## Results in the bucket

| File | Content |
|------|---------|
| `quickcheck/index.csv` | One row per compound: verdict and the main numbers |
| `quickcheck/samples.csv` | One row per sample of each compound, with its own verdict |
| `quickcheck/exchanged.csv` | Pairs of samples of one paper whose spectra were probably exchanged, see [below](#exchanged-spectra). Only a run with `--all` writes it |
| `quickcheck/reports/<compound>.html` | The report to read: structure, spectra against prediction, all signals |
| `quickcheck/reports/<compound>.json` | The same as data |
| `quickcheck/peaks/<sample>.json` | The peaks, with the signed height of each and the peaks of HSQC, HMBC and COSY spectra where they come from a bag. A new run uses them again unless the sample or its bag changed. `--peaks-only` writes just these |

The reports name the compounds and contain predicted shifts, which are marked as such. Never copy
them into `anonymised/` or use the predicted shifts as data.

## The prediction

The expected shifts join those of the cumulative table and of CSP5, with the weights that `hose predict --csp5` uses.
The published table knows the compound's own spectrum, so with it every spectrum would confirm its structure. `hose/leave_out.py`
therefore works out anew what the sources of the table say. Left out are the compound's own constitution, in any source,
and all constitutions of the papers that describe it. CSP5 cannot unlearn: nmrshiftdb2 and NMRexp, which it learned from,
hold some of the compounds. On those they do not hold, the check is as good as on the others (see below).

Compounds that the HOSE table does not have yet get "cannot tell" and a note. Either build the table again, or let the
unpacked copy know them, which takes minutes and leaves the table in the bucket as it is:

```bash
python -m app.cli dataset quickcheck --bucket my-bucket --root work --source NAME --peaks-only   # CSP5 needs the solvents
python -m app.cli hose extend --bucket my-bucket --root TABLES
python -m app.cli dataset quickcheck --bucket my-bucket --root work --tables TABLES --source NAME
```

`hose extend` adds the compounds, the codes of their atoms and the shifts by CSP5, but no measured shifts.

## The score

As in nmrXiv, each nucleus gets a score from 1 to 10. It starts at 10 and loses 0.5 points per ppm of mean deviation (¹H: 5),
and points for the share of atoms that are off: all 10 if every atom had no signal, 5 if every atom were borderline,
and half of that for atoms whose prediction knows only one or two spheres. nmrXiv takes 2 points for each atom without a signal and
1 for each borderline one, whatever the size of the molecule, so its scores of large molecules are lower. An atom matches within 2 ppm (¹H: 0.2) and is borderline within 4 ppm (0.4), 1.5 times that with
three spheres and twice with fewer. Atoms under the solvent do not count. Unexplained peaks do not lower the score, but
the verdict. A spectrum with the verdict "cannot tell" has no score.

Where authors assigned the spectra, `assignment_check` compares each of their shifts with the one expected for that atom:

| Field | Content |
|---|---|
| `result` | `consistent`, `review`, `inconsistent` (a shift is too far off) or `not_assessable` |
| `rows` | Each shift with its atoms, the expected shift and `ok`, `review`, `fail` or `not_assessable`. Two hydrogens of one carbon are compared by their mean |
| `swaps` | Pairs that fit better the other way round, by at least 2 ppm (¹H: 0.2). Hints, nothing is changed |
| `issues` | `missing_signal`, `prediction_impossible`, `equivalence_violation` |
| `offset` | Median deviation, only where most shifts are off by about the same, so that the reference is probably wrong |

The rules are those of `POST /validate/assignments`, which nmrXiv uses. The prediction and the narrower limits are not.

## How it works

1. The peaks of every 1D ¹³C and ¹H spectrum are read from the sample's bag in `standardised/`, if it has version 4
   or later: they are picked from the noise level, solvent signals are marked, and the review's scale corrections are done.
   The bags are read as they are; the nucleus is taken from the name of the folder.
   Downward ¹³C lines (APT, DEPTQ, DEPT-135) that a bag does not list are read from the processed spectrum `1r` and added
   with negative intensities. Raw signals without a processed spectrum, JEOL and JCAMP-DX files are not covered.
   For other samples nmr-cli picks them from the anonymised copy (`parse-spectra -p -d`, as nmrXiv does), and the downward ¹³C lines are added in the same way.
   2D spectra are not used, nor are ¹H spectra that `standardised/index.csv` lists under `doubtful_phase`,
   nor spectra that `dataset review` found under two compounds (`review/disputed.csv`). The report names them.
2. The richest ¹³C and ¹H spectrum of the sample is taken. DEPT spectra add carbons it does not show.
3. The certain corrections in `review/scales.csv` are added to the shifts, and the solvent found there replaces the
   label. JCAMP-DX and Varian spectra that the list does not name, and all spectra of a bucket without a review, are
   corrected by their own ¹³C solvent lines if these are off by more than 0.3 ppm. Each spectrum is corrected
   once, the report says by how much and why, and the data is not changed. Solvent and reference signals are set aside.
4. Each group of equivalent atoms is matched with a peak. Hydrogens on O, N and S are not predicted,
   but may explain as many peaks as there are.
5. ¹³C decides the verdict of a sample, and ¹H where ¹³C says nothing. Where the review reports `missed-peaks`, a poor
   ¹³C result with peaks for fewer than half of the signals reads "too few peaks to judge" and does not count.
6. A compound with several samples fits if one of them does and none contradicts it. The `note`
   column names the samples that need a look or do not fit.

| Verdict | Meaning |
|---------|---------|
| fits | At least 70% of the expected signals found, at least 85% of the peaks explained, mean deviation at most 2 ppm (¹³C) or 0.2 ppm (¹H) |
| look at it | In between, or ¹³C and ¹H disagree, or one sample fits and another does not |
| does not fit | Less than 70% of the signals found and of the peaks explained, or less than 50% and 85%, with at least two signals missing |
| cannot tell | No usable 1D spectrum, too few peaks, or more than 100 atoms besides hydrogen. Often a weak spectrum, where nmr-cli sees only the solvent |

## How far to trust it

The limits were tried on 3,977 samples of all collections, 1,743 of them from the fixed test group of the HOSE table,
which the ranges and the weight of CSP5 were not learned from. Each spectrum was compared with its stated structure and
with those of three other compounds of about the same size. "Before" is version 3, which used the predictors of nmrshiftdb2
and wider limits.

| | | fits | look at it | does not fit | cannot tell |
|---|---|---|---|---|---|
| Stated structure | before | 79.3% | 20.3% | 0.3% | 0.1% |
| | now | 88.2% | 11.1% | 0.7% | 0.1% |
| Wrong structure | before | 8.6% | 55.8% | 34.5% | 1.1% |
| | now | 2.9% | 35.7% | 60.5% | 0.9% |
| Another compound of the same paper | before | 48.5% | 45.3% | 6.1% | 0.1% |
| | now | 41.2% | 44.7% | 14.0% | 0.2% |

On the test group alone 85.4% of the stated and 3.8% of the wrong structures fit. For 2,881 samples whose compounds are neither in
nmrshiftdb2 nor in NMRexp, so that CSP5 cannot know them from there, it is 91.4% and 3.2%.

So "does not fit" is rarely a false alarm, but a wrong structure is not always caught, and two compounds of one
series are often too alike to tell. A verdict from ¹H alone is weaker: 8% of the wrong structures fit the ¹H spectrum,
3% the ¹³C spectrum. The column `based_on` in the index tells which was used.

## Exchanged spectra

Compounds of one paper are often so alike that the check of a single sample passes a spectrum that belongs to its neighbour.
Two samples together say more. For every two samples of a paper the check adds up how far the ¹³C and ¹H peaks lie from
the expected shifts, first as stated and then with the two structures exchanged. What the prediction gets wrong for a
compound, and what a spectrum lacks, is the same both times, so small differences count.

A pair is listed if each spectrum fits the other structure better and both together gain more than 10 points. One point is
1 ppm in ¹³C or 0.1 ppm in ¹H; a signal costs at most 4. Only nuclei whose shifts are expected for both compounds are used.

Tried on 31,953 samples with a ¹³C spectrum from 1,501 papers: when a sample was exchanged with the compound of its paper that is hardest to
tell from it, 68% of the exchanges were found. As stated, 0.4% of the samples are listed (66 pairs), and real exchanges are among them.

The list is for people to look at. It changes no structure, name, assignment or verdict. It cannot find a spectrum of a compound
that is not in the dataset, nor isomers with nearly the same shifts.
