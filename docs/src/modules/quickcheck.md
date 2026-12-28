# Quick check

`dataset quickcheck` compares the measured 1D spectra of each compound with the shifts its
structure should give, and stores a report. It finds samples that are worth a look, such as
swapped files, wrong structures, impure samples and shifted ppm scales. It does not prove a structure.

```bash
python -m app.cli dataset compounds  --bucket my-bucket                       # first, lists the compounds
python -m app.cli dataset review     --bucket my-bucket --all                 # finds shifted scales and disputed spectra
python -m app.cli dataset quickcheck --bucket my-bucket --root work --all
python -m app.cli dataset quickcheck --bucket my-bucket --root work C1234ABCD  # or --source nmrxiv, --limit 20
```

It needs RDKit, Java, `jpype1`, `pystow`, nmr-cli (see `NMR_CLI` under [Dataset](./dataset)) and the
`AWS_` variables. The first run downloads the predictors of
[nmrshiftdb2](https://sourceforge.net/projects/nmrshiftdb2/files/data/) (42 MB) and the CDK.

::: tip Nothing leaves your computer
The shifts are predicted locally, with the program and HOSE codes that nmrshiftdb2 publishes.
No structure and no shift is sent to a service. `POST /validate/assignments` does use the
nmrshiftdb2 website, and needs assigned shifts.
:::

## Results in the bucket

| File | Content |
|------|---------|
| `quickcheck/index.csv` | One row per compound: verdict and the main numbers |
| `quickcheck/samples.csv` | One row per sample of each compound, with its own verdict |
| `quickcheck/reports/<compound>.html` | The report to read: structure, spectra against prediction, all signals |
| `quickcheck/reports/<compound>.json` | The same as data |
| `quickcheck/peaks/<sample>.json` | The peaks, with the signed height of each and the peaks of HSQC, HMBC and COSY spectra where they come from a bag. A new run uses them again unless the sample or its bag changed. `--peaks-only` writes just these |

The reports name the compounds and contain predicted shifts, which are marked as such. Never copy
them into `anonymised/` or use the predicted shifts as data.

## How it works

1. The peaks of every 1D ¹³C and ¹H spectrum are read from the sample's bag in `standardised/`, if it has version 4
   or later: they are picked from the noise level, solvent signals are marked, and the review's scale corrections are done.
   The bags are read as they are; the nucleus is taken from the name of the folder.
   They list upward lines only. Downward ¹³C lines (APT, DEPTQ, DEPT-135) are read from the processed spectrum `1r` and added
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
| fits | At least 70% of the expected signals found, at least 85% of the peaks explained, mean deviation at most 2.5 ppm (¹³C) or 0.25 ppm (¹H) |
| look at it | In between, or ¹³C and ¹H disagree, or one sample fits and another does not |
| does not fit | Less than 70% of the signals found and of the peaks explained, or less than 50% and 85% |
| cannot tell | No usable 1D spectrum, too few peaks, or more than 100 atoms besides hydrogen. Often a weak spectrum, where nmr-cli sees only the solvent |

## How far to trust it

The limits were set on 531 samples from four collections. As a control, 525 of these samples were
compared with the structure of another compound of about the same size.

| | fits | look at it | does not fit | cannot tell |
|---|---|---|---|---|
| Stated structure | 54% | 27% | 2% | 17% |
| Wrong structure | 5% | 34% | 40% | 21% |

So "does not fit" is rarely a false alarm, but a wrong structure is not always caught, and
isomers with similar shifts can both fit. A verdict from ¹H alone is weaker: 11% of the wrong
structures fit the ¹H spectrum, but 3% the ¹³C spectrum. The column `based_on` in the index tells which was used.
