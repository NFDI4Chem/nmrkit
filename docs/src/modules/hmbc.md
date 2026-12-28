# Which HMBC peaks to trust

Structure elucidation reads an HMBC peak as "this hydrogen is 2 or 3 bonds from this carbon". Some peaks come from 4 or
more bonds, from directly bonded pairs that the filter let through, or from noise. The `hmbc` commands learn to tell them
apart, from samples whose structure is known. A finished model needs the peaks and the formula of a sample, not its structure.

```bash
pip install lightgbm
python -m app.cli hmbc collect --bucket nmr-data --root WORK   # about 3 minutes; only reads the bucket
python -m app.cli hmbc learn --root WORK                       # less than a minute
python -m app.cli hmbc score PEAKS.json --formula C15H22O2 --model WORK/hmbc-model.json
```

`WORK` is the folder of `hose build --csp5`: `corpus.sqlt` and `csp5.sqlt` are read. `collect` writes `hmbc-peaks.csv.gz`,
`learn` writes `hmbc-model.json` and `hmbc-report.json`. `score` reads a file as `quickcheck/peaks/<sample id>.json` has it, and
prints for each peak the probability that it is real.

## Where the truth comes from

The atoms at both ends of a peak must be known without the HMBC, or the peaks would confirm themselves. So the peaks are
matched with atoms anew by shifts, DEPT and HSQC alone, or the authors' assignments are used. Then a peak is

- **real** if atoms known to have its two shifts are 2 or 3 bonds apart,
- **false** if no two atoms that could be there are. Atoms without an assigned shift may be anywhere near their expected one, and
  a peak at a signal that no atom explains is not called false,
- **without a label** otherwise. That is about half of all peaks, so the numbers below hold for the clearer half.

Authors may have used the HMBC for their own assignments. A sample is left out if its HMBC shows fewer than 15% of the
known pairs 2 or 3 bonds apart, or if fewer than 4 such pairs are known.

## What the model sees

Each peak is described by about 40 numbers (`peaks.py`): its height compared with the strongest, the median, its row and its
column; how far the next 1D and HSQC signals are; solvent; the HSQC peak of the same carbon, and pairs of peaks one half of a
one-bond coupling to each side; whether COSY leads to the carbon too; and the formula. The learner is LightGBM.

## Results

State of 2026-12-28: learned from 2,558 samples with 25,926 real and 14,286 false peaks. The limits were chosen in the training
samples so that 95% of the real peaks at signals stay. These are the results on the [fixed test group](./hose.md#the-fixed-test-group),
247 samples; the 95% ranges come from drawing whole samples.

"At signals" is a rule without learning: the peak must have a 13C signal that is not the solvent at one end, and a 1H or HSQC
signal at the other.

| Test group | | Real kept | False kept | False among the kept |
|---|---|---|---|---|
| Matched by program: 1,861 real, 1,126 false | height limit | 93% | 85% | 36% |
| | at signals | 100% | 11% | 6.1% |
| | learned | 95% | 3% (2 to 4) | 1.9% |
| Assigned by authors: 1,635 real, 754 false | height limit | 90% | 81% | 29% |
| | at signals | 98% | 8% | 3.4% |
| | learned | 95% | 2% (1 to 4) | 1.2% |

Most false peaks are at no signal at all, and the plain rule finds them. This part looks easier than it is, because labels and rule
both look at positions. The model is needed for what remains, false peaks with a signal at both ends:

| Test group, peaks at signals | | Real kept | False kept |
|---|---|---|---|
| Matched by program: 1,861 real, 121 false | height limit | 93% | 83% (74 to 91) |
| | learned | 95% | 28% (18 to 39) |
| Assigned by authors: 1,608 real, 57 false | height limit | 90% | 77% (64 to 89) |
| | learned | 96% | 32% (16 to 48) |

In a crowded place a peak is called real as soon as one pair of atoms fits, so counting candidates could pass for skill. Where
only one pair of atoms can be meant, the picture is the same: of 41 false peaks 20% are kept, by height 80%; in cross-validation
of 524 false peaks 24%, by height 94%. Without the heights the model is clearly worse, without the formula it is not.

## Real peaks that were never picked

nmr-cli keeps 2D peaks above 15 times the noise and above 3% of the strongest peak. In 131 processed HMBC spectra of 240 drawn,
579 pairs known to be 2 or 3 bonds apart were looked up in the spectrum itself. The last column shows how often there is as
much at 1,031 places where the atoms are 6 or more bonds apart. Hydrogens with two shifts, as in many CH2 groups, were left out:

| | Expected pairs | Places without a link |
|---|---|---|
| Picked | 61% | |
| Not picked, 15 times the noise or more | 16% | 6% |
| Not picked, 5 to 15 times the noise | 13% | 7% |
| Nothing above 5 times the noise | 10% | 82% |

So about a quarter of the expected links are visible but not in the peak lists. Half of those above 15 times the noise are below
3% of the strongest peak.

## A list with lower limits

```bash
export NMR_CLI="node app/scripts/nmr-cli/build/index.js"
python -m app.cli hmbc pick --bucket nmr-data --root WORK               # nearly two hours on 4 cores; can be stopped and started again
python -m app.cli hmbc collect --bucket nmr-data --root WORK --picked
python -m app.cli hmbc learn --root WORK
python -m app.cli hmbc list --bucket nmr-data --root WORK
```

`pick` lets nmr-cli keep HMBC peaks from 5 times the noise and 0.5% of the strongest peak, through the hint `limits`. Bags, viewer
and stored peaks keep the usual limits. `list` writes `hmbc-list.csv.gz` with a row per peak: sample, shifts, height, `real` (the
probability), `keep` (the limit that keeps 95% of the real peaks) and `keep_strict` (in the training samples at most 2% of the kept
peaks with a label are false). A sample that the model learned from is scored by a model that has not seen it.

A trial with 968 training and 242 test samples compared both pickings. A link is expected if two known atoms are 2 or 3 bonds apart:

| Test group | Expected links kept | False peaks per sample |
|---|---|---|
| Usual limits, all peaks | 64% | 5.6 |
| Usual limits, learned (at most 2% false in training) | 60% | 0.14 |
| Lower limits, learned, as strict | 69% | 0.12 |
| Lower limits, learned, 95% of the real peaks kept | 76% | 0.33 |

The kept peaks without a label also rise, from 8 to 11 or 14 per sample. Whether they are right is not known.

State of 2026-12-28: 4,491 samples in the list, learned from 2,661. On the test group `keep` holds 96% of the real peaks and 25% of
the false ones at signals (author-assigned: 96% and 22%), `keep_strict` 89% and 13% (88% and 10%).
