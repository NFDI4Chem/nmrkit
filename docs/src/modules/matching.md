# Matching spectra

`matches` names samples that have no compound, by comparing their peaks with peak lists of known compounds. It only proposes: a structure
enters the dataset once two people have confirmed it in the dataset browser.

## Lists to compare with

- **Printed lists.** [NMRexp](https://doi.org/10.5281/zenodo.17296666) (CC BY 4.0) holds 1.5 million 13C and 1.7 million 1H lists that a program
  read from the supporting information of papers from 2010 to 2024, each with the structure drawn beside it. It names the paper, so a sample can
  be compared with the lists of its own paper first. About 2 of 100 structures are misread. It does not cover The Journal of Organic Chemistry.
- **Our own samples** whose compound is known and fits its spectra.

## Propose compounds

```bash
python -m app.cli matches find --bucket nmr-data --root WORK --printed NMRexp_10to24_1_1004.parquet [--upload]
```

`WORK` keeps the peaks and the predicted shifts for the next run. Reading the peaks of 36,000 samples takes about ten minutes, the
comparison about as long. The command needs `pyarrow` and `csp5`. After an import,
`--source NAME` names only the samples of that collection, and keeps the stored proposals for the others. `--upload` stores the proposals in `matches/proposals.json.gz`. They name
compounds, so they must never be copied to `anonymised/`.

Samples from a repository have the DOI of the deposit; their paper is taken from `(paper: DOI)` in their credit.

A proposal needs all of these:

| | List from the sample's own paper | List from elsewhere |
| --- | --- | --- |
| Listed 13C shifts that have a peak | 85% | 95% |
| 13C peaks that the list explains | 80% | 90% |
| Mean deviation | 0.08 ppm | 0.1 ppm |
| Different 13C shifts | 8 | 8 |
| Lead over the next structure | 0.1 | 0.1 |
| 1H list, if there is one | shown only | must fit |

Lists from elsewhere must be in the same solvent. The scales may differ by up to 0.45 ppm. After that, the shifts that CSP5 predicts for the structure
must fit the spectra as in the [quick check](./quickcheck.md), and the structure must contain the elements that the sample has spectra of. Two of our own samples from
the same paper are never used for each other: where they have the same spectrum, one of them usually has the wrong file.

## How often it is right

`--test 3000` names samples whose compound is known, without using the sample itself, and compares:

| List from | Proposals | Same constitution as in the dataset |
| --- | --- | --- |
| own paper | 270 | 258 (96%) |
| elsewhere | 168 | 156 (93%) |

Most of the others are regioisomers, neighbouring compounds of the paper, and misread drawings. Some are faults in the dataset, so the
true share is a little higher. Stereochemistry is not compared and cannot be told from the lists.

## Confirm and enter

In the browser, **Contribute > Confirm matches** shows each proposal beside the spectra. Verdicts are kept in `matches/reviews/<person>.json`.

```bash
python -m app.cli matches enter --bucket nmr-data            # shows what it would do
python -m app.cli matches enter --bucket nmr-data --apply --by NAME
```

A structure is entered if two different named people find it correct and nobody finds it incorrect. People who only signed in with ORCID
cannot confirm, but their "incorrect" holds a structure back. Afterwards rebuild the bags of these samples.
