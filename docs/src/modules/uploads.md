# Uploads

In the [dataset browser](/deployment/dataset-browser), people upload folders with their own spectra (**Contribute > Upload**). Each
sample goes through the [quick check](/modules/quickcheck). Samples that pass can be published in nmrXiv.

```bash
python -m app.cli dataset browse --root WORK --uploads ./uploads
```

It needs `nmr-cli` (or its command in `NMR_CLI`).

## Samples

A sample is a folder with experiments in it: Bruker or Varian folders, or JEOL and JCAMP-DX files. These may lie one by one in folders named like experiments, such as `1_1h` and `2_13c`. Folders and zip files work.

| Limit | |
| --- | --- |
| One sample | 200 MB, 60 experiments |
| One upload | 2 GB, 50 samples |
| Kept for | 14 days |

Structures come from `.mol` or `.sdf` files in the folder, from a table (`.csv` or `.tsv`, with a column for the folder and one
for SMILES or InChI), from a pasted table, or are drawn. If the files disagree, the person chooses.

## Which samples can be submitted

| Quick check | |
| --- | --- |
| Consistent | yes |
| Needs review, Inconclusive | after the submitter has said why the structure is right; the comment is published too |
| Inconsistent | no |

Only uploads can be submitted, not samples of the dataset. An upload with the same measurement as a sample from nmrXiv is refused,
except on a test site of nmrXiv. If the measurement came from elsewhere, the page only says so.
Signals are compared by their checksums, from `original/<id>/source.json` and, for samples that came as a zip, from the manifest of the bag.
If a sample from nmrXiv of the same compound has neither, an upload is refused too, because nobody can tell.

## Exchanged spectra

When all samples of an upload are checked, they are compared with each other as in the
[quick check](/modules/quickcheck#exchanged-spectra): do the spectra of two compounds fit better with their structures exchanged? If the
person gives the DOI of the paper, the samples that the dataset has from this paper are compared too. The DOI can be given or changed later; only
this comparison is made again then.

The result is a hint. It changes neither the verdict nor whether a sample can be submitted, and nothing in the dataset. A sample needs
a ¹³C spectrum for it. A single sample without a DOI, or whose paper the dataset does not have, cannot be compared.

`GET /api/uploads/<id>` gives `doi`, `ours` (how many samples of the dataset were compared, `null` while the comparison is not done), `not_compared` (whether it failed; it is tried again) and for each
sample `exchanges` (`null` if it was not compared, an empty list if nothing was found). `PUT /api/uploads/<id>/doi` sets the DOI.

## Submitting

Publishing is on when both `--nmrxiv-url` and `--transfer-bucket` are given.

1. The submitter connects their nmrXiv account with an API token. The server keeps the token in memory only.
2. They enter authors and a licence, and confirm the list of samples.
3. The server puts a zip of each sample in the transfer bucket and sends nmrXiv a link that works for one day.
4. nmrXiv validates the sample and publishes it **at once, with a DOI**. This cannot be undone.
5. The server deletes the zip and shows the DOI.

nmrXiv takes these samples at `/api/v1/nmr-data/upload`. A sample keeps its id at every attempt, so nmrXiv never has it twice.
What each person submitted is recorded in `submissions/<login>.json` in the dataset's bucket.
