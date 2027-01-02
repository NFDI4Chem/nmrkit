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

Other files in the folder of a sample, such as a report, are kept with it, up to 50 MB and 200 files per sample. They are published only if the
submitter ticks the box for it. Structure files among them are never sent.

## Files and folders

**Files** shows the upload as in nmrXiv: the folders on the left, the content of the open one on the right, as a list or as tiles. Each
folder at the top is a sample. The page of a sample has the same view of its own files, beside **Quick check**, **Assign peaks** and **Experiments**. People can

- search, sort, and read text files such as `acqus`
- select experiments and move them to another or a new folder, also by drag and drop
- rename samples and experiments
- download a selection as a zip
- drop more samples into it
- remove samples and experiments. What was moved or removed can be undone. Removed files count for the size of the upload until **Delete for good**.

The measured files are never changed. A sample whose experiments change is checked again, and a comment on its structure is then asked for again.
Samples that are submitted cannot be changed.

## Assigned peaks

Which peak belongs to which atom is read from files in the folder of the sample: NMReDATA (`.sdf`), the SDF export of MestReNova, and `.mnova`. The file
must have the structure of the sample. A peak goes to the 1D spectrum of its nucleus.

Otherwise the page asks for it. **Assign peaks** on the page of a sample works as for the compounds of the dataset, and can confirm all automatic
assignments of a spectrum at once. Assignments are not needed to submit a sample. They move along with an experiment to a sample with the same structure.

They stay in the upload (`assigned/<sample>.json`) and do not go into the dataset. nmrXiv gets them as `assignments.nmredata.sdf`, and in `publication-metadata.json` for its own table of assignments.
Atoms are named by their number in the structure file: `C3`, or `H3` for the hydrogens there.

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

1. The submitter connects their nmrXiv account, once.
2. They enter authors, citations, keywords and a licence, and agree to nmrXiv's terms. An ORCID iD fills in an author, a DOI a citation, and affiliations are searched in ROR. The server looks these up. If it cannot reach Crossref, the page asks Crossref itself, which then sees the DOI and the visitor's IP address.
3. The server puts a zip of the samples in the transfer bucket and sends nmrXiv a link that works for one day.
4. nmrXiv validates the samples and publishes them with DOIs. This cannot be undone.
5. The server deletes the zip and shows the DOI.

| Way to publish | Zip and DOI | Needs | Release |
| --- | --- | --- | --- |
| Each sample on its own | one per sample | author, licence | at once |
| As one publication | one zip, a DOI for the publication and each sample | also title, description, keyword and citation | at once, if each citation has a DOI, or at a later date (embargo) |

nmrXiv has an embargo only for publications. `GET /api/v1/nmr-data/features` says what an nmrXiv can do; one without it gets single samples only, and takes API tokens only.

nmrXiv takes the samples at `/api/v1/nmr-data/upload`. A submission keeps its id at every attempt, so nmrXiv never has it twice.
What each person submitted is recorded in `submissions/<login>.json` in the dataset's bucket.

## The nmrXiv account

**Connect nmrXiv account** leads to `/connect/nmr-data` of nmrXiv. The person signs in there, with ORCID or a password, and agrees. nmrXiv sends them back to
`/api/uploads/account/return` with a code that works once, for two minutes, and the server exchanges it for a token (authorization code with PKCE). Somebody who
signed in to the browser with ORCID goes straight to ORCID at nmrXiv. nmrXiv only sends people back to the addresses in its setting
`NMR_DATA_REDIRECTS`; the browser's own address is `--site-url`.

An API token from nmrXiv can be pasted instead. Either way the server keeps the token encrypted in `<uploads>/accounts`, for this nmrXiv only, until the person disconnects. The key is in the
cache folder (`nmrxiv-accounts.key`), not beside the tokens. This needs the package `cryptography`; without it tokens are kept in memory and are gone after a restart.
No answer of the server contains a token.

## Guide and tour

**Guide** explains folders, formats, the quick check, assignments and publishing with examples to try (`#upload/guide`). **Tour** walks through the page that is open. It starts by itself at the first
visit of each page, and the browser remembers that (`upload-tour` in its local storage).
