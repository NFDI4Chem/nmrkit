# Dataset Module

The dataset commands turn NMR samples into a dataset for training structure
elucidation (CASE). Every sample gets a neutral id, and an anonymised copy that does
not reveal the compound. People's names are not a target, but most of them go too.

These are command line tools, not API endpoints. They work on a local folder, and `sync`
copies that folder to object storage.

## Adding data

```bash
python -m app.cli dataset add    path/to/samples/* --source my-collection --root nmr-data
python -m app.cli dataset run    --all --root nmr-data
python -m app.cli dataset verify --all --root nmr-data
```

| Command | What it does |
|---------|--------------|
| `add` | Takes one folder per sample, copies it to `original/<id>/files/` and registers it |
| `run` | Builds `anonymised/<id>/`, checks it, and publishes it only if it is clean. Finished samples are skipped |
| `check` | Searches published copies for leaks again |
| `verify` | Opens published copies with **nmr-cli**, the reader behind NMRium, and counts the spectra |
| `sync` | Compares the folder with an S3 bucket. With `--upload` it uploads what differs. It never deletes |
| `list` | Shows which id is which compound |
| `browse` | Opens a web app to look at standardised samples and add metadata |

The exit code is 0 when everything is clean, 1 when a sample has a problem and 2 for a
usage error.

The commands need Python only. Formula, SMILES, InChI and InChIKey are filled in when
RDKit is installed. `verify` runs `nmr-cli`; set `NMR_CLI` if it is started another way,
for example `NMR_CLI="node app/scripts/nmr-cli/build/index.js"`.

## Collections with mixed folders

When a collection does not have one folder per sample, group it first. `plan` writes
`grouping.csv`, which says which folders form one sample and why; `register` then runs
`add` for each sample.

```bash
python -m app.cli dataset plan     raw-data --config collection.json --out grouping.csv
python -m app.cli dataset register raw-data --config collection.json --plan grouping.csv --root nmr-data
```

```json
{
  "source": "my-collection",
  "origin": "where the folder came from",
  "wrappers": ["to do"],
  "reference": ["old PDFs"],
  "status_words": ["impure"],
  "name_prefixes": ["Anna_"]
}
```

`wrappers` hold several samples, `reference` folders are skipped, and the last two are
removed from folder names before they are used as compound names. `run_pattern` can be set
to the pattern of your spectrometer's run names. `grouping.csv` names compounds, so keep
it with the originals and out of the repository.

## Corrections

When a person finds a wrong label, record it in
`original/_sources/<collection>/corrections.json`. Every `run` applies the file, so a
rebuild never loses a correction, and a changed entry rebuilds its sample.
`original/<id>/` itself is never changed. The file names compounds, so keep it with the
data and out of the repository.

```json
{
  "samples": {
    "N2345678A": { "compound_name": "menthol", "cas": "89-78-1", "note": "label was swapped" },
    "N2345678B": { "exclude": ["exports/other.jdx", "old.zip: 3"] },
    "N2345678C": { "solvent": "CDCl3", "rereference": true },
    "N2345678D": { "withhold": "mixture" }
  }
}
```

| Key | Effect |
|-----|--------|
| `compound_name`, `cas`, `smiles`, `note`, `review` | New values in `index.csv`. Formula and InChI follow from `smiles`. A new name clears `review` unless one is given |
| `exclude` | Files or folders below `files/` that must not reach the copy |
| `solvent` | The solvent the spectra were really measured in |
| `rereference` | Moves the shift scale so that the CDCl3 signals are at 7.26 and 77.16 ppm. Signal files are not touched, and JCAMP files keep their own scale. Needs a 1H and a 13C raw signal |
| `withhold` | Reason; the sample is taken out of `anonymised/` |

Deleting an entry rebuilds the copy without it, but values it wrote to `index.csv` stay.

`run` also points out what a person should look at, in the `findings` column of
`original/index.csv`. It does not block or change anything because of them:

- the 13C signal shows CDCl3, but another solvent is given, or the signal is more than
  1 ppm from its place;
- a JCAMP export comes from another spectrometer run than the Bruker data beside it;
- copies of one raw signal have different processed spectra. Only the first is kept.

## Object storage

```bash
export AWS_ENDPOINT=... AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
python -m app.cli dataset sync my-bucket --root nmr-data            # compare only
python -m app.cli dataset sync my-bucket --root nmr-data --upload
```

`sync` compares size and MD5, and needs `boto3`. Files that exist only in the bucket are
listed, and the exit code is then 1.

`original/index.csv`, `original/evidence.csv` and `anonymised/index.csv` hold rows for
every collection, and an upload replaces the whole file. `sync` therefore does not upload
one of them when the bucket's copy lists samples that are not in
the local `original/index.csv`. It cannot see
that a row in the bucket is newer, so start from the latest tables, and let only one
person or job upload at a time.

## Browsing and adding metadata

`browse` starts a web app on your computer. It lists the compounds in `standardised/`, shows
their spectra in **NMRium**, checks the bags, and lets you add metadata.

```bash
cd app/scripts/dataset-browser && npm ci && npm run build && cd -    # once, and after an update
python -m app.cli dataset browse --bucket my-bucket --author Ada     # or --root nmr-data
```

Then open http://localhost:8765. `--bucket` needs the same `AWS_` variables as `sync`, and
`--port` changes the port.

- Choose a compound to load the spectra of all its samples together. Above 300 MB, the rest
  loads on request. **Samples and spectra** has a row for each sample and a column for each type
  of spectrum: click a mark, a row or a column to see only those spectra. The details of a sample,
  with its authors, licence, bag check and your metadata, are below the spectra. Samples without
  a known compound stand at the end of the list. This needs `original/compounds.csv` and
  `original/compound-samples.csv`.
- If the spectra are in several **solvents**, choose one to load only the samples measured in it.
  Different spellings count as one solvent, and "DMSO" or "MeOD" as the deuterated one. Spectra
  without a solvent are under "Not recorded". **Highlight solvent peaks** marks where the solvent
  and its water are expected. Where the quick check found the 13C scale to be off, the mark moves along.
- **Hover over an atom** in the structure to mark its peaks, and click it to keep them marked.
  **Peaks of the atoms** lists them all; pointing at a row marks the atoms. **Enlarge** shows both
  side by side. Purple solid lines are the authors' assignments, from `hose/shifts.csv.gz`. They stand
  at the shift the authors gave, which can differ from the spectrum if it was referenced differently.
  Blue dashed lines come from the quick check, from `quickcheck/reports/`: a program matched them with
  predicted shifts, and nobody checked them. Yellow to red discs show 13C shifts that are 3, 6 or 10 ppm
  off the prediction.
- **Quick check** shows its verdict for each sample and nucleus, and the peaks it could not explain.
- **Statistics** at the top links to the page given with `--statistics-url` or the variable
  `DATASET_STATISTICS_URL`, and **Diversity analysis** opens `hose/report.html` of the dataset.
  Without them the links are not shown.
- **Search by structure** takes a drawing, a SMILES or a SMARTS and finds compounds that contain
  it, are similar to it, are exactly it, or are a stereoisomer of it. The index is built in
  memory from `original/compounds.csv` at the first search, so it needs no database. The text
  search covers names, CAS numbers and formulas.
- **To check** marks compounds whose SMILES and InChI do not agree, from the column `review`.
  Structure searches follow the InChI for them.
- **Download bag** gives the bag as one zip file, which nmrXiv's own viewer opens too.
- Untick **Show compound names** to look at spectra without knowing the compound. Your browser
  remembers the choice.
- Metadata is saved in `metadata/<id>.json`, next to `original/` and `standardised/`, because
  it can name the compound. Training jobs must not read it. Bags are never changed.
- Each save keeps the earlier versions in `history`. If someone else saved the sample since
  you opened it, your save is refused instead of replacing theirs.
- Changes made inside NMRium, such as picked peaks, are not saved.

The storage keys stay in the server. It has no login, so it only accepts connections from
your own computer and is not part of the NMRKit API.

The app is built from the source of nmrXiv's
[BagIt viewer](https://github.com/NFDI4Chem/nmrxiv/tree/main/resources/bagit-viewer),
taken from a fixed commit by `tools/fetch-viewer.mjs`. To work on it, run `npm run dev` beside
a running `browse`.

## Where the ids are explained

| File | Content |
|------|---------|
| `original/index.csv` | One row per id: source, folder name, compound name, CAS number, structure, `review`, `findings`, checksums |
| `original/evidence.csv` | Every compound name and CAS number found, and in which files |
| `original/<id>/source.json` | Origin and a checksum for every file |
| `original/<id>/anonymise-report.json` | Which source experiment became which number |
| `anonymised/index.csv` | Nuclei, pulse programs, solvent, field. No compound information |

`review` lists what a person should look at before the spectra are validated: conflicting
CAS numbers, a wrong check digit, a title that does not match the folder, or several
structures.

::: warning
Everything in `original/` holds the answers, so training jobs must not read it.
View the CSV files in Excel, but do not save them there: Excel turns some CAS numbers
into dates.
:::

## Rules

`app/modules/dataset/rules.json` lists what may appear in an anonymised copy.
Everything else is left out.

1. Signal and spectrum files are copied byte for byte.
2. Bruker parameter files are rebuilt from the listed settings. Titles, comments, file
   paths, user names and dates go.
3. JCAMP-DX files are rebuilt with one spectrum per file. Structures, assignments and
   peak tables go.
4. Titles, audit files, structures, PDF, images, MestReNova and NMRium files are left out.
5. Probe tuning curves, and experiments with the same raw signal as an earlier one, are
   left out. A copy that has a processed spectrum is preferred over one that has none.
6. An unknown solvent is left out and noted in the report. Add it to `rules.json` if it
   is real.
7. The finished copy is checked again: every line must be allowed, and no known name, CAS
   number, run code or structure may remain. One hit blocks the sample.

Bruker and JCAMP-DX are supported, also inside zip files. JEOL and Varian/Agilent samples
are blocked with a message.

## Reproducibility

An id is random when it is first given and then stays with the folder. Adding the same
files again returns the same id, and changed files are reported instead of replaced. The
same input and rules give byte-identical output. Each result records `rules_version`,
which changes with any edit to the rules or the code, and `anonymised_sha256`.

Keep `original/index.csv`: without it, ids cannot be given again.

## Adding a command group

`app/cli.py` holds the command line. Write a function like `add_dataset_commands` for the
new group and call it in `main`.
