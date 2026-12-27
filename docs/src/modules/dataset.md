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
| `import` | Brings the samples of a repository into an S3 bucket |
| `match` | Finds the compounds of a journal's samples in the papers' supporting information |
| `rebuild` | Builds anonymised copies again from the originals in a bucket |
| `sync` | Compares the folder with an S3 bucket. With `--upload` it uploads what differs. It never deletes |
| `list` | Shows which id is which compound |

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

## Importing from a repository

```bash
python -m app.cli dataset import nmrxiv --bucket my-bucket --root work --limit 20
python -m app.cli dataset rebuild --source nmrxiv --bucket my-bucket --root work
```

`import` works against the bucket directly. For each sample it gives an id, builds the
anonymised copy, uploads both folders and merges the rows into the shared tables. Samples
that are already in the bucket's index are skipped, so it can be stopped and started again.
`--root` is only a working folder. `rebuild` makes the anonymised copies again after the
rules changed; `--blocked` takes the blocked and held samples instead.

What the source says about a sample goes into `original/index.csv`: structure, `licence`
word for word, `credit`, `doi` and the record's `version`. Two columns limit its use:

- `sharing`: the anonymised copy may be used internally only, for example under a
  no-derivatives licence. It is repeated in `anonymised/index.csv`.
- `anonymised` is `held` when no copy may be made; `note` says why. `rebuild <id>` makes one anyway.

| Source | Samples |
|--------|---------|
| `nmrxiv` | The BagIt archives in nmrXiv's public bucket, stored as they are. Only samples that nmrXiv lists as public, and whose release date is not in the future |
| `npmrd` | Measured spectra from the bulk downloads of [NP-MRD](https://np-mrd.org/downloads), CC BY-NC 4.0. Simulated and predicted spectra are left out |
| `acs-jnatprod`, `acs-joc`, `acs-orglett` | Raw data published with papers of J. Nat. Prod., J. Org. Chem. and Org. Lett., from Figshare. See below |
| `angewandte` | Raw data of papers in Angewandte Chemie, from the deposits listed in `sources/angewandte.json`: Zenodo and the repositories of universities. Each deposit's own licence |
| `zenodo` | Measured spectra of small molecules from the records listed in `sources/zenodo.json`. Each record's own licence; without one its samples are held |

`npmrd` needs about 55 GB for its archives. Give `--cache DIR` to keep them for the next
run. NP-MRD has no record of physical samples, so all spectra of one compound in one solvent
make a sample, separately for deposited spectra and those taken over from other databases. A
spectrum listed under several compounds makes a sample that names all of them, with a note
in `review`.

`zenodo` needs `--cache DIR`. Records on [Zenodo](https://zenodo.org) are organised as their authors liked, so
somebody has to look at a record before it goes into `sources/zenodo.json`. The sample is read from the folder names;
where that fails, the entry has regular expressions that say what to take (`include`, `exclude`) and what names the
sample (`sample`). An archive is deleted from the cache when its last sample is done. Small records come
first. Of large archives, only the parts needed are downloaded.

What a compound number stands for comes from the record's structure files and documents (see `dataset labels`). Two
more things can be put into the cache folder: the supporting information of a paper as `papers/<record>/*.pdf`, and
`structures.csv` with the columns `record,label,name,smiles,basis` for what a person has looked up. Samples
that were imported before that get their structures with

```bash
python -m app.cli dataset zenodo-structures --bucket my-bucket --cache DIR --dry-run
```

It fills in only what is missing. A sample whose structure nobody states clearly stays without one.

`angewandte` works in the same way, `--cache` and `structures.csv` included (`zenodo-structures --source angewandte`).
The journal does not keep raw data, but its authors deposit them and link them to the article. An entry in
`sources/angewandte.json` is the deposit's DOI with `_` for `/` and names the `paper`. Two more options are `archives`,
to read only some files of a deposit, and `nested`, for archives that hold a zip file per compound. Besides Zenodo it
reads Figshare, which several universities use (`figshare` is the article's number there), the Dataverse of TU
Dortmund and TU Wien's InvenioRDM.

### Journals

```bash
python -m app.cli dataset import acs-joc --bucket my-bucket --root work --cache cache --merge-every 1000
python -m app.cli dataset match  acs-joc --bucket my-bucket --cache cache
```

Authors sort raw data into folders in their own ways, mostly by the compound's number in the paper. All spectra with
the same number in one paper make a sample, whichever zip they are in. Its address is `<paper DOI>#<number>`. Words
that tell spectra with the same number apart (`cis-3ak`, `6a-Ts`, `3a crude`) make samples of their own. The files of
a sample are stored in a zip with their original paths; a zip within the published zip becomes a folder. The rules are
in `sources/sifolders.py`. Changing them changes addresses, and a rerun then imports the samples concerned once more.

After `import`, the samples have no compound, only a number (in `original_name`). `match` reads each paper's
supporting information and structure files and fills in name and structure where these are certain (see
[below](#structures-behind-the-compound-numbers-of-a-paper)); `review` says why a sample has none. Samples whose
number is shared with an isomer or a derivative, or whose folder names disagree, stay without a structure. `--again`
repeats it for all samples, after `labels.py` has improved.

Large journals go faster in parts that run at the same time, each with its own `--root`: `--part 1/4` to `--part 4/4`.
With several imports at once, `--merge-every 1000` keeps them from rewriting the shared tables all the time.
Zip files with only MestReNova documents (`.mnova`) are left out, because nmrkit cannot read them.

To add a source, write a class with `samples()` and `fetch()` in
`app/modules/dataset/sources/` and name it in `SOURCES`. The base class explains both.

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

## Structures behind the compound numbers of a paper

Raw data published with papers sits in folders such as `3aa` or `Compound 4 (denigrin G)`. This command says what
such labels stand for:

```bash
python -m app.cli dataset labels 3aa 3ab --pdf si.pdf --structures unpacked-zip/
```

It uses, in this order: structure files and ChemDraw XML drawings that carry the number; the systematic name printed
with the number, read by OPSIN; and a trivial name, looked up in PubChem through the Cheminformatics Microservice
(not with `--offline`). A name's structure has to fit the molecular formula that the paper states for the number.
If sources disagree, or PubChem has several structures under a name, there is no structure and the last column says why.

`dataset match` calls `match_paper()` in `labels.py`. The command needs Java, `py2opsin` and `pdftotext` (poppler-utils).

## Compounds and their samples

```bash
python -m app.cli dataset compounds --bucket my-bucket
```

The index has one row per sample, and a compound can have several samples. This command builds two
tables from the index in the bucket. Run it again after every import.

| File | Content |
|------|---------|
| `original/compounds.csv` | One row per compound: a `C` id, name, CAS number, structure, and all its samples |
| `original/compound-samples.csv` | One row per compound and sample, and how they were matched |

- A compound is one full InChIKey, so stereoisomers are separate compounds. `same_skeleton` lists
  the compounds that share the first block of the key.
- InChI cannot state every kind of stereochemistry, and some sources leave it out. Where the names of
  samples with one InChIKey state different stereoisomers, such as (Rp), (Sp) and rac, each is a compound
  of its own. The column `stereo` tells them apart, and samples that do not say stay in a compound
  without it. So `inchikey` alone is not unique; use `compound_id`.
- Non-standard InChIKeys are converted to standard ones, which needs RDKit.
- A sample with several compounds is listed under each of them. `compounds_in_sample` says how many.
- A sample without a structure joins the compound with its CAS number. If there is none, the CAS
  number becomes a compound without a structure.
- `--look-up` sends such CAS numbers to the [Cheminformatics Microservice](https://api.naturalproducts.net/latest/docs),
  which asks PubChem. The answers are kept in `original/cas-structures.csv` with the date and the
  service's version, and later runs read them from there. Do not use it for CAS numbers that must stay private.
- Ethane and propane are ignored: nmrXiv samples of extracts and unknown fractions carry them as
  placeholders. The list is `PLACEHOLDERS` in `compounds.py`.
- Samples without any of this are in `compound-samples.csv` without a compound id.

`review` says where a source's SMILES, InChI and InChIKey do not describe the same structure, for example
because one is the mirror image of the other. Both stay as the source gives them. If several samples
give different SMILES, one that fits the InChIKey is shown. This check needs RDKit.
It also says where stereochemistry comes only from a sample name, or where names and structure disagree.

Compound ids are random and stay the same between runs, so keep `compounds.csv`. They are not
written to `anonymised/` or `standardised/`.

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

Bruker, Varian/Agilent, JEOL Delta and JCAMP-DX are supported, also inside zip files, and zip
files within those. In the copy they look like this:

| Format | Files | What is rebuilt |
|--------|-------|-----------------|
| Bruker | `<n>/fid`, `<n>/acqus`, `<n>/pdata/...` | Parameter files, as above |
| Varian/Agilent | `<n>/fid`, `<n>/procpar` | `procpar`, from the listed parameters. Processed data (`datdir`) is left out |
| JEOL Delta | `jeol/<n>.jdf` | Header texts are blanked, parameters filtered, the text copy of all settings dropped. The signal is unchanged |
| JCAMP-DX | `jcamp/<n>.jdx` | Everything but the listed fields |

nmr-cli cannot open 2D Varian data yet, so `verify` reports those samples.

Only measured spectra are wanted. Files whose path says simulated, predicted or calculated
are left out.

## Reproducibility

An id is random when it is first given and then stays with the folder. Adding the same
files again returns the same id, and changed files are reported instead of replaced. The
same input and rules give byte-identical output. Each result records `rules_version`,
which changes with any edit to the rules or the code, and `anonymised_sha256`.

Keep `original/index.csv`: without it, ids cannot be given again.

## Adding a command group

`app/cli.py` holds the command line. Write a function like `add_dataset_commands` for the
new group and call it in `main`.
