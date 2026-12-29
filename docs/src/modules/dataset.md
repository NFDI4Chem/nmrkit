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
python -m app.cli dataset bag    --all --root nmr-data
```

| Command | What it does |
|---------|--------------|
| `add` | Takes one folder per sample, copies it to `original/<id>/files/` and registers it |
| `run` | Builds `anonymised/<id>/`, checks it, and publishes it only if it is clean. Finished samples are skipped |
| `check` | Searches published copies for leaks again |
| `verify` | Opens published copies with **nmr-cli**, the reader behind NMRium, and counts the spectra |
| `import` | Brings the samples of a repository into an S3 bucket |
| `rebuild` | Builds anonymised copies again from the originals in a bucket |
| `bag` | Packages the originals as BagIt bags in `standardised/`, like nmrXiv's. Bags that are up to date are skipped |
| `bag-bucket` | Does the same for the samples of an S3 bucket, one at a time |
| `validate` | Checks the bags: checksums, completeness, and whether the description fits the files |
| `sync` | Compares the folder with an S3 bucket. With `--upload` it uploads what differs. It never deletes |
| `list` | Shows which id is which compound |

The exit code is 0 when everything is clean, 1 when a sample has a problem and 2 for a
usage error.

The commands need Python only. Formula, SMILES, InChI and InChIKey are filled in when
RDKit is installed. `verify` and `bag` run `nmr-cli`; set `NMR_CLI` if it is started another way,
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

## Bags

`bag` makes the bags that nmrXiv would publish, so its BagIt viewer opens them. They are
built from `original/` and **name the compound: train on `anonymised/` only.**

```
standardised/index.csv                  facts, sizes and checksums, one row per bag
standardised/collections.json           what a person states for a whole source
standardised/<id>/
  bagit.txt  bag-info.txt  manifest-sha256.txt  tagmanifest-sha256.txt
  data/<sample name>/
    10_1h/  12_hsqc/                    one folder per experiment, the files as received
    <InChIKey>.sdf                      the structure
    nmrxiv-meta/<id>.nmrium             the spectra for NMRium, with peaks
    nmrxiv-meta/bio-schema.json         compound, authors, licence, DOI and each experiment
    nmrxiv-meta/CITATION.cff
    nmrxiv-meta/images/                 a preview of each spectrum
```

- **nmrXiv samples** keep the bag nmrXiv published, unchanged.
- **Facts** come from the source. What the source does not say, such as an author or a DOI,
  is left out, never guessed. A structure that the source does not give is taken from
  `original/compounds.csv`, where it was found by CAS number.
- **Peaks** are picked by `nmr-cli` the way nmrXiv does it: `ranges` in 1D and `zones` in 2D
  spectra. They are automatic, not reviewed, and small signals can be missing. `logs` in the
  `.nmrium` file names each spectrum they were picked for. If picking
  takes too long or fails, the bag has no peaks. Integrals come from the original files.
- **Corrections** in `corrections.json` are applied. A corrected solvent is mentioned in the
  description.
- **No bag** is made for samples that are `held` or `withheld`, or without a spectrum that opens.

Bags are folders, not zip files, so that one experiment can be loaded alone.

For data that was never published, state author and licence in `standardised/collections.json`:

```json
{
  "my-collection": {
    "licence": "CC0-1.0",
    "publisher": "Unpublished",
    "authors": [{ "given": "Ada", "family": "Example", "affiliation": "A University", "orcid": "" }]
  }
}
```

`not_in_viewer` in the index lists experiments that are in the bag but that NMRium does not
open, mainly 2D Varian data. If NMRium does not open a JCAMP file, a simpler copy with the same
points is put beside it (`-readable-1.jdx`). A processed spectrum is left out when its parameter
files or its real part are missing, because it keeps NMRium from opening the raw signal.

`doubtful_phase` lists 1H spectra for which only the raw signal exists and the automatic phase
correction left much signal below zero. Do not rely on their peaks.

The previews need a browser and a page that shows NMRium. `BASE_NMRIUM_URL` is the address of
that page, and `SNAPSHOT_BROWSER=chromium` uses Chromium instead of Firefox.

For a dataset that is too large to keep on one disk, build the bags against the bucket:

```bash
python -m app.cli dataset bag-bucket my-bucket --source chemotion --root work
```

`--root` is only a working folder. Bags that are up to date are skipped, so a run can be
stopped and started again. An older bag is replaced only when the new one is valid.

Do not edit a bag: that breaks its checksums. The dataset browser keeps what people add in
`metadata/`, which `sync` ignores.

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

The three `index.csv` files and `original/evidence.csv` hold rows for every collection.
`sync` changes only the rows of the samples in the local copy of a table, and removes those
of samples that were blocked or withheld. It cannot see that a row in the bucket is newer,
so start from the latest tables.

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

Compound ids are random and stay the same between runs, so keep `compounds.csv`. They are not
written to `anonymised/` or `standardised/`.

## Statistics

```bash
python -m app.cli dataset stats --bucket my-bucket --root work --licence my-collection=CC0-1.0
```

Counts compounds, samples and spectra, and how they were measured: nuclei, solvents, temperatures, experiments,
pulse programs, scans, magnets and probes, as on nmrXiv's statistics page. It also counts molecular weights, elements,
licences, and how many compounds have a full set of spectra for structure elucidation. It needs RDKit, only reads from
the bucket, and writes two files to `--root`:

| File | Content |
|------|---------|
| `stats.json` | One row per bar of a chart: `chart`, `source`, `group`, `label`, `count`. No compound is named |
| `spectra.csv` | One row per spectrum with its parameters. Keep it: the next run then reads only new spectra |

- Every figure is given for each source and for `all`. Compounds do not add up, because one can be in several sources.
- Samples that `compounds.csv` does not know yet are counted as compounds by their InChIKey. The numbers of compounds are
  preliminary then, and the command says so; run `compounds` and count again.
- Spectra are counted in `anonymised/`, so samples that are `held`, `blocked` or `withheld` add none.
- JCAMP files count only in samples without raw data. `exports` says how many were left out, and how many of
  these have no raw spectrum of the same nuclei beside them.
- `--licence` names the licence of a source whose samples state none.
- `--group small=x,y` counts the sources `x` and `y` as one, called `small`, so that a compound in both counts once.

### The page in the dataset browser

```bash
npm pack d3@7   # holds dist/d3.min.js
python -m app.cli dataset stats-page --root work --page index.html --d3 d3.min.js --bucket my-bucket
```

The dataset browser shows the same page as the statistics dashboard, read-only. The command puts the dashboard's page file,
`stats.json` and d3 into one HTML file and writes it to `statistics/page.html` in the bucket, with `stats.json` beside it.
It also writes `dashboard.json` to `--root`: the same figures in the form the dashboard reads. Update both in one go:

1. Get the dashboard's present page file (document `files/index.html`), because its design may have been changed there.
2. Run `stats`, then `stats-page`.
3. Upload `dashboard.json` to the dashboard and point its dataset `stats` at it.

The command stops when the page uses a function of the dashboard that `stats_page.html` does not offer, and names sources
that the page does not list yet. `stats.json` in the bucket holds the command that made the figures.

## Formulas for structure elucidation

```bash
python -m app.cli dataset formulas --bucket my-bucket --root work
```

Structure elucidation needs the molecular formula, which `anonymised/` leaves out. This writes it to
`formulas/index.csv` in the bucket, by sample id, for samples with one compound, an HSQC (or HMQC) and an HMBC.
Anything else that points to the compound stays out, and the anonymised copies do not change.

| Column | Content |
|--------|---------|
| `formula` | The whole compound, without charge and with deuterium as H |
| `largest_part` | For salts and solvates: the formula of the largest part. Empty otherwise |
| `heavy_atoms` | Atoms other than hydrogen, in the largest part |
| `usable` | `yes` if the sample meets the rules below |
| `missing` | The rules it does not meet |
| `spectra` | 1H, 13C, multiplicity, COSY, HSQC, HMBC: which of them the sample has, in any format |
| `raw_only` | Those that the Bruker data hold only as a raw signal, without a processed spectrum |
| `note` | Charge, deuterium, number of parts, spectra left out, or structure data that disagree |

The rules are those by which the benchmark of [Ailsa](https://doi.org/10.26434/chemrxiv.15014849/v1) was chosen:

- Bruker data, all in one sample. Raw data count, because they can be processed, for example with NMRPipe;
- HSQC or HMQC, and HMBC;
- a 13C spectrum that shows all carbons (13C, UDEFT, DEPTQ, APT or JMOD);
- a source of multiplicities (DEPT, DEPTQ, APT, JMOD or an edited HSQC);
- one compound without salts or solvates, of C, H, N, O, P, F, Cl, Br and I, with fewer than 40 heavy atoms.

Whether the 13C spectrum really shows all carbons is not checked. 1H and COSY are not required.

Spectra listed in `review/disputed.csv` (columns `id` and `experiment`), which occur under two different compounds, are
left out if the bucket has that file. `note` names them.

Run it again after an import, after `compounds`. The table is replaced as a whole.

## Where the ids are explained

| File | Content |
|------|---------|
| `original/index.csv` | One row per id: source, folder name, compound name, CAS number, structure, `review`, `findings`, checksums |
| `original/evidence.csv` | Every compound name and CAS number found, and in which files |
| `original/<id>/source.json` | Origin and a checksum for every file |
| `original/<id>/anonymise-report.json` | Which source experiment became which number |
| `standardised/index.csv` | The same, with size and checksums of each bag |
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
