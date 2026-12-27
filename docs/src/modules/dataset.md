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
| `browse` | Opens a web app to look at standardised samples and add metadata |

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
  is left out, never guessed.
- **Peaks** are picked by `nmr-cli` the way nmrXiv does it: `ranges` in 1D and `zones` in 2D
  spectra. They are automatic, not reviewed, and small signals can be missing. `logs` in the
  `.nmrium` file names each spectrum they were picked for. Integrals come from the original files.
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

## Browsing and adding metadata

`browse` starts a web app on your computer. It lists the compounds in `standardised/`, shows
their spectra in **NMRium**, checks the bags, and lets you add metadata.

```bash
cd app/scripts/dataset-browser && npm ci && npm run build && cd -    # once, and after an update
python -m app.cli dataset browse --bucket my-bucket --author Ada     # or --root nmr-data
```

Then open http://localhost:8765. `--bucket` needs the same `AWS_` variables as `sync`, and
`--port` changes the port.

- Choose a compound to load the spectra of all its samples together. The 1D spectra show first, the
  2D ones follow. Above 300 MB, the rest loads on request. **Samples** has a row for each sample and a column for each type
  of spectrum: click a mark, a row or a column to see only those spectra. The details of a sample,
  with its authors, licence, bag check and your metadata, are below the spectra. The arrows beside
  the search hide the list of compounds and bring it back; your browser remembers the choice. A small
  **i** in a circle explains what stands next to it. Samples without
  a known compound stand at the end of the list. This needs `original/compounds.csv` and
  `original/compound-samples.csv`.
- If the spectra are in several **solvents**, choose one to load only the samples measured in it.
  Different spellings count as one solvent, and "DMSO" or "MeOD" as the deuterated one. Spectra
  without a solvent are under "Not recorded". **Highlight solvent** marks where the solvent
  and its water are expected. Where the quick check found the 13C scale to be off, the mark moves along.
- **Hover over an atom** in the structure to mark its peaks, and click it to keep them marked.
  **Peaks** lists them all; pointing at a row marks the atoms. **Enlarge** shows both
  side by side. Purple solid lines are the authors' assignments, from `hose/shifts.csv.gz`. They stand
  at the shift the authors gave, which can differ from the spectrum if it was referenced differently.
  Blue dashed lines come from the quick check, from `quickcheck/reports/`: a program matched them with
  predicted shifts, and nobody checked them. Yellow to red discs show 13C shifts that are 3, 6 or 10 ppm
  off the prediction.
- **Assign** lets you say which atoms a peak of a ¹H or ¹³C spectrum belongs to. Choose the peak in the table
  or click it in the spectrum, then click its atoms in the structure. Equivalent atoms go together; hold
  Shift for a single one. ✓ confirms an automatic assignment, ✕ says it is wrong or removes your own. Every
  change is saved at once. These assignments are shown as **Users**, in orange, and replace automatic ones
  in the tables, the structure and the correlations. The authors' stay beside them.
- **Correlations** shows which atoms the COSY, HSQC and HMBC peaks connect: as arrows on the structure,
  and as a list or a matrix of carbons against hydrogens. The peaks are the 2D peaks stored in the bag,
  picked by a program. Each is matched with the shifts assigned in the same sample, within 0.05 ppm for ¹H
  and 0.8 ppm for ¹³C. A peak that fits several atoms is shown with all of them, a peak that fits none is
  only counted, and nothing is drawn that has no measured peak. Matches over more than 3 bonds are often wrong.
- **Quick check** shows its verdict for each sample and nucleus, and the peaks it could not explain.
- **Calculated** submits a compound to [Nutmeg](https://github.com/steinbeck/qm-nmr-calc), which optimises its geometry and
  calculates its ¹H and ¹³C shifts with density functional theory on a cluster, in the solvent you choose. The results are fetched when
  someone opens the compound after the job has finished. The tab then lists them beside the measured shifts, shows the geometry
  in 3D, and puts the calculated spectra above the measured ones. See [Calculations](#calculations-with-nutmeg).
- **Prediction** at the top gives the ¹³C and ¹H shifts of a structure you draw, from the table that
  [`hose build`](./hose.md) stored in `hose/`. For each shift it says how many spheres and compounds it
  rests on, and the HOSE code that was found in the table. The structure is
  drawn with all its hydrogens. This needs Java, `jpype1` and `pystow`. The first prediction downloads the table (112 MB) and
  keeps it unpacked (670 MB) in `~/.cache/nmrkit`, or in the folder named by `NMRKIT_CACHE`. The structure
  is not sent anywhere, and predictions are never saved. The page also draws ¹H and ¹³C spectra from the
  shifts. Line width (1 Hz) and couplings (7 Hz, 8 Hz in aromatic rings, 12 Hz across a double bond) are assumed.
- **Statistics** at the top links to the page given with `--statistics-url` or the variable
  `DATASET_STATISTICS_URL`, and **Diversity** opens `hose/report.html` of the dataset.
  Without them the links are not shown.
- **Structure**, below the search, takes a drawing, a SMILES or a SMARTS and finds compounds that contain
  it, are similar to it, are exactly it, or are a stereoisomer of it. The index is built in
  memory from `original/compounds.csv` at the first search, so it needs no database. The text
  search covers names, CAS numbers and formulas.
- **To check** marks compounds with an open question in the column `review`, such as a SMILES
  and an InChI that do not agree.
  Structure searches follow the InChI for them.
- **Download bag** gives the bag as one zip file, which nmrXiv's own viewer opens too.
- Untick **Names** to look at spectra without knowing the compound. Your browser
  remembers the choice.
- Metadata is saved in `metadata/<id>.json`, next to `original/` and `standardised/`, because
  it can name the compound. Training jobs must not read it. Bags are never changed.
- Assignments are saved in `assignments/<compound id>/<sample id>/<person>.json`, never in the bag. The file
  holds the structure as a molfile, and counts its atoms from 1, so it can still be read when the compound is
  drawn anew. Each entry has the spectrum (its path below `data/` in the bag), the nucleus, the shift as the
  spectrum shows it, the atoms and the time. `confirms: automatic` marks one that was only confirmed, and an
  entry without atoms says that the automatic one is wrong. A file with only `{}` is empty.
- **Thumbs up or down** on a compound is your vote. A second click takes it back. The thumbs-down button
  above the list shows only the compounds that anybody voted down, and ‹ and › step through them.
  **Filters** also finds thumbs up, compounds without a vote, each verdict of the quick check, and
  compounds whose peaks nobody assigned or only the program did, or users did. All filters can be combined. Votes are saved in `votes/<person>.json`,
  one file for each person, with the time. The person is `--author`, or your account name on this computer.
  A server with a login can pass on who it is in a header, named with `--user-header`.
- Each save keeps the earlier versions in `history`. If someone else saved the sample since
  you opened it, your save is refused instead of replacing theirs.
- Changes made inside NMRium, such as picked peaks, are not saved.

### Calculations with Nutmeg

Set these variables for `dataset browse`:

| Variable | Meaning |
|---|---|
| `NUTMEG_TOKEN` | API token of a Nutmeg user. Without it nothing can be submitted, and stored results are still shown. |
| `NUTMEG_URL` | Address of Nutmeg, `https://nutmeg.nmrxiv.org` if not set |
| `NUTMEG_TARGET` | Name of the cluster to use, if the user has several |

- Nutmeg needs API tokens and `execution_target` in its API for this (`API_TOKENS` in its settings).
- All jobs run on the cluster account of the token's owner, whoever submits them. If no cluster is available the
  submission is refused; jobs never run on Nutmeg's own server.
- The structure and the compound id are sent to Nutmeg, not the name. The jobs belong to the token's owner and are not
  listed publicly there, but anyone who has the link of a job can open it.
- Results are saved in `calculated/nutmeg/<compound id>/<solvent>-<method>.json`, apart from the measured data. Each
  file has the shift of every atom, the optimised geometry as a molfile with all hydrogens, the method, and who submitted it.
  Atoms count from 0: those of its `smiles` as written, then the hydrogens as RDKit's `AddHs` adds them. The `smiles` is that of
  `hose/compounds.csv` if it has the same structure, so the numbers fit the assigned shifts and HOSE codes.
  Training jobs must not read this folder.
- `pbe0` optimises the geometry in the solvent, `b3lyp` in the gas phase. One conformer is calculated. Salts, ions, radicals and elements
  beyond krypton are refused. If the structure leaves stereocentres open, one isomer is calculated and the page says so.

The server keeps the large tables in memory and asks the storage each time whether they have changed,
so a rebuilt table shows after reloading the page. Bags, votes, assignments and metadata are always read anew.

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
