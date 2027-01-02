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
| `match` | Finds the compounds of a journal's samples in the papers' supporting information |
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

`solvent` is written into the Bruker, JEOL and JCAMP files of the clean copy. Varian files
keep their own label. When only some spectra carry a wrong label, name them:
`"solvents": {"2": "DMSO-d6", "jeol/1.jdf": "CDCl3"}`.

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

To take many samples out of a bucket, such as mixtures, run `dataset withhold LIST --bucket NAME --root FOLDER --why ...` with a CSV
file of `id` and `why`. It writes the entries, and deletes the copies and bags but not the originals. Run
`dataset compounds` afterwards.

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
- **Peaks** are picked by `nmr-cli` and stored where nmrXiv stores them: `ranges` in 1D and
  `zones` in 2D spectra. nmrXiv's threshold follows the strongest line, which is often the
  solvent. Here the noise decides: a 13C line must be 7 standard deviations above it, a zone 15,
  measured for its row and column too. 13C lines below 3 % of the compound's strongest are left
  out. 1H signals must reach 5 % of the compound's strongest, not of the solvent's or water's, and
  0.2 hydrogens. The peaks are automatic and not reviewed. `logs` in the `.nmrium` file names each spectrum
  they were picked for. If picking takes too long or fails, the bag has no peaks.
- **Downward 13C lines** (APT, DEPTQ, the CH2 of a DEPT-135) are picked too, with heights below zero.
  They must be 10 standard deviations above the noise, sharp, and not beside a strong upward line.
  Many such spectra carry an ordinary pulse program: there, two lines of 20 standard deviations must point
  down. The solvent alone proves nothing, because the feet of a very strong one reach below zero.
  Lines below 3 % of the strongest are left out here too. In a DEPT-90 nothing is picked below zero.
- **Solvent**: its signals are kept, with the kind `nmrSolvent`. In 13C they are recognised by
  their pattern, also when the label is wrong. In 1H, water is marked too, and TMS as `reference`.
- **Phase**: where a 13C spectrum processed from the raw signal is skewed or upside down, the angles
  at the tops of its lines give the correction. A 1H spectrum with much signal below zero is
  corrected the same way, or by the angles that leave the least there. `logs` names these spectra.
- **1H integrals** of the ranges add up to the hydrogens of the compound if the sample is one known
  compound, without the marked signals. This holds for a 1D NOESY with presaturation too. In D2O and CD3OD the hydrogens on O, N and S don't count.
- **Shift scales** listed in `review/scales.csv` with `certain` = yes are corrected in the shift
  filter of the spectrum (`shiftX`, `shift2DX`, `shift2DY`). The files stay as they were received,
  and `logs` says what was added, so it can be taken back. 2D spectra of the same magnet
  and in the same solvent move with the 1D ones. After a wrong lock they do so only if both the 1H and the 13C spectrum had it.
  An axis of a 2D spectrum that was never calibrated is moved to the 1D spectra of the same magnet
  as well, from 0.04 to 1 ppm for 1H and from 0.3 ppm for other nuclei. An axis with a zero of its own stays.
  If the 1D spectrum was not calibrated either but comes from another magnet, the 2D axis gets the
  same amount, because the default zero depends on the solvent only.
- **Diagonal**: in a processed COSY, TOCSY or NOESY both axes have the same middle. If the second one
  is noted elsewhere and the diagonal shows that this is wrong, it is moved (`shift2DY`).
- **Raw 2D spectra**: the peaks lie up to one row (0.8 ppm in 13C) below where NMRium draws the signal.
  NMRium spreads N points over the whole width, although the last point lies one step before its end.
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
open, mainly 2D Varian data. nmr-cli reads raw 2D spectra of Varian itself, so their peaks and pictures are in
the bag and the viewer shows the other spectra. If NMRium does not open a JCAMP file, a simpler copy with the same
points is put beside it (`-readable-1.jdx`). A processed spectrum is left out when its parameter
files or its real part are missing, because it keeps NMRium from opening the raw signal.

`doubtful_phase` lists 1H spectra for which only the raw signal exists and the automatic phase
correction left much signal below zero. Do not rely on their peaks.

`corrected_axis` lists spectra whose files say wrongly where the signals are. Their peaks and pictures are
right, and the log of the viewer file names them: Varian signals that TopSpin converted (mirrored), processed
JEOL spectra whose cut edges the file does not mention (too wide), 13C spectra with the frequency or the name
of 1H, and Varian, SpinWorks and converted Bruker spectra with a displaced zero. The displaced ones carry the
correction in their shift filter. For the others, a viewer that reads the files again draws the wrong axis.

`doubtful_axis` lists 2D spectra whose files do not say how the second axis was measured. They have no peaks,
and the second axis of their picture is a guess. For Bruker data from before `FnMODE`, `MC2` in `proc2s` says it,
and for JEOL data with non-uniform sampling the list of measured points in the file; only spectra without these
are listed. Bruker data with non-uniform sampling whose `nuslist` is missing are listed too.

NMRium transforms raw TPPI signals and signals with non-uniform sampling in its own way, which mirrors or scatters
the peaks of some. The peaks and pictures in the bag come from nmr-cli and are right.

`moved_scale` lists the spectra whose shift scale was corrected, and `doubtful_scale` those that
may need it but were left alone.

The previews need a browser and a page that shows NMRium. `BASE_NMRIUM_URL` is the address of
that page, and `SNAPSHOT_BROWSER=chromium` uses Chromium instead of Firefox.

For a dataset that is too large to keep on one disk, build the bags against the bucket:

```bash
python -m app.cli dataset bag-bucket my-bucket --source chemotion --root work
```

`--root` is only a working folder. Bags that are up to date are skipped, so a run can be
stopped and started again. Samples with a structure come first. An older bag is replaced only when
the new one is valid. `--jobs` readers stay open during the run, each with a browser of its own;
count on 1.5 GB of memory for each.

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
| `bmrb` | Measured spectra of small molecules (entries `bmse...`), one sample for each sample that the entry describes. Entries without spectra are left out |
| `chemotion` | Published samples with NMR data in the Chemotion Repository, from its public BagIt downloads. Only the NMR analyses and the metadata are stored. Exports of a spectrum that is also there as Bruker data, and edited copies of a JCAMP file, stay out of the anonymised copy |
| `nmrxiv` | The BagIt archives in nmrXiv's public bucket, stored as they are. Only samples that nmrXiv lists as public, and whose release date is not in the future |
| `npmrd` | Measured spectra from the bulk downloads of [NP-MRD](https://np-mrd.org/downloads), CC BY-NC 4.0. Simulated and predicted spectra are left out |
| `acs-jnatprod`, `acs-joc`, `acs-orglett` | Raw data published with papers of J. Nat. Prod., J. Org. Chem. and Org. Lett., from Figshare. See below |
| `acs-acscatal`, `acs-analchem`, `acs-bioconjchem`, `acs-centsci`, `acs-infecdis`, `acs-inorgchem`, `acs-jacs`, `acs-jacsau`, `acs-jafc`, `acs-jmedchem`, `acs-medchemlett`, `acs-omega`, `acs-oprd`, `acs-organomet`, `acs-orginorgau`, `acs-suschemeng` | The same for ACS Catal., Anal. Chem., Bioconjugate Chem., ACS Cent. Sci., ACS Infect. Dis., Inorg. Chem., JACS, JACS Au, J. Agric. Food Chem., J. Med. Chem., ACS Med. Chem. Lett., ACS Omega, Org. Process Res. Dev., Organometallics, ACS Org. Inorg. Au and ACS Sustainable Chem. Eng. Solids, polymers, proteins, mixtures and reactions followed over time are left out |
| `angewandte` | Raw data of papers in Angewandte Chemie, from the deposits listed in `sources/angewandte.json`: Zenodo and the repositories of universities. Each deposit's own licence |
| `imperial` | Raw data that chemists of Imperial College London deposit, from the entries listed in `sources/imperial.json`. CC0 or CC BY |
| `journals` | Raw data of papers of RSC, Nature, Wiley, Thieme and other journals, from the deposits listed in `sources/journals.json`. Each deposit's own licence |
| `zenodo` | Measured spectra of small molecules from the records listed in `sources/zenodo.json`. Each record's own licence; without one its samples are held |

`npmrd` needs about 55 GB for its archives. Give `--cache DIR` to keep them for the next
run. NP-MRD has no record of physical samples, so all spectra of one compound in one solvent
make a sample, separately for deposited spectra and those taken over from other databases. A
spectrum listed under several compounds makes a sample that names all of them, with a note
in `review`.

If a source states the solvent and the files name another one, the source wins: the import adds
the solvent to the collection's `corrections.json` and builds the copy with it.

Shift scales are left as they are. BMRB's 13C scale is usually set by DSS, which reads about
2.7 ppm higher than the TMS scale of the other sources; `note` in `original/index.csv` holds the
reference that the entry states.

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

`journals` is the same for papers of other journals, and for deposits that name no paper. It also reads the
repositories of Heidelberg, Bath and the Catalan universities (CORA). Where a deposit has no zip file, `loose`
says so, and its files are put into one archive first. `left_out` names the deposits that were looked at and not
taken, with the reason, so that nobody has to look again.

`imperial` has an entry for nearly every single spectrum, so `also` lists the entries with more spectra of the same
compound. Titles and lists of files come from DataCite. The files are fetched one every ten seconds, as the
repository's robots.txt asks. The compound is read from the title and the drawing of the entry; if they
disagree, the sample stays without a structure.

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

The supporting information of many J. Org. Chem. papers shows spectra and numbers only, and the names are in the
article. With `--articles`, `match` reads articles too, and looks only at the papers it has one of:

```bash
python -m app.cli dataset articles acs-joc acs-jnatprod --bucket my-bucket --articles articles
python -m app.cli dataset match acs-joc --bucket my-bucket --cache cache --articles articles --dry-run found.csv
python -m app.cli dataset match acs-joc --bucket my-bucket --cache cache --articles articles --leave-out ids.txt
```

`dataset articles` gets the articles whose text PubMed Central has. Put articles you have yourself into the same folder
as PDF files, under any name; they are recognised by the DOI on their first two pages. `--dry-run` lists what would be
found and changes nothing, so that you can check it against the spectra, and `--leave-out` skips the samples that do not
fit. In a trial on open articles, about half of the numbered samples of J. Org. Chem. got a structure this way. Articles
of Org. Lett. and JACS rarely print names.

Many pages of the supporting information show a spectrum with the compound's number and its structure drawn beside it.
`dataset drawings` reads these drawings with [DECIMER](https://github.com/Kohulan/DECIMER-Image_Transformer), on your
own computer:

```bash
pip install decimer decimer-segmentation
python -m app.cli dataset drawings read acs-joc --bucket my-bucket --cache cache
python -m app.cli dataset drawings accept acs-joc --bucket my-bucket --cache cache --dry-run found.csv
python -m app.cli dataset drawings accept acs-joc --bucket my-bucket --cache cache
```

`read` keeps its answers in the cache and goes on where it stopped; `--minutes 60` ends it after an hour. It takes a few seconds for a page. On several cores,
start one run per core with `--part 1/4` to `--part 4/4` and `TF_NUM_INTRAOP_THREADS=1`; each needs about 3 GB of memory.
On processors with AMX, `ONEDNN_DEFAULT_FPMATH_MODE=BF16` saves a third of the time.
DECIMER alone is wrong too often, so `accept` only takes a structure if the page shows one structure and names one
compound, DECIMER reads the same from it at two sizes, and either the formula printed with the number fits and the
spectra do not contradict, or the spectra fit and DECIMER is sure. This needs the module `quickcheck`. In a test on 326
compounds of known structure it accepted 109, and 108 of them were right. Test it yourself with `--known`, which reads
up to three samples of each paper that have a structure. It also finds wrong structures in the index.

The samples get the review "structure read from a drawing in the supporting information", so that you can find them again.
`accept --suggested found.csv` applies the rules to structures from elsewhere, such as MestReNova documents; the table has
the columns `sample_id` and `smiles`, and the review says "structure read from a MestReNova document of the sample".
`dataset match --again` removes these structures; run `accept` again after it.

Large journals go faster in parts that run at the same time, each with its own `--root`: `--part 1/4` to `--part 4/4`.
With several imports at once, `--merge-every 1000` keeps them from rewriting the shared tables all the time.
Journals with much raw data that is not of small molecules in solution go through `sources/selection.py`, which lists the
papers and folder names to leave out, and the papers whose folders have to be read in their own way. Look through the
folder names of new papers before importing them.

Zip files with only MestReNova documents (`.mnova`) are left out, because nmrkit cannot read them.

`dataset daily` does all this every night for the sources that need no look first: see
[Daily import](/deployment/daily-import).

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
| `original/compound-samples.csv` | One row per compound and sample, and how they were matched. `identified` is the day on which an older sample got its compound |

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

## History of each sample

Every change to a sample is written down in `history/<sample id>.jsonl` in the bucket, one line per change:

| Field | Content |
|-------|---------|
| `at`, `by`, `why` | When, who, and the reason given with `--why` |
| `what`, `where` | What happened, and to which table or folder |
| `values` | The old and the new value of each column that changed |
| `rows_removed`, `rows_added` | The same for tables with several rows per sample |
| `files_added`, `files_changed`, `files_removed` | File names, with the old and the new MD5 of changed ones. A new folder has only their number |
| `command`, `code`, `run` | The command, the commit of nmrkit, and an id that the changes of one run share |

`import`, `rebuild`, `sync --upload`, `bag-bucket`, `compounds` and `review` (its scale corrections) record what they change, and so does the web app
when somebody saves metadata, assignments, suggestions or reviews. Votes and checks are about compounds, so they are in
`history/<compound id>.jsonl`. Give your name and the reason with any of the commands:

```bash
python -m app.cli dataset bag-bucket my-bucket N12345678 --force --root work --by Ada --why "wrong structure in the paper"
python -m app.cli dataset history N12345678 --bucket my-bucket      # read it; --json for the lines as stored
python -m app.cli dataset history --bucket my-bucket --catch-up     # find changes that nobody recorded
```

- `--catch-up` compares the tables with those of its last run, kept in `history/_tables/`, and adds a line for each
  difference that no line explains. Run it after changing the bucket in any other way. The first run writes down the state of
  every sample. A file that changes without its row in a table is not noticed.
- `--add FILE` adds earlier changes from a file with such lines, each with an `id` as well. They are marked as `recovered`.
- `bag-bucket` reads the old bag before it replaces it, and notes the compound facts and peaks that differ.
- Lines are only added, never changed. Old files are not kept: the history says what changed, but cannot bring it back.
- New code that writes a table or files about samples has to call `record_rows` or `record_files` in `app/modules/history.py`;
  `merge_table` does it by itself.
- The history names compounds. Never copy it to `anonymised/`.
- In the web app, it is under **Sample details**. Suggestions and reviews by others are left out there.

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
- Above the spectra, a button for each kind shows all spectra of that kind; the small number says how many.
- If the spectra are in several **solvents**, choose one there to load only the spectra measured in it.
  Different spellings count as one solvent, and "DMSO" or "MeOD" as the deuterated one. Spectra
  without a solvent are under "Not recorded". **Highlight** marks where the solvent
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
- **Quick check** says in one sentence whether the spectra agree with the structure. Below, each sample has its verdict,
  the one that agrees least first. An open sample shows for ¹³C and ¹H how many expected signals were found, how many peaks
  stay unexplained and the mean deviation, and a plot with the observed peaks above the predicted shifts. A line joins each
  pair. Signals that were not found and unexplained peaks are listed; pointing at one marks it in the structure or the spectrum.
- **Check** at the top leads through the compounds that the quick check doubts, one after the other: first the
  samples in `quickcheck/doubtful.csv` (if there is one), then those that do not fit, then those to look at, the worst first.
  It opens the spectrum in question with **Assign** beside it, and says why the compound is in the list. Say **Correct**, **Incorrect**
  or **Uncertain** and the next compound opens. For an incorrect one you can say what is incorrect, in which samples, and draw the
  right structure. Keys: ← and → to move, C, W and N for the verdicts. What you save goes to
  `checks/<you>.json` in the dataset and changes nothing else: a right structure is a proposal. If the structure of a
  compound changes later, it has to be checked again. A daily goal, days in a row and levels count every verdict the same.
  The page also works on a phone.
- **Solve** at the top shows the samples whose compound nobody knows, one after the other, the easiest first, for people to
  suggest the molecule. Where the paper prints a formula, the page shows it and says what a drawing has too much or too little;
  a suggestion that does not fit is saved all the same, because the formula can be wrong. **Hint** shows the paper and
  the compound's number in it, which is noted with the suggestion. What others suggested shows once you have given
  a suggestion yourself. Suggestions go to `suggestions/<you>.json` and change no compound. The formulas come from
  `challenge/formulas.csv`, which `python -m app.cli dataset challenge TABLE --bucket BUCKET` writes. TABLE comes from
  `dataset paper-formulas TEXTS TABLE --bucket BUCKET`, which reads the formulas from the supporting information; what
  people read in the papers themselves goes in `challenge/checked.csv` and has the last word. Like `original/`,
  it says what the compounds are, so keep it away from training data.
- **Prediction** at the top gives the ¹³C and ¹H shifts of a structure you draw. It uses the
  [cumulative table](./hose.md#the-cumulative-table), `hose/cumulative.sqlt.gz`, or `hose/corpus.sqlt.gz` if
  there is none. For each shift it says how many spheres and compounds it rests on, and the HOSE code that
  was found in the table. 9 of 10 such predictions are closer to the measured shift than the value under **±**. **COCONUT** marks shifts that rest on natural products whose shifts were predicted
  themselves. **DFT8K** marks
  ¹H shifts that were calculated. The structure is drawn with all its hydrogens. This needs Java, `jpype1` and `pystow`. The server
  downloads the table (over 300 MB) when it starts and keeps it unpacked (over 2 GB) in `~/.cache/nmrkit`, or in the
  folder named by `NMRKIT_CACHE`. The structure
  is not sent anywhere, and predictions are never saved. If the package `csp5` is installed and the table holds
  weights for it, each shift is [joined with that of CSP5](./hose.md), a neural network. The page then shows both values,
  marks with **differ** where they are more than 2 ppm (¹³C) or 0.2 ppm (¹H) apart, and lets you choose the
  solvent. CSP5 runs in the server and takes about 800 MB of memory from its first use on. Its PyTorch needs about
  6 GB on disk with the packages for graphics cards, which are not used: install the CPU build of `torch` first to
  avoid them. Without `csp5` the shifts come from the table alone. The page also draws ¹H and ¹³C spectra from the
  shifts. Line width (1 Hz) and couplings (7 Hz, 8 Hz in aromatic rings, 12 Hz across a double bond) are assumed.
- While there is no prediction yet, the page explains it with ibuprofen: what the table and CSP5 say, how much each counts
  by the number of matching spheres, and the mean deviation. The numbers come from the table and `hose/cumulative.json`.
- Without a compound chosen, the page shows the dataset in numbers. A click on a bar
  filters the list. The logo leads back there.
- **About the data** leads to the next three pages. **HOSE code lookup** shows `hose/lookup.html`, which `hose cumulative` writes: how a shift is predicted, the sources and the errors.
- **Statistics** and **Diversity** show `statistics/page.html` and `hose/diversity.html` of the
  dataset, or `hose/report.html` if there is no diversity page. They run without access to the server. An open page is
  loaded again within a minute of a change. While there is no `statistics/page.html`, the link goes to the page given with
  `--statistics-url` or the variable `DATASET_STATISTICS_URL`. Links to missing pages are not shown.
- **Nutmeg** leads to the server given with `--nutmeg-url` or `DATASET_NUTMEG_URL`, https://nutmeg.nmrxiv.org if neither
  is set; an empty value leaves it out. Compounds with finished calculations there carry **Calculated in Nutmeg** with a link for
  each solvent and method, and the filter **Calculated** finds them. The server reads Nutmeg's public list every hour and compares full
  InChIKeys itself, so nothing about the dataset is sent to Nutmeg. Calculated spectra are only linked, never stored with the measured ones.
- **Contribute** leads to the pages **Check** and **Solve**, and to **Confirm** once there are structures that AILSA proposed
  for samples without a known compound (see [AILSA runs](./ailsa#samples-without-a-known-compound)).
- **Structure**, below the search, takes a drawing, a SMILES or a SMARTS and finds compounds that contain
  it, are similar to it (Tanimoto similarity of Morgan fingerprints of at least 0.4), are exactly it, or have the same
  connectivity with any stereochemistry. The index is built in
  memory from `original/compounds.csv` at the first search, so it needs no database. The text
  search covers names, CAS numbers and formulas.
- **Needs review** marks compounds with an open question in the column `review`, such as a SMILES
  and an InChI that do not agree.
  Structure searches follow the InChI for them.
- **Download**, beside the name, gives the bag of the chosen sample as one zip file, which nmrXiv's own viewer opens too.
  While no sample is chosen it gives the bags of all listed samples, each in a folder with its id.
- The details of a sample show once you choose it in the tab **Samples**, where samples are grouped by source.
- Samples added after 28 December 2026 are marked **New** for 30 days, by the date that every import writes to the
  column `added` of `original/index.csv`. Rebuilding a sample or its bag does not change it. Samples that were there
  before and whose compound became known since are marked **Newly identified**. The filter **New data** finds both.
- Untick **Compound names** in the filters to look at spectra without knowing the compound. Your browser
  remembers the choice.
- Metadata is saved in `metadata/<id>.json`, next to `original/` and `standardised/`, because
  it can name the compound. Training jobs must not read it. Bags are never changed.
- Assignments are saved in `assignments/<compound id>/<sample id>/<person>.json`, never in the bag. The file
  holds the structure as a molfile, and counts its atoms from 1, so it can still be read when the compound is
  drawn anew. Each entry has the spectrum (its path below `data/` in the bag), the nucleus, the shift as the
  spectrum shows it, the atoms and the time. `added` is what the bag had added to the shift scale by then, so
  that the browser finds the peak again after a later correction. `confirms: automatic` marks one that was only confirmed, and an
  entry without atoms says that the automatic one is wrong. A file with only `{}` is empty.
- **Thumbs up or down** on a compound is your vote. A second click takes it back. The thumbs-down button
  above the list shows only the compounds that anybody voted down, and ‹ and › step through them.
  **Filters** also finds thumbs up, compounds without a vote, each verdict of the quick check, and
  compounds whose peaks nobody assigned or only the program did, or users did. All filters can be combined. Votes are saved in `votes/<person>.json`,
  one file for each person, with the time. The person is `--author`, or your account name on this computer.
  A server with a login can pass on who it is in a header, named with `--user-header`.
- **Report issue**, at the bottom right of every page, sends a text with the address of the page, your name, the time and the
  size of the window. Reports are saved in `issues/<person>.json`, not on GitHub, because the pages name compounds that are not
  published. **Contribute > Reported issues** lists them for everybody, and there they can be marked as resolved.
- Each save keeps the earlier versions in `history`. If someone else saved the sample since
  you opened it, your save is refused instead of replacing theirs.
- Changes made inside NMRium, such as picked peaks, are not saved.

The server keeps the tables in memory and asks the storage each time whether they have changed. It reads
a changed list of samples or compounds again in the background, at most once a minute. Until then it
shows the one before, so nobody waits while an import is running. Bags, votes, assignments and metadata
are always read anew.

The storage keys stay in the server. It has no login, so it only accepts connections from
your own computer and is not part of the NMRKit API.

The app is built from the source of nmrXiv's
[BagIt viewer](https://github.com/NFDI4Chem/nmrxiv/tree/main/resources/bagit-viewer),
taken from a fixed commit by `tools/fetch-viewer.mjs`. To work on it, run `npm run dev` beside
a running `browse`.
## MestReNova documents

```bash
python -m app.cli dataset mnova spectrum.mnova                              # print what it holds
python -m app.cli dataset mnova --bucket my-bucket --root tables --upload   # all documents of the dataset
```

`.mnova` files are read without MestReNova, also inside zip archives. The format is not published;
the reader takes only the records it knows and checks their lengths. The second form writes these
tables, and `--upload` copies them to `mnova/` in the bucket:

| File | Content |
|------|---------|
| `documents.csv` | One row per document, with the version of MestReNova and what could not be read |
| `spectra.csv.gz` | Title, solvent, nucleus, frequency, pulse sequence, date and other parameters |
| `multiplets.csv.gz` | The authors' multiplets: shift, pattern, couplings, number of atoms, label |
| `assignments.csv.gz` | One row per assigned shift. `atom` counts from 1 in the molfile, `hydrogen` 0 is the atom itself, 1 to n are its hydrogens. `correlations` lists the assigned 2D partners the same way |
| `structures.csv` | The molecules drawn in the documents. `agrees` compares them with the sample's compound |
| `structure-suggestions.csv` | Samples without a compound whose documents show one single structure that no other sample of the paper shows. Check them before use: authors reuse documents and forget old drawings |
| `documents.jsonl.gz` | Everything that was read, molfiles included |

Shifts that MestReNova predicted are left out. Integrals, and
peaks that belong to no multiplet or assignment, are not read. The tables name compounds, so they must
not be copied to `anonymised/`.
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

nmr-cli reads raw 2D Varian data, except J-resolved spectra, spectra with non-uniform sampling and those in which
other parameters than `phase` were varied. `verify` reports these.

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
