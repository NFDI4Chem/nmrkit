# AILSA runs

[AILSA](https://github.com/steinbeck/ailsa) finds the structure of an unknown compound from its NMR spectra. `ailsa publish`
compares finished blind runs with the structures in the dataset, and makes the pages that the
[dataset browser](./dataset#browsing-and-adding-metadata) shows under **AILSA**.

```bash
python -m app.cli ailsa publish results --ailsa ailsa --data cases --cases key.csv \
    --compounds original/compounds.csv --samples original/compound-samples.csv \
    --out work --title "50 samples of my lab" --about "Molecular formula given." \
    --bucket my-bucket --upload
```

| Option | Meaning |
|--------|---------|
| `results` | The results folder of AILSA's `tests/case-benchmark/blind_case_batch.py`, with one folder `CASE…` for each run |
| `--ailsa` | AILSA's repository, installed in its `.venv` |
| `--data` | The spectra the runs were given, one folder for each case |
| `--cases` | CSV file with the columns `case` and `id`, the id of the sample. The id can be left empty for a case that has not finished |
| `--compounds`, `--samples` | The [tables](./dataset) that say which compound a sample is |
| `--title`, `--about` | What was tested, and how. Both are shown on the page |

AILSA's own programs do the work: `grade_blind.py` finds the place of the true structure in each report, and
`tools/run-viewer/build_record.py` reads the record of a run and makes a page of it. The browser shows the run in its own way:
the structure with the shifts AILSA gave to the atoms beside the spectra in NMRium, with a button for each kind of spectrum. Below
them are the candidates, the peaks and correlations, what the structure generator was given (**Constraints**) and each of its runs, a
timeline, who said what to whom (**Steps**), and time and cost. The list of runs also shows how heavy the compounds are. AILSA's page is
linked under **Report**. All assignments shown are AILSA's own, never those of the dataset. AILSA's viewer needs to know which
signal belongs to which atom. Where the record does not say, they are read from the solutions of LSD (`compound.sol`): from the solution
that AILSA chose, or, if it chose only the structure, from all solutions with this structure. Atoms that these place differently get no
shift, and the page says how many carbons that are. Such a run has no link to AILSA's page. A structure is correct if its constitution, or a tautomer of it, is
that of the compound. Stereochemistry is not compared.

AILSA's page says where the data came from (`--title`). It notes that this label was added after the run. The list of credits is left
out of the page. They belong to: [AILSA](https://github.com/steinbeck/ailsa) and its viewer (Christoph Steinbeck, MIT licence, which stays
in the source of each page), the structure generator [LSD](https://github.com/nuzillard/lsd) (Jean-Marc Nuzillard, CNRS, Reims), AILSA's
reference database (doi:10.6084/m9.figshare.31073554), RDKit and nmrglue.

| File | Content |
|------|---------|
| `ailsa/runs.json` | The list: compound, the proposed structure, result, time, tokens and cost |
| `ailsa/runs/<case>.json.gz` | What the browser shows of a run |
| `ailsa/runs/<case>.html.gz` | AILSA's page of the run |

E-mail addresses, user folders and the computer's name are taken out of all of them.

Time and cost come from the record of each run:

- **Stages** last from one of AILSA's phases to the next, and add up to the time of the run.
- **Agents**: the time Claude took to answer, and the time commands ran. Agents work side by side, so their times add up to more than the run.
- **Tokens and cost** are what Claude Code counted, at the list prices of the Claude API. With a subscription this is not what was paid.

Runs that proposed no structure are listed too, with the reason in AILSA's own words, what the structure generator was given and found,
the messages, and the candidates if there were any. AILSA's viewer makes no page for them.

::: warning The results name the compounds
Runs that have not ended are left out. While a test is going, make sure that its agents can read neither
the bucket nor the browser.
:::

## Samples without a known compound

With `--proposals` instead of `--compounds` and `--samples` nothing is compared, because nobody knows the compounds. The list
goes to `ailsa/proposals.json` and the runs form a group of their own, **Unidentified samples**, so they do not count in the
results above. A case name can be used
in one of the two lists only: with `--upload` the command refuses a name that the other list has already.

A proposed structure is marked **Awaiting confirmation** until a spectroscopist says that it is **Correct**, **Incorrect** or
**Uncertain**, with a note and, if they like, a structure of their own. The browser keeps this in `reviews/<person>.json`. How
many gave which verdict is always shown, who and why only after the person's own verdict. A verdict counts for the structure it
was given for: if the run is repeated with another answer, it has to be reviewed again.

A proposal is **Confirmed** when two people find it correct and nobody finds it incorrect. After the first it says **1 of 2
confirmations**. If one finds it correct and another incorrect, it is **Disputed**. Neither proposals nor verdicts change the
dataset by themselves; a maintainer enters confirmed structures with the command below. **Solve** mentions
AILSA's proposal only to people who have proposed a structure for that sample themselves.

## Entering confirmed structures

`ailsa enter` gives a sample without a compound the structure that AILSA proposed, once people have confirmed it on the page:

```bash
python -m app.cli ailsa enter --bucket my-bucket --papers comparison-with-papers.csv          # only shows what it would do
python -m app.cli ailsa enter --bucket my-bucket --papers comparison-with-papers.csv --apply  # enters the structures
```

A structure is entered if

- two different named people find it correct and none finds it incorrect. People who only signed in with ORCID cannot confirm. If
  one of them finds it incorrect, the structure is held back and listed;
- the sample has no compound yet;
- the table `--papers` (columns `case`, `verdict`, `note`, `ailsa_proposal`) says that this structure has been compared with the
  paper: `same`, or `not checkable`. With any other verdict it is held back and listed. Keep this table out of the bucket,
  because the people who judge the proposals must not see it.

The command writes the structure to `original/index.csv`, with the remark that AILSA proposed it and who confirmed it, adds the
same to `original/evidence.csv`, and brings the tables of compounds up to date. The history of each sample records it. AILSA's
assignments of peaks to atoms are not taken over, and nothing is written to `anonymised/`. Run the command again when there are new
confirmations. If somebody disagrees with a structure after it was entered, it is listed, and stays until a person decides.
`dataset match --again` takes such a structure out like any other that is not in the paper's files; the next run enters it again.
Afterwards, `dataset bag-bucket` with the ids brings the bags up to date.
