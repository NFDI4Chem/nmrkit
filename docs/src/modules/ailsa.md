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
`tools/run-viewer/build_record.py` makes the page of a run. Where the viewer fails, because
signals were not assigned to atoms, the page is the run's report as text. A structure is right if its constitution, or a tautomer of it, is that of
the compound. Stereochemistry is not compared.

| File | Content |
|------|---------|
| `ailsa/runs.json` | The list: compound, AILSA's answer, result, minutes |
| `ailsa/runs/<case>.html.gz` | AILSA's page of the run, without e-mail addresses, user folders and the computer's name |

::: warning The results name the compounds
Runs that have not ended are left out. While a test is going, make sure that its agents can read neither
the bucket nor the browser.
:::
