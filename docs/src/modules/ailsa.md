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
`tools/run-viewer/build_record.py` reads the record of a run and makes a page of it. The browser shows the run in its own
way: the structure with the shifts AILSA gave to the atoms beside the spectra in NMRium, with a button for each kind of spectrum, and below them the candidates, the
correlations and the steps. The list of runs also shows how heavy the compounds are. AILSA's page is linked under **Report**. AILSA's viewer needs to know which signal belongs to which atom. Where the
record does not say, the browser leaves out peaks, correlations and steps. A structure is right if its constitution, or a tautomer of it, is that of
the compound. Stereochemistry is not compared.

| File | Content |
|------|---------|
| `ailsa/runs.json` | The list: compound, AILSA's answer, result, time, tokens and cost |
| `ailsa/runs/<case>.json.gz` | What the browser shows of a run |
| `ailsa/runs/<case>.html.gz` | AILSA's page of the run |

E-mail addresses, user folders and the computer's name are taken out of all of them.

Time and cost come from the record of each run:

- **Stages** last from one of AILSA's phases to the next, and add up to the time of the run.
- **Agents**: the time Claude took to answer, and the time commands ran. Agents work side by side, so their times add up to more than the run.
- **Tokens and cost** are what Claude Code counted, at the list prices of the Claude API. With a subscription this is not what was paid.

::: warning The results name the compounds
Runs that have not ended are left out. While a test is going, make sure that its agents can read neither
the bucket nor the browser.
:::
