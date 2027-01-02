# Daily import of new data

`python -m app.cli dataset daily` looks for new data at the sources, imports it and does everything that follows.
The files in `ops/daily-import/` run it on a server every night.

## What a night does

1. **Room.** Nothing is imported if the storage account has less than 300 GB left or the disk less than 30 GB, or if
   the last run is still going.
2. **Import** of samples that are not in the index yet, from `nmrxiv`, `chemotion`, `acs-joc` and `acs-orglett`.
   They get an id, the original and the anonymised copy. Only small molecules are taken: a structure over 1,500 g/mol
   or with open ends, or words such as "polymer" or "crude NMR" in the title, put a sample on the waiting list instead
   (`small.py`). So does an nmrXiv sample that does not name exactly one compound, as it may be an extract or a mixture. A structure that is found only after the import and is over the limit is named in the report.
3. **Waiting list.** The other ACS journals and Zenodo are only looked at. What has raw NMR data goes to
   `imports/waiting.csv`, because somebody has to see first whether it is of small molecules in solution, and how
   the authors sorted it. Zenodo records that were looked at and refused are under `left_out` in `sources/zenodo.json`.
4. **Structures** for the new samples of journals, from the supporting information (`dataset match`), then the
   **compound table** and the **bags** in `standardised/`. A structure is tried for 3 days, a bag for 14.
5. **Check and report.** Every new sample must have its folders in the bucket.

Each step is a process of its own, so one that fails does not stop the others, and the next night does what is left.
Samples that are there already are not replaced. All changes are in the history of each sample, by "daily import".

Not part of it: `bmrb` and `npmrd`, which change rarely; the quick check, which needs a lookup table that
knows the new compounds; and the lookup table and statistics themselves.

## Reports

`imports/latest.json` in the bucket is the report of the last night, `imports/reports/` has all. `status` is

- `ok`: everything was done, also if nothing was new
- `attention`: done, but something failed or is paused; `problems` says what
- `failed`: nothing was imported, or the run broke off

A source with more than 1,000 new samples in one night is paused after them. Most likely it has changed its addresses,
and the samples are there already. Have a look, then run `run.sh --resume NAME`.

## Import what waits

Look at the record or the folder names of the paper. Leave out what does not belong in the dataset with a line in
`sources/selection.py`, or add the record to `sources/zenodo.json` (see [Dataset](/modules/dataset#importing-from-a-repository)).
Then run `dataset import` for that source. What was imported leaves the list the next night.

## Set up

```bash
cd ops/daily-import
ln -s ../dataset-browser/.env .env    # or a file with AWS_ENDPOINT, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and STORAGE_PROXY
mkdir nmrium                          # put the built page that shows NMRium here, with index.html at the top
NMRKIT_COMMIT=$(git rev-parse --short=12 HEAD) docker compose build
# our dataset has the page in its bucket:
docker compose run --rm -T --entrypoint python daily -c "import os,sys; from app.modules.dataset.storage import connect; \
  sys.stdout.buffer.write(connect().get_object(Bucket=os.environ['BUCKET'], Key='imports/nmrium-page.tgz')['Body'].read())" | tar xz --strip-components=1 -C nmrium
chmod -R a+rX nmrium
./run.sh --check                      # shows what is new, changes nothing
crontab -e                            # 0 3 * * * /path/to/nmrkit/ops/daily-import/run.sh
```

It may use 2 processors and 6 GB of memory (`DAILY_CPUS`, `DAILY_MEMORY`), and stops starting steps after 5 hours.
`last-run.log` beside `run.sh` has the output of the last night, `runs.log` one line per night, and the volume
`work` the full logs of the last 90.

To update, run `git pull` and build again. To stop it, take the line out of the crontab.
