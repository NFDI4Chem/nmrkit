# Elucidation connector

A connector (MCP server) with which Claude, ChatGPT or another assistant finds a structure from NMR spectra. The server reads the
spectra, generates the structures and ranks them. The assistant only decides what the atoms are and which correlations to trust, so
the answers it has to read stay small: about 1 to 3 kB for a small compound.

::: warning
It has no login. Started by hand it answers only the computer it runs on (127.0.0.1).
:::

| Tool | What it does |
|------|--------------|
| `guide` | The steps from spectra to a structure, and what the results cannot say |
| `upload_spectra` | Shows a box in the chat where the person uploads the spectra of a sample |
| `add_sample` | Stores a zip file that is attached to the chat (only with `--files`) |
| `read_spectra` | Peak picking of a sample: carbons with their type, protons, HMBC and COSY correlations |
| `solve_structure` | Generates all structures that fit atoms and correlations with LSD, and ranks them by predicted <sup>13</sup>C shifts |
| `check_structure` | Predicts the <sup>13</sup>C shifts of a SMILES, and compares them with measured peaks |
| `show_result` | Shows an interactive view of the result in the chat, and gives the link to the same view as a page |

All tools but `add_sample` only read and compute; what they computed is kept with an uploaded sample for the view. The assistant gives atoms and correlations as data. The server checks them, says in words what is
wrong, and writes the input of LSD itself, so no command from outside reaches it.

## Running it

It needs Python 3.12, the readers for Bruker data of [AILSA](https://github.com/steinbeck/ailsa) (MIT licence, version 2),
[LSD](https://github.com/nuzillard/lsd) (GPL version 2) as AILSA's guide installs it, Java, and the table that
[`hose cumulative`](./hose) writes. AILSA needs newer versions of some packages than nmrkit, so give it an environment of its own:

```bash
pip install "mcp>=2.3" scipy jpype1 pystow   # in AILSA's environment
python -m app.modules.elucidation.server --table cumulative.sqlt --samples samples
```

The address is `http://127.0.0.1:8790/mcp`. `samples` has one folder for each sample, named by a code of letters and digits, with its
Bruker experiments. `NMRKIT_HOSE_JARS` can name a folder with the two Java programs for HOSE codes; otherwise they are downloaded at
the first start.

## Uploading spectra

A file attached to a chat does not reach a connector on every plan. `upload_spectra` therefore shows a box in the chat itself
([MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview)), in apps that can show one. The person chooses the folder or a
zip file with the Bruker spectra of one sample and gives the molecular formula. The box sends the spectra straight to this
server, not through the assistant, and then writes the code of the sample and the formula into the chat.

The page at `http://127.0.0.1:8790/` does the same for apps without such boxes: it gives a code of twelve characters and a request to
paste. Both use `sending.js`. Because every app runs the box under an address of its own, `/samples` accepts requests from any web
page (CORS). There are no logins that such a page could misuse, and the limits below hold for it too.

With `--files` the server also takes a zip file that is attached to the chat, by the
[extension for file uploads](https://claude.com/docs/connectors/building/files) of MCP. Claude calls `add_sample` with the size of the
file, gets an address, sends the file there and calls the tool again. It does this only for connectors that people add from its
directory, and after Anthropic has approved the host. For others the tool would only fail, so it is off until then. The extension is
experimental and can change. These files all come from Anthropic's servers, so they share one limit of 200 a day.

- Only the files that are needed are kept, under new names. Titles, notes, the names of folders and the comments in the parameter files
  are left out.
- Raw spectra are processed at upload (see below), so nobody has to do it in TopSpin first. Spectra that TopSpin has processed are used
  as they are. Those that cannot be processed are named: 2D spectra with non-uniform sampling and without its list, and APT, whose signs nothing confirms. Projections in 2D experiments and the
  pulse profiles that TopSpin writes to `pdata/700` and up are not taken for spectra.
- Uploads are deleted after 7 days, or at once with the button. Samples that were put into the folder by hand stay.
- Anyone who has the code can read the spectra.
- `EXAMPLE1` (C<sub>12</sub>H<sub>22</sub>O<sub>2</sub>) is a sample for trying the connector: [S851 of nmrXiv](https://nmrxiv.org/sample/S851), CC0. To set it up, upload the
  sample's zip file, copy the folder with the new code to `EXAMPLE1` and delete the file `uploaded` in the copy, so that it stays.
- At most 200 MB are accepted for one sample and 20 GB for all. Names and stated sizes in the zip file are not trusted.

## Raw spectra

`raw.py` hands raw spectra to nmrkit's own `nmr-cli` (`serve-spectra` with `processed`), which does the Fourier transforms and the phase
of <sup>13</sup>C and <sup>1</sup>H. It then

- corrects the phase of DEPT and edited HSQC, so that CH and CH<sub>3</sub> point up and CH<sub>2</sub> down. An aromatic CH, the
  <sup>13</sup>C spectrum's phase and the DEPT-135 show which way is up. HMBC and COSY are used as magnitudes;
- smooths the HSQC, whose side lobes would look like protons on the neighbouring carbons;
- moves the <sup>13</sup>C scale so that the solvent lies where it belongs;
- writes `pdata/1` as TopSpin would. The answer of `read_spectra` names the spectra that were processed here.

A sample takes about 5 seconds. Outside the container, `NMR_CLI` can name the program. Without it raw spectra are reported as not processed.
On 38 samples that TopSpin had processed too, 34 gave the same types for all carbons. A sample with only CH<sub>2</sub> groups can come out upside down.

## How it works

- **Peaks.** All local maxima above the noise. HMBC peaks are given for each proton with their height relative to the strongest one.
  Remainders of one-bond couplings are left out, also where such a half lies on another proton.
- **Structures.** LSD runs for at most 60 seconds, two runs at a time, and stops at 20,000 solutions. Rings of three and four atoms
  are only allowed on request.
- **Phenyl rings.** With several equal carbons LSD tries every way to spread them and does not finish. If the carbons fit phenyl rings
  and LSD cannot finish, the rings are assumed, and the answer says so. The assistant can also give rings itself (`aromatic_rings`).
  Sugars such as lactose still do not finish.
- **Ranking.** Each carbon counts by its error relative to the usual error of its prediction. `misfit` is the sum; smaller is better.
  It is no probability.

It does not find stereochemistry, and it takes the molecular formula as given.

## Limits

There are no accounts, and assistants don't say who is asking: Claude's requests all come from the same few addresses. So the code of a
sample stands for the person. The assistant gives it with every call; the counts start again at midnight UTC.

| Per day | For each sample | Without a code, together | For everybody |
|---------|-----------------|--------------------------|---------------|
| Readings of spectra | 30 | not possible | 2,000 |
| Calculations of structures | 40 | 200 | 1,500 |
| Predictions | 200 | 2,000 | 10,000 |
| Views of results and spectra | 300 | not possible | 20,000 |
| Uploads | 10 for each internet address | | 200 |

Samples that were put into the folder by hand, such as `EXAMPLE1`, are for everybody: together they may take half of the last column, and
several people can use them at once.

Each sample has one long calculation at a time, two run at once on the server, and ten more can wait. When a limit is reached, the
answer says so and when to try again. Calls that did not run are not counted. The numbers are in `limits.py` and are first guesses.
A restart of the server sets the counts to zero.

The address of an upload is only held in memory, as a hash with a key that changes every day. IPv6 addresses count by their first
64 bits. A university or company that shares one address shares the ten uploads.

## The view of a result

`show_result` and the page `/view#CODE` show the same (`view.html`): the proposed structure with its shifts, the spectra, and tabs for
candidates, peaks, correlations (as list and matrix, with the number of bonds in the chosen structure), the input of LSD, its runs, the
timeline and the assistant's remarks. Pointing at a peak or a row marks its atoms and its place in the spectrum.

- **Structures** are drawn by the Cheminformatics Microservice, which the browser asks itself. It allows pictures but no scripts from
  other pages, so the marked atoms are a new picture. It colours the whole ring if two neighbours in a ring are marked, so then only
  one is coloured.
- **Spectra** open in NMRium (`nmrium.nmrxiv.org`) in a frame of the page. The page hands it the files (`/samples/CODE/spectra.zip`, or
  one kind such as `hsqc.zip`). NMRium only takes files from the pages in `allowed-origins.json` of nmrium-react-wrapper. The linked
  view beside it is a simple drawing of our own.
- **In the chat** Claude shows frames only for connectors that it lists as *Verified*; for others it leaves them empty. The view there
  has the linked spectra and a button that opens the page. After such a verification set `FRAMES=yes`: then the view offers NMRium in
  the chat too.
- **What it shows** comes from `steps.jsonl` in the folder of the sample: each call of the tools with its time and result, at most the
  last 100 (`result.py`). It is deleted with the sample. For examples nothing is kept, because everybody uses them; a file made
  beforehand can lie there, such as `ops/elucidation/example1.steps.jsonl` for `EXAMPLE1`.

## Privacy notice

`/privacy` shows the notice, linked from the upload page. The operator states the missing parts in a JSON file (`--notice notice.json`)
with `operator`, `contact`, `officer` (data protection officer), `logs` (what the web server in front records), `basis` (legal basis)
and `authority` (where to complain). Parts that are missing stand in square brackets. Change `UPDATED` in `upload.py` with the text.
The folder with the samples must not go into backups, or the 7 days in the notice are wrong.

## On a server

`ops/elucidation/` runs the connector in a container of its own, with AILSA, LSD, Java and the programs for HOSE codes inside. It holds
no keys and has read-only access to the table.

```bash
cd ops/elucidation
cp .env.example .env          # address, proxy
cp notice.example.json notice.json    # what the operator states in the privacy notice; adapt it
docker compose build && docker compose create
docker run --rm -v /FOLDER:/from:ro -v nmr-elucidation_table:/table busybox \
    sh -c 'cp /from/cumulative.sqlt /table/ && chmod a+r /table/cumulative.sqlt'
docker compose up -d
```

`FOLDER` holds `cumulative.sqlt`, unpacked from `hose/cumulative.sqlt.gz` in the bucket. After replacing the table, restart the container.
The container may use two processor cores and 4 GB of memory, so it leaves room for others on the same server.

It answers only the web server named in `PROXY`, and its own computer. That web server needs a certificate and these settings (nginx):

```nginx
server {
    listen 443 ssl;
    server_name elucidate.example.org;    # the same as in ADDRESS
    # ssl_certificate ...
    access_log off;                       # or state in notice.json what is logged and for how long
    client_max_body_size 201m;

    location / {
        proxy_pass http://SERVER:8790;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $remote_addr;    # not $proxy_add_x_forwarded_for
        proxy_request_buffering off;
        proxy_read_timeout 300s;          # a calculation can take two minutes
        proxy_send_timeout 300s;
    }
}
```

## Before it is open to everybody

- The privacy notice, checked and complete.
- Free users of Claude can add it by its address, `https://…/mcp`. For ChatGPT's free plan it probably has to be listed in OpenAI's
  directory.
