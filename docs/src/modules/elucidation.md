# Elucidation connector

A connector (MCP server) with which Claude, ChatGPT or another assistant finds a structure from NMR spectra. The server reads the
spectra, generates the structures and ranks them. The assistant only decides what the atoms are and which correlations to trust, so
the answers it has to read stay small: about 1 to 3 kB for a small compound.

::: warning
It answers only the computer it runs on (127.0.0.1). It has no login and no limits for each user yet.
:::

| Tool | What it does |
|------|--------------|
| `guide` | The steps from spectra to a structure, and what the results cannot say |
| `read_spectra` | Peak picking of a sample: carbons with their type, protons, HMBC and COSY correlations |
| `solve_structure` | Generates all structures that fit atoms and correlations with LSD, and ranks them by predicted <sup>13</sup>C shifts |
| `check_structure` | Predicts the <sup>13</sup>C shifts of a SMILES, and compares them with measured peaks |

All tools only read and compute. The assistant gives atoms and correlations as data. The server checks them, says in words what is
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

## How it works

- **Peaks.** All local maxima above the noise. HMBC peaks are given for each proton with their height relative to the strongest one.
  Remainders of one-bond couplings are left out, also where such a half lies on another proton.
- **Structures.** LSD runs for at most 60 seconds, two runs at a time, and stops at 20,000 solutions. Rings of three and four atoms
  are only allowed on request.
- **Ranking.** Each carbon counts by its error relative to the usual error of its prediction. `misfit` is the sum; smaller is better.
  It is no probability.

It does not find stereochemistry, and it takes the molecular formula as given.

## Before it goes online

- A way to bring in spectra: assistants cannot pass files to a connector.
- Limits for each user, and a proxy with HTTPS.
- Free users of Claude can add it by its address. For ChatGPT's free plan it probably has to be listed in OpenAI's directory.
