# Asymmetric Algorithmic Leveling

Working-paper project testing whether predictive text, autocorrect and voice-to-text
standardize digital English *selectively*: flattening low-identity non-standard forms
(*alright*, *alot*, *gonna*) while leaving dictionary-accepted variants (*grey/gray*) and
high-identity vernacular (*yall*) intact. The evidence is US Google Trends data (2004–present).

Author: Joshua van Antwerp (independent researcher, Lehi, Utah)

## Status

| Stage | What | Status |
|---|---|---|
| v1 | 11 pairs, unquoted terms, Hamed–Rao Mann–Kendall | Exploratory. Unquoted multi-word terms inflated the standard forms; superseded. |
| v2 | 20 pairs, log-odds + HAC, repeat pulls | Exploratory. HAC lag rule too short; terms still unquoted. |
| v3 | Exact-phrase terms, benchmarks, permutation test, regional dose-response | **Confirmatory, registered before data collection.** |

## Layout

```
trends_v3.py                 confirmatory pipeline (register / fetch / fetch-regions / analyze)
protocol_v3.json             frozen protocol written by --register
registration_v3.json         SHA-256 of script + protocol, with UTC timestamp
trends_data_v3/              raw pulls (pull_YYYYMMDD/, regions_YYYYMMDD/) — committed
results_v3/                  report.md and CSVs from --analyze (plots are regenerated)
data/v1_unquoted/            v1 raw pulls (unquoted terms; do not mix with v3)
analysis/v1_reanalysis/      log-odds / HAC / breakpoint reanalysis of the v1 data
archive/v1, archive/v2       earlier pipelines, kept for the record
docs/                        paper draft and review notes
```

## Running v3

```bash
pip install -r requirements.txt
python trends_v3.py --register          # once, before any pull; then commit + push (see below)
python trends_v3.py --fetch             # once a day on >= 5 different days (~15 min each)
python trends_v3.py --fetch-regions     # once
python trends_v3.py --analyze --covariates states.csv --cov-col <column>
```

`states.csv` holds one state-level smartphone-adoption measure, keyed by `geoCode`
(`US-TX`) or `state`. Use a change score from about 2013 to the most recent year.

`--fetch` refuses to run if the script or protocol differs from the registered hashes.
Any change after registration has to be re-registered and disclosed as a deviation.

## Pre-registration

The registration commit is the one that adds `protocol_v3.json` and
`registration_v3.json`. It must be pushed to a public remote before the first `--fetch`.
For a stronger timestamp than a git commit, also file the two hashes as an OSF
registration or archive the tagged release on Zenodo.

## Known limitations

Google Trends is a sampled, rescaled index, and search queries are a transactional register,
not interpersonal writing. Trends cannot separate typed, swiped and spoken queries.
See `docs/review_notes.md`.

## Protocol amendments

| # | Date (UTC) | Before any v3 data? | Change |
|---|---|---|---|
| 1 | 2026-11-29 | Yes | The registration check rewrote `protocol_v3.json` with OS-native line endings, so it always failed on Windows. It now hashes the protocol in memory. Protocol content and hash unchanged (`a4777a42…`); only the script hash changed. Tag: `v3-registration-amend1`. |
