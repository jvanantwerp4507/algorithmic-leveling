# Review and reanalysis notes (Nov 2026)

## Findings from reanalysing v1 (`analysis/v1_reanalysis/`)

- Table 1 of the v1.0 draft reproduces exactly from `data/v1_unquoted/`.
- With deseasonalized log-odds and Newey–West (12-lag) errors, all four targets decline after
  2019. *alright* dominates (−0.25 logit/yr; the others −0.02 to −0.05).
- Controls *grey* and *theatre* are equivalent to zero after 2019 within ±0.05 logit/yr (TOST).
- The category contrast is not significant at the pair level (Welch p = 0.17, Mann–Whitney
  p = 0.13, n = 4 vs 2). The v1 "tripartite split" is not established.
- Except for *alright*, the variant forms grew in absolute terms; the standard forms grew faster.
- The Jan-2016 break is not specific to apostrophes (*gonna* and *yall* jump too).
- Pre-2014 trends are large and differ by pair, so the controls do not give parallel trends.

## Exact-phrase check (single pull, endpoint comparison)

- Quoting "all right" cut its 2019→2026 growth from +240% to +57%. *alright*'s decline
  shrinks from about 61%→20% share to about 87%→71%, but is still clearly negative.
- Quoting barely changed "a lot" or "going to": the standard-form growth is not an any-order
  matching artifact. It may still be general growth in long, conversational queries, which the
  v3 benchmark phrases are designed to measure.

## Revisions still owed in the paper

See the referee report: define dictionary friction and identity salience independently of
outcomes; drop "prove"; replace "pre-registered" for v1/v2 with "exploratory"; rewrite the
abstract and Table 1 around the v3 exact-phrase results; expand the literature base.
