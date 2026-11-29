#!/usr/bin/env python3
"""
trends_v3.py — Confirmatory battery for "Asymmetric Algorithmic Leveling".

Workflow
  1. python trends_v3.py --register        # writes protocol_v3.json + registration_v3.json, prints SHA-256s.
                                          # Post the hashes (OSF / git commit) BEFORE the first pull.
  2. python trends_v3.py --fetch           # one pull per day, on >=5 different days (tag = today's date)
  3. python trends_v3.py --fetch-regions   # once: state-level shares for two windows (dose-response test)
  4. python trends_v3.py --analyze [--covariates states.csv --cov-col smartphone_only_change]

Design decisions (all fixed in the protocol before data collection):
  * Multi-word terms are quoted -> exact-phrase matching (any-order matching inflated "all right").
  * Shares are computed per pull, then averaged across pulls (each pull is rescaled to its own max).
  * Primary model: logit(share) ~ t_years + C(month), Newey-West HAC with 12 lags (24-lag sensitivity).
    Normal-theory CIs, p-values and TOST throughout, so they are mutually consistent.
  * Benchmark collocations with no variant form estimate generic exact-phrase growth since 2019.
  * Pair is the unit of inference for category claims: permutation test, leave-one-out, and a
    WLS meta-regression that adjusts for each pair's 2004-2013 pre-trend.
  * Exclusions are rule-based and logged; nothing is dropped by hand.
"""
import argparse
import glob
import hashlib
import itertools
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- protocol
DATA_ROOT = "trends_data_v3"
OUT_DIR = "results_v3"
PROTOCOL_PATH = "protocol_v3.json"
REGISTRATION_PATH = "registration_v3.json"

DELAY_SECONDS = 25
QUOTE_MULTIWORD = True
PRIMARY_START = "2019-01"
SECONDARY_START = "2016-02"          # after the Jan-2016 Trends pipeline change
PRETREND_WINDOW = ("2004-01", "2013-12")
MIN_VOLUME_FLOOR = 10.0              # minor term mean in primary window
MAX_ZERO_PCT = 5.0                   # % of primary-window months with a zero in either term
TOST_MARGIN = 0.05                   # logit/yr (~1.25 pp/yr at share 0.5)
HAC_LAGS = 12
HAC_LAGS_SENS = 24
N_PERMUTATIONS = 20000               # used only if exact enumeration is too large
SEED = 20261129
REGION_WINDOWS = [("2010-01-01", "2013-12-31"), ("2023-01-01", "2026-10-31")]

# (variant, standard, group, category, tier)
#   group: Target | Control | Vernacular       tier: confirmatory | exploratory
# Confirmatory pairs = same lexeme, same meaning, one form non-standard or flagged.
# Exploratory pairs carry a known construct problem (different part of speech, polysemy, brands).
PAIRS = [
    # Non-standard fused / eye-dialect forms (Targets)
    ("alright",   "all right",  "Target",  "Fused",          "confirmatory"),
    ("alot",      "a lot",      "Target",  "Fused",          "confirmatory"),
    ("gonna",     "going to",   "Target",  "Eye-dialect",    "confirmatory"),
    ("wanna",     "want to",    "Target",  "Eye-dialect",    "confirmatory"),
    ("thru",      "through",    "Target",  "Clipped",        "confirmatory"),
    ("tho",       "though",     "Target",  "Clipped",        "confirmatory"),
    ("kinda",     "kind of",    "Target",  "Eye-dialect",    "exploratory"),   # failed floor in v1
    ("gotta",     "got to",     "Target",  "Eye-dialect",    "exploratory"),   # 'got to the store'
    ("cuz",       "because",    "Target",  "Clipped",        "exploratory"),
    ("everyday",  "every day",  "Target",  "Fused (POS)",    "exploratory"),   # adj vs adverbial
    ("awhile",    "a while",    "Target",  "Fused (POS)",    "exploratory"),
    ("anymore",   "any more",   "Target",  "Fused (POS)",    "exploratory"),
    # Dictionary-accepted orthographic variants (Controls)
    ("grey",      "gray",       "Control", "Orthographic",   "confirmatory"),
    ("theatre",   "theater",    "Control", "Orthographic",   "confirmatory"),
    ("adviser",   "advisor",    "Control", "Orthographic",   "confirmatory"),
    ("judgement", "judgment",   "Control", "Orthographic",   "confirmatory"),
    ("towards",   "toward",     "Control", "Orthographic",   "confirmatory"),
    ("cancelled", "canceled",   "Control", "Orthographic",   "confirmatory"),
    ("donut",     "doughnut",   "Control", "Orthographic",   "exploratory"),   # brand queries
    # High-identity vernacular
    ("yall",      "you guys",   "Vernacular", "Regional pronoun", "confirmatory"),
]

# Collocations with no competing variant: estimate generic exact-phrase growth since 2019.
BENCHMARKS = ["as well", "in order to", "such as", "a bit", "at least"]

# Pairs pulled by state for the mobile-adoption dose-response test.
REGION_PAIRS = [("yall", "you guys"), ("alright", "all right"), ("alot", "a lot"), ("grey", "gray")]


def protocol_dict():
    return {
        "version": "v3",
        "quote_multiword": QUOTE_MULTIWORD,
        "primary_start": PRIMARY_START,
        "secondary_start": SECONDARY_START,
        "pretrend_window": list(PRETREND_WINDOW),
        "min_volume_floor": MIN_VOLUME_FLOOR,
        "max_zero_pct": MAX_ZERO_PCT,
        "tost_margin_logit_yr": TOST_MARGIN,
        "hac_lags": HAC_LAGS,
        "hac_lags_sensitivity": HAC_LAGS_SENS,
        "n_permutations": N_PERMUTATIONS,
        "seed": SEED,
        "region_windows": REGION_WINDOWS,
        "pairs": PAIRS,
        "benchmarks": BENCHMARKS,
        "region_pairs": REGION_PAIRS,
        "primary_hypothesis": "Confirmatory US Targets have more negative post-2019 logit slopes than "
                              "confirmatory US Controls (pair-level permutation test, two-sided, alpha=.05).",
    }


# ----------------------------------------------------------------------------- helpers
def q(term):
    return f'"{term}"' if (QUOTE_MULTIWORD and " " in term) else term


def slug(term):
    return term.replace('"', "").replace("'", "").replace(" ", "_")


def pair_file(v, s, geo="US"):
    return f"{slug(v)}_vs_{slug(s)}_{geo}.csv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_failure(kind, terms, err):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "fetch_failures.csv")
    row = pd.DataFrame([{"utc": utc_now(), "kind": kind, "terms": " | ".join(terms), "error": str(err)[:300]}])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


# ----------------------------------------------------------------------------- registration
def protocol_bytes():
    """Canonical protocol serialization (LF line endings) — identical on every OS."""
    return json.dumps(protocol_dict(), indent=2, sort_keys=True).encode("utf-8")


def protocol_sha256():
    return hashlib.sha256(protocol_bytes()).hexdigest()


def write_protocol():
    with open(PROTOCOL_PATH, "wb") as f:
        f.write(protocol_bytes())


def register():
    write_protocol()
    reg = {
        "registered_utc": utc_now(),
        "protocol_sha256": protocol_sha256(),
        "script_sha256": sha256(os.path.abspath(__file__)),
    }
    with open(REGISTRATION_PATH, "w", newline="\n") as f:
        json.dump(reg, f, indent=2)
    print(json.dumps(reg, indent=2))
    print("\nPost these hashes (OSF registration or a pushed git commit) before running --fetch.")


def check_registration(allow_unregistered):
    if not os.path.exists(REGISTRATION_PATH):
        if allow_unregistered:
            print("[WARN] No registration found; pulls will be labelled unregistered.")
            return False
        sys.exit("No registration_v3.json. Run --register first (or pass --allow-unregistered).")
    with open(REGISTRATION_PATH) as f:
        reg = json.load(f)
    # Hash the protocol in memory; never rewrite files during the check.
    ok = (reg["protocol_sha256"] == protocol_sha256()
          and reg["script_sha256"] == sha256(os.path.abspath(__file__)))
    if not ok and not allow_unregistered:
        sys.exit("Script or protocol changed since registration. Re-register (and disclose) or pass "
                 "--allow-unregistered.")
    return ok


# ----------------------------------------------------------------------------- fetching
def _request(fn, kind, terms):
    for attempt in range(1, 4):
        try:
            out = fn()
            time.sleep(DELAY_SECONDS)
            return out
        except Exception as e:  # pytrends raises generic errors on 429s
            wait = DELAY_SECONDS * 2 ** attempt
            print(f"  [ERR] attempt {attempt}: {e}. Sleeping {wait}s")
            time.sleep(wait)
            last = e
    log_failure(kind, terms, last)
    print(f"  [FAIL] logged to {OUT_DIR}/fetch_failures.csv")
    return None


def fetch_pull(tag, registered):
    from pytrends.request import TrendReq
    pull_dir = os.path.join(DATA_ROOT, f"pull_{tag}")
    os.makedirs(pull_dir, exist_ok=True)
    meta_path = os.path.join(pull_dir, "_pull_meta.json")
    if not os.path.exists(meta_path):
        with open(meta_path, "w", newline="\n") as f:
            json.dump({"tag": tag, "started_utc": utc_now(), "registered": registered,
                       "protocol_sha256": protocol_sha256()}, f, indent=2)
    py = TrendReq(hl="en-US", tz=360)

    jobs = [(v, s) for v, s, *_ in PAIRS] + [(b, None) for b in BENCHMARKS]
    for v, s in jobs:
        fpath = os.path.join(pull_dir, pair_file(v, s) if s else f"bench_{slug(v)}_US.csv")
        if os.path.exists(fpath):
            print(f"[SKIP] {os.path.basename(fpath)}")
            continue
        kw = [q(v)] + ([q(s)] if s else [])
        print(f"[FETCH:{tag}] {kw}")

        def go():
            py.build_payload(kw_list=kw, cat=0, timeframe="all", geo="US", gprop="")
            return py.interest_over_time()

        df = _request(go, "time", kw)
        if df is None or df.empty:
            if df is not None:
                log_failure("time", kw, "empty result")
            continue
        df = df.rename(columns={q(v): v, **({q(s): s} if s else {})})
        df.to_csv(fpath)
        print(f"  [OK] {fpath}")


def fetch_regions(tag):
    from pytrends.request import TrendReq
    out_dir = os.path.join(DATA_ROOT, f"regions_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    py = TrendReq(hl="en-US", tz=360)
    for v, s in REGION_PAIRS:
        for a, b in REGION_WINDOWS:
            fpath = os.path.join(out_dir, f"{slug(v)}_vs_{slug(s)}_{a[:4]}-{b[:4]}.csv")
            if os.path.exists(fpath):
                continue
            kw = [q(v), q(s)]

            def go():
                py.build_payload(kw_list=kw, cat=0, timeframe=f"{a} {b}", geo="US", gprop="")
                return py.interest_by_region(resolution="REGION", inc_low_vol=True, inc_geo_code=True)

            df = _request(go, "region", kw + [f"{a}..{b}"])
            if df is None:
                continue
            df.rename(columns={q(v): v, q(s): s}).to_csv(fpath)
            print(f"  [OK] {fpath}")


# ----------------------------------------------------------------------------- loading
def _read_pull(path, cols):
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    if "isPartial" in d.columns:
        d = d[d["isPartial"].astype(str).str.lower() != "true"]
    if not all(c in d.columns for c in cols):
        return None
    return d[cols].apply(pd.to_numeric, errors="coerce").astype(float)


def load_pair(v, s):
    """Returns (raw-mean df with v, s, share), n_pulls, per-month SD of share across pulls (pp)."""
    files = sorted(glob.glob(os.path.join(DATA_ROOT, "pull_*", pair_file(v, s))))
    pulls = [p for p in (_read_pull(f, [v, s]) for f in files) if p is not None]
    if not pulls:
        return None, 0, None
    shares = pd.concat([p[v] / (p[v] + p[s]).replace(0, np.nan) for p in pulls], axis=1)
    raw_v = pd.concat([p[v] for p in pulls], axis=1)
    raw_s = pd.concat([p[s] for p in pulls], axis=1)
    out = pd.DataFrame({v: raw_v.mean(axis=1), s: raw_s.mean(axis=1), "share": shares.mean(axis=1)}).dropna()
    sd = (shares.std(axis=1) * 100.0) if len(pulls) > 1 else None
    return out, len(pulls), sd


def load_benchmark(b):
    files = sorted(glob.glob(os.path.join(DATA_ROOT, "pull_*", f"bench_{slug(b)}_US.csv")))
    pulls = [p for p in (_read_pull(f, [b]) for f in files) if p is not None]
    if not pulls:
        return None
    return pd.concat([p[b] for p in pulls], axis=1).mean(axis=1)


# ----------------------------------------------------------------------------- models
def _norm_p(z):
    from scipy import stats
    return 2 * stats.norm.sf(abs(z))


def fit_trend(share, start, end=None):
    """logit(share) ~ t_years + C(month), HAC(12) primary and HAC(24) sensitivity."""
    import statsmodels.formula.api as smf
    from scipy import stats
    sh = share.loc[start:end] if end else share.loc[start:]
    sh = sh[(sh > 0) & (sh < 1)]
    if len(sh) < 36:
        return None
    d = pd.DataFrame({"y": np.log(sh / (1 - sh))})
    d["t"] = (d.index - d.index[0]).days / 365.25
    d["m"] = d.index.month
    model = smf.ols("y ~ t + C(m)", data=d)
    r12 = model.fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    r24 = model.fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS_SENS})
    b, se = float(r12.params["t"]), float(r12.bse["t"])
    z = stats.norm.ppf(0.975)
    p_tost = max(stats.norm.sf((b + TOST_MARGIN) / se), stats.norm.cdf((b - TOST_MARGIN) / se))
    pbar = float(sh.mean())
    resid = r12.resid.values
    return {
        "n": len(d), "slope": b, "se": se, "lo": b - z * se, "hi": b + z * se,
        "p": float(r12.pvalues["t"]), "se24": float(r24.bse["t"]), "p24": float(r24.pvalues["t"]),
        "p_tost": float(p_tost), "pp_yr": pbar * (1 - pbar) * b * 100.0,
        "resid_ac1": float(np.corrcoef(resid[:-1], resid[1:])[0, 1]),
    }


def jan2016_audit(series):
    """Dec-2015 -> Jan-2016 log change, as a z-score against all other Dec->Jan changes,
    and its percentile among all month-to-month absolute log changes."""
    x = np.log(series + 0.5)
    mom = x.diff().dropna()
    janchg = mom[mom.index.month == 1]
    key = pd.Timestamp("2016-01-01")
    if key not in janchg.index or len(janchg) < 5:
        return np.nan, np.nan, np.nan
    j = float(janchg.loc[key])
    others = janchg.drop(key)
    z = (j - others.mean()) / others.std(ddof=1) if others.std(ddof=1) > 0 else np.nan
    pct = float((mom.abs() < abs(j)).mean() * 100.0)
    return round(j * 100, 1), round(float(z), 2), round(pct, 1)


def log_growth(series, year=2019):
    base = series[series.index.year == year].mean()
    now = series.tail(12).mean()
    if not (base > 0 and now > 0):
        return np.nan
    return float(np.log(now / base))


def permutation_test(t, c, rng):
    """Two-sided test on difference in means of pair-level slopes; exact when feasible."""
    allv = np.concatenate([t, c])
    obs = t.mean() - c.mean()
    n, k = len(allv), len(t)
    combos = None
    from math import comb
    if comb(n, k) <= 200_000:
        combos = itertools.combinations(range(n), k)
        diffs = []
        for idx in combos:
            mask = np.zeros(n, bool)
            mask[list(idx)] = True
            diffs.append(allv[mask].mean() - allv[~mask].mean())
        diffs = np.array(diffs)
        exact = True
    else:
        diffs = np.empty(N_PERMUTATIONS)
        for i in range(N_PERMUTATIONS):
            perm = rng.permutation(allv)
            diffs[i] = perm[:k].mean() - perm[k:].mean()
        exact = False
    p = float((np.abs(diffs) >= abs(obs) - 1e-12).mean())
    return obs, p, exact, len(diffs)


# ----------------------------------------------------------------------------- analysis
def analyze(covariates=None, cov_col=None):
    import statsmodels.api as sm
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # Benchmarks -> generic exact-phrase growth baseline
    bench_rows = []
    for b in BENCHMARKS:
        s = load_benchmark(b)
        if s is not None:
            bench_rows.append({"Benchmark": b, "LogGrowth_2019_to_Now": log_growth(s),
                               "Mean_2019": s[s.index.year == 2019].mean(), "Mean_Latest12": s.tail(12).mean()})
    bench = pd.DataFrame(bench_rows)
    baseline = float(bench["LogGrowth_2019_to_Now"].median()) if not bench.empty else np.nan
    bench.to_csv(os.path.join(OUT_DIR, "benchmarks.csv"), index=False)

    rows, excl = [], []
    for v, s, group, cat, tier in PAIRS:
        df, n_pulls, sd = load_pair(v, s)
        label = f"{v} vs {s}"
        if df is None:
            excl.append({"Pair": label, "Tier": tier, "Reason": "no pulls"})
            continue
        prim = df.loc[PRIMARY_START:]
        minor = float(min(prim[v].mean(), prim[s].mean()))
        zeros = float(((prim[v] == 0) | (prim[s] == 0)).mean() * 100)
        if minor < MIN_VOLUME_FLOOR or zeros > MAX_ZERO_PCT:
            excl.append({"Pair": label, "Tier": tier, "Group": group, "Minor_Mean_19+": round(minor, 2),
                         "Zero_%": round(zeros, 1), "Reason": "volume floor / zeros"})
            continue
        f19 = fit_trend(df["share"], PRIMARY_START)
        f16 = fit_trend(df["share"], SECONDARY_START)
        fpre = fit_trend(df["share"], *PRETREND_WINDOW)
        if f19 is None:
            excl.append({"Pair": label, "Tier": tier, "Reason": "too few valid months"})
            continue
        gv, gs = log_growth(df[v]), log_growth(df[s])
        jv = jan2016_audit(df[v])
        js = jan2016_audit(df[s])
        if f19["p"] >= 0.05:
            mech = "Flat (n.s.)"
        elif f19["slope"] < 0:
            mech = ("Variant contraction" if gv < 0 else
                    "Standard outgrows variant")
        else:
            mech = "Variant gains share"
        rows.append({
            "Group": group, "Category": cat, "Tier": tier, "Pair": label, "Pulls": n_pulls,
            "PullSD_19+_pp": round(float(sd.loc[PRIMARY_START:].mean()), 2) if sd is not None else np.nan,
            "Share_2019%": round(df["share"][df.index.year == 2019].mean() * 100, 1),
            "Share_Latest12%": round(df["share"].tail(12).mean() * 100, 1),
            "Slope19": f19["slope"], "SE19": f19["se"], "CI19_lo": f19["lo"], "CI19_hi": f19["hi"],
            "p19": f19["p"], "p19_lag24": f19["p24"], "TOST_p": f19["p_tost"],
            "Equiv_zero": f19["p_tost"] < 0.05, "pp_yr19": f19["pp_yr"], "ResidAC1": f19["resid_ac1"],
            "Slope16": f16["slope"] if f16 else np.nan, "p16": f16["p"] if f16 else np.nan,
            "PreTrend": fpre["slope"] if fpre else np.nan, "PreTrend_p": fpre["p"] if fpre else np.nan,
            "LogGrowth_Var": gv, "LogGrowth_Std": gs,
            "Excess_Var_vs_Bench": gv - baseline, "Excess_Std_vs_Bench": gs - baseline,
            "Mechanism (descriptive)": mech,
            "Jan16_Var_chg%": jv[0], "Jan16_Var_z": jv[1], "Jan16_Var_pctile": jv[2],
            "Jan16_Std_chg%": js[0], "Jan16_Std_z": js[1], "Jan16_Std_pctile": js[2],
        })

    res = pd.DataFrame(rows)
    ex = pd.DataFrame(excl)
    if not res.empty:
        conf = res["Tier"] == "confirmatory"
        res["p19_holm_conf"] = np.nan
        res.loc[conf, "p19_holm_conf"] = multipletests(res.loc[conf, "p19"], method="holm")[1]
    res.to_csv(os.path.join(OUT_DIR, "results_pairs.csv"), index=False)
    ex.to_csv(os.path.join(OUT_DIR, "exclusion_log.csv"), index=False)

    lines = [f"# v3 analysis — {utc_now()}", ""]
    lines.append(f"Benchmark exact-phrase log growth 2019->latest12 (median of {len(bench)}): "
                 f"{baseline:+.3f}  (x{np.exp(baseline):.2f})" if not np.isnan(baseline)
                 else "Benchmarks: none loaded")
    show = ["Tier", "Group", "Pair", "Pulls", "Share_2019%", "Share_Latest12%", "Slope19", "CI19_lo",
            "CI19_hi", "p19", "TOST_p", "PreTrend", "Mechanism (descriptive)"]
    if not res.empty:
        lines += ["", "## Included pairs", res[show].round(4).to_string(index=False)]
    lines += ["", f"## Excluded ({len(ex)})", ex.to_string(index=False) if not ex.empty else "none"]

    # ---- Primary hypothesis: confirmatory Targets vs Controls, pair-level
    c = res[res["Tier"] == "confirmatory"] if not res.empty else res
    t = c[c["Group"] == "Target"] if not c.empty else c
    k = c[c["Group"] == "Control"] if not c.empty else c
    lines += ["", "## Primary test: confirmatory Targets vs Controls (post-2019 logit slopes)"]
    if len(t) >= 3 and len(k) >= 3:
        obs, p, exact, nperm = permutation_test(t["Slope19"].values, k["Slope19"].values, rng)
        w = stats.ttest_ind(t["Slope19"], k["Slope19"], equal_var=False)
        u = stats.mannwhitneyu(t["Slope19"], k["Slope19"], alternative="two-sided")
        lines.append(f"Targets n={len(t)} mean={t['Slope19'].mean():+.4f} | Controls n={len(k)} "
                     f"mean={k['Slope19'].mean():+.4f}")
        lines.append(f"Permutation ({'exact' if exact else 'MC'}, {nperm} perms): diff={obs:+.4f}, p={p:.4f}")
        lines.append(f"Welch p={w.pvalue:.4f} | Mann-Whitney p={u.pvalue:.4f}")
        lines.append("Leave-one-target-out permutation p:")
        for i, row in t.reset_index(drop=True).iterrows():
            tt = t["Slope19"].values[np.arange(len(t)) != i]
            _, pl, _, _ = permutation_test(tt, k["Slope19"].values, rng)
            lines.append(f"  drop {row['Pair']:<24s} p={pl:.4f}")
        # Meta-regression: slope ~ target + pretrend, inverse-variance weights, HC3
        m = pd.concat([t, k]).dropna(subset=["PreTrend"])
        if len(m) >= 6:
            X = sm.add_constant(pd.DataFrame({"target": (m["Group"] == "Target").astype(float),
                                              "pretrend": m["PreTrend"]}))
            wls = sm.WLS(m["Slope19"], X, weights=1 / m["SE19"] ** 2).fit(cov_type="HC3")
            lines.append(f"WLS meta-regression (HC3): target={wls.params['target']:+.4f} "
                         f"(SE {wls.bse['target']:.4f}, p={wls.pvalues['target']:.4f}); "
                         f"pretrend={wls.params['pretrend']:+.3f} (p={wls.pvalues['pretrend']:.3f})")
    else:
        lines.append(f"Not run: need >=3 confirmatory pairs per group (have {len(t)} targets, {len(k)} controls).")

    # ---- Regional dose-response
    lines += ["", "## Regional dose-response (state logit change between region windows)"]
    lines += regional_analysis(covariates, cov_col)

    report = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "report.md"), "w", newline="\n", encoding="utf-8") as f:
        f.write(report)
    print(report)
    if not res.empty:
        make_plots(res)


def regional_analysis(covariates, cov_col):
    import statsmodels.formula.api as smf
    out = []
    dirs = sorted(glob.glob(os.path.join(DATA_ROOT, "regions_*")))
    if not dirs:
        return ["No regional pulls (run --fetch-regions)."]
    cov = None
    if covariates:
        cov = pd.read_csv(covariates)
        key = "geoCode" if "geoCode" in cov.columns else "state"
        cov = cov.set_index(key)
    (a1, b1), (a2, b2) = REGION_WINDOWS
    tables = []
    for v, s in REGION_PAIRS:
        windows = []
        for a, b in REGION_WINDOWS:
            fs = [os.path.join(d, f"{slug(v)}_vs_{slug(s)}_{a[:4]}-{b[:4]}.csv") for d in dirs]
            fs = [f for f in fs if os.path.exists(f)]
            if not fs:
                break
            parts = []
            for f in fs:
                d = pd.read_csv(f, index_col=0)
                d["share"] = d[v] / (d[v] + d[s]).replace(0, np.nan)
                parts.append(d.set_index("geoCode")["share"] if "geoCode" in d.columns else d["share"])
            windows.append(pd.concat(parts, axis=1).mean(axis=1))
        if len(windows) < 2:
            out.append(f"{v} vs {s}: missing a window")
            continue
        w0, w1 = windows
        ok = (w0 > 0) & (w0 < 1) & (w1 > 0) & (w1 < 1)
        dl = (np.log(w1 / (1 - w1)) - np.log(w0 / (1 - w0)))[ok].rename("dlogit")
        tab = pd.DataFrame({"pair": f"{v} vs {s}", "share_w0": w0[ok], "share_w1": w1[ok], "dlogit": dl})
        tables.append(tab)
        msg = (f"{v} vs {s}: {ok.sum()} states, median dlogit {dl.median():+.3f}, "
               f"IQR [{dl.quantile(.25):+.3f}, {dl.quantile(.75):+.3f}]")
        if cov is not None and cov_col in cov.columns:
            mm = tab.join(cov[[cov_col]], how="inner").dropna()
            if len(mm) >= 10:
                r = smf.ols(f"dlogit ~ {cov_col}", data=mm).fit(cov_type="HC3")
                msg += (f" | dlogit ~ {cov_col}: b={r.params[cov_col]:+.4f} "
                        f"(SE {r.bse[cov_col]:.4f}, p={r.pvalues[cov_col]:.3f}, n={len(mm)})")
        out.append(msg)
    if tables:
        pd.concat(tables).to_csv(os.path.join(OUT_DIR, "regional_changes.csv"))
    if cov is None:
        out.append("No covariates file supplied: pass --covariates states.csv --cov-col <column> "
                   "(rows keyed by geoCode like US-TX, or 'state').")
    return out


def make_plots(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Target": "#c53030", "Control": "#2b6cb0", "Vernacular": "#2f855a"}
    d = res.sort_values(["Tier", "Group", "Slope19"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.42 * len(d) + 1.5)))
    ax.axvspan(-TOST_MARGIN, TOST_MARGIN, color="#edf2f7", label=f"Equivalence margin ±{TOST_MARGIN}")
    ax.axvline(0, color="#4a5568", ls="--", lw=1)
    for i, r in d.iterrows():
        c = colors.get(r["Group"], "#2d3748")
        mfc = c if r["Tier"] == "confirmatory" else "white"
        ax.errorbar(r["Slope19"], i, xerr=[[r["Slope19"] - r["CI19_lo"]], [r["CI19_hi"] - r["Slope19"]]],
                    fmt="o", color=c, mfc=mfc, capsize=3, elinewidth=1.8)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([f"{r['Pair']}  [{r['Group']}{'' if r['Tier']=='confirmatory' else ', expl.'}]"
                        for _, r in d.iterrows()], fontsize=8.5)
    ax.set_xlabel(f"Post-2019 logit slope per year, 95% CI (HAC {HAC_LAGS} lags, deseasonalized)")
    ax.set_title("Variant share trends by pair (hollow = exploratory)", fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "forest_post2019.png"), dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.axhline(0, color="#a0aec0", ls="--")
    ax.axvline(0, color="#a0aec0", ls="--")
    ax.plot([-2, 3], [-2, 3], color="#cbd5e0", lw=1)
    for g, sub in d.groupby("Group"):
        ax.scatter(sub["Excess_Std_vs_Bench"], sub["Excess_Var_vs_Bench"], color=colors.get(g), s=50, label=g)
        for _, r in sub.iterrows():
            ax.annotate(r["Pair"].split(" vs ")[0], (r["Excess_Std_vs_Bench"], r["Excess_Var_vs_Bench"]),
                        xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Standard form: log growth 2019→latest12, minus benchmark")
    ax.set_ylabel("Variant form: log growth 2019→latest12, minus benchmark")
    ax.set_title("Growth decomposition relative to generic phrase growth", fontweight="bold")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "decomposition_vs_benchmark.png"), dpi=200)
    plt.close()


# ----------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true", help="write protocol + hashes, then exit")
    ap.add_argument("--fetch", action="store_true", help="pull today's batch (pairs + benchmarks)")
    ap.add_argument("--fetch-regions", action="store_true", help="pull state-level shares for both windows")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tag", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--allow-unregistered", action="store_true")
    ap.add_argument("--covariates", help="CSV of state covariates keyed by geoCode (US-TX) or state")
    ap.add_argument("--cov-col", help="covariate column for the dose-response regression")
    a = ap.parse_args()
    if a.register:
        register()
        sys.exit(0)
    if not (a.fetch or a.fetch_regions or a.analyze):
        ap.print_help()
        sys.exit(0)
    os.makedirs(DATA_ROOT, exist_ok=True)
    if a.fetch or a.fetch_regions:
        reg = check_registration(a.allow_unregistered)
        if a.fetch:
            fetch_pull(a.tag, reg)
        if a.fetch_regions:
            fetch_regions(a.tag)
    if a.analyze:
        analyze(a.covariates, a.cov_col)
