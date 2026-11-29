import os
import json
import time
import glob
import argparse
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats
from pytrends.request import TrendReq

warnings.filterwarnings("ignore", category=FutureWarning)

# --- CONFIGURATION & RULE-BASED PROTOCOL ---
DATA_ROOT = "trends_data_v2"
OUT_DIR = "results_v2"
DELAY_SECONDS = 25          # Polite delay between pytrends requests
PRIMARY_START = "2019-01"   # Neural autocorrect & voice-search era (avoids 2016 break)
SECONDARY_START = "2016-02" # Post-Jan-2016 Google Trends pipeline overhaul
MIN_VOLUME_FLOOR = 10.0     # Automated exclusion: minor term mean < 10 in primary window
MAX_ZERO_PCT = 5.0          # Automated exclusion: >5% zero-volume months in primary window
TOST_MARGIN = 0.05          # Equivalence bound in logit/year (~1.25 pp/yr at p=0.5)

# Expanded 20-pair battery: (variant, standard, geo, category, group_for_test)
PAIRS = [
    # Fused-vs-Spaced Autocorrect Targets (6)
    ("alright", "all right", "US", "Fused Target", "Target"),
    ("alot", "a lot", "US", "Fused Target", "Target"),
    ("everyday", "every day", "US", "Fused Target", "Target"),
    ("awhile", "a while", "US", "Fused Target", "Target"),
    ("anymore", "any more", "US", "Fused Target", "Target"),
    ("someday", "some day", "US", "Fused Target", "Target"),
    # Eye-Dialect Contractions (3)
    ("gonna", "going to", "US", "Eye-Dialect", "Target"),
    ("wanna", "want to", "US", "Eye-Dialect", "Target"),
    ("gotta", "got to", "US", "Eye-Dialect", "Target"),
    # Dictionary-Accepted Orthographic Controls (7)
    ("grey", "gray", "US", "Orthographic Control", "Control"),
    ("theatre", "theater", "US", "Orthographic Control", "Control"),
    ("cancelled", "canceled", "US", "Orthographic Control", "Control"),
    ("donut", "doughnut", "US", "Orthographic Control", "Control"),
    ("adviser", "advisor", "US", "Orthographic Control", "Control"),
    ("barbeque", "barbecue", "US", "Orthographic Control", "Control"),
    ("judgement", "judgment", "US", "Orthographic Control", "Control"),
    # High-Identity Vernacular + State-Level Check (4)
    ("yall", "you guys", "US", "High-Identity Vernacular", "Vernacular"),
    ("yall", "you guys", "US-TX", "Regional Anchor (TX)", "StateCheck"),
    ("yall", "you guys", "US-NY", "Non-Regional Diffusion (NY)", "StateCheck"),
    ("bruh", "dude", "US", "High-Identity Vernacular", "Vernacular"),
]

os.makedirs(DATA_ROOT, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def pair_filename(variant, standard, geo):
    return f"{variant.replace(' ', '_')}_vs_{standard.replace(' ', '_')}_{geo}.csv"


def fetch_pull(pull_tag):
    """Fetches all pairs into a dated subfolder, preserving isPartial."""
    pull_dir = os.path.join(DATA_ROOT, f"pull_{pull_tag}")
    os.makedirs(pull_dir, exist_ok=True)
    pytrends = TrendReq(hl="en-US", tz=360)

    # Save timestamped protocol snapshot
    protocol_path = os.path.join(OUT_DIR, "protocol_snapshot.json")
    if not os.path.exists(protocol_path):
        with open(protocol_path, "w") as f:
            json.dump({
                "created_utc": datetime.utcnow().isoformat(),
                "primary_start": PRIMARY_START,
                "secondary_start": SECONDARY_START,
                "min_volume_floor": MIN_VOLUME_FLOOR,
                "max_zero_pct": MAX_ZERO_PCT,
                "tost_margin_logit_yr": TOST_MARGIN,
                "pairs": PAIRS,
            }, f, indent=2)

    for variant, standard, geo, cat, _ in PAIRS:
        fpath = os.path.join(pull_dir, pair_filename(variant, standard, geo))
        if os.path.exists(fpath):
            print(f"[SKIP] Already pulled in {pull_tag}: {variant} vs {standard} ({geo})")
            continue

        print(f"[FETCH:{pull_tag}] '{variant}' vs '{standard}' ({geo})...")
        for attempt in range(1, 4):
            try:
                pytrends.build_payload(
                    kw_list=[variant, standard],
                    cat=0,
                    timeframe="all",
                    geo=geo,
                    gprop="",
                )
                df = pytrends.interest_over_time()
                if df.empty:
                    print(f"  [WARN] Empty result for {variant} vs {standard}")
                    break
                # KEEP isPartial so analysis explicitly filters partial months
                df.to_csv(fpath)
                print(f"  [OK] Saved -> {fpath}")
                time.sleep(DELAY_SECONDS)
                break
            except Exception as e:
                wait = DELAY_SECONDS * attempt
                print(f"  [ERR] Attempt {attempt} ({e}). Sleeping {wait}s...")
                time.sleep(wait)


def load_averaged_pair(variant, standard, geo):
    """Loads all dated pulls for a pair, drops partial months, and averages across pulls."""
    fname = pair_filename(variant, standard, geo)
    files = sorted(glob.glob(os.path.join(DATA_ROOT, "pull_*", fname)))
    if not files:
        return None, 0, np.nan

    dfs = []
    for f in files:
        d = pd.read_csv(f, index_col=0, parse_dates=True)
        if "isPartial" in d.columns:
            # Handle bool or string 'True'
            mask = d["isPartial"].astype(str).str.lower() != "true"
            d = d[mask]
        if variant in d.columns and standard in d.columns:
            sub = d[[variant, standard]].apply(pd.to_numeric, errors="coerce").astype(float)
            dfs.append(sub)

    if not dfs:
        return None, 0, np.nan

    # Align on common complete dates and average across pulls
    concat = pd.concat(dfs, axis=1, keys=range(len(dfs)))
    v_mat = concat.xs(variant, axis=1, level=1)
    s_mat = concat.xs(standard, axis=1, level=1)

    avg_df = pd.DataFrame({
        variant: v_mat.mean(axis=1),
        standard: s_mat.mean(axis=1),
    }).dropna()

    # Estimate inter-pull sampling noise (mean SD of variant share across pulls)
    if len(dfs) > 1:
        share_mat = (v_mat / (v_mat + s_mat).replace(0, np.nan)) * 100.0
        pull_sd = float(share_mat.std(axis=1).mean())
    else:
        pull_sd = np.nan

    return avg_df, len(dfs), pull_sd


def fit_deseasonalized_hac(sub_df, variant, standard):
    """Fits logit(share) ~ t_yr + C(month) with Newey-West HAC errors & TOST."""
    v = sub_df[variant].values
    s = sub_df[standard].values
    tot = v + s
    valid = (tot > 0) & (v > 0) & (s > 0)
    work = sub_df.loc[valid].copy()

    if len(work) < 24:
        return None

    share = work[variant] / (work[variant] + work[standard])
    work["logit_share"] = np.log(share / (1.0 - share))
    work["t_yr"] = (work.index - work.index[0]).days / 365.25
    work["month"] = work.index.month

    n = len(work)
    maxlags = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    model = smf.ols("logit_share ~ t_yr + C(month)", data=work).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )

    slope = float(model.params["t_yr"])
    se = float(model.bse["t_yr"])
    ci_low, ci_high = [float(x) for x in model.conf_int().loc["t_yr"]]
    p_val = float(model.pvalues["t_yr"])

    # Approximate pp/yr at mean share: d(p)/dt = p*(1-p)*slope
    mean_p = float(share.mean())
    pp_per_yr = mean_p * (1.0 - mean_p) * slope * 100.0

    # TOST equivalence test against +/- TOST_MARGIN
    df_resid = model.df_resid
    t_upper = (slope - (-TOST_MARGIN)) / se
    t_lower = (TOST_MARGIN - slope) / se
    p_tost = float(max(stats.t.sf(t_upper, df_resid), stats.t.sf(t_lower, df_resid)))

    return {
        "n_months": n,
        "slope_logit": slope,
        "se_logit": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_val": p_val,
        "pp_per_yr": pp_per_yr,
        "p_tost": p_tost,
        "equiv_zero": p_tost < 0.05,
    }


def classify_mechanism(df, variant, standard, slope_logit, p_val):
    """Distinguishes Active Substitution from Denominator Expansion (2019 vs latest 12m)."""
    y2019 = df[df.index.year == 2019]
    latest = df.tail(12)
    if y2019.empty or latest.empty:
        return np.nan, np.nan, np.nan, np.nan, "Insufficient"

    v_19, s_19 = float(y2019[variant].mean()), float(y2019[standard].mean())
    v_now, s_now = float(latest[variant].mean()), float(latest[standard].mean())
    v_chg = ((v_now - v_19) / v_19 * 100.0) if v_19 > 0 else np.nan
    s_chg = ((s_now - s_19) / s_19 * 100.0) if s_19 > 0 else np.nan

    if p_val >= 0.05:
        mech = "Flat / Non-Significant"
    elif slope_logit < 0:
        if v_chg < -5.0 and s_chg > 5.0:
            mech = "Active Substitution"
        elif v_chg >= -5.0 and s_chg > v_chg:
            mech = "Denominator Expansion"
        else:
            mech = "Dual Contraction"
    else:
        mech = "Variant Expansion"

    return v_chg, s_chg, v_now, s_now, mech


def jan_2016_break_check(df, variant, standard):
    """Measures Dec 2015 -> Jan 2016 jump to audit platform pipeline breaks."""
    try:
        dec15 = df.loc["2015-12-01"]
        jan16 = df.loc["2016-01-01"]
        v_jump = ((jan16[variant] - dec15[variant]) / dec15[variant] * 100.0) if dec15[variant] > 0 else np.nan
        s_jump = ((jan16[standard] - dec15[standard]) / dec15[standard] * 100.0) if dec15[standard] > 0 else np.nan
        return round(float(v_jump), 1), round(float(s_jump), 1)
    except Exception:
        return np.nan, np.nan


def make_plots(valid_df):
    """Generates (1) Forest Plot of Post-2019 Log-Odds Slopes and (2) Mechanism Scatter."""
    # --- PLOT 1: Forest Plot ---
    plot_df = valid_df.sort_values(["Group", "Post19_Slope_Logit"], ascending=[True, True]).reset_index(drop=True)
    color_map = {"Target": "#c53030", "Control": "#2b6cb0", "Vernacular": "#2f855a", "StateCheck": "#805ad5"}

    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(plot_df) + 1.5)))
    ax.axvspan(-TOST_MARGIN, TOST_MARGIN, color="#edf2f7", alpha=0.9, label=f"Equivalence Zone (±{TOST_MARGIN} logit/yr)")
    ax.axvline(0, color="#4a5568", linestyle="--", linewidth=1.1)

    y_pos = np.arange(len(plot_df))
    for i, row in plot_df.iterrows():
        c = color_map.get(row["Group"], "#2d3748")
        xerr = [[row["Post19_Slope_Logit"] - row["Post19_CI_Low"]], [row["Post19_CI_High"] - row["Post19_Slope_Logit"]]]
        ax.errorbar(row["Post19_Slope_Logit"], i, xerr=xerr, fmt="o", color=c, ecolor=c, elinewidth=2, capsize=4, markersize=6)

    labels = [f"{r['Pair']} ({r['Geo']}) [{r['Category']}]" for _, r in plot_df.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Deseasonalized Log-Odds Slope (logit / year, 2019–Present) with 95% HAC CI", fontsize=10)
    ax.set_title("Post-2019 Digital Standardization: Log-Odds Slopes by Linguistic Category", fontsize=12, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "forest_plot_post2019.png"), dpi=300)
    plt.close()

    # --- PLOT 2: Mechanism Decomposition (Active Substitution vs Denominator Expansion) ---
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.axhline(0, color="#718096", linestyle="--", linewidth=1)
    ax.axvline(0, color="#718096", linestyle="--", linewidth=1)

    for grp, sub in valid_df.groupby("Group"):
        c = color_map.get(grp, "#2d3748")
        ax.scatter(sub["Std_Chg_19_to_Now%"], sub["Var_Chg_19_to_Now%"], color=c, s=65, alpha=0.85, label=grp)
        for _, r in sub.iterrows():
            ax.annotate(f"{r['Pair'].split(' vs ')[0]} ({r['Geo']})",
                        (r["Std_Chg_19_to_Now%"], r["Var_Chg_19_to_Now%"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax.set_xlabel("Standard Form Raw Index Change: 2019 → Latest 12m (%)", fontsize=10)
    ax.set_ylabel("Variant Form Raw Index Change: 2019 → Latest 12m (%)", fontsize=10)
    ax.set_title("Mechanism Decomposition: Active Substitution (Bottom-Right) vs. Denominator Expansion (Top-Right)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "decomposition_2019_vs_now.png"), dpi=300)
    plt.close()


def analyze():
    rows, exclusions = [], []

    for variant, standard, geo, category, group in PAIRS:
        df, n_pulls, pull_sd = load_averaged_pair(variant, standard, geo)
        if df is None:
            exclusions.append({"Pair": f"{variant} vs {standard}", "Geo": geo, "Reason": "No pull files found"})
            continue

        # Primary (2019+) and Secondary (post-Jan-2016) windows
        df_19 = df[df.index >= PRIMARY_START]
        df_16 = df[df.index >= SECONDARY_START]

        minor_mean = min(df_19[variant].mean(), df_19[standard].mean())
        zero_pct = ((df_19[variant] == 0) | (df_19[standard] == 0)).mean() * 100.0

        # Automated rule-based exclusion check
        if minor_mean < MIN_VOLUME_FLOOR or zero_pct > MAX_ZERO_PCT:
            exclusions.append({
                "Pair": f"{variant} vs {standard}",
                "Geo": geo,
                "Category": category,
                "Minor_Vol_Mean_19+": round(minor_mean, 2),
                "Zero_Month_%": round(zero_pct, 1),
                "Reason": f"Failed floor (minor_mean={minor_mean:.1f} < {MIN_VOLUME_FLOOR} or zeros={zero_pct:.1f}% > {MAX_ZERO_PCT}%)",
            })
            continue

        res19 = fit_deseasonalized_hac(df_19, variant, standard)
        res16 = fit_deseasonalized_hac(df_16, variant, standard)
        if res19 is None:
            exclusions.append({"Pair": f"{variant} vs {standard}", "Geo": geo, "Reason": "Insufficient valid months"})
            continue

        v_chg, s_chg, _, _, mech = classify_mechanism(df, variant, standard, res19["slope_logit"], res19["p_val"])
        v_j16, s_j16 = jan_2016_break_check(df, variant, standard)

        share_19 = (df_19[variant] / (df_19[variant] + df_19[standard])) * 100.0
        rows.append({
            "Group": group,
            "Category": category,
            "Pair": f"{variant} vs {standard}",
            "Geo": geo,
            "Pulls": n_pulls,
            "Pull_SD_pp": round(pull_sd, 2) if pd.notna(pull_sd) else np.nan,
            "Share_2019%": round(share_19[share_19.index.year == 2019].mean(), 1),
            "Share_Latest12m%": round(share_19.tail(12).mean(), 1),
            "Post19_Slope_Logit": round(res19["slope_logit"], 4),
            "Post19_CI_Low": round(res19["ci_low"], 4),
            "Post19_CI_High": round(res19["ci_high"], 4),
            "Post19_pp_yr": round(res19["pp_per_yr"], 2),
            "Post19_p": round(res19["p_val"], 5),
            "TOST_p": round(res19["p_tost"], 4),
            "Equiv_Zero": res19["equiv_zero"],
            "Post16_Slope_Logit": round(res16["slope_logit"], 4) if res16 else np.nan,
            "Var_Chg_19_to_Now%": round(v_chg, 1),
            "Std_Chg_19_to_Now%": round(s_chg, 1),
            "Mechanism": mech,
            "Jan16_Var_Jump%": v_j16,
        })

    valid_df = pd.DataFrame(rows)
    excl_df = pd.DataFrame(exclusions)

    valid_df.to_csv(os.path.join(OUT_DIR, "results_valid_pairs.csv"), index=False)
    excl_df.to_csv(os.path.join(OUT_DIR, "protocol_exclusion_log.csv"), index=False)

    print("\n=== INCLUDED PAIRS (DESEASONALIZED LOG-ODDS + HAC) ===")
    if not valid_df.empty:
        cols_show = ["Category", "Pair", "Geo", "Share_2019%", "Share_Latest12m%", "Post19_Slope_Logit", "Post19_p", "TOST_p", "Mechanism"]
        print(valid_df[cols_show].to_string(index=False))

    print(f"\n=== EXCLUDED PAIRS ({len(excl_df)}) ===")
    if not excl_df.empty:
        print(excl_df.to_string(index=False))

    # --- CATEGORY-LEVEL HYPOTHESIS TESTS (US NATIONAL PAIRS ONLY) ---
    us_df = valid_df[valid_df["Geo"] == "US"]
    t_slopes = us_df[us_df["Group"] == "Target"]["Post19_Slope_Logit"].values
    c_slopes = us_df[us_df["Group"] == "Control"]["Post19_Slope_Logit"].values

    if len(t_slopes) >= 3 and len(c_slopes) >= 3:
        w_stat, w_p = stats.ttest_ind(t_slopes, c_slopes, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(t_slopes, c_slopes, alternative="two-sided")

        # Sensitivity test excluding 'alright' outlier
        t_no_alright = us_df[(us_df["Group"] == "Target") & (~us_df["Pair"].str.startswith("alright"))]["Post19_Slope_Logit"].values
        _, w_p_no_out = stats.ttest_ind(t_no_alright, c_slopes, equal_var=False)
        _, u_p_no_out = stats.mannwhitneyu(t_no_alright, c_slopes, alternative="two-sided")

        print("\n=== CATEGORY CONTRAST: TARGETS vs. ORTHOGRAPHIC CONTROLS (US, 2019+) ===")
        print(f"Targets (n={len(t_slopes)}): mean={t_slopes.mean():.4f}, median={np.median(t_slopes):.4f} logit/yr")
        print(f"Controls (n={len(c_slopes)}): mean={c_slopes.mean():.4f}, median={np.median(c_slopes):.4f} logit/yr")
        print(f"All Targets vs Controls -> Welch p = {w_p:.4f}, Mann-Whitney p = {u_p:.4f}")
        print(f"Sensitivity (excl. 'alright', n={len(t_no_alright)}) -> Welch p = {w_p_no_out:.4f}, Mann-Whitney p = {u_p_no_out:.4f}")

    if not valid_df.empty:
        make_plots(valid_df)
        print(f"\nSaved charts and tables to ./{OUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="Pull a new dated batch from Google Trends")
    parser.add_argument("--analyze", action="store_true", help="Run HAC/TOST analysis on all saved pulls")
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%d"), help="Pull folder tag (default: today YYYYMMDD)")
    args = parser.parse_args()

    if not args.fetch and not args.analyze:
        # Default behavior: fetch today's pull, then analyze
        fetch_pull(args.tag)
        analyze()
    else:
        if args.fetch:
            fetch_pull(args.tag)
        if args.analyze:
            analyze()