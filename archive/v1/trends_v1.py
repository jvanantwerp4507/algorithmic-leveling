import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymannkendall as mk
from pytrends.request import TrendReq

# Silence pytrends internal pandas FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning)

# --- CONFIGURATION ---
OUTPUT_DIR = "trends_data"
PLOT_DIR = "trends_plots"
SPLIT_2014 = 2014  # Mainstream mobile predictive bars (iOS QuickType)
SPLIT_2019 = 2019  # Neural/transformer autocorrect & voice search surge
DELAY_SECONDS = 25 # Polite delay to avoid HTTP 429 rate limits
MIN_VOLUME_FLOOR = 10  # Flag pairs where minor variant averages < 10 (quantization noise)

# Format: (non_standard_or_variant, standard_equivalent, geo_code, category_label)
PAIRS = [
    # Already cached from your first run
    ("grey", "gray", "US", "Orthographic Control"),
    ("cancelled", "canceled", "US", "Orthographic Control"),
    ("alright", "all right", "US", "Autocorrect Target"),
    ("kinda", "kind of", "US", "Eye-Dialect"),
    ("gonna", "going to", "US", "Eye-Dialect"),
    ("yall", "you guys", "US", "High-Identity Vernacular"),
    ("needs washed", "needs to be washed", "US-PA", "Regional Morphosyntax"),
    # New balanced-volume pairs
    ("alot", "a lot", "US", "Autocorrect Target"),
    ("everyday", "every day", "US", "Autocorrect Target"),
    ("theatre", "theater", "US", "Orthographic Control"),
    ("catalogue", "catalog", "US", "Orthographic Control"),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def fetch_or_load_pair(pytrends, variant, standard, geo):
    """Loads cached CSV if present; otherwise fetches via pytrends."""
    safe_name = f"{variant.replace(' ', '_')}_vs_{standard.replace(' ', '_')}_{geo}.csv"
    filepath = os.path.join(OUTPUT_DIR, safe_name)

    if os.path.exists(filepath):
        print(f"[CACHE] Loaded {safe_name}")
        return pd.read_csv(filepath, index_col=0, parse_dates=True)

    print(f"[FETCH] Pulling '{variant}' vs '{standard}' ({geo})...")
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
                print(f"  [WARN] Empty dataframe for {variant} vs {standard}.")
                return None

            df = df.drop(columns=["isPartial"], errors="ignore")
            df.to_csv(filepath)
            print(f"  [OK] Saved -> {filepath}")
            time.sleep(DELAY_SECONDS)
            return df

        except Exception as e:
            wait = DELAY_SECONDS * attempt
            print(f"  [ERR] Attempt {attempt} failed ({e}). Sleeping {wait}s...")
            time.sleep(wait)

    print(f"  [SKIP] Rate-limited on {variant} vs {standard}.")
    return None


def run_mk_test(series):
    """Runs Hamed-Rao modified Mann-Kendall test for autocorrelated monthly data."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 12:
        return "insufficient_data", np.nan, np.nan
    try:
        res = mk.hamed_rao_modification_test(clean)
    except Exception:
        res = mk.original_test(clean)
    return res.trend, round(res.slope * 12, 2), res.p  # % pts per year


def style_axis(ax, df, variant, standard, geo, category, post14_slope, post14_p, low_vol_flag):
    """Applies clean publication styling to a matplotlib axis."""
    ax.plot(df.index, df["variant_share_pct"], color="#2b6cb0", alpha=0.22, linewidth=1.0, label="Monthly Share")
    ax.plot(df.index, df["rolling_12m"], color="#1a365d", linewidth=2.2, label="12-Mo Rolling Avg")

    # Inflection lines
    ax.axvline(pd.Timestamp(f"{SPLIT_2014}-01-01"), color="#c53030", linestyle="--", linewidth=1.2, alpha=0.85, label="2014 (QuickType)")
    ax.axvline(pd.Timestamp(f"{SPLIT_2019}-01-01"), color="#dd6b20", linestyle=":", linewidth=1.5, alpha=0.9, label="2019 (Neural/Voice)")

    # Clean spines & grid
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"'{variant}' Share (%)", fontsize=9)
    ax.set_title(f"'{variant}' vs. '{standard}' ({geo}) — {category}", fontsize=11, fontweight="bold", pad=8)

    # Stats annotation box
    p_str = "< 0.001" if (pd.notna(post14_p) and post14_p < 0.001) else (f"= {post14_p:.3f}" if pd.notna(post14_p) else "N/A")
    slope_str = f"{post14_slope:+.2f}%/yr" if pd.notna(post14_slope) else "N/A"
    note = f"Post-2014: {slope_str} (p {p_str})"
    if low_vol_flag:
        note += "\n⚠ Low-volume quantization noise"

    ax.text(
        0.02, 0.06, note, transform=ax.transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e0", alpha=0.9)
    )


def main():
    pytrends = TrendReq(hl="en-US", tz=360)
    summary_rows = []
    plotted_data = []

    for variant, standard, geo, category in PAIRS:
        df = fetch_or_load_pair(pytrends, variant, standard, geo)
        if df is None or variant not in df.columns or standard not in df.columns:
            continue

        # Ensure numeric float64 so rolling() never hits NAType
        v_col = pd.to_numeric(df[variant], errors="coerce").astype(float)
        s_col = pd.to_numeric(df[standard], errors="coerce").astype(float)
        total = (v_col + s_col).replace(0, np.nan)

        df["variant_share_pct"] = (v_col / total) * 100.0
        df["rolling_12m"] = df["variant_share_pct"].rolling(window=12, min_periods=6).mean()

        # Check quantization floor
        minor_mean = min(v_col.mean(), s_col.mean())
        low_vol_flag = minor_mean < MIN_VOLUME_FLOOR

        # Period splits
        pre14 = df[df.index.year < SPLIT_2014]["variant_share_pct"]
        post14 = df[df.index.year >= SPLIT_2014]["variant_share_pct"]
        post19 = df[df.index.year >= SPLIT_2019]["variant_share_pct"]

        _, post14_slope, post14_p = run_mk_test(post14)
        post19_trend, post19_slope, post19_p = run_mk_test(post19)

        summary_rows.append({
            "Category": category,
            "Pair": f"{variant} vs {standard}",
            "Geo": geo,
            "Pre14_Mean%": round(pre14.mean(), 1) if not pre14.dropna().empty else np.nan,
            "Latest12m%": round(df["variant_share_pct"].tail(12).mean(), 1),
            "Post14_Slope/yr": post14_slope,
            "Post14_p": round(post14_p, 4) if pd.notna(post14_p) else np.nan,
            "Post19_Slope/yr": post19_slope,
            "Post19_p": round(post19_p, 4) if pd.notna(post19_p) else np.nan,
            "Minor_Vol_Mean": round(minor_mean, 1),
            "Low_Vol_Flag": low_vol_flag,
        })

        # Save individual clean plot
        fig, ax = plt.subplots(figsize=(9, 4.5))
        style_axis(ax, df, variant, standard, geo, category, post14_slope, post14_p, low_vol_flag)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5)
        plt.tight_layout()
        plot_path = os.path.join(PLOT_DIR, f"{variant.replace(' ', '_')}_vs_{standard.replace(' ', '_')}_{geo}.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()

        plotted_data.append((df, variant, standard, geo, category, post14_slope, post14_p, low_vol_flag))

    # Save summary table
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv("summary_results.csv", index=False)
        print("\n=== STATISTICAL SUMMARY ===")
        print(summary_df.to_string(index=False))

    # Build combined multi-panel figure
    if plotted_data:
        n = len(plotted_data)
        cols = 2
        rows = (n + 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(15, 4.0 * rows))
        axes = np.array(axes).flatten()

        for i, item in enumerate(plotted_data):
            style_axis(axes[i], *item)
            if i == 0:
                axes[i].legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")

        # Hide unused subplot if odd number of pairs
        for j in range(n, len(axes)):
            axes[j].axis("off")

        fig.suptitle("Algorithmic Dialect Leveling: Variant Share Over Time (2004–Present)", fontsize=15, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.985])
        panel_path = os.path.join(PLOT_DIR, "all_pairs_summary.png")
        plt.savefig(panel_path, dpi=300)
        plt.close()
        print(f"\nSaved combined multi-panel chart -> {panel_path}")


if __name__ == "__main__":
    main()