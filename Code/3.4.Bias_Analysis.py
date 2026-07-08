
import os
import glob
import warnings

import numpy as np
import pandas as pd
from matplotlib import rcParams
from mizani.transforms import trans_new
from plotnine import (
    aes,
    element_blank,
    element_text,
    facet_wrap,
    geom_hline,
    geom_line,
    geom_point,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    scale_x_continuous,
    scale_color_manual,
    theme,
    theme_minimal,
)

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(SCRIPT_DIR, "..", "Data", "Processed")
FORECAST_DIR = os.path.join(SCRIPT_DIR, "..", "Data", "Forecasts")
REVISION_DIR = os.path.join(SCRIPT_DIR, "..", "Revision1")
BIAS_EPSILON_OUTPUT = os.path.join(REVISION_DIR, "sky_condition_bias_epsilon.pdf")

MM_TO_IN = 0.03937
MIN_BIN_SAMPLES = 100
N_EQUAL_BINS = 18
EPS_XMIN = 1.0
EPS_XMAX = 12.0
EPS_EXCLUDE = 1.0  # drop exact overcast floor (degenerate Perez ε)
OVERCAST_EPS_HI = 1.065
OVERCAST_AXIS_FRAC = 0.15  # share of x-axis devoted to overcast band [1, 1.065]

SELECTED_MODELS = [
    "CLIPER",
    "XGBoost-Kappa",
    "Chronos-Bolt-Kappa",
    "Chronos-2-Kappa",
    "TimesFM-2.5-Kappa",
    "TTM-R1-Kappa",
    "TTM-R2-Kappa",
    "TabPFN-2.5-Kappa",
    "TiRex-Kappa",
]
MODEL_COLORS = [
    "#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
    "#0072B2", "#D55E00", "#CC79A7", "#4b0082",
]

rcParams["font.family"] = "serif"
rcParams["font.serif"] = ["Times New Roman"]
rcParams["font.size"] = 8


def load_all_data():
    """Load pooled 2024 observations and forecasts for all stations."""
    station_files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*_15min_qc.csv")))
    all_obs = []
    all_forecast_series = {"GHI": {}, "DNI": {}}

    print("Loading data...")
    for f in station_files:
        raw_stn = os.path.basename(f).split("_")[0]

        df = pd.read_csv(f)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp").sort_index()
        try:
            df = df.loc["2024"]
        except KeyError:
            continue
        df["station"] = raw_stn
        df = df.set_index("station", append=True).swaplevel(0, 1)
        all_obs.append(df)

        model_dirs = [
            d for d in os.listdir(FORECAST_DIR)
            if os.path.isdir(os.path.join(FORECAST_DIR, d))
        ]
        for m_dir in model_dirs:
            fc_path = os.path.join(FORECAST_DIR, m_dir, f"{raw_stn}_forecast_2024.csv")
            if not os.path.exists(fc_path):
                continue
            try:
                fc_df = pd.read_csv(fc_path)
                fc_df["timestamp"] = pd.to_datetime(fc_df["timestamp"])
                fc_df = fc_df.set_index("timestamp").sort_index()
                for col in fc_df.columns:
                    var = None
                    if "pred_GHI_" in col:
                        var = "GHI"
                    elif "pred_DNI_" in col:
                        var = "DNI"
                    if not var:
                        continue

                    if m_dir == "CLIPER":
                        m_name = "CLIPER"
                    else:
                        if "direct" in col:
                            suffix = "Direct"
                        elif "csky" in col or "kappa" in col:
                            suffix = "Kappa"
                        else:
                            suffix = col.split("_")[-1].capitalize()
                        m_name = f"{m_dir}-{suffix}"

                    s_df = fc_df[col].to_frame()
                    s_df["station"] = raw_stn
                    s_df = s_df.set_index("station", append=True).swaplevel(0, 1)
                    if m_name not in all_forecast_series[var]:
                        all_forecast_series[var][m_name] = []
                    all_forecast_series[var][m_name].append(s_df[col])
            except Exception as exc:
                print(f"Error loading {fc_path}: {exc}")

    if not all_obs:
        return None, None

    obs_concat = pd.concat(all_obs)
    final_forecasts = {"GHI": {}, "DNI": {}}
    for var in ["GHI", "DNI"]:
        for m_name, series_list in all_forecast_series[var].items():
            final_forecasts[var][m_name] = pd.concat(series_list)
    return obs_concat, final_forecasts


def compute_perez_epsilon(df):
    """Return continuous sky clearness ε (Perez et al., 1990)."""
    ghi = df["measured_GHI"]
    dni = df["measured_DNI"]
    z_deg = df["zenith_angle"]
    z_rad = np.radians(z_deg)

    bhi = dni * np.cos(z_rad)
    dhi = ghi - bhi

    dhi_safe = dhi.clip(lower=1.0)
    z3 = z_rad ** 3
    num = ((dhi_safe + dni.clip(lower=0)) / dhi_safe) + 1.041 * z3
    den = 1 + 1.041 * z3
    eps = num / den

    # Same daytime mask as 3.3: exclude twilight/night and very low GHI
    valid_mask = (z_deg < 85) & (ghi > 10)
    eps = eps.where(valid_mask)
    return eps


def build_equal_count_bins(epsilon, mask):
    """Assign equal-count bin indices on masked ε; return metadata from pooled daytime sample."""
    eps_pool = epsilon.loc[mask].dropna()
    eps_pool = eps_pool[(eps_pool != EPS_EXCLUDE) & (eps_pool <= EPS_XMAX)]

    ranks = eps_pool.rank(method="first")
    bin_idx_pool = pd.qcut(ranks, q=N_EQUAL_BINS, labels=False, duplicates="drop")
    bin_idx = pd.Series(np.nan, index=epsilon.index, dtype=float)
    bin_idx.loc[eps_pool.index] = bin_idx_pool

    centers, lefts, rights, counts = [], [], [], []
    bin_ids = sorted(int(x) for x in bin_idx_pool.dropna().unique())
    for i in bin_ids:
        in_bin = eps_pool[bin_idx_pool == i]
        centers.append(in_bin.median())
        lefts.append(in_bin.min())
        rights.append(in_bin.max())
        counts.append(len(in_bin))

    meta = {
        "bin_ids": bin_ids,
        "centers": centers,
        "lefts": lefts,
        "rights": rights,
        "counts": counts,
    }
    return bin_idx, meta


def _epsilon_forward(eps):
    """Map ε to plot coordinate; expand the narrow overcast band [1, 1.065]."""
    eps = np.asarray(eps, dtype=float)
    out = np.empty_like(eps)
    overcast = eps <= OVERCAST_EPS_HI
    span = OVERCAST_EPS_HI - EPS_XMIN
    out[overcast] = (eps[overcast] - EPS_XMIN) / span * OVERCAST_AXIS_FRAC
    log_lo = np.log10(OVERCAST_EPS_HI)
    log_hi = np.log10(EPS_XMAX)
    cloudy_clear = ~overcast
    out[cloudy_clear] = OVERCAST_AXIS_FRAC + (1 - OVERCAST_AXIS_FRAC) * (
        (np.log10(eps[cloudy_clear]) - log_lo) / (log_hi - log_lo)
    )
    return out


def _epsilon_inverse(x):
    """Inverse of the piecewise ε plotting coordinate."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    overcast = x <= OVERCAST_AXIS_FRAC
    span = OVERCAST_EPS_HI - EPS_XMIN
    out[overcast] = x[overcast] / OVERCAST_AXIS_FRAC * span + EPS_XMIN
    log_lo = np.log10(OVERCAST_EPS_HI)
    log_hi = np.log10(EPS_XMAX)
    cloudy_clear = ~overcast
    frac = (x[cloudy_clear] - OVERCAST_AXIS_FRAC) / (1 - OVERCAST_AXIS_FRAC)
    out[cloudy_clear] = 10 ** (frac * (log_hi - log_lo) + log_lo)
    return out


def _epsilon_breaks(limits):
    """Axis breaks in transformed coordinates."""
    breaks = [1.0, 1.015, 1.065, 2, 3, 4.5, 6, 9, 12]
    lo, hi = limits
    breaks = [b for b in breaks if lo <= b <= hi]
    return np.array([_epsilon_forward(b) for b in breaks])


def _epsilon_log_format(breaks):
    """Format break labels as original ε values."""
    labels = _epsilon_inverse(breaks)
    return [f"{v:.3g}" if v < 1.1 else f"{v:g}" for v in labels]


EPSILON_PLOT_TRANS = trans_new(
    "epsilon_piecewise",
    _epsilon_forward,
    _epsilon_inverse,
    _epsilon_breaks,
    _epsilon_log_format,
)


def compute_bias_by_epsilon(obs_df, forecasts, epsilon, selected_models):
    """
    Compute MBE (W/m²) within equal-count ε bins, pooled across stations.
    Daytime only: Z < 85°, GHI > 10 W/m², and ε ≠ 1.0 (consistent with 3.3, minus degenerate floor).
    """
    base_mask = (
        (obs_df["zenith_angle"] < 85)
        & (obs_df["measured_GHI"] > 10)
        & epsilon.notna()
        & (epsilon != EPS_EXCLUDE)
    )
    bin_idx_all, meta = build_equal_count_bins(epsilon, base_mask)
    rows = []

    for var, obs_col in [("GHI", "measured_GHI"), ("DNI", "measured_DNI")]:
        valid_mask = base_mask & obs_df[obs_col].notna()
        y_true = obs_df.loc[valid_mask, obs_col]
        bin_idx = bin_idx_all.loc[valid_mask]

        for model in selected_models:
            if model not in forecasts[var]:
                continue
            y_pred = forecasts[var][model].reindex(y_true.index)
            pair_mask = y_pred.notna()
            t = y_true[pair_mask]
            p = y_pred[pair_mask]
            b = bin_idx[pair_mask]

            for j, i in enumerate(meta["bin_ids"]):
                cm = b == i
                n = int(cm.sum())
                if n < MIN_BIN_SAMPLES:
                    continue
                diff = p[cm] - t[cm]
                mbe = diff.mean()
                mean_obs = t[cm].mean()
                nmbe = (mbe / mean_obs) * 100 if mean_obs != 0 else np.nan
                rows.append({
                    "Variable": "GHI" if var == "GHI" else "BNI",
                    "Model": model,
                    "epsilon_center": meta["centers"][j],
                    "epsilon_left": meta["lefts"][j],
                    "epsilon_right": meta["rights"][j],
                    "nMBE": nmbe,
                    "MBE": mbe,
                    "N": n,
                })

    return pd.DataFrame(rows), meta


def plot_bias_vs_epsilon(df_bias, selected_models, model_colors, width_in, height_in):
    df_plot = df_bias.copy()
    df_plot = df_plot[(df_plot["epsilon_center"] > EPS_EXCLUDE) & (df_plot["epsilon_center"] <= EPS_XMAX)]
    df_plot["Model"] = pd.Categorical(df_plot["Model"], categories=selected_models, ordered=True)
    df_plot["Variable"] = pd.Categorical(df_plot["Variable"], categories=["GHI", "BNI"], ordered=True)
    color_map = dict(zip(selected_models, model_colors))

    p = (
        ggplot(df_plot, aes(x="epsilon_center", y="MBE", color="Model", group="Model"))
        + geom_hline(yintercept=0, color="black", size=0.4, linetype="solid")
        + geom_vline(xintercept=1.065, color="gray", size=0.4, linetype="dashed")
        + geom_vline(xintercept=4.5, color="gray", size=0.4, linetype="dashed")
        + geom_line(size=0.7)
        + geom_point(size=1.5, stroke=0)
        + facet_wrap("~Variable", ncol=1, scales="free_y")
        + labs(
            x="Sky's clearness, $\\epsilon$ (bin median)",
            y="MBE (W/m$^2$)",
        )
        + scale_x_continuous(
            trans=EPSILON_PLOT_TRANS,
            limits=(EPS_XMIN, EPS_XMAX),
            expand=(0, 0),
        )
        + scale_color_manual(values=color_map)
        + guides(color=guide_legend(nrow=3, override_aes={"size": 2, "alpha": 1}))
        + theme_minimal()
        + theme(
            text=element_text(family="Times New Roman", size=8),
            axis_text=element_text(size=8),
            strip_text=element_text(size=8),
            legend_position="bottom",
            legend_title=element_blank(),
            legend_key_size=5,
            legend_entry_spacing_x=2,
            figure_size=(width_in, height_in),
            panel_spacing=0.02,
            legend_box_spacing=0.01,
            legend_margin=0,
            panel_grid_minor=element_blank(),
        )
    )
    return p


def main():
    print("--- Starting Bias vs Epsilon Analysis ---")
    obs_df, forecasts = load_all_data()
    if obs_df is None:
        return

    epsilon = compute_perez_epsilon(obs_df)
    df_bias, bin_meta = compute_bias_by_epsilon(obs_df, forecasts, epsilon, SELECTED_MODELS)

    if df_bias.empty:
        print("No bias results computed (check data availability).")
        return

    print(f"\nEqual-count bins: {len(bin_meta['bin_ids'])} (target {N_EQUAL_BINS})")
    print("Pooled bin counts:", bin_meta["counts"])
    print("Bin ε ranges (min – max) and medians:")
    for j, i in enumerate(bin_meta["bin_ids"]):
        print(
            f"  [{i}] ε ∈ [{bin_meta['lefts'][j]:.4f}, {bin_meta['rights'][j]:.4f}]  "
            f"median={bin_meta['centers'][j]:.4f}  N={bin_meta['counts'][j]}"
        )

    for var in ["GHI", "BNI"]:
        print(f"\n{var} bin sample counts:")
        counts = (
            df_bias[df_bias["Variable"] == var]
            .groupby("epsilon_center", observed=False)["N"]
            .max()
            .sort_index()
        )
        print(counts.to_string())

    print("\nGenerating bias vs epsilon figure...")
    os.makedirs(REVISION_DIR, exist_ok=True)
    p = plot_bias_vs_epsilon(
        df_bias, SELECTED_MODELS, MODEL_COLORS, 90 * MM_TO_IN, 100 * MM_TO_IN
    )
    p.save(BIAS_EPSILON_OUTPUT, dpi=300)
    print(f"Saved: {BIAS_EPSILON_OUTPUT}")
    print("--- Bias vs Epsilon Analysis Complete ---")


if __name__ == "__main__":
    main()
