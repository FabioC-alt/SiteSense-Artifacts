"""
benchmarks/run_sota_comparison.py
=================================
Phase A Reproducible Experimental Benchmark Suite for GeoLoRA (Q1-Q10).

Evaluates GeoLoRA against Literature Families 1, 2, 3, and 5 + Internal Ablation
+ Operational Network Planning (T8) on the canonical Bologna LoRaWAN dataset
under strict zero-leakage protocols:
  - LOPO-CV (Leave-One-Position-Out): unseen candidate sensor locations
  - LOGO-CV (Leave-One-Gateway-Out): unseen gateway transferability
  - Random 5-Fold Split: demonstrates spatiotemporal leakage in pure Tabular ML

Outputs saved to benchmarks/results/:
  - sota_benchmark_summary.json
  - lopo_predictions_all_models.csv
  - latex_tables.tex
  - 4 publication-grade 300 DPI PNG figures

Run from repo root:
  python benchmarks/run_sota_comparison.py
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from pipelines.train_model import fit_tobit_trend, haversine_dist_matrix, PL_CENSOR_BOUND_DB

OUT_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

FREQ_MHZ = 868.1
LAMBDA_M = 299792458.0 / (FREQ_MHZ * 1e6)

SECTOR_HEADINGS = {
    "NORD": 0.0,
    "EST": 90.0,
    "SUD": 180.0,
    "OVEST": 270.0,
}

FEATURE_COLS = [
    "log10_d",
    "near_hinge_500",
    "far_hinge_3000",
    "delta_alt_asl",
    "elevation_angle_asl_deg",
    "gw_height_agl",
    "log1p_penetration",
    "bldg_penetration_ratio",
    "log1p_bldg_count",
    "sensor_bcr_100",
    "gw_bcr_100",
    "log1p_fresnel_area",
    "fresnel_bldg_count",
    "sector_cos_align",
]

COORDS_DIST_COLS = ["log10_d", "dlat", "dlon", "delta_alt_asl", "gw_height_agl"]


# =============================================================================
# 1. DATA LOADING (CANONICAL UNIFIED DATASET)
# =============================================================================

def bearing_deg(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)
    y = np.sin(dlam) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def load_canonical_dataset():
    e3_path = os.path.join(REPO_ROOT, "data", "work", "e3_features.pkl")
    gw_path = os.path.join(REPO_ROOT, "data", "work", "gw.pkl")
    clut_path = os.path.join(REPO_ROOT, "clutter_analysis", "data", "link_clutter_metrics.csv")

    df = pd.read_pickle(e3_path).copy().reset_index(drop=True)
    gw_df = pd.read_pickle(gw_path).set_index("gateway_id")

    # Physical validity filter: discard links with observed PL below 868 MHz Free-Space Path Loss (FSPL)
    dist_safe = np.maximum(df["dist_m"].astype(float).values, 1.0)
    fspl_868 = 20.0 * np.log10(dist_safe) + 20.0 * np.log10(868.0) - 27.55
    pl_vals = df["path_loss_median"].astype(float).values
    phys_valid = np.isnan(pl_vals) | (pl_vals >= fspl_868)
    n_dropped_fspl = int((~phys_valid).sum())
    if n_dropped_fspl > 0:
        print(f"[Physical Filter] Dropped {n_dropped_fspl} unphysical link(s) with PL < FSPL(d, 868 MHz).")
        df = df[phys_valid].copy().reset_index(drop=True)

    extra_cols = [
        "gw_bcr_100",
        "bldg_intersection_count",
        "bldg_penetration_ratio",
        "fresnel_r1_max_m",
        "fresnel_bldg_count",
    ]
    if os.path.exists(clut_path):
        cdf = pd.read_csv(clut_path)[["dev_eui", "gateway_id"] + extra_cols].drop_duplicates(["dev_eui", "gateway_id"])
        df = df.merge(cdf, on=["dev_eui", "gateway_id"], how="left")

    # Keep active gateways (n_rx >= 1 somewhere in the dataset)
    obs_gws = sorted(list(df[df["n_rx"] >= 1]["gateway_id"].unique()))
    df = df[df["gateway_id"].isin(obs_gws)].copy().reset_index(drop=True)

    # Derived physical features
    df["dist_m"] = np.maximum(df["dist_m"].astype(float), 1.0)
    df["log10_d"] = np.log10(df["dist_m"].values)
    df["elevation_angle_asl_deg"] = np.degrees(
        np.arctan2(df["delta_alt_asl"].astype(float), df["dist_m"].values)
    )
    df["bldg_penetration_pct_raw"] = (df["bldg_penetration_m"].astype(float) / df["dist_m"].values) * 100.0

    # Fill missing clutter cols with NaN-safe defaults ONLY where needed for derived transforms (fold-imputation handled inside folds)
    for col in ["bldg_penetration_m", "sensor_bcr_100", "fresnel_encroachment_area_m2"] + extra_cols:
        if col not in df.columns:
            df[col] = np.nan

    df["near_hinge_500"] = np.maximum(0.0, np.log10(500.0) - df["log10_d"])
    df["far_hinge_3000"] = np.maximum(0.0, df["log10_d"] - np.log10(3000.0))

    # Sector antenna alignment for directional gateways
    az = bearing_deg(df["glat"].values, df["glon"].values, df["dlat"].values, df["dlon"].values)
    sector_align = np.zeros(len(df), dtype=float)
    for i, gw in enumerate(df["gateway_id"].values):
        if gw in gw_df.index:
            nome = str(gw_df.loc[gw, "nome"]).upper()
            for tag, heading in SECTOR_HEADINGS.items():
                if tag in nome:
                    sector_align[i] = np.cos(np.radians(az[i] - heading))
                    break
    df["sector_cos_align"] = sector_align

    # Keep in-bounds links with valid 3D clutter metrics (or impute per-fold; let's check both)
    return df, obs_gws


def prepare_fold_features(train_df, test_df):
    """Leakage-free fold-median imputation for any missing clutter values."""
    tr = train_df.copy()
    te = test_df.copy()
    impute_cols = [
        "bldg_penetration_m",
        "bldg_penetration_pct_raw",
        "bldg_penetration_ratio",
        "bldg_intersection_count",
        "sensor_bcr_100",
        "gw_bcr_100",
        "fresnel_encroachment_area_m2",
        "fresnel_bldg_count",
        "fresnel_r1_max_m",
    ]
    for col in impute_cols:
        med = float(np.nanmedian(tr[col].values)) if np.any(~np.isnan(tr[col].values)) else 0.0
        tr[col] = tr[col].fillna(med)
        te[col] = te[col].fillna(med)

    for d in (tr, te):
        d["bldg_penetration_pct"] = d["bldg_penetration_pct_raw"]
        d["log1p_penetration"] = np.log1p(np.maximum(d["bldg_penetration_m"].values, 0.0))
        d["log1p_fresnel_area"] = np.log1p(np.maximum(d["fresnel_encroachment_area_m2"].values, 0.0))
        d["log1p_bldg_count"] = np.log1p(np.maximum(d["bldg_intersection_count"].values, 0.0))
    return tr, te


# =============================================================================
# 2. CLASSICAL EMPIRICAL & DETERMINISTIC PHYSICS MODELS (T1 & T2)
# =============================================================================

def okumura_hata_urban(dist_m, hb_m, hm_m=2.0, freq_mhz=FREQ_MHZ):
    d_km = np.maximum(dist_m / 1000.0, 0.05)
    hb = np.clip(hb_m, 10.0, 200.0)
    hm = np.clip(hm_m, 1.0, 10.0)
    a_hm = (1.1 * np.log10(freq_mhz) - 0.7) * hm - (1.56 * np.log10(freq_mhz) - 0.8)
    pl = (
        69.55
        + 26.16 * np.log10(freq_mhz)
        - 13.82 * np.log10(hb)
        - a_hm
        + (44.9 - 6.55 * np.log10(hb)) * np.log10(d_km)
    )
    return pl


def cost231_hata_urban(dist_m, hb_m, hm_m=2.0, freq_mhz=FREQ_MHZ, cm=3.0):
    d_km = np.maximum(dist_m / 1000.0, 0.05)
    hb = np.clip(hb_m, 10.0, 200.0)
    hm = np.clip(hm_m, 1.0, 10.0)
    a_hm = (1.1 * np.log10(freq_mhz) - 0.7) * hm - (1.56 * np.log10(freq_mhz) - 0.8)
    pl = (
        46.3
        + 33.9 * np.log10(freq_mhz)
        - 13.82 * np.log10(hb)
        - a_hm
        + (44.9 - 6.55 * np.log10(hb)) * np.log10(d_km)
        + cm
    )
    return pl


def itur_p526_knife_edge(df_in, freq_mhz=FREQ_MHZ):
    """
    Deterministic ITU-R P.526 3D Fresnel / Knife-Edge Diffraction model:
      PL = FSPL(d, f) + J(nu_eff) + multi-edge Epstein-Peterson correction
    Uses exact 3D Fresnel encroachment area, max first-Fresnel radius, and
    intersected building count along the sensor-gateway line-of-sight.
    """
    d_m = np.maximum(df_in["dist_m"].values.astype(float), 1.0)
    fspl = 20.0 * np.log10(d_m) + 20.0 * np.log10(freq_mhz) - 27.55

    r1 = np.maximum(df_in["fresnel_r1_max_m"].values.astype(float), 1.0)
    enc_area = np.maximum(df_in["fresnel_encroachment_area_m2"].values.astype(float), 0.0)
    n_fresnel = np.maximum(df_in["fresnel_bldg_count"].values.astype(float), 0.0)

    # Effective dimensionless Fresnel clearance parameter nu = sqrt(2) * h_eff / r1
    # Estimate effective encroachment height from area / penetrated length
    pen_m = np.maximum(df_in["bldg_penetration_m"].values.astype(float), 1.0)
    h_eff = np.where(enc_area > 0.0, enc_area / np.maximum(pen_m, 10.0), -0.5 * r1)
    nu = np.sqrt(2.0) * (h_eff / r1)

    # ITU-R P.526 single knife-edge diffraction formula J(nu)
    j_nu = np.where(
        nu > -0.78,
        6.9 + 20.0 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1.0) + nu - 0.1),
        0.0,
    )
    # Multi-screen diffraction accumulation (log-scaled over Fresnel-obstructing screens)
    multi_loss = np.where(n_fresnel > 1.0, 3.5 * np.log2(n_fresnel), 0.0)
    return fspl + j_nu + multi_loss


# =============================================================================
# 3. STATISTICAL & HYBRID MODELS (T3, T6, GeoLoRA)
# =============================================================================

def fit_pure_tobit_ldpl(x_logd, y, is_censored, censor_weight=0.20):
    """Family 3 baseline (Callebaut & Van der Perre 2020): global LDPL Tobit MLE."""
    unc = ~is_censored
    X = np.column_stack([np.ones(len(x_logd)), x_logd])
    beta_init, *_ = np.linalg.lstsq(X[unc], y[unc], rcond=None)
    sigma_init = np.clip(float(np.std(y[unc] - X[unc] @ beta_init)), 2.0, 15.0)
    init_params = np.array([beta_init[0], beta_init[1], np.log(sigma_init)])
    bounds = [(0.0, 180.0), (0.0, 6.0), (np.log(1.0), np.log(25.0))]

    def neg_ll(params):
        a, n_exp, log_s = params
        s = np.exp(log_s)
        mu = a + n_exp * x_logd
        ll_u = np.sum(norm.logpdf(y[unc], loc=mu[unc], scale=s))
        ll_c = censor_weight * np.sum(norm.logsf((PL_CENSOR_BOUND_DB - mu[is_censored]) / s)) if np.any(is_censored) else 0.0
        return -(ll_u + ll_c)

    res = minimize(neg_ll, init_params, method="L-BFGS-B", bounds=bounds)
    return float(res.x[0]), float(res.x[1]), float(np.exp(res.x[2]))


def fit_ols_per_gw(G_tr, cov_tr, y_tr, reg_gw=0.02):
    """Regularized OLS baseline with per-gateway intercepts + covariates."""
    n_gw = G_tr.shape[1]
    X = np.column_stack([G_tr, cov_tr])
    # Ridge penalty only on gateway deviations from mean
    P = np.zeros((X.shape[1], X.shape[1]))
    M = np.eye(n_gw) - np.ones((n_gw, n_gw)) / n_gw
    P[:n_gw, :n_gw] = reg_gw * M
    beta = np.linalg.solve(X.T @ X + P + 1e-6 * np.eye(X.shape[1]), X.T @ y_tr)
    return beta[:n_gw], beta[n_gw:]


def gp_krige(train_df, unc_mask, residuals, test_df, lengthscale_m=1500.0, gp_sigma2=6.0, nugget=0.50):
    preds, vars_ = [], []
    for _, row in test_df.iterrows():
        g = row["gateway_id"]
        c_test = np.array([[row["dlat"], row["dlon"]]])
        gw_mask = (train_df["gateway_id"].values == g) & unc_mask
        if gw_mask.sum() >= 3:
            c_train = train_df[gw_mask][["dlat", "dlon"]].values
            r_g = residuals[gw_mask]
            D_mat = haversine_dist_matrix(c_train, c_train)
            K = gp_sigma2 * np.exp(-D_mat / lengthscale_m) + (nugget + 1e-4) * np.eye(len(c_train))
            D_star = haversine_dist_matrix(c_test, c_train)
            k_star = gp_sigma2 * np.exp(-D_star / lengthscale_m)
            krig_res = float((k_star @ np.linalg.solve(K, r_g)).item())
            k_inv_k = np.linalg.solve(K, k_star.T)
            v_model = max(float(gp_sigma2 + nugget - (k_star @ k_inv_k).item()), nugget)
        else:
            krig_res = 0.0
            v_model = gp_sigma2
        preds.append(krig_res)
        vars_.append(v_model)
    return np.array(preds), np.array(vars_)


# =============================================================================
# 4. METRICS & EVALUATION HELPERS
# =============================================================================

def summarize_regression(y_true, y_pred, std=None):
    err = y_true - y_pred
    ae = np.abs(err)
    out = {
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "MAE": round(float(np.mean(ae)), 2),
        "MedAE": round(float(np.median(ae)), 2),
        "P90": round(float(np.percentile(ae, 90)), 2),
        "Bias": round(float(np.mean(err)), 2),
        "within_3db_pct": round(float(np.mean(ae <= 3.0) * 100.0), 1),
        "within_5db_pct": round(float(np.mean(ae <= 5.0) * 100.0), 1),
    }
    if std is not None:
        cov90 = np.mean((y_true >= y_pred - 1.645 * std) & (y_true <= y_pred + 1.645 * std)) * 100.0
        out["cov90_pct"] = round(float(cov90), 1)
        out["ci90_width_db"] = round(float(np.mean(2.0 * 1.645 * std)), 2)
    return out


def build_pure_ml_models():
    return {
        "Pure ML: RF (14 3D + GW)": RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42),
        "Pure ML: GBR (14 3D + GW)": GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
        "Pure ML: SVR-RBF (14 3D + GW)": SVR(kernel="rbf", C=10.0, epsilon=0.5),
        "Pure ML: MLP-ANN (14 3D + GW)": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600, early_stopping=False, random_state=42),
        "Pure ML: k-NN (14 3D + GW)": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "Pure ML: Direct Ridge (No Tobit)": Ridge(alpha=20.0),
    }


def make_ml_pipeline(estimator, num_cols):
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("gw", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["gateway_id"]),
        ]
    )
    return make_pipeline(pre, estimator)


# =============================================================================
# 5. MAIN LOPO-CV BENCHMARK (T1, T2, T3, T5, T6, T8)
# =============================================================================

def run_lopo_suite(df, obs_gws):
    gw_idx = {g: i for i, g in enumerate(obs_gws)}
    unc_positions = sorted(df[~df["is_censored"]]["dev_eui"].unique())

    # All models evaluated on BOTH uncensored (for RMSE/MAE) and ALL 369 links (for T8 outage/planning)
    model_list = [
        # T1: Family 1 (Empirical & Terrain-Based)
        "T1: LDPL Global (OLS)",
        "T1: LDPL Per-GW (OLS)",
        "T1: Okumura-Hata (Raw)",
        "T1: Okumura-Hata (Calibrated)",
        "T1: COST-231 Hata (Raw)",
        "T1: COST-231 Hata (Calibrated)",
        "T1: Terrain-Only DEM (OLS)",
        # T2: Family 2 (Deterministic 3D Diffraction)
        "T2: ITU-R P.526 3D (Raw)",
        "T2: ITU-R P.526 3D (Calibrated)",
        # T3: Family 3 (Censoring-Aware Statistical)
        "T3: Callebaut Pure Tobit (Global)",
        "T3: Multi-GW Tobit (No Clutter)",
        # T5: Family 5 (Pure Black-Box ML)
        "T5: Pure RF (Coords+Dist)",
        "T5: Pure RF (14 3D + GW)",
        "T5: Pure GBR (14 3D + GW)",
        "T5: Pure SVR (14 3D + GW)",
        "T5: Pure MLP-ANN (14 3D + GW)",
        "T5: Pure k-NN (14 3D + GW)",
        "T5: Direct Ridge (No Tobit)",
        # T6: GeoLoRA Ablation & Full Architecture
        "T6: OLS (Per-GW + Elev + Clutter)",
        "T6: Tobit (Raw Covariates)",
        "T6: Stage 1 Tobit (Normalized)",
        "T6: Stage 1 + Stage 3 (Tobit + GP)",
        "T6: Stage 1 + Stage 2 (Tobit + Ridge)",
        "GeoLoRA (3-Stage: Tobit + Ridge + GP)",
    ]

    all_preds = {m: np.zeros(len(df)) for m in model_list}
    all_stds = {
        "T6: Stage 1 + Stage 3 (Tobit + GP)": np.zeros(len(df)),
        "GeoLoRA (3-Stage: Tobit + Ridge + GP)": np.zeros(len(df)),
    }
    timings_ms = {m: [] for m in model_list}

    def gw_matrix(sub_df):
        G = np.zeros((len(sub_df), len(obs_gws)))
        for i, g in enumerate(sub_df["gateway_id"].values):
            if g in gw_idx:
                G[i, gw_idx[g]] = 1.0
        return G

    for held_pos in df["dev_eui"].unique():
        te_mask = (df["dev_eui"] == held_pos).values
        tr_df_raw = df[~te_mask].reset_index(drop=True)
        te_df_raw = df[te_mask].reset_index(drop=True)
        tr_df, te_df = prepare_fold_features(tr_df_raw, te_df_raw)

        unc_tr = ~tr_df["is_censored"].values
        y_tr = tr_df["path_loss_median"].values
        cens_tr = tr_df["is_censored"].values
        G_tr, G_te = gw_matrix(tr_df), gw_matrix(te_df)
        x_tr = 10.0 * tr_df["log10_d"].values
        x_te = 10.0 * te_df["log10_d"].values

        # ---- T1: Empirical & Terrain-Based ----
        # LDPL Global
        lr_g = LinearRegression().fit(x_tr[unc_tr].reshape(-1, 1), y_tr[unc_tr])
        t0 = time.perf_counter()
        all_preds["T1: LDPL Global (OLS)"][te_mask] = lr_g.predict(x_te.reshape(-1, 1))
        timings_ms["T1: LDPL Global (OLS)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # LDPL Per-GW
        a_ldpl, b_ldpl = fit_ols_per_gw(G_tr[unc_tr], x_tr[unc_tr].reshape(-1, 1), y_tr[unc_tr])
        t0 = time.perf_counter()
        all_preds["T1: LDPL Per-GW (OLS)"][te_mask] = G_te @ a_ldpl + b_ldpl[0] * x_te
        timings_ms["T1: LDPL Per-GW (OLS)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # Okumura-Hata Raw & Calibrated
        oh_tr = okumura_hata_urban(tr_df["dist_m"].values, tr_df["gw_height_agl"].values)
        t0 = time.perf_counter()
        oh_te = okumura_hata_urban(te_df["dist_m"].values, te_df["gw_height_agl"].values)
        timings_ms["T1: Okumura-Hata (Raw)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))
        oh_offset = float(np.mean(y_tr[unc_tr] - oh_tr[unc_tr]))
        all_preds["T1: Okumura-Hata (Raw)"][te_mask] = oh_te
        all_preds["T1: Okumura-Hata (Calibrated)"][te_mask] = oh_te + oh_offset
        timings_ms["T1: Okumura-Hata (Calibrated)"].append(timings_ms["T1: Okumura-Hata (Raw)"][-1])

        # COST-231 Hata Raw & Calibrated
        c231_tr = cost231_hata_urban(tr_df["dist_m"].values, tr_df["gw_height_agl"].values)
        t0 = time.perf_counter()
        c231_te = cost231_hata_urban(te_df["dist_m"].values, te_df["gw_height_agl"].values)
        timings_ms["T1: COST-231 Hata (Raw)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))
        c231_offset = float(np.mean(y_tr[unc_tr] - c231_tr[unc_tr]))
        all_preds["T1: COST-231 Hata (Raw)"][te_mask] = c231_te
        all_preds["T1: COST-231 Hata (Calibrated)"][te_mask] = c231_te + c231_offset
        timings_ms["T1: COST-231 Hata (Calibrated)"].append(timings_ms["T1: COST-231 Hata (Raw)"][-1])

        # Terrain-Only DEM (OLS)
        cov_dem_tr = np.column_stack([x_tr, tr_df["elevation_angle_asl_deg"].values])
        cov_dem_te = np.column_stack([x_te, te_df["elevation_angle_asl_deg"].values])
        a_dem, b_dem = fit_ols_per_gw(G_tr[unc_tr], cov_dem_tr[unc_tr], y_tr[unc_tr])
        t0 = time.perf_counter()
        all_preds["T1: Terrain-Only DEM (OLS)"][te_mask] = G_te @ a_dem + cov_dem_te @ b_dem
        timings_ms["T1: Terrain-Only DEM (OLS)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # ---- T2: Deterministic ITU-R P.526 3D Knife-Edge Diffraction ----
        p526_tr = itur_p526_knife_edge(tr_df)
        t0 = time.perf_counter()
        p526_te = itur_p526_knife_edge(te_df)
        timings_ms["T2: ITU-R P.526 3D (Raw)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))
        p526_offset = float(np.mean(y_tr[unc_tr] - p526_tr[unc_tr]))
        all_preds["T2: ITU-R P.526 3D (Raw)"][te_mask] = p526_te
        all_preds["T2: ITU-R P.526 3D (Calibrated)"][te_mask] = p526_te + p526_offset
        timings_ms["T2: ITU-R P.526 3D (Calibrated)"].append(timings_ms["T2: ITU-R P.526 3D (Raw)"][-1])

        # ---- T3: Censoring-Aware Statistical (Callebaut 2020) ----
        a_cal, n_cal, _ = fit_pure_tobit_ldpl(x_tr, y_tr, cens_tr)
        t0 = time.perf_counter()
        all_preds["T3: Callebaut Pure Tobit (Global)"][te_mask] = a_cal + n_cal * x_te
        timings_ms["T3: Callebaut Pure Tobit (Global)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # Multi-GW Tobit (No Clutter)
        zeros_tr, zeros_te = np.zeros(len(tr_df)), np.zeros(len(te_df))
        a_nc, n_nc, be_nc, _, _ = fit_tobit_trend(
            G_tr, x_tr, tr_df["elevation_angle_asl_deg"].values, zeros_tr, y_tr, cens_tr, reg_gw=0.02
        )
        t0 = time.perf_counter()
        all_preds["T3: Multi-GW Tobit (No Clutter)"][te_mask] = (
            G_te @ a_nc + n_nc * x_te + be_nc * te_df["elevation_angle_asl_deg"].values
        )
        timings_ms["T3: Multi-GW Tobit (No Clutter)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # ---- T5: Pure Black-Box Tabular ML (trained on uncensored links only) ----
        tr_unc_df = tr_df[unc_tr]
        rf_coords = make_ml_pipeline(
            RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=4, random_state=42, n_jobs=-1),
            COORDS_DIST_COLS,
        )
        rf_coords.fit(tr_unc_df[COORDS_DIST_COLS + ["gateway_id"]], y_tr[unc_tr])
        t0 = time.perf_counter()
        all_preds["T5: Pure RF (Coords+Dist)"][te_mask] = rf_coords.predict(te_df[COORDS_DIST_COLS + ["gateway_id"]])
        timings_ms["T5: Pure RF (Coords+Dist)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        pure_ml_map = {
            "T5: Pure RF (14 3D + GW)": RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=4, random_state=42, n_jobs=-1),
            "T5: Pure GBR (14 3D + GW)": GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42),
            "T5: Pure SVR (14 3D + GW)": SVR(kernel="rbf", C=10.0, epsilon=0.5),
            "T5: Pure MLP-ANN (14 3D + GW)": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
            "T5: Pure k-NN (14 3D + GW)": KNeighborsRegressor(n_neighbors=7, weights="distance"),
            "T5: Direct Ridge (No Tobit)": Ridge(alpha=20.0),
        }
        for mname, est in pure_ml_map.items():
            pipe = make_ml_pipeline(est, FEATURE_COLS)
            pipe.fit(tr_unc_df[FEATURE_COLS + ["gateway_id"]], y_tr[unc_tr])
            t0 = time.perf_counter()
            all_preds[mname][te_mask] = pipe.predict(te_df[FEATURE_COLS + ["gateway_id"]])
            timings_ms[mname].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # ---- T6: GeoLoRA Ablation & Full 3-Stage Architecture ----
        # OLS (Per-GW + Elev + Clutter)
        cov_full_tr = np.column_stack([x_tr, tr_df["elevation_angle_asl_deg"].values, tr_df["bldg_penetration_pct"].values])
        cov_full_te = np.column_stack([x_te, te_df["elevation_angle_asl_deg"].values, te_df["bldg_penetration_pct"].values])
        a_ols, b_ols = fit_ols_per_gw(G_tr[unc_tr], cov_full_tr[unc_tr], y_tr[unc_tr])
        t0 = time.perf_counter()
        all_preds["T6: OLS (Per-GW + Elev + Clutter)"][te_mask] = G_te @ a_ols + cov_full_te @ b_ols
        timings_ms["T6: OLS (Per-GW + Elev + Clutter)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # Tobit Raw Covariates (delta_alt_asl, bldg_penetration_m, reg_gw=1.0)
        a_raw, n_raw, be_raw, bc_raw, _ = fit_tobit_trend(
            G_tr, x_tr, tr_df["delta_alt_asl"].values, tr_df["bldg_penetration_m"].values, y_tr, cens_tr, reg_gw=1.0
        )
        t0 = time.perf_counter()
        all_preds["T6: Tobit (Raw Covariates)"][te_mask] = (
            G_te @ a_raw + n_raw * x_te + be_raw * te_df["delta_alt_asl"].values + bc_raw * te_df["bldg_penetration_m"].values
        )
        timings_ms["T6: Tobit (Raw Covariates)"].append((time.perf_counter() - t0) * 1000.0 / len(te_df))

        # Stage 1: Tobit Normalized (elev_deg, bldg_pct, reg_gw=0.02)
        a_t, n_t, be_t, bc_t, _ = fit_tobit_trend(
            G_tr, x_tr, tr_df["elevation_angle_asl_deg"].values, tr_df["bldg_penetration_pct"].values, y_tr, cens_tr, reg_gw=0.02
        )
        mu_tr = G_tr @ a_t + n_t * x_tr + be_t * tr_df["elevation_angle_asl_deg"].values + bc_t * tr_df["bldg_penetration_pct"].values
        t0 = time.perf_counter()
        mu_te = G_te @ a_t + n_t * x_te + be_t * te_df["elevation_angle_asl_deg"].values + bc_t * te_df["bldg_penetration_pct"].values
        t_s1 = (time.perf_counter() - t0) * 1000.0 / len(te_df)
        all_preds["T6: Stage 1 Tobit (Normalized)"][te_mask] = mu_te
        timings_ms["T6: Stage 1 Tobit (Normalized)"].append(t_s1)

        # Stage 1 + Stage 3 (Tobit + Kriging GP)
        res_tr = np.zeros(len(tr_df))
        res_tr[unc_tr] = y_tr[unc_tr] - mu_tr[unc_tr]
        t0 = time.perf_counter()
        krig_s1, var_s1 = gp_krige(tr_df, unc_tr, res_tr, te_df)
        t_s3 = (time.perf_counter() - t0) * 1000.0 / len(te_df)
        all_preds["T6: Stage 1 + Stage 3 (Tobit + GP)"][te_mask] = mu_te + krig_s1
        sig_base_s1 = float(np.std(res_tr[unc_tr]))
        all_stds["T6: Stage 1 + Stage 3 (Tobit + GP)"][te_mask] = np.sqrt(sig_base_s1 ** 2 + var_s1)
        timings_ms["T6: Stage 1 + Stage 3 (Tobit + GP)"].append(t_s1 + t_s3)

        # Stage 2: Regularized Residual Ridge (alpha=50) on Stage 1 residuals
        X_ml_tr = tr_df[FEATURE_COLS].values
        X_ml_te = te_df[FEATURE_COLS].values
        ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
        ridge_pipe.fit(X_ml_tr[unc_tr], res_tr[unc_tr])
        t0 = time.perf_counter()
        ml_res_te = ridge_pipe.predict(X_ml_te)
        t_s2 = (time.perf_counter() - t0) * 1000.0 / len(te_df)
        all_preds["T6: Stage 1 + Stage 2 (Tobit + Ridge)"][te_mask] = mu_te + ml_res_te
        timings_ms["T6: Stage 1 + Stage 2 (Tobit + Ridge)"].append(t_s1 + t_s2)

        # Full GeoLoRA: Stage 1 + Stage 2 + Stage 3 (Spatial GP on leftover residuals)
        ml_res_tr = ridge_pipe.predict(X_ml_tr)
        rem_res_tr = np.zeros(len(tr_df))
        rem_res_tr[unc_tr] = res_tr[unc_tr] - ml_res_tr[unc_tr]
        t0 = time.perf_counter()
        krig_full, var_full = gp_krige(tr_df, unc_tr, rem_res_tr, te_df)
        t_s3_full = (time.perf_counter() - t0) * 1000.0 / len(te_df)
        all_preds["GeoLoRA (3-Stage: Tobit + Ridge + GP)"][te_mask] = mu_te + ml_res_te + krig_full
        sig_base_full = float(np.std(rem_res_tr[unc_tr]))
        all_stds["GeoLoRA (3-Stage: Tobit + Ridge + GP)"][te_mask] = np.sqrt(sig_base_full ** 2 + var_full)
        timings_ms["GeoLoRA (3-Stage: Tobit + Ridge + GP)"].append(t_s1 + t_s2 + t_s3_full)

    return all_preds, all_stds, {m: round(float(np.mean(v)), 4) for m, v in timings_ms.items()}


# =============================================================================
# 6. RANDOM 5-FOLD & LOGO-CV (T5 LEAKAGE & GATEWAY TRANSFERABILITY)
# =============================================================================

def run_random_and_logo(df, obs_gws):
    unc_df = df[~df["is_censored"]].copy().reset_index(drop=True)
    y_all = unc_df["path_loss_median"].values
    models_to_check = {
        "Pure RF (14 3D + GW)": lambda: make_ml_pipeline(RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=4, random_state=42, n_jobs=-1), FEATURE_COLS),
        "Pure GBR (14 3D + GW)": lambda: make_ml_pipeline(GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42), FEATURE_COLS),
        "Pure SVR (14 3D + GW)": lambda: make_ml_pipeline(SVR(kernel="rbf", C=10.0, epsilon=0.5), FEATURE_COLS),
        "Pure MLP-ANN (14 3D + GW)": lambda: make_ml_pipeline(MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42), FEATURE_COLS),
        "Pure k-NN (14 3D + GW)": lambda: make_ml_pipeline(KNeighborsRegressor(n_neighbors=7, weights="distance"), FEATURE_COLS),
    }

    # --- A. Random 5-Fold Split (with leakage across positions) ---
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rand_preds = {k: np.zeros(len(unc_df)) for k in models_to_check}
    rand_preds["GeoLoRA (3-Stage)"] = np.zeros(len(unc_df))

    gw_idx = {g: i for i, g in enumerate(obs_gws)}
    for tr_idx, te_idx in kf.split(unc_df):
        tr_u, te_u = prepare_fold_features(unc_df.iloc[tr_idx], unc_df.iloc[te_idx])
        for name, factory in models_to_check.items():
            m = factory()
            m.fit(tr_u[FEATURE_COLS + ["gateway_id"]], tr_u["path_loss_median"].values)
            rand_preds[name][te_idx] = m.predict(te_u[FEATURE_COLS + ["gateway_id"]])

        # GeoLoRA on same random split (including censored links in training)
        cens_df = df[df["is_censored"]].copy()
        tr_comb = pd.concat([tr_u, cens_df], ignore_index=True)
        tr_comb, te_u2 = prepare_fold_features(tr_comb, te_u)
        G_tr = np.zeros((len(tr_comb), len(obs_gws)))
        for i, g in enumerate(tr_comb["gateway_id"].values):
            G_tr[i, gw_idx[g]] = 1.0
        G_te = np.zeros((len(te_u2), len(obs_gws)))
        for i, g in enumerate(te_u2["gateway_id"].values):
            G_te[i, gw_idx[g]] = 1.0
        x_tr = 10.0 * tr_comb["log10_d"].values
        x_te = 10.0 * te_u2["log10_d"].values
        a_t, n_t, be_t, bc_t, _ = fit_tobit_trend(
            G_tr, x_tr, tr_comb["elevation_angle_asl_deg"].values, tr_comb["bldg_penetration_pct"].values,
            tr_comb["path_loss_median"].values, tr_comb["is_censored"].values, reg_gw=0.02
        )
        mu_tr = G_tr @ a_t + n_t * x_tr + be_t * tr_comb["elevation_angle_asl_deg"].values + bc_t * tr_comb["bldg_penetration_pct"].values
        mu_te = G_te @ a_t + n_t * x_te + be_t * te_u2["elevation_angle_asl_deg"].values + bc_t * te_u2["bldg_penetration_pct"].values
        unc_m = ~tr_comb["is_censored"].values
        res_tr = np.zeros(len(tr_comb))
        res_tr[unc_m] = tr_comb["path_loss_median"].values[unc_m] - mu_tr[unc_m]
        rp = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
        rp.fit(tr_comb[FEATURE_COLS].values[unc_m], res_tr[unc_m])
        ml_tr = rp.predict(tr_comb[FEATURE_COLS].values)
        ml_te = rp.predict(te_u2[FEATURE_COLS].values)
        rem_tr = np.zeros(len(tr_comb))
        rem_tr[unc_m] = res_tr[unc_m] - ml_tr[unc_m]
        krig_te, _ = gp_krige(tr_comb, unc_m, rem_tr, te_u2)
        rand_preds["GeoLoRA (3-Stage)"][te_idx] = mu_te + ml_te + krig_te

    rand_metrics = {k: summarize_regression(y_all, v) for k, v in rand_preds.items()}

    # --- B. Leave-One-Gateway-Out (LOGO-CV) ---
    logo_preds = {k: np.zeros(len(unc_df)) for k in models_to_check}
    logo_preds["GeoLoRA (3-Stage)"] = np.zeros(len(unc_df))

    for held_gw in unc_df["gateway_id"].unique():
        te_mask = (unc_df["gateway_id"] == held_gw).values
        tr_u, te_u = prepare_fold_features(unc_df[~te_mask], unc_df[te_mask])
        for name, factory in models_to_check.items():
            m = factory()
            m.fit(tr_u[FEATURE_COLS + ["gateway_id"]], tr_u["path_loss_median"].values)
            logo_preds[name][te_mask] = m.predict(te_u[FEATURE_COLS + ["gateway_id"]])

        # GeoLoRA under LOGO: unseen gateway uses mean alpha_bar + zero GP residual
        tr_full = df[df["gateway_id"] != held_gw].copy().reset_index(drop=True)
        tr_full, te_u2 = prepare_fold_features(tr_full, te_u)
        tr_gws = sorted(tr_full["gateway_id"].unique())
        t_idx = {g: i for i, g in enumerate(tr_gws)}
        G_tr = np.zeros((len(tr_full), len(tr_gws)))
        for i, g in enumerate(tr_full["gateway_id"].values):
            G_tr[i, t_idx[g]] = 1.0
        x_tr = 10.0 * tr_full["log10_d"].values
        x_te = 10.0 * te_u2["log10_d"].values
        a_t, n_t, be_t, bc_t, _ = fit_tobit_trend(
            G_tr, x_tr, tr_full["elevation_angle_asl_deg"].values, tr_full["bldg_penetration_pct"].values,
            tr_full["path_loss_median"].values, tr_full["is_censored"].values, reg_gw=0.02
        )
        alpha_bar = float(np.mean(a_t))
        mu_tr = G_tr @ a_t + n_t * x_tr + be_t * tr_full["elevation_angle_asl_deg"].values + bc_t * tr_full["bldg_penetration_pct"].values
        mu_te = alpha_bar + n_t * x_te + be_t * te_u2["elevation_angle_asl_deg"].values + bc_t * te_u2["bldg_penetration_pct"].values
        unc_m = ~tr_full["is_censored"].values
        res_tr = tr_full["path_loss_median"].values[unc_m] - mu_tr[unc_m]
        rp = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
        rp.fit(tr_full[FEATURE_COLS].values[unc_m], res_tr)
        ml_te = rp.predict(te_u2[FEATURE_COLS].values)
        logo_preds["GeoLoRA (3-Stage)"][te_mask] = mu_te + ml_te

    logo_metrics = {k: summarize_regression(y_all, v) for k, v in logo_preds.items()}
    return rand_metrics, logo_metrics


# =============================================================================
# 7. T8 OPERATIONAL NETWORK PLANNING EVALUATION
# =============================================================================

def evaluate_network_planning_t8(df, all_preds, all_stds):
    """
    Evaluate binary New-Sensor Site Qualification across EU868 thresholds:
      126 dB (SF7 high-margin), 130 dB (SF9-10 urban), 134 dB (SF12 coverage edge).
    Ground truth: a link is truly qualified (1) iff NOT censored AND path_loss_median <= thresh.
    """
    thresholds = [126.0, 130.0, 134.0]
    models_t8 = [
        ("LDPL Global (OLS)", all_preds["T1: LDPL Global (OLS)"], None),
        ("Okumura-Hata (Cal.)", all_preds["T1: Okumura-Hata (Calibrated)"], None),
        ("Pure ML: RF (14 3D)", all_preds["T5: Pure RF (14 3D + GW)"], None),
        ("GeoLoRA (Point Est.)", all_preds["GeoLoRA (3-Stage: Tobit + Ridge + GP)"], None),
        ("GeoLoRA (Risk-Aware CI90)", all_preds["GeoLoRA (3-Stage: Tobit + Ridge + GP)"], all_stds["GeoLoRA (3-Stage: Tobit + Ridge + GP)"]),
    ]

    results = {}
    for thresh in thresholds:
        y_true_bin = ((~df["is_censored"].values) & (df["path_loss_median"].values <= thresh)).astype(int)
        t_res = {}
        for name, pred_pl, std_pl in models_t8:
            # Lower predicted PL = higher probability of connecting
            score_conn = -(pred_pl if std_pl is None else (pred_pl + 1.645 * std_pl))
            y_hat_bin = ((pred_pl if std_pl is None else (pred_pl + 1.645 * std_pl)) <= thresh).astype(int)

            tn = int(np.sum((y_true_bin == 0) & (y_hat_bin == 0)))
            fp = int(np.sum((y_true_bin == 0) & (y_hat_bin == 1)))
            fpr = fp / max(fp + tn, 1) * 100.0
            prec = precision_score(y_true_bin, y_hat_bin, zero_division=0) * 100.0
            rec = recall_score(y_true_bin, y_hat_bin, zero_division=0) * 100.0
            f1 = f1_score(y_true_bin, y_hat_bin, zero_division=0) * 100.0
            auc = roc_auc_score(y_true_bin, score_conn) if len(np.unique(y_true_bin)) > 1 else np.nan

            # Site-level (best gateway per candidate position)
            site_fp, site_neg, site_tp, site_pos = 0, 0, 0, 0
            for pos in df["dev_eui"].unique():
                m = (df["dev_eui"] == pos).values
                true_ok = int(np.any(y_true_bin[m] == 1))
                pred_ok = int(np.any(y_hat_bin[m] == 1))
                if true_ok == 0:
                    site_neg += 1
                    site_fp += int(pred_ok == 1)
                else:
                    site_pos += 1
                    site_tp += int(pred_ok == 1)

            t_res[name] = {
                "FPR_pct": round(fpr, 1),
                "Precision_pct": round(prec, 1),
                "Recall_pct": round(rec, 1),
                "F1_pct": round(f1, 1),
                "ROC_AUC": round(float(auc), 3),
                "site_TP": site_tp,
                "site_Pos": site_pos,
                "site_FP": site_fp,
                "site_Neg": site_neg,
            }
        results[f"{int(thresh)}dB"] = t_res
    return results


# =============================================================================
# 8. DISTANCE-STRATIFIED BREAKDOWN & PUBLICATION FIGURES
# =============================================================================

def distance_breakdown(df_unc, preds_prod, preds_full):
    bands = [
        ("< 500 m", 0, 500),
        ("0.5-1 km", 500, 1000),
        ("1-2 km", 1000, 2000),
        ("2-5 km", 2000, 5000),
        ("> 5 km", 5000, 1e9),
    ]
    rows = []
    y = df_unc["path_loss_median"].values
    d = df_unc["dist_m"].values
    for label, lo, hi in bands:
        m = (d >= lo) & (d < hi)
        if m.sum() == 0:
            continue
        m_prod = summarize_regression(y[m], preds_prod[m])
        m_full = summarize_regression(y[m], preds_full[m])
        rows.append({
            "band": label,
            "n": int(m.sum()),
            "prod_RMSE": m_prod["RMSE"],
            "prod_MAE": m_prod["MAE"],
            "full_RMSE": m_full["RMSE"],
            "full_MAE": m_full["MAE"],
            "mae_gain": round(m_full["MAE"] - m_prod["MAE"], 2),
        })
    return rows


def generate_figures(lopo_summary, rand_metrics, logo_metrics, dist_rows, t8_res):
    plt.rcParams["font.family"] = "DejaVu Sans"

    # --- Fig 1: SOTA LOPO-CV Comparison across all families ---
    show_models = [
        ("T1: Okumura-Hata (Calibrated)", "F1: Okumura-Hata (Cal.)", "#3B82F6"),
        ("T1: LDPL Global (OLS)", "F1: LDPL Global (OLS)", "#3B82F6"),
        ("T1: Terrain-Only DEM (OLS)", "F1: Terrain-Only DEM", "#3B82F6"),
        ("T2: ITU-R P.526 3D (Calibrated)", "F2: ITU-R P.526 3D (Cal.)", "#0284C7"),
        ("T3: Callebaut Pure Tobit (Global)", "F3: Callebaut Pure Tobit", "#D97706"),
        ("T5: Pure MLP-ANN (14 3D + GW)", "F5: Pure MLP-ANN (14 3D)", "#DC2626"),
        ("T5: Pure RF (14 3D + GW)", "F5: Pure RF (14 3D)", "#DC2626"),
        ("T5: Pure GBR (14 3D + GW)", "F5: Pure GBR (14 3D)", "#DC2626"),
        ("T6: Stage 1 Tobit (Normalized)", "GeoLoRA Stage 1 (Tobit)", "#10B981"),
        ("T6: Stage 1 + Stage 3 (Tobit + GP)", "GeoLoRA Stage 1+3 (Tobit+GP)", "#10B981"),
        ("GeoLoRA (3-Stage: Tobit + Ridge + GP)", "GeoLoRA Full (3-Stage)", "#047857"),
    ]
    labels = [x[1] for x in show_models][::-1]
    rmses = [lopo_summary[x[0]]["RMSE"] for x in show_models][::-1]
    maes = [lopo_summary[x[0]]["MAE"] for x in show_models][::-1]
    colors = [x[2] for x in show_models][::-1]

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=300)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, rmses, height=0.62, color=colors, alpha=0.88, edgecolor="#0F172A", linewidth=0.5)
    for i, (r, m) in enumerate(zip(rmses, maes)):
        ax.text(r + 0.14, i, f"RMSE: {r:.2f} dB  (MAE: {m:.2f})", va="center", ha="left", fontsize=8.5, fontweight=("bold" if i == 0 else "normal"), color="#0F172A")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2, color="#0F172A")
    ax.set_xlabel("Unseen-Location Path-Loss Error — LOPO-CV RMSE (dB)", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, max(rmses) + 3.8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_sota_lopo_comparison.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Fig 2: Random Split (Leakage) vs LOPO-CV vs LOGO-CV ---
    comp_models = [
        ("Pure RF (14 3D + GW)", "T5: Pure RF (14 3D + GW)", "Pure RF"),
        ("Pure GBR (14 3D + GW)", "T5: Pure GBR (14 3D + GW)", "Pure GBR"),
        ("Pure SVR (14 3D + GW)", "T5: Pure SVR (14 3D + GW)", "Pure SVR"),
        ("Pure MLP-ANN (14 3D + GW)", "T5: Pure MLP-ANN (14 3D + GW)", "Pure MLP"),
        ("GeoLoRA (3-Stage)", "GeoLoRA (3-Stage: Tobit + Ridge + GP)", "GeoLoRA\n(Ours)"),
    ]
    x = np.arange(len(comp_models))
    w = 0.25
    r_vals = [rand_metrics[k[0]]["RMSE"] for k in comp_models]
    lopo_vals = [lopo_summary[k[1]]["RMSE"] for k in comp_models]
    logo_vals = [logo_metrics[k[0]]["RMSE"] for k in comp_models]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    b1 = ax.bar(x - w, r_vals, w, label="Random 5-Fold (Leakage)", color="#94A3B8", edgecolor="#334155", linewidth=0.6)
    b2 = ax.bar(x, lopo_vals, w, label="LOPO-CV (Unseen Locations)", color="#059669", edgecolor="#065F46", linewidth=0.6)
    b3 = ax.bar(x + w, logo_vals, w, label="LOGO-CV (Unseen Gateways)", color="#EA580C", edgecolor="#9A3412", linewidth=0.6)
    for bars_g in (b1, b2, b3):
        for b in bars_g:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([k[2] for k in comp_models], fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Path-Loss RMSE (dB)", fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, max(max(r_vals), max(lopo_vals), max(logo_vals)) + 1.8)
    ax.legend(frameon=True, fontsize=9.0, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_leakage_random_vs_lopo.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Fig 3: Distance-Stratified MAE Breakdown ---
    bands = [r["band"] for r in dist_rows]
    p_mae = [r["prod_MAE"] for r in dist_rows]
    f_mae = [r["full_MAE"] for r in dist_rows]
    x = np.arange(len(bands))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=300)
    b1 = ax.bar(x - w / 2, p_mae, w, label="2-Stage Baseline (Tobit + Kriging)", color="#64748B")
    b2 = ax.bar(x + w / 2, f_mae, w, label="Full GeoLoRA (Tobit + Residual Ridge + Kriging)", color="#059669")
    for bars_g in (b1, b2):
        for b in bars_g:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['band']}\n(n={r['n']})" for r in dist_rows], fontsize=9.2)
    ax.set_ylabel("Unseen-Location MAE (dB)", fontsize=10.0, fontweight="bold")
    ax.set_ylim(0, max(max(p_mae), max(f_mae)) + 1.4)
    ax.legend(frameon=True, fontsize=9.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_distance_ablation.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Fig 4: T8 Operational Network Planning (FPR across thresholds) ---
    thresh_keys = ["126dB", "130dB", "134dB"]
    thresh_labels = ["SF7 / High-Margin\n(PL <= 126 dB)", "SF9-10 / Standard\n(PL <= 130 dB)", "SF12 / Edge\n(PL <= 134 dB)"]
    m_plot = [
        ("LDPL Global (OLS)", "#3B82F6"),
        ("Pure ML: RF (14 3D)", "#DC2626"),
        ("GeoLoRA (Point Est.)", "#10B981"),
        ("GeoLoRA (Risk-Aware CI90)", "#065F46"),
    ]
    x = np.arange(len(thresh_keys))
    w = 0.19
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)
    for idx, (mname, col) in enumerate(m_plot):
        vals = [t8_res[tk][mname]["FPR_pct"] for tk in thresh_keys]
        bars_g = ax.bar(x + (idx - 1.5) * w, vals, w, label=mname, color=col, edgecolor="#0F172A", linewidth=0.4)
        for b in bars_g:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(thresh_labels, fontsize=9.4, fontweight="bold")
    ax.set_ylabel("False Positive Rate — Unusable Sites Approved (%)", fontsize=9.6, fontweight="bold")
    ax.set_ylim(0, max(t8_res[tk][m[0]]["FPR_pct"] for tk in thresh_keys for m in m_plot) + 12.0)
    ax.legend(frameon=True, fontsize=8.8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_network_planning_t8.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_latex_tables(lopo_summary, timings_ms, rand_metrics, logo_metrics, t8_res):
    lines = []
    lines.append("% Auto-generated by benchmarks/run_sota_comparison.py\n")
    lines.append("% Table A: SOTA LOPO-CV Benchmark (Unseen Sensor Locations)\n")
    lines.append("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n")
    lines.append("\\caption{Phase~A Benchmark under Strict Leave-One-Position-Out Cross-Validation (LOPO-CV) on Unseen Candidate Sensor Locations.}\n")
    lines.append("\\begin{tabular}{lccccccc}\n\\toprule\n")
    lines.append("\\textbf{Model / Family} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{MedAE} & \\textbf{Bias} & \\textbf{$\\le 5$ dB} & \\textbf{CI90} & \\textbf{ms/link} \\\\\n\\midrule\n")
    for m, stats in lopo_summary.items():
        ci = f"{stats['cov90_pct']:.1f}\\%" if "cov90_pct" in stats else "---"
        bold = m.startswith("GeoLoRA")
        m_clean = m.replace("_", "\\_").replace("&", "\\&")
        row = f"{m_clean} & {stats['RMSE']:.2f} & {stats['MAE']:.2f} & {stats['MedAE']:.2f} & {stats['Bias']:+.2f} & {stats['within_5db_pct']:.1f}\\% & {ci} & {timings_ms[m]:.3f} \\\\"
        if bold:
            row = f"\\textbf{{{m_clean}}} & \\textbf{{{stats['RMSE']:.2f}}} & \\textbf{{{stats['MAE']:.2f}}} & \\textbf{{{stats['MedAE']:.2f}}} & {stats['Bias']:+.2f} & \\textbf{{{stats['within_5db_pct']:.1f}\\%}} & \\textbf{{{ci}}} & {timings_ms[m]:.3f} \\\\"
        lines.append(row + "\n")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    lines.append("% Table B: T8 Operational Network Planning (130 dB SF9-10 Standard Urban Threshold)\n")
    lines.append("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n")
    lines.append("\\caption{Operational New-Sensor Site Qualification (T8) at $\\text{PL}_{\\max} = 130\\,\\text{dB}$ across all 369 LOPO Links.}\n")
    lines.append("\\begin{tabular}{lccccc}\n\\toprule\n")
    lines.append("\\textbf{Decision Model} & \\textbf{FPR (\\%)} $\\downarrow$ & \\textbf{Precision (\\%)} & \\textbf{Recall (\\%)} & \\textbf{F1 (\\%)} & \\textbf{ROC-AUC} \\\\\n\\midrule\n")
    for name, s in t8_res["130dB"].items():
        lines.append(f"{name} & {s['FPR_pct']:.1f} & {s['Precision_pct']:.1f} & {s['Recall_pct']:.1f} & {s['F1_pct']:.1f} & {s['ROC_AUC']:.3f} \\\\\n")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    out_tex = os.path.join(OUT_DIR, "latex_tables.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return out_tex


# =============================================================================
# 9. MAIN ENTRY POINT
# =============================================================================

def main():
    t_start = time.perf_counter()
    df, obs_gws = load_canonical_dataset()
    unc_mask = ~df["is_censored"].values
    n_pos = int(df[unc_mask]["dev_eui"].nunique())
    n_unc = int(unc_mask.sum())
    n_cens = int((~unc_mask).sum())

    print("=" * 92)
    print("GEOLORA PHASE A — REPRODUCIBLE SOTA & NETWORK-PLANNING BENCHMARK SUITE")
    print(f"Dataset: {n_pos} positions | {len(obs_gws)} active GWs | {n_unc} uncensored + {n_cens} censored = {len(df)} links")
    print("=" * 92)

    all_preds, all_stds, timings_ms = run_lopo_suite(df, obs_gws)
    y_unc = df.loc[unc_mask, "path_loss_median"].values

    lopo_summary = {}
    print("\n[1] STRICT LOPO-CV RESULTS (UNSEEN SENSOR LOCATIONS, N_unc =", n_unc, ")")
    print(f"{'Model':<42} | {'RMSE':>6} | {'MAE':>6} | {'MedAE':>6} | {'Bias':>6} | {'<=5dB':>6} | {'CI90':>6} | {'ms/lnk':>7}")
    print("-" * 102)
    for m, p in all_preds.items():
        std_u = all_stds[m][unc_mask] if m in all_stds else None
        st = summarize_regression(y_unc, p[unc_mask], std_u)
        lopo_summary[m] = st
        ci_str = f"{st['cov90_pct']:5.1f}%" if "cov90_pct" in st else "   -- "
        print(f"{m:<42} | {st['RMSE']:6.2f} | {st['MAE']:6.2f} | {st['MedAE']:6.2f} | {st['Bias']:+6.2f} | {st['within_5db_pct']:5.1f}% | {ci_str} | {timings_ms[m]:7.3f}")

    # T5: Random 5-Fold vs LOGO-CV
    rand_metrics, logo_metrics = run_random_and_logo(df, obs_gws)
    print("\n[2] T5 PROTOCOL COMPARISON: RANDOM 5-FOLD (LEAKAGE) vs LOPO-CV vs LOGO-CV (RMSE dB)")
    print(f"{'Model':<28} | {'Random 5-Fold':>14} | {'LOPO-CV':>10} | {'LOGO-CV':>10}")
    print("-" * 72)
    map_lopo = {
        "Pure RF (14 3D + GW)": "T5: Pure RF (14 3D + GW)",
        "Pure GBR (14 3D + GW)": "T5: Pure GBR (14 3D + GW)",
        "Pure SVR (14 3D + GW)": "T5: Pure SVR (14 3D + GW)",
        "Pure MLP-ANN (14 3D + GW)": "T5: Pure MLP-ANN (14 3D + GW)",
        "Pure k-NN (14 3D + GW)": "T5: Pure k-NN (14 3D + GW)",
        "GeoLoRA (3-Stage)": "GeoLoRA (3-Stage: Tobit + Ridge + GP)",
    }
    for k, lkey in map_lopo.items():
        print(f"{k:<28} | {rand_metrics[k]['RMSE']:14.2f} | {lopo_summary[lkey]['RMSE']:10.2f} | {logo_metrics[k]['RMSE']:10.2f}")

    # T6: Distance-stratified breakdown
    dist_rows = distance_breakdown(
        df[unc_mask],
        all_preds["T6: Stage 1 + Stage 3 (Tobit + GP)"][unc_mask],
        all_preds["GeoLoRA (3-Stage: Tobit + Ridge + GP)"][unc_mask],
    )
    print("\n[3] T6 DISTANCE-STRATIFIED BREAKDOWN (2-Stage Tobit+GP vs Full 3-Stage GeoLoRA)")
    for r in dist_rows:
        print(f"  {r['band']:<10} (n={r['n']:2d}) | 2-Stage: RMSE={r['prod_RMSE']:5.2f} MAE={r['prod_MAE']:5.2f} | GeoLoRA: RMSE={r['full_RMSE']:5.2f} MAE={r['full_MAE']:5.2f} (Delta MAE={r['mae_gain']:+.2f} dB)")

    # T8: Operational Network Planning
    t8_res = evaluate_network_planning_t8(df, all_preds, all_stds)
    print("\n[4] T8 OPERATIONAL NETWORK PLANNING (LINK-LEVEL QUALIFICATION, N = 369)")
    for tk, res_dict in t8_res.items():
        print(f"  --- Threshold PL <= {tk} ---")
        for name, s in res_dict.items():
            print(f"    {name:<26} | FPR={s['FPR_pct']:5.1f}% | Prec={s['Precision_pct']:5.1f}% | Rec={s['Recall_pct']:5.1f}% | F1={s['F1_pct']:5.1f}% | AUC={s['ROC_AUC']:.3f}")

    # Save outputs
    pred_df = df[["dev_eui", "gateway_id", "dist_m", "is_censored", "path_loss_median"]].copy()
    for m, p in all_preds.items():
        pred_df[m] = np.round(p, 3)
    pred_df["GeoLoRA_std"] = np.round(all_stds["GeoLoRA (3-Stage: Tobit + Ridge + GP)"], 3)
    pred_df.to_csv(os.path.join(OUT_DIR, "lopo_predictions_all_models.csv"), index=False)

    summary_payload = {
        "dataset": {"positions": n_pos, "gateways": len(obs_gws), "uncensored": n_unc, "censored": n_cens, "total_links": len(df)},
        "lopo_summary": lopo_summary,
        "timings_ms_per_link": timings_ms,
        "t5_random_5fold": rand_metrics,
        "t5_logo_cv": logo_metrics,
        "t6_distance_breakdown": dist_rows,
        "t8_network_planning": t8_res,
    }
    with open(os.path.join(OUT_DIR, "sota_benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    out_tex = export_latex_tables(lopo_summary, timings_ms, rand_metrics, logo_metrics, t8_res)
    generate_figures(lopo_summary, rand_metrics, logo_metrics, dist_rows, t8_res)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 92)
    print(f"DONE in {elapsed:.1f}s! Outputs saved to: {OUT_DIR}")
    print(f"  - sota_benchmark_summary.json")
    print(f"  - lopo_predictions_all_models.csv")
    print(f"  - {os.path.basename(out_tex)}")
    print(f"  - figures/ (4 publication-grade 300 DPI PNGs)")
    print("=" * 92)


if __name__ == "__main__":
    main()
