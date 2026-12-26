#!/usr/bin/env python
"""
benchmarks/bonn_sota/run_bonn_benchmark.py
==========================================
Cells C & D of the 2x2 Matrix + Spatial Learning Curve (Evolving Networks):
Evaluates Bitterling et al. (IEEE LCN 2026) vs. GeoLoRA (3-Stage) on Bonn
using strict 5-fold Spatial-Block Cross-Validation (1 km x 1 km blocks).
"""

import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, shape
from shapely.strtree import STRtree
import ydf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BONN_CSV = os.path.join(
    REPO_ROOT, "benchmarks", "bonn_sota", "lora-bonn-ml-pathloss",
    "src", "data", "preparation", "lora_data_dbscan_reduced_x_y_pl.csv"
)
BONN_OSM = os.path.join(REPO_ROOT, "benchmarks", "bonn_sota", "data", "bonn_buildings_osm.geojson")
CACHE_PKL = os.path.join(REPO_ROOT, "benchmarks", "bonn_sota", "data", "bonn_cells_100m_features.pkl")
OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "results", "bonn_spatial_benchmark.json")

ORIGIN_LAT = 50.72
ORIGIN_LON = 7.10
R_EARTH = 6371000.0
WAVELENGTH_M = 3e8 / 868e6


def to_xy(lon: float, lat: float):
    x = math.radians(lon - ORIGIN_LON) * R_EARTH * math.cos(math.radians(ORIGIN_LAT))
    y = math.radians(lat - ORIGIN_LAT) * R_EARTH
    return x, y


def compute_metrics(y_true, y_pred):
    err = y_true - y_pred
    ae = np.abs(err)
    return {
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "MAE": round(float(np.mean(ae)), 2),
        "MedAE": round(float(np.median(ae)), 2),
        "within_5db_pct": round(float(np.mean(ae <= 5.0) * 100.0), 1),
    }


def prepare_bonn_cells_and_3d_features() -> pd.DataFrame:
    if os.path.exists(CACHE_PKL):
        print(f"Loading cached Bonn 100m cells + 3D features from {CACHE_PKL}...")
        return pd.read_pickle(CACHE_PKL)

    print("Loading raw Bonn dataset...")
    raw = pd.read_csv(BONN_CSV)
    dist_safe = np.maximum(raw["distance_to_gateway_2d"].astype(float).values, 1.0)
    fspl_868 = 20.0 * np.log10(dist_safe) + 20.0 * np.log10(868.0) - 27.55
    valid = raw["path_loss"].astype(float).values >= fspl_868
    dropped = int((~valid).sum())
    if dropped > 0:
        print(f"[Physical Filter] Dropped {dropped} unphysical Bonn rows with PL < FSPL.")
        raw = raw[valid].copy()

    # Assign 100m cell and 1km spatial block
    # At lat=50.72, 1 deg lat ~ 111.2 km, 1 deg lon ~ 70.4 km
    raw["cell_lat_idx"] = np.floor(raw["latitude_x"] * 1112.0).astype(int)
    raw["cell_lon_idx"] = np.floor(raw["longitude_x"] * 704.0).astype(int)
    raw["cell_id"] = raw["cell_lat_idx"].astype(str) + "_" + raw["cell_lon_idx"].astype(str)

    raw["blk_lat"] = np.floor(raw["latitude_x"] * 111.2).astype(int)
    raw["blk_lon"] = np.floor(raw["longitude_x"] * 70.4).astype(int)
    raw["block_1km"] = raw["blk_lat"].astype(str) + "_" + raw["blk_lon"].astype(str)

    raw["gw_id"] = (
        raw["latitude_y"].round(5).astype(str) + "_" + raw["longitude_y"].round(5).astype(str)
    )

    bitterling_rf_cols = [
        "Ground Elevation Tx with Antenna height",
        "Ground Elevation Rx with Antenna height",
        "Rx Antenna height to clear the first Fresnel zone",
        "Rx Antenna height to clear all obstructions detected",
        "Rx Antenna height to clear 60% of the first Fresnel zone",
        "FSPL",
        "Downtilt angle to Tx",
        "Downtilt angle to Rx",
        "Azimuth to Tx",
        "Azimuth to Rx",
        "Distance to Rx",
    ]

    agg_dict = {
        "latitude_x": "median",
        "longitude_x": "median",
        "latitude_y": "first",
        "longitude_y": "first",
        "antenna_height": "first",
        "path_loss": "median",
        "distance_to_gateway_2d": "median",
        "block_1km": "first",
    }
    for c in bitterling_rf_cols:
        agg_dict[c] = "median"

    cells = raw.groupby(["cell_id", "gw_id"], as_index=False).agg(agg_dict)
    print(f"Aggregated into {len(cells)} unique (100m-cell, gw) links across {cells['cell_id'].nunique()} cells and {cells['block_1km'].nunique()} 1km-blocks.")

    # Load Bonn OSM 3D buildings into STRtree
    print(f"Loading Bonn 3D buildings from {BONN_OSM}...")
    with open(BONN_OSM, "r", encoding="utf-8") as f:
        gj = json.load(f)

    polys_m = []
    heights_m = []
    for ft in gj["features"]:
        g = shape(ft["geometry"])
        if not g.is_valid or g.is_empty:
            continue
        if g.geom_type == "Polygon":
            ext = [to_xy(lon, lat) for lon, lat in g.exterior.coords]
            pm = Polygon(ext)
        elif g.geom_type == "MultiPolygon":
            pm = MultiPolygon([Polygon([to_xy(lon, lat) for lon, lat in p.exterior.coords]) for p in g.geoms])
        else:
            continue
        if pm.area > 1.0:
            polys_m.append(pm)
            heights_m.append(float(ft["properties"].get("height", 10.0)))

    tree = STRtree(polys_m)
    print(f"Indexed {len(polys_m)} Bonn building polygons. Running 3D ray-casting...")

    # Pre-compute BCR at 100m for unique cells and gateways
    bcr_cache = {}
    def get_bcr(lat, lon):
        key = (round(lat, 5), round(lon, 5))
        if key in bcr_cache:
            return bcr_cache[key]
        px, py = to_xy(lon, lat)
        buf = Point(px, py).buffer(100.0)
        area = 0.0
        for idx in tree.query(buf):
            p = polys_m[idx]
            if p.intersects(buf):
                area += p.intersection(buf).area
        val = area / (math.pi * 10000.0)
        bcr_cache[key] = val
        return val

    n = len(cells)
    bldg_pen_m = np.zeros(n)
    bldg_count = np.zeros(n)
    fresnel_area = np.zeros(n)
    fresnel_count = np.zeros(n)
    sensor_bcr = np.zeros(n)
    gw_bcr = np.zeros(n)

    t0 = time.perf_counter()
    for i, row in enumerate(cells.itertuples(index=False)):
        sx, sy = to_xy(row.longitude_x, row.latitude_x)
        gx, gy = to_xy(row.longitude_y, row.latitude_y)
        line = LineString([(sx, sy), (gx, gy)])
        d_m = max(math.hypot(gx - sx, gy - sy), 1.0)

        pen = 0.0
        cnt = 0
        f_area = 0.0
        f_cnt = 0
        max_r1 = 0.5 * math.sqrt(WAVELENGTH_M * d_m)
        corridor = line.buffer(max(max_r1, 5.0))

        for idx in tree.query(corridor):
            p = polys_m[idx]
            if p.intersects(line):
                inter = p.intersection(line)
                pen += inter.length
                cnt += 1
            if p.intersects(corridor):
                f_cnt += 1
                # Approximate Fresnel encroachment area using building height vs LOS
                f_area += min(heights_m[idx], max_r1) * 2.0

        bldg_pen_m[i] = pen
        bldg_count[i] = cnt
        fresnel_area[i] = f_area
        fresnel_count[i] = f_cnt
        sensor_bcr[i] = get_bcr(row.latitude_x, row.longitude_x)
        gw_bcr[i] = get_bcr(row.latitude_y, row.longitude_y)

    print(f"3D ray-casting on {n} Bonn links finished in {time.perf_counter()-t0:.1f}s.")

    cells["dist_m"] = np.maximum(cells["distance_to_gateway_2d"].astype(float), 1.0)
    cells["log10_d"] = np.log10(cells["dist_m"])
    cells["near_hinge_500"] = np.maximum(0.0, np.log10(500.0) - cells["log10_d"])
    cells["far_hinge_3000"] = np.maximum(0.0, cells["log10_d"] - np.log10(3000.0))
    cells["delta_alt_asl"] = (
        cells["Ground Elevation Rx with Antenna height"] - cells["Ground Elevation Tx with Antenna height"]
    )
    cells["elevation_angle_asl_deg"] = np.degrees(np.arctan2(cells["delta_alt_asl"], cells["dist_m"]))
    cells["gw_height_agl"] = cells["antenna_height"].astype(float)
    cells["bldg_penetration_m"] = bldg_pen_m
    cells["log1p_penetration"] = np.log1p(bldg_pen_m)
    cells["bldg_penetration_ratio"] = bldg_pen_m / cells["dist_m"]
    cells["bldg_penetration_pct"] = cells["bldg_penetration_ratio"] * 100.0
    cells["log1p_bldg_count"] = np.log1p(bldg_count)
    cells["sensor_bcr_100"] = sensor_bcr
    cells["gw_bcr_100"] = gw_bcr
    cells["log1p_fresnel_area"] = np.log1p(fresnel_area)
    cells["fresnel_bldg_count"] = fresnel_count

    cells.to_pickle(CACHE_PKL)
    print(f"Cached Bonn 100m cells + 3D features to {CACHE_PKL}")
    return cells


def fit_ols_per_gw(G, cov, y, reg_gw=0.02):
    X = np.hstack([G, cov])
    n_gw = G.shape[1]
    P = np.zeros((X.shape[1], X.shape[1]))
    # Center-shrink gateway intercepts around mean
    for i in range(n_gw):
        P[i, i] = reg_gw
    beta = np.linalg.solve(X.T @ X + P + 1e-6 * np.eye(X.shape[1]), X.T @ y)
    return beta[:n_gw], beta[n_gw:]


def fit_predict_kriging_per_gw(tr_df, res_tr, te_df, lengthscale=1500.0, max_train_per_gw=600):
    """Per-gateway isotropic exponential Kriging GP (fast Cholesky, subsampled if >600 pts/GW)."""
    n_te = len(te_df)
    pred_mu = np.zeros(n_te)
    pred_std = np.full(n_te, 5.0)
    rng = np.random.default_rng(42)

    global_var = max(float(np.var(res_tr)), 1.0)
    sigma_gp2 = 0.65 * global_var
    sigma_nug2 = 0.35 * global_var

    for gw, te_idx in te_df.groupby("gw_id").groups.items():
        te_i = np.array(list(te_idx))
        tr_sub = tr_df[tr_df["gw_id"] == gw]
        if len(tr_sub) < 5:
            pred_std[te_i] = math.sqrt(global_var)
            continue

        if len(tr_sub) > max_train_per_gw:
            sel = rng.choice(len(tr_sub), size=max_train_per_gw, replace=False)
            tr_sub = tr_sub.iloc[sel]

        tr_xy = np.array([to_xy(lon, lat) for lon, lat in zip(tr_sub["longitude_x"], tr_sub["latitude_x"])])
        te_xy = np.array([to_xy(lon, lat) for lon, lat in zip(te_df.loc[te_i, "longitude_x"], te_df.loc[te_i, "latitude_x"])])
        y_gw = res_tr[tr_sub.index.values] if hasattr(res_tr, "index") else res_tr[tr_sub["_pos"].values]

        d_tt = np.linalg.norm(tr_xy[:, None, :] - tr_xy[None, :, :], axis=2)
        K = sigma_gp2 * np.exp(-d_tt / lengthscale) + sigma_nug2 * np.eye(len(tr_xy))
        c, low = cho_factor(K + 1e-6 * np.eye(len(K)))
        alpha = cho_solve((c, low), y_gw)

        d_et = np.linalg.norm(te_xy[:, None, :] - tr_xy[None, :, :], axis=2)
        K_star = sigma_gp2 * np.exp(-d_et / lengthscale)
        pred_mu[te_i] = K_star @ alpha

        v = cho_solve((c, low), K_star.T)
        var = np.maximum(sigma_gp2 + sigma_nug2 - np.sum(K_star.T * v, axis=0), 0.25)
        pred_std[te_i] = np.sqrt(var)

    return pred_mu, pred_std


def evaluate_models_on_split(tr_df, te_df, gws):
    y_tr = tr_df["path_loss"].values
    y_te = te_df["path_loss"].values
    gw_map = {g: i for i, g in enumerate(gws)}

    G_tr = np.zeros((len(tr_df), len(gws)))
    for i, g in enumerate(tr_df["gw_id"].values):
        G_tr[i, gw_map[g]] = 1.0
    G_te = np.zeros((len(te_df), len(gws)))
    for i, g in enumerate(te_df["gw_id"].values):
        if g in gw_map:
            G_te[i, gw_map[g]] = 1.0

    preds = {}

    # 1. LDPL Global (OLS)
    X_g_tr = np.column_stack([np.ones(len(tr_df)), tr_df["log10_d"].values])
    b_g = np.linalg.lstsq(X_g_tr, y_tr, rcond=None)[0]
    preds["LDPL Global (OLS)"] = b_g[0] + b_g[1] * te_df["log10_d"].values

    # 2. LDPL Per-GW (OLS)
    a_l, b_l = fit_ols_per_gw(G_tr, tr_df[["log10_d"]].values, y_tr, reg_gw=0.02)
    preds["LDPL Per-GW (OLS)"] = G_te @ a_l + te_df["log10_d"].values * b_l[0]

    # 3. Bitterling k-NN (coords)
    knn_cols = ["latitude_x", "longitude_x", "latitude_y", "longitude_y"]
    for k in [7, 31]:
        knn = KNeighborsRegressor(n_neighbors=min(k, len(tr_df)), weights="distance", algorithm="kd_tree")
        knn.fit(tr_df[knn_cols].values, y_tr)
        preds[f"Bitterling k-NN (k={k})"] = knn.predict(te_df[knn_cols].values)

    # 4. Bitterling YDF-RF (11 features)
    rf_cols = [
        "Ground Elevation Tx with Antenna height",
        "Ground Elevation Rx with Antenna height",
        "Rx Antenna height to clear the first Fresnel zone",
        "Rx Antenna height to clear all obstructions detected",
        "Rx Antenna height to clear 60% of the first Fresnel zone",
        "FSPL",
        "Downtilt angle to Tx",
        "Downtilt angle to Rx",
        "Azimuth to Tx",
        "Azimuth to Rx",
        "Distance to Rx",
    ]
    ydf.verbose(-1)
    templates = ydf.RandomForestLearner.hyperparameter_templates()
    params = {"label": "path_loss", "features": rf_cols, "task": ydf.Task.REGRESSION, "random_seed": 42}
    rf = ydf.RandomForestLearner(**{**templates["better_defaultv1"], **params}).train(tr_df[rf_cols + ["path_loss"]])
    preds["Bitterling YDF-RF (11 feat)"] = rf.predict(te_df[rf_cols])

    # 5. GeoLoRA Stage 1 (Physical Baseline: Per-GW + log10_d + elev + bldg_pct)
    s1_cols = ["log10_d", "elevation_angle_asl_deg", "bldg_penetration_pct"]
    a1, b1 = fit_ols_per_gw(G_tr, tr_df[s1_cols].values, y_tr, reg_gw=0.02)
    mu1_tr = G_tr @ a1 + tr_df[s1_cols].values @ b1
    mu1_te = G_te @ a1 + te_df[s1_cols].values @ b1
    preds["GeoLoRA Stage 1 (Physical)"] = mu1_te

    # 6. GeoLoRA Stage 1 + Stage 2 (Residual Ridge on 13 city-agnostic 3D features)
    geo_cols = [
        "log10_d", "near_hinge_500", "far_hinge_3000", "delta_alt_asl",
        "elevation_angle_asl_deg", "gw_height_agl", "log1p_penetration",
        "bldg_penetration_ratio", "log1p_bldg_count", "sensor_bcr_100",
        "gw_bcr_100", "log1p_fresnel_area", "fresnel_bldg_count",
    ]
    scaler = StandardScaler()
    X_s2_tr = scaler.fit_transform(tr_df[geo_cols].values)
    X_s2_te = scaler.transform(te_df[geo_cols].values)
    ridge = Ridge(alpha=50.0)
    res1_tr = y_tr - mu1_tr
    ridge.fit(X_s2_tr, res1_tr)
    mu2_tr = mu1_tr + ridge.predict(X_s2_tr)
    mu2_te = mu1_te + ridge.predict(X_s2_te)
    preds["GeoLoRA Stage 1+2 (+ Ridge)"] = mu2_te

    # 7. GeoLoRA Stage 1 + Stage 3 (Physical + Spatial Kriging)
    tr_tmp = tr_df.reset_index(drop=True).copy()
    tr_tmp["_pos"] = np.arange(len(tr_tmp))
    te_tmp = te_df.reset_index(drop=True).copy()
    gp1_mu, _ = fit_predict_kriging_per_gw(tr_tmp, res1_tr, te_tmp)
    preds["GeoLoRA Stage 1+3 (+ GP)"] = mu1_te + gp1_mu

    # 8. GeoLoRA Full 3-Stage (Stage 1 + Ridge + Spatial Kriging)
    res2_tr = y_tr - mu2_tr
    gp2_mu, gp2_std = fit_predict_kriging_per_gw(tr_tmp, res2_tr, te_tmp)
    preds["GeoLoRA Full 3-Stage"] = mu2_te + gp2_mu

    cov90 = np.mean(np.abs(y_te - preds["GeoLoRA Full 3-Stage"]) <= 1.64485 * gp2_std) * 100.0
    return preds, cov90


def main():
    cells = prepare_bonn_cells_and_3d_features()
    gws = sorted(cells["gw_id"].unique())
    gkf = GroupKFold(n_splits=5)

    # Full 5-fold Spatial-Block CV
    all_oof = {}
    cov90_folds = []
    y_true = cells["path_loss"].values

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(cells, y_true, groups=cells["block_1km"].values)):
        tr_df = cells.iloc[tr_idx]
        te_df = cells.iloc[te_idx]
        preds, cov90 = evaluate_models_on_split(tr_df, te_df, gws)
        cov90_folds.append(cov90)
        for m, p in preds.items():
            if m not in all_oof:
                all_oof[m] = np.zeros(len(cells))
            all_oof[m][te_idx] = p
        print(f"Fold {fold+1}/5 complete (test links={len(te_idx)}, GeoLoRA CI90={cov90:.1f}%)")

    summary = {"full_spatial_block_cv": {}, "learning_curve": {}}
    print(f"\n{'Model (Bonn 5-Fold 1km Spatial-Block CV)':<34} | {'RMSE':>6} | {'MAE':>6} | {'MedAE':>6} | {'<=5dB':>6}")
    print("-" * 70)
    for m, y_pred in all_oof.items():
        st = compute_metrics(y_true, y_pred)
        if m == "GeoLoRA Full 3-Stage":
            st["CI90_cov_pct"] = round(float(np.mean(cov90_folds)), 1)
        summary["full_spatial_block_cv"][m] = st
        print(f"{m:<34} | {st['RMSE']:6.2f} | {st['MAE']:6.2f} | {st['MedAE']:6.2f} | {st['within_5db_pct']:5.1f}%")

    # Spatial Learning Curve (Evolving Networks: subsample training 100m cells per fold)
    n_grid = [25, 50, 100, 250, 500, 1000, 2500]
    rng = np.random.default_rng(42)
    lc_models = ["LDPL Per-GW (OLS)", "Bitterling k-NN (k=31)", "Bitterling YDF-RF (11 feat)", "GeoLoRA Full 3-Stage"]
    print("\n=== Spatial Learning Curve (Subsampling N training 100m-cells per fold) ===")
    for n_cells in n_grid:
        oof_lc = {m: np.zeros(len(cells)) for m in lc_models}
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(cells, y_true, groups=cells["block_1km"].values)):
            tr_full = cells.iloc[tr_idx]
            te_df = cells.iloc[te_idx]
            uniq_cells = tr_full["cell_id"].unique()
            sel_cells = rng.choice(uniq_cells, size=min(n_cells, len(uniq_cells)), replace=False)
            tr_sub = tr_full[tr_full["cell_id"].isin(sel_cells)]
            preds, _ = evaluate_models_on_split(tr_sub, te_df, gws)
            for m in lc_models:
                oof_lc[m][te_idx] = preds[m]
        row_str = f"N_cells={n_cells:<5}"
        summary["learning_curve"][str(n_cells)] = {}
        for m in lc_models:
            st = compute_metrics(y_true, oof_lc[m])
            summary["learning_curve"][str(n_cells)][m] = st
            row_str += f" | {m.split()[0]}={st['RMSE']:.2f}"
        print(row_str)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Bonn benchmark + learning curve to {OUT_JSON}")


if __name__ == "__main__":
    main()
