#!/usr/bin/env python
"""
benchmarks/brno_sota/run_brno_benchmark.py
==========================================
Full unseen-location benchmark on Brno (291 discrete outdoor positions,
BUTResearch/MDPI_Data_Urban_LPWA_Measurement) using 5-fold GroupKFold by position:
  - LDPL Global & Per-GW (OLS)
  - Bitterling k-NN (k=7, 31) & YDF-RF (11 features)
  - DeepLoRa Bi-LSTM (re-implementation, K=20 sequential strip segments)
  - GeoLoRA Ablation: Stage 1 -> Stage 1+2 -> Stage 1+3 -> Full 3-Stage (+ CI90)
  - Spatial Learning Curve (N_pos = 25, 50, 100, 150, Full)
"""

import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, shape
from shapely.strtree import STRtree
import ydf

BASE_DIR = os.path.dirname(__file__)
ARTIFACT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, BASE_DIR)

from run_deeplora_baseline import train_predict_bilstm, K_STEPS, STRIP_HALF_WIDTH_M

_BRNO_JSON_NAME = "exportMessages_2019 LoRaWAN_CRA_1527_with_device_position.json"
_CANDIDATES = [
    os.path.join(ARTIFACT_ROOT, "MDPI_Data_Urban_LPWA_Measurement", _BRNO_JSON_NAME),
    os.path.join(ARTIFACT_ROOT, "MDPI_Data_Urban_LPWA_Measurement", "data", _BRNO_JSON_NAME),
    os.path.join(BASE_DIR, _BRNO_JSON_NAME),
]
JSON_PATH = next((p for p in _CANDIDATES if os.path.exists(p)), _CANDIDATES[0])
ELEV_PATH = os.path.join(BASE_DIR, "brno_elevations.json")
OSM_PATH = os.path.join(BASE_DIR, "brno_buildings_osm.geojson")
CACHE_PKL = os.path.join(BASE_DIR, "brno_links_features.pkl")
CACHE_SEQ = os.path.join(BASE_DIR, "brno_deeplora_seqs.npy")
OUT_JSON = os.path.join(ARTIFACT_ROOT, "results", "brno_benchmark.json")

ORIGIN_LAT = 49.195
ORIGIN_LON = 16.608
R_EARTH = 6371000.0
WAVELENGTH_M = 3e8 / 868e6
TX_POWER_DBM = 14.0  # Nominal EU868 TX power


def to_xy(lon: float, lat: float):
    x = math.radians(lon - ORIGIN_LON) * R_EARTH * math.cos(math.radians(ORIGIN_LAT))
    y = math.radians(lat - ORIGIN_LAT) * R_EARTH
    return x, y


def bearing_deg(lat1, lon1, lat2, lon2):
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * R_EARTH * math.asin(math.sqrt(a))


def compute_metrics(y_true, y_pred):
    err = y_true - y_pred
    ae = np.abs(err)
    return {
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "MAE": round(float(np.mean(ae)), 2),
        "MedAE": round(float(np.median(ae)), 2),
        "within_5db_pct": round(float(np.mean(ae <= 5.0) * 100.0), 1),
    }


def prepare_brno_dataset():
    if os.path.exists(CACHE_PKL) and os.path.exists(CACHE_SEQ):
        print(f"Loading cached Brno features & sequences...")
        return pd.read_pickle(CACHE_PKL), np.load(CACHE_SEQ)

    with open(ELEV_PATH, "r", encoding="utf-8") as f:
        elevs = json.load(f)

    recs = []
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            dlat = float(r["device_Lat"])
            dlon = float(r["device_Lon"])
            pos_id = f"{dlat:.6f},{dlon:.6f}"
            for g in r.get("gws", []):
                glat = float(g["lat"])
                glon = float(g["lon"])
                gid = g["gweui"]
                rssi = float(g["rssi"])
                dist_m = max(haversine_m(dlat, dlon, glat, glon), 1.0)
                pl = TX_POWER_DBM - rssi
                fspl = 20.0 * math.log10(dist_m) + 20.0 * math.log10(868.0) - 27.55
                if pl < fspl:
                    continue
                recs.append({
                    "pos_id": pos_id,
                    "gw_id": gid,
                    "dlat": dlat,
                    "dlon": dlon,
                    "glat": glat,
                    "glon": glon,
                    "dist_m": dist_m,
                    "path_loss": pl,
                    "fspl": fspl,
                })

    raw_df = pd.DataFrame(recs)
    # Aggregate by (pos_id, gw_id)
    links = raw_df.groupby(["pos_id", "gw_id"], as_index=False).agg({
        "dlat": "first",
        "dlon": "first",
        "glat": "first",
        "glon": "first",
        "dist_m": "median",
        "path_loss": "median",
        "fspl": "median",
    })

    # Keep gateways with >= 10 observed positions for stable per-GW / Kriging calibration
    gw_counts = links["gw_id"].value_counts()
    keep_gws = gw_counts[gw_counts >= 10].index
    links = links[links["gw_id"].isin(keep_gws)].copy().reset_index(drop=True)
    print(f"Brno dataset: {len(links)} links across {links['pos_id'].nunique()} positions and {links['gw_id'].nunique()} gateways.")

    # Load OSM 3D buildings
    print(f"Loading Brno OSM 3D buildings from {OSM_PATH}...")
    with open(OSM_PATH, "r", encoding="utf-8") as f:
        gj = json.load(f)

    polys, heights = [], []
    for ft in gj["features"]:
        g = shape(ft["geometry"])
        if not g.is_valid or g.is_empty:
            continue
        if g.geom_type == "Polygon":
            pm = Polygon([to_xy(lon, lat) for lon, lat in g.exterior.coords])
        elif g.geom_type == "MultiPolygon":
            pm = MultiPolygon([Polygon([to_xy(lon, lat) for lon, lat in p.exterior.coords]) for p in g.geoms])
        else:
            continue
        if pm.area > 1.0:
            polys.append(pm)
            heights.append(float(ft["properties"].get("height", 10.0)))

    tree = STRtree(polys)
    print(f"Indexed {len(polys)} Brno building polygons.")

    # Estimate GW AGL from underlying/nearby OSM building (+2m pole, fallback 15m)
    gw_heights_agl = {}
    for gid, grp in links.groupby("gw_id"):
        gx, gy = to_xy(float(grp["glon"].iloc[0]), float(grp["glat"].iloc[0]))
        pt = Point(gx, gy).buffer(20.0)
        best_h = 0.0
        for idx in tree.query(pt):
            if polys[idx].intersects(pt) and heights[idx] > best_h:
                best_h = heights[idx]
        gw_heights_agl[gid] = (best_h + 2.0) if best_h > 0 else 15.0

    # Elevations ASL
    links["dev_ground_asl"] = [elevs.get(f"{la:.6f},{lo:.6f}", 230.0) for la, lo in zip(links["dlat"], links["dlon"])]
    links["gw_ground_asl"] = [elevs.get(f"{la:.6f},{lo:.6f}", 250.0) for la, lo in zip(links["glat"], links["glon"])]
    links["gw_height_agl"] = [gw_heights_agl[g] for g in links["gw_id"]]
    links["dev_total_asl"] = links["dev_ground_asl"] + 1.5
    links["gw_total_asl"] = links["gw_ground_asl"] + links["gw_height_agl"]
    links["delta_alt_asl"] = links["gw_total_asl"] - links["dev_total_asl"]

    # BCR cache
    bcr_cache = {}
    def get_bcr(lat, lon):
        key = (round(lat, 6), round(lon, 6))
        if key in bcr_cache:
            return bcr_cache[key]
        px, py = to_xy(lon, lat)
        buf = Point(px, py).buffer(100.0)
        area = sum(polys[idx].intersection(buf).area for idx in tree.query(buf) if polys[idx].intersects(buf))
        val = area / (math.pi * 10000.0)
        bcr_cache[key] = val
        return val

    n = len(links)
    bldg_pen_m = np.zeros(n)
    bldg_count = np.zeros(n)
    fresnel_area = np.zeros(n)
    fresnel_count = np.zeros(n)
    max_excess = np.zeros(n)
    r1_max_arr = np.zeros(n)
    sensor_bcr = np.zeros(n)
    gw_bcr = np.zeros(n)
    seqs = np.zeros((n, K_STEPS, 4), dtype=np.float32)

    print("Running 3D ray-casting + DeepLoRa strip extraction on Brno links...")
    t0 = time.perf_counter()
    for i, row in enumerate(links.itertuples(index=False)):
        sx, sy = to_xy(row.dlon, row.dlat)
        gx, gy = to_xy(row.glon, row.glat)
        line = LineString([(sx, sy), (gx, gy)])
        d_m = max(math.hypot(gx - sx, gy - sy), 1.0)
        max_r1 = 0.5 * math.sqrt(WAVELENGTH_M * d_m)
        r1_max_arr[i] = max_r1
        corridor = line.buffer(max(max_r1, 5.0))

        pen, cnt, f_area, f_cnt, m_exc = 0.0, 0, 0.0, 0, 0.0
        s_asl = row.dev_total_asl
        g_asl = row.gw_total_asl
        for idx in tree.query(corridor):
            p = polys[idx]
            if p.intersects(line):
                inter = p.intersection(line)
                pen += inter.length
                cnt += 1
                # Approximate LOS height at midpoint of link
                los_h = 0.5 * (row.dev_ground_asl + 1.5 + row.gw_ground_asl + row.gw_height_agl)
                b_top = row.dev_ground_asl + heights[idx]
                if b_top - los_h > m_exc:
                    m_exc = b_top - los_h
            if p.intersects(corridor):
                f_cnt += 1
                f_area += min(heights[idx], max_r1) * 2.0

        bldg_pen_m[i] = pen
        bldg_count[i] = cnt
        fresnel_area[i] = f_area
        fresnel_count[i] = f_cnt
        max_excess[i] = m_exc
        sensor_bcr[i] = get_bcr(row.dlat, row.dlon)
        gw_bcr[i] = get_bcr(row.glat, row.glon)

        # DeepLoRa K=20 strip features
        seg_len = d_m / K_STEPS
        for k in range(K_STEPS):
            t_a, t_b = k / K_STEPS, (k + 1) / K_STEPS
            seg = LineString([
                (sx + t_a * (gx - sx), sy + t_a * (gy - sy)),
                (sx + t_b * (gx - sx), sy + t_b * (gy - sy)),
            ]).buffer(STRIP_HALF_WIDTH_M, cap_style=2)
            s_area = max(seg.area, 1.0)
            b_area, mh, bc = 0.0, 0.0, 0
            for idx in tree.query(seg):
                p = polys[idx]
                if p.intersects(seg):
                    b_area += p.intersection(seg).area
                    bc += 1
                    if heights[idx] > mh:
                        mh = heights[idx]
            seqs[i, k, 0] = min(b_area / s_area, 1.0)
            seqs[i, k, 1] = mh / 50.0
            seqs[i, k, 2] = min(bc / 10.0, 2.0)
            seqs[i, k, 3] = math.log1p(seg_len) / 6.0

    print(f"Finished 3D ray-casting + sequences in {time.perf_counter()-t0:.1f}s.")

    links["log10_d"] = np.log10(links["dist_m"])
    links["near_hinge_500"] = np.maximum(0.0, np.log10(500.0) - links["log10_d"])
    links["far_hinge_3000"] = np.maximum(0.0, links["log10_d"] - np.log10(3000.0))
    links["elevation_angle_asl_deg"] = np.degrees(np.arctan2(links["delta_alt_asl"], links["dist_m"]))
    links["bldg_penetration_m"] = bldg_pen_m
    links["log1p_penetration"] = np.log1p(bldg_pen_m)
    links["bldg_penetration_ratio"] = bldg_pen_m / links["dist_m"]
    links["bldg_penetration_pct"] = links["bldg_penetration_ratio"] * 100.0
    links["log1p_bldg_count"] = np.log1p(bldg_count)
    links["sensor_bcr_100"] = sensor_bcr
    links["gw_bcr_100"] = gw_bcr
    links["log1p_fresnel_area"] = np.log1p(fresnel_area)
    links["fresnel_bldg_count"] = fresnel_count

    # Bitterling 11 features
    gw_h = links["gw_height_agl"].values
    links["Ground Elevation Tx with Antenna height"] = links["dev_total_asl"]
    links["Ground Elevation Rx with Antenna height"] = links["gw_total_asl"]
    links["Rx Antenna height to clear all obstructions detected"] = np.maximum(gw_h, gw_h + max_excess)
    links["Rx Antenna height to clear the first Fresnel zone"] = np.maximum(gw_h, gw_h + max_excess + r1_max_arr)
    links["Rx Antenna height to clear 60% of the first Fresnel zone"] = np.maximum(gw_h, gw_h + max_excess + 0.6 * r1_max_arr)
    links["FSPL"] = links["fspl"]
    links["Downtilt angle to Rx"] = links["elevation_angle_asl_deg"]
    links["Downtilt angle to Tx"] = -links["elevation_angle_asl_deg"]
    links["Azimuth to Tx"] = bearing_deg(links["glat"].values, links["glon"].values, links["dlat"].values, links["dlon"].values)
    links["Azimuth to Rx"] = bearing_deg(links["dlat"].values, links["dlon"].values, links["glat"].values, links["glon"].values)
    links["Distance to Rx"] = links["dist_m"]

    links.to_pickle(CACHE_PKL)
    np.save(CACHE_SEQ, seqs)
    return links, seqs


def fit_ols_per_gw(G, cov, y, reg_gw=0.02):
    X = np.hstack([G, cov])
    n_gw = G.shape[1]
    P = np.zeros((X.shape[1], X.shape[1]))
    for i in range(n_gw):
        P[i, i] = reg_gw
    beta = np.linalg.solve(X.T @ X + P + 1e-6 * np.eye(X.shape[1]), X.T @ y)
    return beta[:n_gw], beta[n_gw:]


def fit_predict_kriging_per_gw(tr_df, res_tr, te_df, lengthscale=1500.0):
    n_te = len(te_df)
    pred_mu = np.zeros(n_te)
    pred_std = np.full(n_te, 5.0)
    global_var = max(float(np.var(res_tr)), 1.0)
    sigma_gp2 = 0.65 * global_var
    sigma_nug2 = 0.35 * global_var

    for gw, te_idx in te_df.groupby("gw_id").groups.items():
        te_i = np.array(list(te_idx))
        tr_sub = tr_df[tr_df["gw_id"] == gw]
        if len(tr_sub) < 5:
            pred_std[te_i] = math.sqrt(global_var)
            continue

        tr_xy = np.array([to_xy(lon, lat) for lon, lat in zip(tr_sub["dlon"], tr_sub["dlat"])])
        te_xy = np.array([to_xy(lon, lat) for lon, lat in zip(te_df.loc[te_i, "dlon"], te_df.loc[te_i, "dlat"])])
        y_gw = res_tr[tr_sub["_pos"].values]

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


def eval_split(tr_df, te_df, seq_tr, seq_te, gws, run_bilstm=True):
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

    # 1. LDPL Global & Per-GW
    Xg = np.column_stack([np.ones(len(tr_df)), tr_df["log10_d"].values])
    bg = np.linalg.lstsq(Xg, y_tr, rcond=None)[0]
    preds["LDPL Global (OLS)"] = bg[0] + bg[1] * te_df["log10_d"].values

    al, bl = fit_ols_per_gw(G_tr, tr_df[["log10_d"]].values, y_tr, reg_gw=0.02)
    preds["LDPL Per-GW (OLS)"] = G_te @ al + te_df["log10_d"].values * bl[0]

    # 2. Bitterling k-NN & YDF-RF
    knn_cols = ["dlat", "dlon", "glat", "glon"]
    for k in [7, 31]:
        knn = KNeighborsRegressor(n_neighbors=min(k, len(tr_df)), weights="distance", algorithm="kd_tree")
        knn.fit(tr_df[knn_cols].values, y_tr)
        preds[f"Bitterling k-NN (k={k})"] = knn.predict(te_df[knn_cols].values)

    rf_cols = [
        "Ground Elevation Tx with Antenna height",
        "Ground Elevation Rx with Antenna height",
        "Rx Antenna height to clear the first Fresnel zone",
        "Rx Antenna height to clear all obstructions detected",
        "Rx Antenna height to clear 60% of the first Fresnel zone",
        "FSPL", "Downtilt angle to Tx", "Downtilt angle to Rx",
        "Azimuth to Tx", "Azimuth to Rx", "Distance to Rx",
    ]
    ydf.verbose(-1)
    templates = ydf.RandomForestLearner.hyperparameter_templates()
    params = {"label": "path_loss", "features": rf_cols, "task": ydf.Task.REGRESSION, "random_seed": 42}
    rf = ydf.RandomForestLearner(**{**templates["better_defaultv1"], **params}).train(tr_df[rf_cols + ["path_loss"]])
    preds["Bitterling YDF-RF (11 feat)"] = rf.predict(te_df[rf_cols])

    # 3. DeepLoRa Bi-LSTM
    if run_bilstm:
        meta_cols = ["log10_d", "delta_alt_asl", "gw_height_agl"]
        preds["DeepLoRa Bi-LSTM (re-impl)"] = train_predict_bilstm(
            seq_tr, tr_df[meta_cols].values, y_tr,
            seq_te, te_df[meta_cols].values, epochs=60, batch_size=64
        )

    # 4. GeoLoRA Ablation
    s1_cols = ["log10_d", "elevation_angle_asl_deg", "bldg_penetration_pct"]
    a1, b1 = fit_ols_per_gw(G_tr, tr_df[s1_cols].values, y_tr, reg_gw=0.02)
    mu1_tr = G_tr @ a1 + tr_df[s1_cols].values @ b1
    mu1_te = G_te @ a1 + te_df[s1_cols].values @ b1
    preds["GeoLoRA Stage 1 (Physical)"] = mu1_te

    geo_cols = [
        "log10_d", "near_hinge_500", "far_hinge_3000", "delta_alt_asl",
        "elevation_angle_asl_deg", "gw_height_agl", "log1p_penetration",
        "bldg_penetration_ratio", "log1p_bldg_count", "sensor_bcr_100",
        "gw_bcr_100", "log1p_fresnel_area", "fresnel_bldg_count",
    ]
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(tr_df[geo_cols].values)
    Xs_te = scaler.transform(te_df[geo_cols].values)
    ridge = Ridge(alpha=50.0)
    res1_tr = y_tr - mu1_tr
    ridge.fit(Xs_tr, res1_tr)
    mu2_tr = mu1_tr + ridge.predict(Xs_tr)
    mu2_te = mu1_te + ridge.predict(Xs_te)
    preds["GeoLoRA Stage 1+2 (+ Ridge)"] = mu2_te

    tr_tmp = tr_df.reset_index(drop=True).copy()
    tr_tmp["_pos"] = np.arange(len(tr_tmp))
    te_tmp = te_df.reset_index(drop=True).copy()
    gp1_mu, _ = fit_predict_kriging_per_gw(tr_tmp, res1_tr, te_tmp)
    preds["GeoLoRA Stage 1+3 (+ GP)"] = mu1_te + gp1_mu

    res2_tr = y_tr - mu2_tr
    gp2_mu, gp2_std = fit_predict_kriging_per_gw(tr_tmp, res2_tr, te_tmp)
    preds["GeoLoRA Full 3-Stage"] = mu2_te + gp2_mu
    cov90 = np.mean(np.abs(y_te - preds["GeoLoRA Full 3-Stage"]) <= 1.64485 * gp2_std) * 100.0
    return preds, cov90


def main():
    links, seqs = prepare_brno_dataset()
    gws = sorted(links["gw_id"].unique())
    gkf = GroupKFold(n_splits=5)
    y_true = links["path_loss"].values

    all_oof = {}
    cov90_folds = []
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(links, y_true, groups=links["pos_id"].values)):
        preds, cov90 = eval_split(
            links.iloc[tr_idx], links.iloc[te_idx], seqs[tr_idx], seqs[te_idx], gws, run_bilstm=True
        )
        cov90_folds.append(cov90)
        for m, p in preds.items():
            if m not in all_oof:
                all_oof[m] = np.zeros(len(links))
            all_oof[m][te_idx] = p
        print(f"Brno Fold {fold+1}/5 done (test links={len(te_idx)}, GeoLoRA CI90={cov90:.1f}%)")

    summary = {"full_position_cv": {}, "learning_curve": {}}
    print(f"\n{'Model (Brno 5-Fold Unseen-Position CV)':<34} | {'RMSE':>6} | {'MAE':>6} | {'MedAE':>6} | {'<=5dB':>6}")
    print("-" * 70)
    for m, yp in all_oof.items():
        st = compute_metrics(y_true, yp)
        if m == "GeoLoRA Full 3-Stage":
            st["CI90_cov_pct"] = round(float(np.mean(cov90_folds)), 1)
        summary["full_position_cv"][m] = st
        print(f"{m:<34} | {st['RMSE']:6.2f} | {st['MAE']:6.2f} | {st['MedAE']:6.2f} | {st['within_5db_pct']:5.1f}%")

    # Learning Curve on Brno
    rng = np.random.default_rng(42)
    lc_models = ["LDPL Per-GW (OLS)", "Bitterling k-NN (k=31)", "Bitterling YDF-RF (11 feat)", "DeepLoRa Bi-LSTM (re-impl)", "GeoLoRA Full 3-Stage"]
    print("\n=== Brno Spatial Learning Curve ===")
    for n_pos in [25, 50, 100, 150]:
        oof_lc = {m: np.zeros(len(links)) for m in lc_models}
        for tr_idx, te_idx in gkf.split(links, y_true, groups=links["pos_id"].values):
            tr_df = links.iloc[tr_idx]
            uniq_p = tr_df["pos_id"].unique()
            sel_p = rng.choice(uniq_p, size=min(n_pos, len(uniq_p)), replace=False)
            mask = tr_df["pos_id"].isin(sel_p).values
            tr_sub = tr_idx[mask]
            preds, _ = eval_split(
                links.iloc[tr_sub], links.iloc[te_idx], seqs[tr_sub], seqs[te_idx], gws, run_bilstm=True
            )
            for m in lc_models:
                oof_lc[m][te_idx] = preds[m]
        summary["learning_curve"][str(n_pos)] = {}
        row_s = f"N_pos={n_pos:<4}"
        for m in lc_models:
            st = compute_metrics(y_true, oof_lc[m])
            summary["learning_curve"][str(n_pos)][m] = st
            row_s += f" | {m.split()[0]}={st['RMSE']:.2f}"
        print(row_s)

    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Brno results to {OUT_JSON}")


if __name__ == "__main__":
    main()
