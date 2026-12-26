#!/usr/bin/env python
"""
benchmarks/run_deeplora_baseline.py
===================================
Faithful Bi-LSTM re-implementation of DeepLoRa (Liu et al., IEEE INFOCOM 2021)
evaluated on both:
  1. Bologna (178 valid links, 26 positions, LOPO-CV)
  2. Bonn (17,570 100m-cell links, 5-fold 1km Spatial-Block CV + Learning Curve)

Note: DeepLoRa did not release official source code; this baseline extracts
ordered 2D strip segments (K=20) along each link from 3D building footprints
and trains a 2-layer Bi-LSTM + global link metadata head.
"""

import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from shapely.geometry import LineString, Polygon, MultiPolygon, shape
from shapely.strtree import STRtree

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from benchmarks.run_sota_comparison import load_canonical_dataset

K_STEPS = 20
STRIP_HALF_WIDTH_M = 25.0  # 50m corridor strip along link


def compute_metrics(y_true, y_pred):
    err = y_true - y_pred
    ae = np.abs(err)
    return {
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "MAE": round(float(np.mean(ae)), 2),
        "MedAE": round(float(np.median(ae)), 2),
        "within_5db_pct": round(float(np.mean(ae <= 5.0) * 100.0), 1),
    }


def load_building_tree(geojson_path: str, origin_lat: float, origin_lon: float):
    r_earth = 6371000.0
    cos_lat = math.cos(math.radians(origin_lat))

    def to_xy(lon, lat):
        return (
            math.radians(lon - origin_lon) * r_earth * cos_lat,
            math.radians(lat - origin_lat) * r_earth,
        )

    with open(geojson_path, "r", encoding="utf-8") as f:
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
            props = ft.get("properties", {})
            h = props.get("height", props.get("ALTEZZA", props.get("UN_VOL_AV", 10.0)))
            try:
                h_val = float(h) if h is not None else 10.0
            except (TypeError, ValueError):
                h_val = 10.0
            heights.append(h_val if 1.0 <= h_val <= 200.0 else 10.0)

    return STRtree(polys), polys, heights, to_xy


def extract_strip_sequences(df, lat_s_col, lon_s_col, lat_g_col, lon_g_col,
                            tree, polys, heights, to_xy) -> np.ndarray:
    """Extract (N, K_STEPS, 4) sequential strip features along each link."""
    n = len(df)
    seqs = np.zeros((n, K_STEPS, 4), dtype=np.float32)

    for i, (ls, lons, lg, long_) in enumerate(
        zip(df[lat_s_col], df[lon_s_col], df[lat_g_col], df[lon_g_col])
    ):
        sx, sy = to_xy(float(lons), float(ls))
        gx, gy = to_xy(float(long_), float(lg))
        d_m = max(math.hypot(gx - sx, gy - sy), 1.0)
        seg_len = d_m / K_STEPS

        for k in range(K_STEPS):
            t0 = k / K_STEPS
            t1 = (k + 1) / K_STEPS
            p0 = (sx + t0 * (gx - sx), sy + t0 * (gy - sy))
            p1 = (sx + t1 * (gx - sx), sy + t1 * (gy - sy))
            seg_line = LineString([p0, p1])
            strip = seg_line.buffer(STRIP_HALF_WIDTH_M, cap_style=2)
            strip_area = max(strip.area, 1.0)

            bldg_area = 0.0
            max_h = 0.0
            b_cnt = 0
            for idx in tree.query(strip):
                p = polys[idx]
                if p.intersects(strip):
                    bldg_area += p.intersection(strip).area
                    b_cnt += 1
                    if heights[idx] > max_h:
                        max_h = heights[idx]

            seqs[i, k, 0] = min(bldg_area / strip_area, 1.0)  # NLoS/building fraction
            seqs[i, k, 1] = max_h / 50.0                        # normalized building height
            seqs[i, k, 2] = min(b_cnt / 10.0, 2.0)              # building density in segment
            seqs[i, k, 3] = math.log1p(seg_len) / 6.0           # segment length scale
    return seqs


class DeepLoRaBiLSTM(nn.Module):
    def __init__(self, seq_dim=4, meta_dim=3, hidden_dim=32):
        super().__init__()
        self.lstm = nn.LSTM(seq_dim, hidden_dim, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + meta_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, seq, meta):
        out, _ = self.lstm(seq)
        pooled = out.mean(dim=1)
        x = torch.cat([pooled, meta], dim=1)
        return self.head(x).squeeze(-1)


def train_predict_bilstm(seq_tr, meta_tr, y_tr, seq_te, meta_te,
                         epochs=60, batch_size=64, lr=3e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    m_tr = scaler.fit_transform(meta_tr).astype(np.float32)
    m_te = scaler.transform(meta_te).astype(np.float32)

    y_mean = float(np.mean(y_tr))
    y_std = max(float(np.std(y_tr)), 1.0)
    y_tr_n = ((y_tr - y_mean) / y_std).astype(np.float32)

    model = DeepLoRaBiLSTM(seq_dim=seq_tr.shape[2], meta_dim=m_tr.shape[1], hidden_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.MSELoss()

    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(seq_tr), torch.from_numpy(m_tr), torch.from_numpy(y_tr_n)
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

    model.train()
    for _ in range(epochs):
        for sb, mb, yb in dl:
            opt.zero_grad()
            pred = model(sb, mb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_n = model(torch.from_numpy(seq_te), torch.from_numpy(m_te)).numpy()
    return pred_n * y_std + y_mean


def run_bologna():
    print("=== Running DeepLoRa Bi-LSTM on Bologna LOPO-CV (N=178) ===")
    df, _ = load_canonical_dataset()
    u = df[~df["is_censored"].astype(bool)].copy().reset_index(drop=True)

    b_path = os.path.join(REPO_ROOT, "clutter_analysis", "data", "bologna_buildings_ctc.geojson")
    tree, polys, heights, to_xy = load_building_tree(b_path, 44.4949, 11.3426)
    seqs = extract_strip_sequences(u, "dlat", "dlon", "glat", "glon", tree, polys, heights, to_xy)
    meta = u[["log10_d", "delta_alt_asl", "gw_height_agl"]].astype(float).values
    y = u["path_loss_median"].astype(float).values

    oof = np.zeros(len(u))
    for pos in sorted(u["dev_eui"].unique()):
        te = (u["dev_eui"] == pos).values
        oof[te] = train_predict_bilstm(
            seqs[~te], meta[~te], y[~te], seqs[te], meta[te], epochs=80, batch_size=32
        )

    st = compute_metrics(y, oof)
    print(f"Bologna DeepLoRa Bi-LSTM LOPO-CV: {st}")
    out_p = os.path.join(REPO_ROOT, "benchmarks", "results", "deeplora_bologna.json")
    with open(out_p, "w") as f:
        json.dump({"DeepLoRa Bi-LSTM (re-impl)": st}, f, indent=2)
    return st


def run_bonn():
    print("\n=== Running DeepLoRa Bi-LSTM on Bonn 5-Fold Spatial-Block CV ===")
    cache_bonn = os.path.join(REPO_ROOT, "benchmarks", "bonn_sota", "data", "bonn_cells_100m_features.pkl")
    seq_cache = os.path.join(REPO_ROOT, "benchmarks", "bonn_sota", "data", "bonn_deeplora_seqs.npy")
    cells = pd.read_pickle(cache_bonn)

    if os.path.exists(seq_cache):
        print(f"Loading cached Bonn sequences from {seq_cache}...")
        seqs = np.load(seq_cache)
    else:
        bonn_osm = os.path.join(REPO_ROOT, "benchmarks", "bonn_sota", "data", "bonn_buildings_osm.geojson")
        tree, polys, heights, to_xy = load_building_tree(bonn_osm, 50.72, 7.10)
        t0 = time.perf_counter()
        seqs = extract_strip_sequences(
            cells, "latitude_x", "longitude_x", "latitude_y", "longitude_y",
            tree, polys, heights, to_xy
        )
        np.save(seq_cache, seqs)
        print(f"Extracted & cached Bonn sequences in {time.perf_counter()-t0:.1f}s.")

    meta = cells[["log10_d", "delta_alt_asl", "gw_height_agl"]].astype(float).values
    y = cells["path_loss"].astype(float).values
    gkf = GroupKFold(n_splits=5)

    oof = np.zeros(len(cells))
    for fold, (tr, te) in enumerate(gkf.split(cells, y, groups=cells["block_1km"].values)):
        oof[te] = train_predict_bilstm(
            seqs[tr], meta[tr], y[tr], seqs[te], meta[te], epochs=35, batch_size=256
        )
        print(f"  Bonn Fold {fold+1}/5 done.")
    full_st = compute_metrics(y, oof)
    print(f"Bonn DeepLoRa Bi-LSTM Full Spatial-Block CV: {full_st}")

    # Learning curve subset points
    lc_res = {}
    rng = np.random.default_rng(42)
    for n_cells in [25, 100, 500, 2500]:
        oof_lc = np.zeros(len(cells))
        for tr, te in gkf.split(cells, y, groups=cells["block_1km"].values):
            tr_df = cells.iloc[tr]
            uniq = tr_df["cell_id"].unique()
            sel = rng.choice(uniq, size=min(n_cells, len(uniq)), replace=False)
            mask_sub = tr_df["cell_id"].isin(sel).values
            tr_sub = tr[mask_sub]
            ep = 60 if n_cells <= 100 else 40
            bs = 32 if n_cells <= 100 else 128
            oof_lc[te] = train_predict_bilstm(
                seqs[tr_sub], meta[tr_sub], y[tr_sub], seqs[te], meta[te], epochs=ep, batch_size=bs
            )
        lc_res[str(n_cells)] = compute_metrics(y, oof_lc)
        print(f"  Bonn LC N_cells={n_cells}: {lc_res[str(n_cells)]}")

    out_p = os.path.join(REPO_ROOT, "benchmarks", "results", "deeplora_bonn.json")
    with open(out_p, "w") as f:
        json.dump({"full_spatial_block_cv": full_st, "learning_curve": lc_res}, f, indent=2)
    return full_st, lc_res


if __name__ == "__main__":
    run_bologna()
    run_bonn()
