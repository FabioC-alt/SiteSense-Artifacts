#!/usr/bin/env python
"""
benchmarks/run_cross_pipeline_bologna.py
========================================
Cell A of the 2x2 Matrix: Bitterling et al. (IEEE LCN 2026) pipeline
evaluated on Bologna's canonical LOPO-CV dataset (178 valid links, 26 positions).
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
import ydf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from benchmarks.run_sota_comparison import load_canonical_dataset, bearing_deg


def compute_metrics(y_true, y_pred):
    err = y_true - y_pred
    ae = np.abs(err)
    return {
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "MAE": round(float(np.mean(ae)), 2),
        "MedAE": round(float(np.median(ae)), 2),
        "within_5db_pct": round(float(np.mean(ae <= 5.0) * 100.0), 1),
    }


def build_bitterling_features(df: pd.DataFrame) -> pd.DataFrame:
    c3_path = os.path.join(REPO_ROOT, "clutter_analysis", "data", "link_3d_clutter_metrics.csv")
    c3 = pd.read_csv(c3_path)[["dev_eui", "gateway_id", "bldg_3d_max_excess_m"]].drop_duplicates(["dev_eui", "gateway_id"])
    out = df.merge(c3, on=["dev_eui", "gateway_id"], how="left")

    dist_m = np.maximum(out["dist_m"].astype(float).values, 1.0)
    excess_m = np.nan_to_num(out["bldg_3d_max_excess_m"].astype(float).values, nan=0.0)
    r1_m = np.nan_to_num(out["fresnel_r1_max_m"].astype(float).values, nan=0.0)
    gw_h = out["gw_height_agl"].astype(float).values

    out["latitude_x"] = out["dlat"].astype(float)
    out["longitude_x"] = out["dlon"].astype(float)
    out["latitude_y"] = out["glat"].astype(float)
    out["longitude_y"] = out["glon"].astype(float)

    out["Ground Elevation Tx with Antenna height"] = out["dev_total_asl"].astype(float)
    out["Ground Elevation Rx with Antenna height"] = out["gw_total_asl"].astype(float)
    out["Rx Antenna height to clear all obstructions detected"] = np.maximum(gw_h, gw_h + excess_m)
    out["Rx Antenna height to clear the first Fresnel zone"] = np.maximum(gw_h, gw_h + excess_m + r1_m)
    out["Rx Antenna height to clear 60% of the first Fresnel zone"] = np.maximum(gw_h, gw_h + excess_m + 0.6 * r1_m)
    out["FSPL"] = 20.0 * np.log10(dist_m) + 20.0 * np.log10(868.0) - 27.55
    out["Downtilt angle to Rx"] = out["elevation_angle_asl_deg"].astype(float)
    out["Downtilt angle to Tx"] = -out["elevation_angle_asl_deg"].astype(float)
    out["Azimuth to Tx"] = bearing_deg(out["glat"].values, out["glon"].values, out["dlat"].values, out["dlon"].values)
    out["Azimuth to Rx"] = bearing_deg(out["dlat"].values, out["dlon"].values, out["glat"].values, out["dlon"].values)
    out["Distance to Rx"] = dist_m
    return out


def main():
    df, _ = load_canonical_dataset()
    df = build_bitterling_features(df)

    # Evaluate on the exact same uncensored links (178 links across 26 positions)
    u = df[~df["is_censored"].astype(bool)].copy().reset_index(drop=True)
    positions = sorted(u["dev_eui"].unique())
    y_true = u["path_loss_median"].astype(float).values

    features_knn = ["latitude_x", "longitude_x", "latitude_y", "longitude_y"]
    features_rf = [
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

    preds = {"Bitterling YDF-RF (11 feat)": np.zeros(len(u))}
    for k in [3, 7, 31]:
        for w in ["distance", "uniform"]:
            preds[f"Bitterling k-NN (k={k}, {w})"] = np.zeros(len(u))

    ydf.verbose(-1)
    templates = ydf.RandomForestLearner.hyperparameter_templates()

    for pos in positions:
        te_mask = (u["dev_eui"] == pos).values
        tr_df = u.loc[~te_mask].copy()
        te_df = u.loc[te_mask].copy()

        # 1. YDF Random Forest (exact template better_defaultv1 from Bitterling et al.)
        params = {
            "label": "path_loss_median",
            "features": features_rf,
            "task": ydf.Task.REGRESSION,
            "random_seed": 42,
        }
        merged = {**templates["better_defaultv1"], **params}
        model_rf = ydf.RandomForestLearner(**merged).train(tr_df[features_rf + ["path_loss_median"]])
        preds["Bitterling YDF-RF (11 feat)"][te_mask] = model_rf.predict(te_df[features_rf])

        # 2. k-NN models (exact kd_tree + coords from Bitterling et al.)
        X_tr_k = tr_df[features_knn].values
        y_tr_k = tr_df["path_loss_median"].values
        X_te_k = te_df[features_knn].values
        for k in [3, 7, 31]:
            for w in ["distance", "uniform"]:
                knn = KNeighborsRegressor(n_neighbors=min(k, len(tr_df)), weights=w, algorithm="kd_tree")
                knn.fit(X_tr_k, y_tr_k)
                preds[f"Bitterling k-NN (k={k}, {w})"][te_mask] = knn.predict(X_te_k)

    # LDPL-Bonn out-of-the-box from TraditionalPropagationPipeline: PL(d) = 123.54 + 10 * 2.27 * log10(d / 1000)
    # Wait: let's check both out-of-the-box LDPL and in-fold calibrated LDPL already in lopo_predictions_all_models.csv
    results = {}
    print(f"\n{'Model (Bologna LOPO-CV, N=178 links)':<36} | {'RMSE':>6} | {'MAE':>6} | {'MedAE':>6} | {'<=5dB':>6}")
    print("-" * 72)
    for name, y_pred in preds.items():
        m = compute_metrics(y_true, y_pred)
        results[name] = m
        print(f"{name:<36} | {m['RMSE']:6.2f} | {m['MAE']:6.2f} | {m['MedAE']:6.2f} | {m['within_5db_pct']:5.1f}%")

    # Compare with GeoLoRA from lopo_predictions_all_models.csv
    lopo_csv = os.path.join(REPO_ROOT, "benchmarks", "results", "lopo_predictions_all_models.csv")
    if os.path.exists(lopo_csv):
        lopo_df = pd.read_csv(lopo_csv)
        lopo_u = lopo_df[~lopo_df["is_censored"].astype(bool)]
        for col in ["T1: LDPL Global (OLS)", "T1: LDPL Per-GW (OLS)", "GeoLoRA (3-Stage: Tobit + Ridge + GP)"]:
            m = compute_metrics(lopo_u["path_loss_median"].values, lopo_u[col].values)
            results[col] = m
            print(f"{col:<36} | {m['RMSE']:6.2f} | {m['MAE']:6.2f} | {m['MedAE']:6.2f} | {m['within_5db_pct']:5.1f}%")

    out_path = os.path.join(REPO_ROOT, "benchmarks", "results", "cell_a_bitterling_on_bologna.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
