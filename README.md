# SiteSense-Artifacts

Reproducibility package for the paper:  
**"Where to Place the Next Sensor? Path-Loss Prediction for Evolving Urban LoRaWAN Networks"**

This repository provides the benchmark scripts, baseline wrappers (including our DeepLoRa Bi-LSTM re-implementation), spatial-split definitions, and aggregated result files behind **Table II**, **Table III**, and **Fig. 4** of the paper.

---

## Repository Contents

```text
SiteSense-Artifacts/
├── README.md
├── requirements.txt
├── scripts/
│   ├── run_sota_comparison.py         # Bologna LOPO-CV & ablation (Table II & III)
│   ├── run_cross_pipeline_bologna.py  # Bitterling et al. YDF-RF & k-NN on Bologna
│   ├── fetch_bonn_osm.py              # Downloads Bonn 3D buildings from OpenStreetMap
│   ├── run_bonn_benchmark.py          # Bonn 5-fold 1km Spatial-Block CV + learning curve
│   ├── fetch_brno_env.py              # Downloads Brno DEM elevations & OSM 3D buildings
│   ├── run_brno_benchmark.py          # Brno 5-fold position CV + learning curve
│   └── run_deeplora_baseline.py       # 2-layer Bi-LSTM re-implementation (DeepLoRa)
└── results/
    ├── sota_benchmark_summary.json    # Full Bologna SOTA & ablation metrics
    ├── cell_a_bitterling_on_bologna.json
    ├── deeplora_bologna.json
    ├── bonn_spatial_benchmark.json    # Bonn 5-fold Spatial-Block CV + learning curve
    ├── deeplora_bonn.json
    └── brno_benchmark.json            # Brno 5-fold Position CV + learning curve
```

---

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
# Optional on CPU-only Linux servers/VMs (avoids downloading ~5 GB CUDA wheels):
pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
pip install --no-cache-dir -r requirements.txt
```

---

## Reproducing Public Cross-City Benchmarks (Bonn & Brno)

Both **Bonn** and **Brno** use open-access LoRaWAN datasets combined with public OpenStreetMap 3D building footprints and Copernicus/Open-Meteo DEM elevations.

### 1. Bonn (Germany)
1. Clone the public Bonn dataset and Bitterling et al. repository:
   ```bash
   git clone --depth 1 https://github.com/mclab-hbrs/lora-bonn-ml-pathloss.git
   ```
2. Fetch Bonn 3D building footprints from OpenStreetMap and run the 5-fold $1\,\text{km} \times 1\,\text{km}$ Spatial-Block CV + Learning Curve:
   ```bash
   python scripts/fetch_bonn_osm.py
   python scripts/run_bonn_benchmark.py
   ```

### 2. Brno (Czechia)
1. Clone the public Brno dataset repository (`BUTResearch`):
   ```bash
   git clone --depth 1 https://github.com/BUTResearch/MDPI_Data_Urban_LPWA_Measurement.git
   ```
2. Fetch Brno DEM elevations and OSM 3D building footprints, then run the 5-fold unseen-position CV + Learning Curve:
   ```bash
   python scripts/fetch_brno_env.py
   python scripts/run_brno_benchmark.py
   ```

### 3. DeepLoRa Bi-LSTM Re-Implementation
Because DeepLoRa (Liu et al., IEEE INFOCOM 2021) did not release official code or data, `scripts/run_deeplora_baseline.py` implements a faithful 2-layer Bi-LSTM over $K=20$ ordered $50\,\text{m}$-wide corridor segments extracted from the exact same 3D building footprints alongside global link metadata ($\log_{10} d$, $\Delta\text{alt}$, gateway height).

---

## Note on Municipal Telemetry (Bologna)

Raw municipal LoRaWAN packet logs and proprietary telemetry from the Bologna deployment (Lepida ScpA) are omitted for operational privacy. The exact evaluation scripts (`run_sota_comparison.py`, `run_cross_pipeline_bologna.py`) and all aggregated Bologna benchmark outputs (`results/sota_benchmark_summary.json`, `results/cell_a_bitterling_on_bologna.json`, `results/deeplora_bologna.json`) are included directly in this package.
