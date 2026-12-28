# Project Status

**Last Updated:** 2026-12-28  
**Current Phase:** Reproducibility Verification (IEEE VTC2027-Fall)  
**Active Branch / Target:** `main`

## Completed
- [x] Published `SiteSense-Artifacts` with benchmark scripts, DeepLoRa Bi-LSTM wrapper, and aggregated result JSONs.
- [x] Fixed standalone relative paths, lazy imports, and `scripts/data/` creation (`224814c`).
- [x] Verified **Bonn** end-to-end clean-room reproduction on Hetzner (`RMSE=5.53 dB`, `MAE=4.23 dB`, `MedAE=3.38 dB`, `±5 dB=67.7%`).
- [x] Converted `scripts/fetch_brno_env.py` and `scripts/run_brno_benchmark.py` to streaming JSON parsing (< 50 MB RAM) and documented CPU-only PyTorch install in `README.md`.

## In Progress / Active Blockers
- [ ] Run end-to-end **Brno** reproduction (`scripts/fetch_brno_env.py` -> `scripts/run_brno_benchmark.py`) on Hetzner after streaming fix.

## Next Steps
1. Execute Brno end-to-end in `/home/agent/jobs/` on Hetzner and verify `results/brno_benchmark.json` matches paper Table II/III (`RMSE=5.24`, `MAE=3.91`).
2. Confirm Bologna municipal data authorization with co-authors before VTC2027-Fall submission (Feb 1, 2027).
