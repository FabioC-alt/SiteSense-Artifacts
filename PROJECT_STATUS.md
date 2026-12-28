# Project Status

**Last Updated:** 2026-12-28  
**Current Phase:** Pre-Submission Review (IEEE VTC2027-Fall)  
**Active Branch / Target:** `main`

## Completed
- [x] Published `SiteSense-Artifacts` with benchmark scripts, DeepLoRa Bi-LSTM wrapper, and aggregated result JSONs.
- [x] Fixed standalone relative paths, lazy imports, and `scripts/data/` creation (`224814c`).
- [x] Verified **Bonn** end-to-end clean-room reproduction on Hetzner (`RMSE=5.53 dB`, `MAE=4.23 dB`, `MedAE=3.38 dB`, `±5 dB=67.7%`).
- [x] Converted `scripts/fetch_brno_env.py` and `scripts/run_brno_benchmark.py` to streaming JSON parsing + 3×3 tiled Overpass download (< 50 MB / low RAM) and documented CPU-only PyTorch install in `README.md`.
- [x] Verified **Brno** end-to-end clean-room reproduction on Hetzner via Redoo Agent (`RMSE=5.24 dB`, `MAE=3.91 dB`, `MedAE=2.99 dB`, `±5 dB=71.9%`, `CI90=85.0%`).

## In Progress / Active Blockers
- [ ] Awaiting co-author feedback on venue (`IEEE VTC2027-Fall`), page target (5 vs. 6 pages), and Bologna municipal data authorization.

## Next Steps
1. Audit `references.bib` and finalize text/layout on Overleaf for IEEE VTC2027-Fall (deadline Feb 1, 2027).
