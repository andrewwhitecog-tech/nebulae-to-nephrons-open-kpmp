# Nebulae to Nephrons — Open-KPMP Kidney Biopsy Anomaly Discovery Starter Repo

Starter computational-pathology discovery repository for the **NIDDK / NIH Kidney AI Discovery Challenge** (`https://www.herox.com/KidneyAI`, deadline **April 29, 2027**).

## Compliance & Scientific Boundary
- **Open Data Only:** Enforces `data_provenance="OPEN_KPMP_ONLY"` (no controlled-access data, no prohibited federal funding).
- **Non-Clinical Research Notice:** Outputs morphological anomaly hypotheses for computational discovery and pathology review only; not a clinical diagnostic tool.
- **Single-Command Reproducibility:** Runs end-to-end inside Docker with deterministic random seeds and SHA-256 input provenance logging.

## Quick Start (Local Python)
```powershell
C:\Python314\python.exe -m pytest -v tests
C:\Python314\python.exe -m nebulae_nephrons.pipeline --input <open_kpmp_dir> --output <out_dir> --seed 42
```

## Single-Command Docker Execution
```bash
docker build -t nebulae-nephrons:v0.1 .
docker run --rm -v /path/to/kpmp_open:/data/kpmp_open:ro -v /path/to/output:/output nebulae-nephrons:v0.1
```
