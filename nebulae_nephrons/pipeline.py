"""
Nebulae to Nephrons — Astronomy-Inspired Morphological Anomaly Discovery Pipeline
=================================================================================
Target: NIDDK / NIH Kidney AI Discovery Challenge (herox.com/KidneyAI, due Apr 29, 2027)
Data Boundary: STRICTLY open-access KPMP Kidney Tissue Atlas data only (zero controlled-access data).
Non-Clinical Notice: Computational pathology discovery research tool; not a clinical diagnostic device.

Core Astronomy Analogy:
  1. Sky-Background / Glass Masking: Strip bright-field glass whitespace via tissue saturation/luminance.
  2. Multi-Scale Patch Descriptors: Extract rotation-invariant color, stain-ratio, and multi-scale
     Laplacian/gradient morphological descriptors across tissue tiles (extensible to SSL ViT embeddings).
  3. PSF-Style Robust Manifold Subtraction: Subtract each slide's robust median tissue manifold
     (median + MAD scaling) to isolate subtle rare structural outliers analogous to gravitational arcs.
  4. Ensemble Out-of-Distribution Scoring: Combine robust L2 residual + kNN memory-bank distance +
     deterministic Isolation Forest score, then output ranked candidate anomalies, coordinates,
     spatial heatmap preview, and SHA-256 provenance manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace, sobel
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

from .report_builder import build_discovery_html, save_top_k_tile_crops


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".svs")


def _tile_svs_openslide(path: Path, tile_size: int, min_tissue_frac: float, max_tiles: int = 2000) -> list[dict[str, Any]]:
    """Tile a multi-resolution Aperio .svs whole-slide image using OpenSlide when installed."""
    try:
        import openslide  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenSlide Python bindings are required to read .svs files natively "
            "(pre-installed inside the challenge Docker container)."
        ) from exc

    slide = openslide.OpenSlide(str(path))
    try:
        # Select pyramid level closest to ~20x or manageable downsample (~4x)
        level = min(1, slide.level_count - 1)
        lw, lh = slide.level_dimensions[level]
        downsample = float(slide.level_downsamples[level])
        tiles: list[dict[str, Any]] = []
        for y in range(0, max(0, lh - tile_size + 1), tile_size):
            for x in range(0, max(0, lw - tile_size + 1), tile_size):
                region = slide.read_region((int(x * downsample), int(y * downsample)), level, (tile_size, tile_size))
                rgb = np.asarray(region.convert("RGB"))
                frac = compute_tissue_fraction(rgb)
                if frac >= min_tissue_frac:
                    tiles.append({
                        "source_file": path.name,
                        "x": int(x),
                        "y": int(y),
                        "level": int(level),
                        "tile_size": int(tile_size),
                        "tissue_fraction": round(frac, 4),
                        "descriptor": extract_multiscale_descriptor(rgb),
                    })
                    if len(tiles) >= max_tiles:
                        return tiles
        return tiles
    finally:
        slide.close()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_tissue_fraction(rgb: np.ndarray, white_thresh: float = 235.0, sat_thresh: float = 0.04) -> float:
    """Estimate fraction of pixels belonging to stained tissue vs bright-field glass."""
    arr = rgb.astype(np.float32)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    cmax = np.max(arr, axis=-1)
    cmin = np.min(arr, axis=-1)
    sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)
    tissue = (lum < white_thresh) | (sat > sat_thresh)
    return float(np.mean(tissue))


def extract_multiscale_descriptor(rgb: np.ndarray) -> np.ndarray:
    """
    Extract a compact, rotation-invariant 22-D morphological descriptor per tile:
      - RGB channel means & stds (6)
      - Optical-density stain proxy means & stds (6)
      - Multi-scale edge/gradient magnitudes at sigma=1 and sigma=3 (4)
      - Multi-scale Laplacian curvature energy at sigma=1 and sigma=3 (4)
      - Luminance 10th & 90th quantiles (2)
    """
    arr = rgb.astype(np.float32) / 255.0
    rgb_mean = arr.mean(axis=(0, 1))
    rgb_std = arr.std(axis=(0, 1))

    od = -np.log(np.clip(arr, 1e-3, 1.0))
    od_mean = od.mean(axis=(0, 1))
    od_std = od.std(axis=(0, 1))

    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    feats: list[float] = [
        *rgb_mean.tolist(),
        *rgb_std.tolist(),
        *od_mean.tolist(),
        *od_std.tolist(),
    ]
    for sigma in (1.0, 3.0):
        sm = gaussian_filter(gray, sigma=sigma)
        gx = sobel(sm, axis=0)
        gy = sobel(sm, axis=1)
        gmag = np.hypot(gx, gy)
        lap = np.abs(laplace(sm))
        feats.extend([
            float(gmag.mean()),
            float(gmag.std()),
            float(lap.mean()),
            float(lap.std()),
        ])
    q10, q90 = np.quantile(gray, [0.10, 0.90])
    feats.extend([float(q10), float(q90)])
    return np.asarray(feats, dtype=np.float32)


def tile_image(path: Path, tile_size: int = 128, min_tissue_frac: float = 0.25) -> list[dict[str, Any]]:
    """Slice an RGB image or .svs whole-slide image into non-overlapping tissue tiles, rejecting glass whitespace."""
    if path.suffix.lower() == ".svs":
        return _tile_svs_openslide(path, tile_size=tile_size, min_tissue_frac=min_tissue_frac)
    with Image.open(path) as im:
        rgb_full = np.asarray(im.convert("RGB"))
    h, w, _ = rgb_full.shape
    tiles: list[dict[str, Any]] = []
    if h < tile_size or w < tile_size:
        frac = compute_tissue_fraction(rgb_full)
        if frac >= min_tissue_frac:
            tiles.append({
                "source_file": path.name,
                "x": 0,
                "y": 0,
                "tile_size": min(h, w),
                "tissue_fraction": round(frac, 4),
                "descriptor": extract_multiscale_descriptor(rgb_full),
            })
        return tiles

    for y in range(0, h - tile_size + 1, tile_size):
        for x in range(0, w - tile_size + 1, tile_size):
            patch = rgb_full[y : y + tile_size, x : x + tile_size]
            frac = compute_tissue_fraction(patch)
            if frac >= min_tissue_frac:
                tiles.append({
                    "source_file": path.name,
                    "x": int(x),
                    "y": int(y),
                    "tile_size": int(tile_size),
                    "tissue_fraction": round(frac, 4),
                    "descriptor": extract_multiscale_descriptor(patch),
                })
    return tiles


def score_tiles_ensemble(descriptors: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    """
    Astronomy-inspired PSF-subtraction + Ensemble OOD anomaly scoring:
      1. Robust median/MAD background subtraction -> standardized residual norm.
      2. kNN memory-bank local outlier distance.
      3. Deterministic Isolation Forest anomaly score.
    Returns normalized component scores and combined ensemble score.
    """
    n = descriptors.shape[0]
    if n == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return {"residual": empty, "knn": empty, "iforest": empty, "ensemble": empty}

    med = np.median(descriptors, axis=0)
    mad = np.median(np.abs(descriptors - med), axis=0)
    scale = np.where(mad > 1e-5, 1.4826 * mad, np.maximum(np.std(descriptors, axis=0), 1e-5))
    z = (descriptors - med) / scale

    residual = np.linalg.norm(z, axis=1)

    k = min(max(2, n // 5), 10, n)
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(z)
    dists, _ = nn.kneighbors(z)
    knn = dists[:, 1:].mean(axis=1) if k > 1 else np.zeros((n,), dtype=np.float32)

    if n >= 8:
        iso = IsolationForest(n_estimators=100, random_state=seed, contamination="auto")
        iso.fit(z)
        iforest = -iso.score_samples(z)
    else:
        iforest = np.zeros((n,), dtype=np.float32)

    def _robust_norm(v: np.ndarray) -> np.ndarray:
        if v.size == 0:
            return v
        lo, hi = float(np.percentile(v, 5)), float(np.percentile(v, 95))
        if hi - lo < 1e-6:
            return np.zeros_like(v)
        return np.clip((v - lo) / (hi - lo), 0.0, 5.0)

    r_n = _robust_norm(residual)
    k_n = _robust_norm(knn)
    i_n = _robust_norm(iforest)
    ensemble = 0.45 * r_n + 0.35 * k_n + 0.20 * i_n
    return {
        "residual": residual,
        "knn": knn,
        "iforest": iforest,
        "ensemble": ensemble,
    }


def run_pipeline(
    input_dir: Path,
    output_dir: Path,
    tile_size: int = 128,
    min_tissue_frac: float = 0.25,
    top_k: int = 15,
    seed: int = 42,
    data_provenance: str = "OPEN_KPMP_ONLY",
) -> dict[str, Any]:
    if data_provenance != "OPEN_KPMP_ONLY":
        raise ValueError("NIDDK challenge rule violation: only OPEN_KPMP_ONLY provenance is permitted.")

    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    all_tiles: list[dict[str, Any]] = []
    input_hashes: dict[str, str] = {}
    for fp in files:
        input_hashes[fp.name] = sha256_file(fp)
        all_tiles.extend(tile_image(fp, tile_size=tile_size, min_tissue_frac=min_tissue_frac))

    if not all_tiles:
        manifest = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_provenance": data_provenance,
            "seed": seed,
            "files_scanned": len(files),
            "tissue_tiles_scored": 0,
            "top_anomalies": [],
            "input_sha256": input_hashes,
        }
        (output_dir / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    X = np.stack([t["descriptor"] for t in all_tiles], axis=0)
    scores = score_tiles_ensemble(X, seed=seed)

    ranked: list[dict[str, Any]] = []
    for idx, t in enumerate(all_tiles):
        ranked.append({
            "source_file": t["source_file"],
            "x": t["x"],
            "y": t["y"],
            "tile_size": t["tile_size"],
            "tissue_fraction": t["tissue_fraction"],
            "ensemble_score": round(float(scores["ensemble"][idx]), 4),
            "residual_z_norm": round(float(scores["residual"][idx]), 4),
            "knn_distance": round(float(scores["knn"][idx]), 4),
            "iforest_score": round(float(scores["iforest"][idx]), 4),
        })
    ranked.sort(key=lambda r: r["ensemble_score"], reverse=True)

    source_map = {fp.name: fp for fp in files}
    top_enriched = save_top_k_tile_crops(ranked[:top_k], source_map=source_map, output_dir=output_dir)
    heatmaps = _render_spatial_heatmaps(ranked, output_dir)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pipeline_version": "0.2.0",
        "data_provenance": data_provenance,
        "seed": seed,
        "files_scanned": len(files),
        "tissue_tiles_scored": len(all_tiles),
        "top_anomalies": top_enriched,
        "input_sha256": input_hashes,
        "heatmap_pngs": heatmaps,
        "discovery_report_html": "DISCOVERY_REPORT.html",
    }
    build_discovery_html(manifest, output_dir=output_dir)
    (output_dir / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "ALL_TILE_SCORES.json").write_text(json.dumps(ranked, indent=2), encoding="utf-8")
    return manifest


def _render_spatial_heatmaps(ranked: list[dict[str, Any]], output_dir: Path) -> list[str]:
    """Render clean per-slide spatial anomaly heatmap PNGs for pathology visual review."""
    by_file: dict[str, list[dict[str, Any]]] = {}
    for row in ranked:
        by_file.setdefault(row["source_file"], []).append(row)

    out_paths: list[str] = []
    for fname, rows in sorted(by_file.items()):
        ts = max(1, int(rows[0]["tile_size"]))
        cols = max(int(r["x"]) // ts for r in rows) + 1
        rows_n = max(int(r["y"]) // ts for r in rows) + 1
        grid = np.zeros((rows_n, cols), dtype=np.float32)
        for r in rows:
            grid[int(r["y"]) // ts, int(r["x"]) // ts] = float(r["ensemble_score"])
        vmax = max(float(grid.max()), 1e-6)
        norm = np.clip(grid / vmax, 0.0, 1.0)
        # Clinical high-contrast amber-crimson on dark navy (strictly legible scientific palette)
        rgb = np.zeros((rows_n, cols, 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(norm * 255.0, 18, 255).astype(np.uint8)
        rgb[..., 1] = np.clip((1.0 - np.abs(norm - 0.55) * 1.8) * 210.0 * norm, 24, 220).astype(np.uint8)
        rgb[..., 2] = np.clip((1.0 - norm) * 140.0, 20, 140).astype(np.uint8)

        im = Image.fromarray(rgb, mode="RGB").resize((cols * 48, rows_n * 48), Image.Resampling.NEAREST)
        out_name = f"{Path(fname).stem}_anomaly_heatmap.png"
        out_path = output_dir / out_name
        im.save(out_path)
        out_paths.append(out_name)
    return out_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Nebulae to Nephrons — Open-KPMP Anomaly Discovery Pipeline")
    parser.add_argument("--input", required=True, type=Path, help="Directory of open-access KPMP slides/tiles")
    parser.add_argument("--output", required=True, type=Path, help="Directory for deterministic anomaly reports")
    parser.add_argument("--tile-size", type=int, default=128, help="Tile size in pixels (default 128)")
    parser.add_argument("--min-tissue", type=float, default=0.25, help="Minimum tissue fraction to keep tile")
    parser.add_argument("--top-k", type=int, default=15, help="Number of top anomalies in summary manifest")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = parser.parse_args()

    manifest = run_pipeline(
        input_dir=args.input,
        output_dir=args.output,
        tile_size=args.tile_size,
        min_tissue_frac=args.min_tissue,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(
        f"[NEBULAE-NEPHRONS] files={manifest['files_scanned']} "
        f"tiles={manifest['tissue_tiles_scored']} top_anomalies={len(manifest['top_anomalies'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
