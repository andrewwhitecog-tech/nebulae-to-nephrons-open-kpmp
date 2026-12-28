"""
Unit & scientific-sanity tests for the Nebulae to Nephrons Open-KPMP Discovery Pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nebulae_nephrons.pipeline import compute_tissue_fraction, run_pipeline


def _build_synthetic_biopsy_slide(path: Path, tile: int = 64, grid: int = 6) -> set[tuple[int, int]]:
    """
    Create a deterministic 384x384 synthetic H&E-like biopsy grid:
      - Top row (6 tiles): bright-field glass background (must be masked out)
      - Remaining 30 tiles: uniform baseline eosin/hematoxylin tissue texture
      - 3 injected rare morphological anomalies (crescent/ring/dense inclusion)
    Returns exact (x, y) pixel coordinates of the 3 injected anomaly tiles.
    """
    rng = np.random.default_rng(12345)
    img = np.zeros((grid * tile, grid * tile, 3), dtype=np.uint8)

    # Glass whitespace top row
    img[:tile, :, :] = 248

    # Baseline pink/purple stained tissue on rows 1..5
    base_h = (grid - 1) * tile
    base = np.zeros((base_h, grid * tile, 3), dtype=np.float32)
    base[..., 0] = 208.0 + rng.normal(0.0, 6.0, size=(base_h, grid * tile))
    base[..., 1] = 152.0 + rng.normal(0.0, 6.0, size=(base_h, grid * tile))
    base[..., 2] = 188.0 + rng.normal(0.0, 6.0, size=(base_h, grid * tile))
    img[tile:, :, :] = np.clip(base, 0, 255).astype(np.uint8)

    # Inject 3 distinct structural anomalies at known tile coordinates
    anomaly_cells = [(1, 2), (3, 4), (5, 3)]  # (col, row)
    anomaly_coords: set[tuple[int, int]] = set()
    yy, xx = np.mgrid[0:tile, 0:tile]
    cy, cx = tile / 2.0, tile / 2.0
    dist = np.hypot(xx - cx, yy - cy)

    for col, row in anomaly_cells:
        x0, y0 = col * tile, row * tile
        anomaly_coords.add((x0, y0))
        patch = img[y0 : y0 + tile, x0 : x0 + tile].copy()
        # High-contrast hypercellular crescent ring + dense dark inclusion
        ring = (dist >= 12) & (dist <= 22)
        core = dist < 8
        patch[ring] = np.array([62, 28, 118], dtype=np.uint8)
        patch[core] = np.array([25, 18, 45], dtype=np.uint8)
        img[y0 : y0 + tile, x0 : x0 + tile] = patch

    Image.fromarray(img, mode="RGB").save(path)
    return anomaly_coords


def test_glass_background_rejected_and_anomalies_ranked_top(tmp_path: Path):
    in_dir = tmp_path / "kpmp_open"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    slide = in_dir / "synthetic_kpmp_slide01.png"
    injected = _build_synthetic_biopsy_slide(slide, tile=64, grid=6)

    manifest = run_pipeline(in_dir, out_dir, tile_size=64, min_tissue_frac=0.25, top_k=5, seed=42)
    # 36 total tiles - 6 glass tiles = 30 tissue tiles scored
    assert manifest["files_scanned"] == 1
    assert manifest["tissue_tiles_scored"] == 30
    assert manifest["data_provenance"] == "OPEN_KPMP_ONLY"

    all_scores = json.loads((out_dir / "ALL_TILE_SCORES.json").read_text(encoding="utf-8"))
    assert len(all_scores) == 30

    # Top 3 scored tiles must capture all 3 injected morphological anomalies
    top3_coords = {(r["x"], r["y"]) for r in all_scores[:3]}
    assert top3_coords == injected

    # Verify AUROC >= 0.99 on anomaly separation
    y_true = [1 if (r["x"], r["y"]) in injected else 0 for r in all_scores]
    y_score = [r["ensemble_score"] for r in all_scores]
    assert roc_auc_score(y_true, y_score) >= 0.99


def test_deterministic_reproducibility_with_fixed_seed(tmp_path: Path):
    in_dir = tmp_path / "kpmp_open"
    in_dir.mkdir()
    _build_synthetic_biopsy_slide(in_dir / "slide.png", tile=64, grid=6)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    m1 = run_pipeline(in_dir, out1, tile_size=64, seed=42)
    m2 = run_pipeline(in_dir, out2, tile_size=64, seed=42)
    assert m1["top_anomalies"] == m2["top_anomalies"]
    assert m1["input_sha256"] == m2["input_sha256"]


def test_non_open_provenance_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="OPEN_KPMP_ONLY"):
        run_pipeline(tmp_path, tmp_path / "out", data_provenance="CONTROLLED_ACCESS")


def test_dockerfile_single_command_entrypoint():
    df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "ENTRYPOINT" in df
    assert "nebulae_nephrons.pipeline" in df
    assert "libopenslide0" in df


def test_tissue_fraction_distinguishes_glass_from_tissue():
    glass = np.full((64, 64, 3), 248, dtype=np.uint8)
    stained = np.full((64, 64, 3), [190, 120, 165], dtype=np.uint8)
    assert compute_tissue_fraction(glass) < 0.05
    assert compute_tissue_fraction(stained) > 0.95


def test_spatial_heatmap_png_emitted(tmp_path: Path):
    in_dir = tmp_path / "kpmp_open"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _build_synthetic_biopsy_slide(in_dir / "slide_heat.png", tile=64, grid=6)
    manifest = run_pipeline(in_dir, out_dir, tile_size=64, seed=42)
    assert manifest["heatmap_pngs"] == ["slide_heat_anomaly_heatmap.png"]
    hm = out_dir / "slide_heat_anomaly_heatmap.png"
    assert hm.is_file() and hm.stat().st_size > 200


def test_kpmp_manifest_strict_open_guard(tmp_path: Path):
    from nebulae_nephrons.kpmp_manifest_ingest import download_open_manifest, parse_open_kpmp_manifest

    # 1. Valid open-only manifest passes dry-run ingest cleanly
    good_csv = tmp_path / "open.csv"
    good_csv.write_text(
        "File Name,Data Format,Access,Workflow Type,File URL\n"
        "slide01.svs,svs,open,H&E stain,https://atlas.kpmp.org/sample/slide01.svs\n"
        "slide02.svs,svs,open,PAS stain,https://atlas.kpmp.org/sample/slide02.svs\n",
        encoding="utf-8",
    )
    rec = download_open_manifest(good_csv, tmp_path / "dl", limit=2, dry_run=True)
    assert rec["provenance"] == "OPEN_KPMP_ONLY"
    assert rec["selected_count"] == 2
    assert (tmp_path / "dl" / "KPMP_INGEST_RECEIPT.json").is_file()

    # 2. Controlled-access row MUST raise ValueError immediately under strict_open=True
    bad_csv = tmp_path / "mixed.csv"
    bad_csv.write_text(
        "File Name,Data Format,Access,Workflow Type,File URL\n"
        "restricted.fastq,fastq,controlled,WGS,https://atlas.kpmp.org/sample/restricted.fastq\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="OPEN-DATA GUARD FAILED"):
        parse_open_kpmp_manifest(bad_csv, strict_open=True)


def test_clinical_enrichment_mann_whitney_and_bh_fdr():
    from nebulae_nephrons.clinical_enrichment import benjamini_hochberg, evaluate_cohort_enrichment

    # Monotonicity and bounds check for Benjamini-Hochberg
    qs = benjamini_hochberg([0.001, 0.04, 0.50])
    assert qs[0] < 0.01 and qs[0] <= qs[1] <= qs[2] <= 1.0

    # Clear separation: CKD slides score much higher than Healthy Reference
    scores = {
        "h1.svs": 0.41, "h2.svs": 0.45, "h3.svs": 0.39, "h4.svs": 0.48, "h5.svs": 0.42,
        "ckd1.svs": 2.80, "ckd2.svs": 3.10, "ckd3.svs": 2.95, "ckd4.svs": 3.25, "ckd5.svs": 2.70,
        "aki1.svs": 0.44, "aki2.svs": 0.46, "aki3.svs": 0.43, "aki4.svs": 0.47, "aki5.svs": 0.40,
    }
    cohorts = {
        "h1.svs": "Healthy Reference", "h2.svs": "Healthy Reference", "h3.svs": "Healthy Reference",
        "h4.svs": "Healthy Reference", "h5.svs": "Healthy Reference",
        "ckd1.svs": "CKD", "ckd2.svs": "CKD", "ckd3.svs": "CKD", "ckd4.svs": "CKD", "ckd5.svs": "CKD",
        "aki1.svs": "AKI", "aki2.svs": "AKI", "aki3.svs": "AKI", "aki4.svs": "AKI", "aki5.svs": "AKI",
    }
    res = evaluate_cohort_enrichment(scores, cohorts)
    by_c = {c["cohort"]: c for c in res["comparisons"]}
    assert by_c["CKD"]["significant_fdr_05"] is True
    assert by_c["CKD"]["effect_delta_median"] > 2.0
    assert by_c["AKI"]["significant_fdr_05"] is False


def test_svs_adapter_clear_error_without_openslide(tmp_path: Path):
    from nebulae_nephrons.pipeline import tile_image

    fake_svs = tmp_path / "dummy.svs"
    fake_svs.write_bytes(b"not-a-real-svs")
    try:
        import openslide  # noqa: F401
        pytest.skip("openslide installed locally; skip missing-binding check")
    except ImportError:
        with pytest.raises(RuntimeError, match="OpenSlide"):
            tile_image(fake_svs)


def test_discovery_html_report_and_top_k_crops_generated(tmp_path: Path):
    in_dir = tmp_path / "kpmp_open"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _build_synthetic_biopsy_slide(in_dir / "slide_report.png", tile=64, grid=6)

    manifest = run_pipeline(in_dir, out_dir, tile_size=64, top_k=5, seed=42)
    report_html = out_dir / "DISCOVERY_REPORT.html"
    assert manifest["discovery_report_html"] == "DISCOVERY_REPORT.html"
    assert report_html.is_file()
    content = report_html.read_text(encoding="utf-8")
    assert "OPEN_KPMP_ONLY" in content
    assert "Non-Clinical Research Notice" in content
    assert "data:image/png;base64," in content
    crops = list((out_dir / "anomaly_crops").glob("rank_*.png"))
    assert len(crops) == 5
