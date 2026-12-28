"""
Judge-Ready Visual Discovery Report Builder (report_builder.py)
===============================================================
Generates a self-contained, clinical-clean HTML discovery report
(DISCOVERY_REPORT.html) from a completed Nebulae to Nephrons pipeline run:
  - Embedded spatial anomaly heatmap(s)
  - Top-K cropped anomalous tissue tiles with exact (x, y) coordinates
  - Ensemble & component OOD scores (PSF residual, kNN distance, Isolation Forest)
  - Optional Mann-Whitney U + Benjamini-Hochberg FDR cohort enrichment table
  - Strict OPEN_KPMP_ONLY provenance & input SHA-256 verification ledger

Strictly non-clinical computational pathology discovery output.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

from PIL import Image


def _img_to_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def save_top_k_tile_crops(
    ranked_top_k: list[dict[str, Any]],
    source_map: dict[str, Path],
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Save crisp PNG crops for each top-K anomalous tissue tile (supports PNG/TIFF/JPG)."""
    crops_dir = output_dir / "anomaly_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    enriched: list[dict[str, Any]] = []

    opened_cache: dict[str, Image.Image] = {}
    try:
        for rank, row in enumerate(ranked_top_k, start=1):
            fname = row["source_file"]
            src_path = source_map.get(fname)
            crop_rel = ""
            if src_path and src_path.is_file() and src_path.suffix.lower() != ".svs":
                if fname not in opened_cache:
                    opened_cache[fname] = Image.open(src_path).convert("RGB")
                im = opened_cache[fname]
                x, y, ts = int(row["x"]), int(row["y"]), int(row["tile_size"])
                crop = im.crop((x, y, min(im.width, x + ts), min(im.height, y + ts)))
                crop_name = f"rank_{rank:02d}_{Path(fname).stem}_x{x}_y{y}.png"
                crop_path = crops_dir / crop_name
                crop.save(crop_path)
                crop_rel = f"anomaly_crops/{crop_name}"
            enriched.append({**row, "rank": rank, "crop_relpath": crop_rel})
    finally:
        for im in opened_cache.values():
            im.close()
    return enriched


def build_discovery_html(
    manifest: dict[str, Any],
    output_dir: Path,
    enrichment: dict[str, Any] | None = None,
) -> Path:
    """Render a clean, self-contained HTML discovery report for pathology review."""
    heatmaps_html = []
    for hm_name in manifest.get("heatmap_pngs", []):
        hm_path = output_dir / hm_name
        if hm_path.is_file():
            uri = _img_to_data_uri(hm_path)
            heatmaps_html.append(
                f'<figure class="hm-card"><img src="{uri}" alt="{html.escape(hm_name)}">'
                f"<figcaption>{html.escape(hm_name)}</figcaption></figure>"
            )

    cards_html = []
    for row in manifest.get("top_anomalies", []):
        rank = row.get("rank", "")
        crop_rel = row.get("crop_relpath", "")
        img_tag = ""
        if crop_rel and (output_dir / crop_rel).is_file():
            img_tag = f'<img src="{_img_to_data_uri(output_dir / crop_rel)}" alt="Rank {rank} tile">'
        cards_html.append(
            f'<div class="tile-card">'
            f'<div class="tile-head"><strong>#{rank}</strong> &middot; {html.escape(str(row["source_file"]))}</div>'
            f"{img_tag}"
            f'<div class="tile-meta">'
            f'Coord: ({row["x"]}, {row["y"]}) &middot; Size: {row["tile_size"]}px<br>'
            f'Ensemble: <strong>{row["ensemble_score"]:.3f}</strong> &middot; '
            f'Residual Z: {row["residual_z_norm"]:.2f}<br>'
            f'kNN: {row["knn_distance"]:.2f} &middot; iForest: {row["iforest_score"]:.2f}'
            f"</div></div>"
        )

    enrich_html = ""
    if enrichment and enrichment.get("comparisons"):
        rows_tr = []
        for c in enrichment["comparisons"]:
            sig = "YES (q < 0.05)" if c["significant_fdr_05"] else "No"
            rows_tr.append(
                f"<tr><td>{html.escape(str(c['cohort']))}</td>"
                f"<td>{c['n_cohort']} vs {c['n_reference']}</td>"
                f"<td>{c['cohort_median_score']:.3f} vs {c['reference_median_score']:.3f}</td>"
                f"<td>{c['p_value']:.5f}</td><td>{c['fdr_q_value']:.5f}</td><td>{sig}</td></tr>"
            )
        enrich_html = (
            "<section><h2>Clinical Cohort Enrichment (Mann-Whitney U + BH-FDR)</h2>"
            "<table><thead><tr><th>Cohort</th><th>N (Cohort vs Ref)</th>"
            "<th>Median Score</th><th>p-value</th><th>FDR q-value</th><th>Significant</th></tr></thead>"
            f"<tbody>{''.join(rows_tr)}</tbody></table></section>"
        )

    sha_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td><code>{html.escape(v)}</code></td></tr>"
        for k, v in sorted((manifest.get("input_sha256") or {}).items())
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nebulae to Nephrons — Morphological Anomaly Discovery Report</title>
<style>
  body {{ margin: 0; padding: 32px 20px 64px; background: #f8fafc; color: #0f172a; font-family: "Segoe UI", Arial, sans-serif; line-height: 1.55; }}
  main {{ max-width: 1120px; margin: 0 auto; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 32px 36px; }}
  h1 {{ margin: 0 0 8px; font-family: Georgia, serif; font-size: 2rem; color: #0f172a; }}
  h2 {{ margin: 28px 0 12px; font-family: Georgia, serif; font-size: 1.35rem; color: #1e3a5f; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .meta-bar {{ display: flex; flex-wrap: wrap; gap: 14px; background: #f1f5f9; padding: 12px 16px; border-radius: 6px; font-size: 0.92rem; margin: 14px 0 20px; }}
  .notice {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 14px; font-size: 0.9rem; margin-bottom: 18px; }}
  .hm-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }}
  .hm-card {{ margin: 0; background: #0f172a; color: #f8fafc; padding: 12px; border-radius: 8px; text-align: center; }}
  .hm-card img {{ max-width: 100%; height: auto; image-rendering: pixelated; border-radius: 4px; }}
  .hm-card figcaption {{ margin-top: 8px; font-size: 0.85rem; }}
  .tile-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 14px; }}
  .tile-card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; background: #ffffff; }}
  .tile-head {{ font-size: 0.86rem; margin-bottom: 6px; word-break: break-all; }}
  .tile-card img {{ width: 100%; height: auto; border-radius: 4px; display: block; margin-bottom: 8px; }}
  .tile-meta {{ font-size: 0.82rem; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }}
  th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; color: #0f172a; }}
</style>
</head>
<body>
<main>
  <h1>Nebulae to Nephrons — Morphological Anomaly Discovery Report</h1>
  <div class="meta-bar">
    <span><strong>Provenance:</strong> {html.escape(str(manifest.get("data_provenance", "")))}</span>
    <span><strong>Seed:</strong> {manifest.get("seed")}</span>
    <span><strong>Slides Scanned:</strong> {manifest.get("files_scanned")}</span>
    <span><strong>Tissue Tiles Scored:</strong> {manifest.get("tissue_tiles_scored")}</span>
    <span><strong>Generated UTC:</strong> {html.escape(str(manifest.get("generated_utc", "")))}</span>
  </div>
  <div class="notice">
    <strong>Non-Clinical Research Notice:</strong> Computational pathology anomaly hypotheses generated strictly from open-access KPMP data. Not a clinical diagnostic device.
  </div>
  <section>
    <h2>Spatial Anomaly Heatmaps</h2>
    <div class="hm-grid">{''.join(heatmaps_html) or '<p>No heatmaps generated.</p>'}</div>
  </section>
  <section>
    <h2>Top Ranked Candidate Anomalous Tissue Tiles</h2>
    <div class="tile-grid">{''.join(cards_html) or '<p>No candidate tiles.</p>'}</div>
  </section>
  {enrich_html}
  <section>
    <h2>Input File Provenance (SHA-256)</h2>
    <table><thead><tr><th>Slide File</th><th>SHA-256 Digest</th></tr></thead><tbody>{sha_rows}</tbody></table>
  </section>
</main>
</body>
</html>
"""
    report_path = output_dir / "DISCOVERY_REPORT.html"
    report_path.write_text(doc, encoding="utf-8")
    return report_path
