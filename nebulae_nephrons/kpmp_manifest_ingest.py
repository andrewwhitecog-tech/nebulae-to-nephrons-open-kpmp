"""
Open-KPMP Manifest Ingestor (kpmp_manifest_ingest.py)
=====================================================
Parses CSV manifests exported from https://atlas.kpmp.org/repository
(Data Category=Pathology, Data Type=Imaging, Data Format=svs, Access=open).

HARD COMPLIANCE GUARD (NIDDK / NIH Kidney AI Challenge Rules):
  - Rejects any row whose access column is NOT explicitly "open"
    (prevents accidental ingestion of controlled-access dbGaP files).
  - Supports --dry-run, --limit N, resumable streaming download, and SHA-256 receipts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ALLOWED_FORMATS = {"svs", "tif", "tiff", "png"}


def _pick_col(row: dict[str, str], candidates: tuple[str, ...]) -> str:
    lower_map = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
    for cand in candidates:
        if cand in lower_map and lower_map[cand]:
            return lower_map[cand]
    return ""


def parse_open_kpmp_manifest(
    csv_path: Path,
    allowed_stains: set[str] | None = None,
    strict_open: bool = True,
) -> dict[str, Any]:
    """
    Parse a KPMP repository CSV manifest and keep strictly open-access imaging rows.
    If strict_open=True, raises ValueError on any row missing or violating Access=open.
    """
    accepted: list[dict[str, str]] = []
    rejected_controlled: list[dict[str, str]] = []
    skipped_format: int = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            access = _pick_col(row, ("access", "data access", "access_level")).lower()
            fmt = _pick_col(row, ("data format", "format", "file_format")).lower().lstrip(".")
            fname = _pick_col(row, ("file name", "filename", "name")) or f"kpmp_file_{idx}.{fmt or 'svs'}"
            url = _pick_col(row, ("file url", "url", "download_url", "download link"))
            stain = _pick_col(row, ("workflow type", "stain", "panel", "data type"))

            if access != "open":
                rejected_controlled.append({"row": str(idx), "file_name": fname, "access": access or "MISSING"})
                if strict_open:
                    raise ValueError(
                        f"NIDDK OPEN-DATA GUARD FAILED at row {idx} ({fname}): "
                        f"access={access!r} is not 'open'."
                    )
                continue

            if fmt and fmt not in ALLOWED_FORMATS:
                skipped_format += 1
                continue

            if allowed_stains:
                s_low = stain.lower()
                if not any(st.lower() in s_low for st in allowed_stains):
                    continue

            accepted.append({
                "file_name": fname,
                "data_format": fmt or "svs",
                "access": "open",
                "stain": stain,
                "url": url,
            })

    return {
        "manifest_path": str(csv_path),
        "parsed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accepted_open_count": len(accepted),
        "rejected_non_open_count": len(rejected_controlled),
        "skipped_non_image_format_count": skipped_format,
        "accepted": accepted,
        "rejected": rejected_controlled,
    }


def download_open_manifest(
    csv_path: Path,
    dest_dir: Path,
    limit: int = 10,
    dry_run: bool = True,
) -> dict[str, Any]:
    parsed = parse_open_kpmp_manifest(csv_path, strict_open=True)
    selected = parsed["accepted"][: max(0, limit)] if limit > 0 else parsed["accepted"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[dict[str, Any]] = []
    for item in selected:
        target = dest_dir / Path(item["file_name"]).name
        if dry_run:
            downloaded.append({"file_name": target.name, "status": "DRY_RUN_READY", "url": item["url"]})
            continue
        if not item["url"].startswith(("https://", "http://")):
            downloaded.append({"file_name": target.name, "status": "SKIPPED_NO_URL", "url": item["url"]})
            continue
        if target.is_file() and target.stat().st_size > 0:
            downloaded.append({"file_name": target.name, "status": "ALREADY_PRESENT", "bytes": target.stat().st_size})
            continue
        h = hashlib.sha256()
        total_b = 0
        req = urllib.request.Request(item["url"], headers={"User-Agent": "NorthStar-OpenKPMP-Ingest/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp, target.open("wb") as out_f:
            for chunk in iter(lambda: resp.read(1024 * 256), b""):
                out_f.write(chunk)
                h.update(chunk)
                total_b += len(chunk)
        downloaded.append({
            "file_name": target.name,
            "status": "DOWNLOADED",
            "bytes": total_b,
            "sha256": h.hexdigest(),
        })

    receipt = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": "OPEN_KPMP_ONLY",
        "dry_run": dry_run,
        "selected_count": len(selected),
        "files": downloaded,
    }
    (dest_dir / "KPMP_INGEST_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict Open-Access KPMP Manifest Ingestor")
    parser.add_argument("--manifest", required=True, type=Path, help="Path to exported atlas.kpmp.org CSV")
    parser.add_argument("--dest", required=True, type=Path, help="Destination folder for open slides")
    parser.add_argument("--limit", type=int, default=10, help="Max slides to pull (default 10)")
    parser.add_argument("--download", action="store_true", help="Actually download files (default is dry-run)")
    args = parser.parse_args()

    rec = download_open_manifest(args.manifest, args.dest, limit=args.limit, dry_run=(not args.download))
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
