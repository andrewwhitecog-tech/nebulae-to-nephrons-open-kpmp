"""
Statistical Clinical Enrichment Evaluator (clinical_enrichment.py)
==================================================================
Tests whether discovered morphological anomaly scores are significantly enriched
in specific open-KPMP clinical cohorts (e.g., AKI or CKD vs Healthy Reference)
using non-parametric Mann-Whitney U tests with Benjamini-Hochberg FDR correction.

Strictly non-clinical computational discovery validation on open KPMP metadata.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_vals = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m, 0, -1):
        orig_idx, p = indexed[rank_rev - 1]
        adj = min(running_min, (p * m) / rank_rev)
        running_min = adj
        q_vals[orig_idx] = round(min(1.0, max(0.0, adj)), 6)
    return q_vals


def evaluate_cohort_enrichment(
    slide_scores: dict[str, float],
    slide_cohorts: dict[str, str],
    reference_label: str = "Healthy Reference",
) -> dict[str, Any]:
    """
    Compare slide-level anomaly scores (e.g., top-5% tile anomaly score per slide)
    for every non-reference cohort against `reference_label` via Mann-Whitney U
    with Benjamini-Hochberg FDR correction.
    """
    ref_vals = [
        float(score)
        for sid, score in slide_scores.items()
        if slide_cohorts.get(sid) == reference_label
    ]
    if len(ref_vals) < 2:
        raise ValueError(f"Need at least 2 slides in reference cohort {reference_label!r} (got {len(ref_vals)})")

    other_labels = sorted({c for sid, c in slide_cohorts.items() if sid in slide_scores and c != reference_label})
    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    for label in other_labels:
        vals = [float(score) for sid, score in slide_scores.items() if slide_cohorts.get(sid) == label]
        if len(vals) < 2:
            continue
        stat, pval = mannwhitneyu(vals, ref_vals, alternative="two-sided")
        raw_ps.append(float(pval))
        rows.append({
            "cohort": label,
            "n_cohort": len(vals),
            "n_reference": len(ref_vals),
            "cohort_median_score": round(float(np.median(vals)), 4),
            "reference_median_score": round(float(np.median(ref_vals)), 4),
            "effect_delta_median": round(float(np.median(vals) - np.median(ref_vals)), 4),
            "mann_whitney_u": round(float(stat), 4),
            "p_value": round(float(pval), 6),
        })

    q_vals = benjamini_hochberg(raw_ps)
    for r, q in zip(rows, q_vals):
        r["fdr_q_value"] = q
        r["significant_fdr_05"] = bool(q < 0.05)

    return {
        "reference_cohort": reference_label,
        "comparisons": rows,
    }


def load_clinical_cohorts_csv(csv_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            low = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            sid = low.get("file name") or low.get("slide_id") or low.get("source_file") or ""
            cohort = low.get("cohort") or low.get("disease_category") or low.get("enrollment_category") or ""
            if sid and cohort:
                out[sid] = cohort
    return out
