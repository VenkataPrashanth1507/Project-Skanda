#!/usr/bin/env python3
"""Run the Indian cross-sectional model only after the audited-panel gate passes."""
# Keep the challenger wired into the full historical regression workflow.
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from indian_prediction_model import FEATURES, MIN_MODEL_FEATURE_COVERAGE, ModelPolicy, fit_latest_ensemble, release_gate, validate_panel, walk_forward_validate  # noqa: E402

REQUIRED = {
    "DATE", "SYMBOL", "SERIES", "ISIN", "PIT_ELIGIBLE", "PIT_MAPPING_STATUS", "MARKET_CAP_CLASS",
    "ASSET_CLASS", "CORPORATE_ACTION_ADJUSTED", "FWD5_CLOSE_TO_CLOSE", "FWD5_OPEN_TO_CLOSE",
    "DATA_PROVIDER", "DATA_RIGHTS_VERIFIED", "DATA_RIGHTS_EVIDENCE",
    "CORPORATE_ACTION_COVERAGE_VERIFIED", "CORPORATE_ACTION_HISTORICAL_SCOPE_CONFIRMED", *FEATURES,
}

def preflight(columns: set[str], rows: int, panel: pd.DataFrame | None = None) -> dict[str, Any]:
    missing = sorted(REQUIRED - columns)
    reasons = []
    value_checks: dict[str, int] = {}
    if "ISIN" not in columns:
        reasons.append("Historical per-session ISIN mapping is missing.")
    if "PIT_ELIGIBLE" not in columns or "MARKET_CAP_CLASS" not in columns:
        reasons.append("Point-in-time AMFI category eligibility is missing.")
    if "CORPORATE_ACTION_ADJUSTED" not in columns or "FWD5_CLOSE_TO_CLOSE" not in columns or "FWD5_OPEN_TO_CLOSE" not in columns:
        reasons.append("Verified corporate-action-adjusted five-session close-to-close target and next-open-to-fifth-close entry return are required.")
    if "DATA_PROVIDER" not in columns or "DATA_RIGHTS_VERIFIED" not in columns or "DATA_RIGHTS_EVIDENCE" not in columns:
        reasons.append("Provider provenance and explicit data-use rights evidence are required before model training.")
    absent_features = sorted(set(FEATURES) - columns)
    if absent_features:
        reasons.append("Required model features are missing: " + ", ".join(absent_features))
    if rows <= 0:
        reasons.append("The input panel contains no rows.")

    if panel is not None and not panel.empty:
        false_mask = pd.Series(False, index=panel.index)
        isin_ok = (
            panel["ISIN"].astype("string").str.fullmatch(r"INE[A-Z0-9]{9}", na=False)
            if "ISIN" in panel else false_mask
        )
        pit_flag_ok = (
            panel["PIT_ELIGIBLE"].astype("string").str.strip().str.lower().isin({"true", "1", "yes", "y"})
            if "PIT_ELIGIBLE" in panel else false_mask
        )
        pit_status_ok = (
            panel["PIT_MAPPING_STATUS"].astype("string").str.strip().eq("verified_small_mid_eq")
            if "PIT_MAPPING_STATUS" in panel else false_mask
        )
        pit_ok = pit_flag_ok & pit_status_ok
        adjusted_ok = (
            panel["CORPORATE_ACTION_ADJUSTED"].astype("string").str.strip().str.lower().isin({"true", "1", "yes", "y"})
            if "CORPORATE_ACTION_ADJUSTED" in panel else false_mask
        )
        small_mid_ok = (
            panel["MARKET_CAP_CLASS"].astype("string").str.strip().str.lower().isin({"small cap", "mid cap"})
            if "MARKET_CAP_CLASS" in panel else false_mask
        )
        provider_values = (
            panel["DATA_PROVIDER"].astype("string").str.strip().str.upper()
            if "DATA_PROVIDER" in panel else pd.Series("", index=panel.index, dtype="string")
        )
        provider_ok = provider_values.isin({
            "UPSTOX_HISTORICAL_CANDLE_V3", "NSE_BHAVCOPY_ARCHIVE"
        })
        upstox_rows = provider_values.eq("UPSTOX_HISTORICAL_CANDLE_V3")
        legacy_nse_rows = provider_values.eq("NSE_BHAVCOPY_ARCHIVE")
        scope_values = (
            panel["DATA_RIGHTS_SCOPE"].astype("string").str.strip().str.lower()
            if "DATA_RIGHTS_SCOPE" in panel else pd.Series("", index=panel.index, dtype="string")
        )
        rights_scope_ok = (
            (~upstox_rows | scope_values.str.contains(
                "private individual research only", regex=False, na=False
            ))
            & (upstox_rows | legacy_nse_rows)
        )
        universe_coverage_ok = (
            panel["UNIVERSE_COVERAGE_VERIFIED"].astype("string").str.strip().str.lower().isin(
                {"true", "1", "yes", "y"}
            )
            if "UNIVERSE_COVERAGE_VERIFIED" in panel else ~upstox_rows
        )
        corporate_action_coverage_ok = (
            panel["CORPORATE_ACTION_COVERAGE_VERIFIED"].astype("string").str.strip().str.lower().isin(
                {"true", "1", "yes", "y"}
            )
            if "CORPORATE_ACTION_COVERAGE_VERIFIED" in panel else ~upstox_rows
        )
        corporate_action_scope_ok = (
            panel["CORPORATE_ACTION_HISTORICAL_SCOPE_CONFIRMED"].astype("string").str.strip().str.lower().isin(
                {"true", "1", "yes", "y"}
            )
            if "CORPORATE_ACTION_HISTORICAL_SCOPE_CONFIRMED" in panel else false_mask
        )
        rights_ok = (
            panel["DATA_RIGHTS_VERIFIED"].astype("string").str.strip().str.lower().isin({"true", "1", "yes", "y"})
            if "DATA_RIGHTS_VERIFIED" in panel else false_mask
        )
        evidence_values = (
            panel["DATA_RIGHTS_EVIDENCE"].astype("string").str.strip()
            if "DATA_RIGHTS_EVIDENCE" in panel else pd.Series("", index=panel.index, dtype="string")
        )
        rights_evidence_ok = (
            evidence_values.notna()
            & evidence_values.ne("")
            & (~upstox_rows | evidence_values.eq(
                "https://upstox.com/developer/api-documentation/api-usage-policy/"
            ))
            & (upstox_rows | legacy_nse_rows)
        )
        feature_non_null = {
            column: int(
                pd.to_numeric(panel[column], errors="coerce")
                .replace([float("inf"), float("-inf")], float("nan")).notna().sum()
            )
            for column in FEATURES if column in panel
        }
        value_checks = {
            "feature_non_null_rows": feature_non_null,
            "valid_isin_rows": int(isin_ok.sum()),
            "pit_eligible_rows": int(pit_ok.sum()),
            "verified_pit_status_rows": int(pit_status_ok.sum()),
            "small_mid_cap_rows": int(small_mid_ok.sum()),
            "corporate_action_adjusted_rows": int(adjusted_ok.sum()),
            "non_null_5session_close_to_close_target_rows": int(pd.to_numeric(panel["FWD5_CLOSE_TO_CLOSE"], errors="coerce").notna().sum()) if "FWD5_CLOSE_TO_CLOSE" in panel else 0,
            "non_null_5session_open_entry_return_rows": int(pd.to_numeric(panel["FWD5_OPEN_TO_CLOSE"], errors="coerce").notna().sum()) if "FWD5_OPEN_TO_CLOSE" in panel else 0,
            "upstox_provider_rows": int(upstox_rows.sum()),
            "legacy_nse_provider_rows": int(legacy_nse_rows.sum()),
            "nse_bhavcopy_provider_rows": int(legacy_nse_rows.sum()),
            "data_rights_verified_rows": int(rights_ok.sum()),
            "data_rights_evidence_rows": int(rights_evidence_ok.sum()),
            "private_use_scope_rows": int(rights_scope_ok.sum()),
            "complete_upstox_universe_rows": int(universe_coverage_ok.sum()),
            "verified_corporate_action_coverage_rows": int(corporate_action_coverage_ok.sum()),
            "corporate_action_historical_scope_confirmed_rows": int(corporate_action_scope_ok.sum()),
        }
        if not isin_ok.any():
            reasons.append("ISIN column exists but contains no valid Indian ISIN values.")
        if not pit_ok.any():
            reasons.append("No rows are marked PIT_ELIGIBLE by a verified point-in-time universe join.")
        if not small_mid_ok.any():
            reasons.append("No rows have verified Small Cap or Mid Cap classification.")
        if not provider_ok.all():
            reasons.append("Every training row must originate from authenticated Upstox Historical Candle V3 or the official NSE historical Bhavcopy archive; other providers are disabled.")
        if not rights_ok.all() or not rights_evidence_ok.all() or not rights_scope_ok.all():
            reasons.append("Every training row must carry the Upstox private-use policy URL and the private individual research scope. Public display and redistribution are prohibited.")
        if not universe_coverage_ok.all():
            reasons.append("The historical AMFI Small/Mid ISIN union is incomplete: every requested ISIN must have a non-empty Upstox candle response.")
        if not corporate_action_coverage_ok.all():
            reasons.append("Upstox corporate-action requests or price-relevant event normalization are incomplete for the admitted security set.")
        if not adjusted_ok.any():
            reasons.append("No rows are positively flagged as corporate-action-adjusted.")
        empty_features = [name for name, count in feature_non_null.items() if count == 0]
        if empty_features:
            reasons.append("Required features contain no usable values: " + ", ".join(empty_features))
        target_ok = (
            pd.to_numeric(panel["FWD5_OPEN_TO_CLOSE"], errors="coerce")
            .replace([float("inf"), float("-inf")], float("nan")).notna()
            if "FWD5_OPEN_TO_CLOSE" in panel else false_mask
        )
        eligible_label_rows = isin_ok & pit_ok & small_mid_ok & adjusted_ok & target_ok
        value_checks["eligible_identity_adjusted_target_rows"] = int(eligible_label_rows.sum())
        value_checks["eligible_label_sessions"] = int(
            pd.to_datetime(panel.loc[eligible_label_rows, "DATE"], errors="coerce").nunique()
        ) if "DATE" in panel else 0

        feature_matrix = pd.DataFrame({
            name: pd.to_numeric(panel[name], errors="coerce")
            .replace([float("inf"), float("-inf")], float("nan"))
            for name in FEATURES if name in panel
        }, index=panel.index)
        if len(feature_matrix.columns) == len(FEATURES):
            row_feature_coverage = feature_matrix.notna().sum(axis=1) / float(len(FEATURES))
            coverage_ok = row_feature_coverage >= MIN_MODEL_FEATURE_COVERAGE
        else:
            row_feature_coverage = pd.Series(0.0, index=panel.index)
            coverage_ok = pd.Series(False, index=panel.index)
        model_eligible_rows = (
            eligible_label_rows & provider_ok & rights_ok & rights_evidence_ok & rights_scope_ok
            & universe_coverage_ok & corporate_action_coverage_ok & coverage_ok
        )
        value_checks["minimum_model_feature_coverage"] = MIN_MODEL_FEATURE_COVERAGE
        value_checks["model_feature_coverage_rows"] = int(coverage_ok.sum())
        value_checks["model_eligible_rows"] = int(model_eligible_rows.sum())
        value_checks["model_eligible_sessions"] = int(
            pd.to_datetime(panel.loc[model_eligible_rows, "DATE"], errors="coerce").nunique()
        ) if "DATE" in panel else 0

        if not eligible_label_rows.any():
            reasons.append("No rows simultaneously pass ISIN, point-in-time Small/Mid-cap, corporate-action and forward-target checks.")
        if not coverage_ok.any():
            reasons.append(
                f"No training rows meet the minimum {MIN_MODEL_FEATURE_COVERAGE:.0%} feature-coverage requirement."
            )
        required_sessions = (
            ModelPolicy().min_train_sessions + ModelPolicy().embargo_sessions
            + ModelPolicy().min_test_sessions
        )
        if model_eligible_rows.any() and value_checks["model_eligible_sessions"] < required_sessions:
            reasons.append(
                "Insufficient rights-cleared, corporate-action-adjusted, point-in-time and feature-complete sessions: "
                f"{value_checks['model_eligible_sessions']} available; {required_sessions} required."
            )

    if panel is None:
        reasons.append("Provider identity and the published private-use policy scope must be present on actual panel rows before model training.")
    if missing or rows <= 0 or reasons:
        return {
            "ready": False,
            "missing_columns": missing,
            "value_checks": value_checks,
            "reasons": reasons or ["Required model-panel schema is incomplete."],
        }
    return {"ready": True, "missing_columns": [], "value_checks": value_checks, "reasons": []}

def run(panel_path: Path, output_path: Path) -> dict[str, Any]:
    if not panel_path.is_file():
        result = {
            "schema_version": 1, "status": "blocked_missing_panel", "training_started": False,
            "rows_seen": 0, "eligible_rows": 0, "metrics": None, "candidates": [],
            "walk_forward": {}, "latest_fit": {},
            "release_gate": {"ready": False, "reasons": ["Audited price panel file is missing."]},
            "probabilities_allowed": False, "predicted_returns_allowed": False,
            "reasons": ["Audited price panel file is missing."],
        }
    else:
        panel = pd.read_csv(panel_path) if panel_path.suffix.lower() == ".csv" else pd.read_parquet(panel_path)
        gate = preflight(set(panel.columns), len(panel), panel)
        if not gate["ready"]:
            result = {
                "schema_version": 1, "status": "blocked_data_quality", "training_started": False,
                "rows_seen": int(len(panel)), "eligible_rows": 0, "metrics": None, "candidates": [],
                "walk_forward": {}, "latest_fit": {},
                "release_gate": {"ready": False, "reasons": gate.get("reasons", [])},
                "probabilities_allowed": False, "predicted_returns_allowed": False,
                **gate,
            }
        else:
            eligible = validate_panel(panel)
            if eligible.empty:
                result = {
                    "schema_version": 1, "status": "blocked_no_eligible_rows", "training_started": False,
                    "rows_seen": int(len(panel)), "eligible_rows": 0, "metrics": None, "candidates": [],
                    "walk_forward": {}, "latest_fit": {},
                    "release_gate": {"ready": False, "reasons": ["No rows passed strict identity, point-in-time and adjustment gates."]},
                    "probabilities_allowed": False, "predicted_returns_allowed": False,
                    "reasons": ["No rows passed strict identity, point-in-time and adjustment gates."],
                }
            else:
                policy = ModelPolicy()
                metrics = walk_forward_validate(eligible, policy)
                fit = fit_latest_ensemble(eligible, policy)
                method = metrics.get("methods", {}).get("ensemble", {})
                test_sessions = int(method.get("test_sessions", 0))
                universe_audited = (
                    panel["UNIVERSE_COVERAGE_VERIFIED"].astype("string").str.strip().str.lower().isin(
                        {"true", "1", "yes", "y"}
                    ).all()
                    if "UNIVERSE_COVERAGE_VERIFIED" in panel else False
                )
                corporate_action_scope_confirmed = (
                    panel["CORPORATE_ACTION_HISTORICAL_SCOPE_CONFIRMED"].astype("string").str.strip().str.lower().isin(
                        {"true", "1", "yes", "y"}
                    ).all()
                    if "CORPORATE_ACTION_HISTORICAL_SCOPE_CONFIRMED" in panel else False
                )
                release = release_gate(
                    point_in_time_universe_audited=bool(universe_audited),
                    corporate_actions_adjusted=bool(corporate_action_scope_confirmed),
                    out_of_sample_sessions=test_sessions,
                    beats_best_baseline=bool(method.get("beats_best_baseline_gross", False)),
                    beats_best_baseline_top5pct_recall=bool(
                        method.get("beats_best_baseline_top5pct_recall", False)
                    ),
                    locked_holdout_passed=False,
                    # Upstox's published policy authorizes private research. Historical
                    # corporate-action scope and the locked holdout remain independent
                    # release gates.
                    data_rights_verified=True,
                    expected_returns_validated=False,
                    calibrated_probabilities_passed=False,
                )
                fit_completed = (
                    metrics.get("status") == "evaluated"
                    and fit.get("status") == "research_rank_only"
                )
                result = {
                    "schema_version": 1,
                    "status": (
                        "evaluated_not_promoted" if fit_completed
                        else metrics.get("status") if metrics.get("status") != "evaluated"
                        else fit.get("status", "blocked_latest_fit")
                    ),
                    "training_started": bool(fit_completed), "rows_seen": int(len(panel)),
                    "eligible_rows": int(len(eligible)), "walk_forward": metrics,
                    "latest_fit": fit, "release_gate": release,
                    "expected_returns_allowed": bool(release.get("expected_returns_allowed", False)),
                    "probabilities_allowed": bool(release.get("probabilities_allowed", False)),
                    "predicted_returns_allowed": bool(release.get("expected_returns_allowed", False)),
                    "note": (
                        "Research-only fit. Upstox's corporate-actions endpoint does not document its historical start date, "
                        "so historical action scope is not confirmed; locked holdout and execution-cost gates also remain mandatory. "
                        "Predicted returns and calibrated probabilities stay disabled."
                    ),
                }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"], "training_started": result["training_started"],
        "rows_seen": result.get("rows_seen", 0), "eligible_rows": result.get("eligible_rows", 0),
        "reasons": result.get("reasons", []), "report": str(output_path),
    }, ensure_ascii=False, indent=2))
    return result

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=ROOT / "build" / "athena-audit" / "price_panel_audit.parquet", help="Audited panel in CSV or Parquet format.")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "athena-audit" / "model_training_report.json")
    args = parser.parse_args()
    run(args.panel, args.output)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
