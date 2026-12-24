"""Conservative point-in-time AMFI category reconstruction by exact NSE symbol.

NSE full bhavcopy does not contain ISIN. This module joins each historical
session only to the AMFI snapshot whose conservative validity interval covers
that session. It never uses the current category retrospectively.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

VALID_CLASSES = {"Large Cap", "Mid Cap", "Small Cap"}
ELIGIBLE_CLASSES = {"Mid Cap", "Small Cap"}


def load_amfi_snapshots(root: Path) -> list[dict[str, Any]]:
    """Load normalized AMFI snapshots named by their verified manifest."""
    root = Path(root)
    manifest_path = root / "data" / "amfi_history" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshots: list[dict[str, Any]] = []
    for item in manifest.get("snapshots", []):
        snapshot_id = str(item.get("snapshot_id") or "")
        payload_path = root / "data" / "amfi_history" / (snapshot_id + ".json")
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        if payload.get("snapshot_id") != snapshot_id:
            raise ValueError(f"AMFI snapshot id mismatch: {snapshot_id}")
        if payload.get("sha256") != item.get("sha256"):
            raise ValueError(f"AMFI snapshot digest mismatch: {snapshot_id}")
        if payload.get("valid_from_conservative") != item.get("valid_from_conservative"):
            raise ValueError(f"AMFI snapshot validity mismatch: {snapshot_id}")
        if payload.get("valid_to") != item.get("valid_to"):
            raise ValueError(f"AMFI snapshot end date mismatch: {snapshot_id}")
        rows = payload.get("rows")
        if not isinstance(rows, list) or len(rows) != int(item.get("row_count", -1)):
            raise ValueError(f"AMFI snapshot row count mismatch: {snapshot_id}")
        snapshots.append(payload)
    if not snapshots:
        raise ValueError("No AMFI point-in-time snapshots are available")
    snapshots.sort(key=lambda x: str(x["valid_from_conservative"]))
    return snapshots


def _snapshot_index(snapshot: dict[str, Any]) -> tuple[dict[str, tuple[str, str]], set[str]]:
    """Return unique symbol mappings plus a set of ambiguous NSE symbols."""
    grouped: dict[str, set[tuple[str, str]]] = {}
    for row in snapshot.get("rows", []):
        symbol = str(row.get("nse_symbol") or "").strip().upper()
        isin = str(row.get("isin") or "").strip().upper()
        category = str(row.get("category") or "").strip()
        if not symbol or symbol in {"-", "NAN", "NONE"}:
            continue
        if not (len(isin) == 12 and isin.startswith("INE")):
            continue
        if category not in VALID_CLASSES:
            continue
        grouped.setdefault(symbol, set()).add((isin, category))
    ambiguous = {symbol for symbol, identities in grouped.items() if len(identities) != 1}
    unique = {
        symbol: next(iter(identities))
        for symbol, identities in grouped.items()
        if len(identities) == 1
    }
    return unique, ambiguous


def reconstruct_point_in_time_universe(
    frame: pd.DataFrame,
    snapshots: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach conservative PIT ISIN/category values to DATE/SYMBOL/SERIES rows."""
    required = {"DATE", "SYMBOL", "SERIES"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("PIT join input missing: " + ", ".join(sorted(missing)))
    if not snapshots:
        raise ValueError("At least one AMFI snapshot is required")

    out = frame.copy()
    dates = pd.to_datetime(out["DATE"], errors="coerce").dt.date
    if dates.isna().any():
        raise ValueError("PIT join contains invalid dates")
    symbols = out["SYMBOL"].astype("string").str.strip().str.upper()
    series = out["SERIES"].astype("string").str.strip().str.upper()

    out["ISIN"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["MARKET_CAP_CLASS"] = pd.Series("Unverified", index=out.index, dtype="string")
    out["PIT_SNAPSHOT_ID"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["PIT_VALID_FROM"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["PIT_VALID_TO"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["PIT_MAPPING_STATUS"] = pd.Series("no_valid_snapshot", index=out.index, dtype="string")
    out["PIT_ELIGIBLE"] = False

    prepared = []
    for snapshot in snapshots:
        start = date.fromisoformat(str(snapshot["valid_from_conservative"]))
        end = date.fromisoformat(str(snapshot["valid_to"]))
        mapping, ambiguous = _snapshot_index(snapshot)
        prepared.append((start, end, str(snapshot.get("snapshot_id")), mapping, ambiguous))

    for session_date, group_indices in dates.groupby(dates).groups.items():
        idx = group_indices
        selected = [item for item in prepared if item[0] <= session_date <= item[1]]
        if len(selected) > 1:
            raise ValueError(f"Overlapping AMFI validity intervals for {session_date}")
        if not selected:
            out.loc[idx, "PIT_MAPPING_STATUS"] = "no_valid_snapshot"
            continue
        start, end, snapshot_id, mapping, ambiguous = selected[0]
        out.loc[idx, "PIT_SNAPSHOT_ID"] = snapshot_id
        out.loc[idx, "PIT_VALID_FROM"] = start.isoformat()
        out.loc[idx, "PIT_VALID_TO"] = end.isoformat()

        day_symbols = symbols.loc[idx]
        day_series = series.loc[idx]
        isin_map = {symbol: identity[0] for symbol, identity in mapping.items()}
        category_map = {symbol: identity[1] for symbol, identity in mapping.items()}
        day_isins = day_symbols.map(isin_map).astype("string")
        day_categories = day_symbols.map(category_map).astype("string")
        ambiguous_mask = day_symbols.isin(ambiguous)
        known_mask = day_isins.notna() & ~ambiguous_mask

        out.loc[idx, "ISIN"] = day_isins
        out.loc[idx, "MARKET_CAP_CLASS"] = day_categories.fillna("Unverified")
        status = pd.Series("symbol_not_in_snapshot", index=idx, dtype="string")
        status.loc[ambiguous_mask] = "ambiguous_symbol_mapping"
        status.loc[known_mask & day_series.ne("EQ")] = "not_mainboard_eq"
        status.loc[known_mask & day_series.eq("EQ") & day_categories.isin(ELIGIBLE_CLASSES)] = "verified_small_mid_eq"
        status.loc[known_mask & day_series.eq("EQ") & ~day_categories.isin(ELIGIBLE_CLASSES)] = "not_small_mid_cap"
        out.loc[idx, "PIT_MAPPING_STATUS"] = status
        eligible = known_mask & day_series.eq("EQ") & day_categories.isin(ELIGIBLE_CLASSES)
        out.loc[idx, "PIT_ELIGIBLE"] = eligible.astype(bool)

    status_counts = {
        str(value): int(count)
        for value, count in out["PIT_MAPPING_STATUS"].value_counts(dropna=False).items()
    }
    eligible = out["PIT_ELIGIBLE"].fillna(False).astype(bool)
    mapped = out["ISIN"].notna()
    metadata = {
        "method": "Exact NSE SYMBOL joined to the AMFI snapshot whose conservative validity interval contains the exchange session.",
        "snapshots_available": len(snapshots),
        "rows_total": int(len(out)),
        "rows_with_isin": int(mapped.sum()),
        "rows_small_mid_eq_eligible": int(eligible.sum()),
        "rows_not_eligible": int((~eligible).sum()),
        "mapping_status_counts": status_counts,
        "validity_policy": "First five calendar days after each AMFI half-year data boundary are deliberately unclassified.",
        "identity_warning": "NSE full bhavcopy has no ISIN field. Exact symbol joins with ambiguous/unmatched identities remain unverified; no current-symbol mapping is applied retrospectively.",
    }
    return out, metadata
