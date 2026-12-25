"""Conservative point-in-time AMFI category reconstruction.

Prefer exact ISIN identity supplied by Upstox. Fall back to exact NSE symbol
only for sources that do not carry ISIN (for example NSE bhavcopy).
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
    """Load normalized AMFI snapshots and verify each against its manifest."""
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


def _snapshot_index(snapshot: dict[str, Any]):
    """Build independently ambiguity-checked ISIN and symbol indexes."""
    by_isin_rows: dict[str, set[str]] = {}
    by_symbol_rows: dict[str, set[tuple[str, str]]] = {}
    for row in snapshot.get("rows", []):
        symbol = str(row.get("nse_symbol") or "").strip().upper()
        isin = str(row.get("isin") or "").strip().upper()
        category = str(row.get("category") or "").strip()
        if not (len(isin) == 12 and isin.startswith("INE")) or category not in VALID_CLASSES:
            continue
        by_isin_rows.setdefault(isin, set()).add(category)
        if symbol and symbol not in {"-", "NAN", "NONE"}:
            by_symbol_rows.setdefault(symbol, set()).add((isin, category))
    ambiguous_isins = {key for key, values in by_isin_rows.items() if len(values) != 1}
    by_isin = {key: next(iter(values)) for key, values in by_isin_rows.items() if len(values) == 1}
    ambiguous_symbols = {key for key, values in by_symbol_rows.items() if len(values) != 1}
    by_symbol = {key: next(iter(values)) for key, values in by_symbol_rows.items() if len(values) == 1}
    return by_isin, ambiguous_isins, by_symbol, ambiguous_symbols


def reconstruct_point_in_time_universe(
    frame: pd.DataFrame,
    snapshots: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach PIT ISIN/category by exact ISIN where available, else exact symbol."""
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
    has_source_isin = "UPSTOX_ISIN" in out.columns
    source_isins = (
        out["UPSTOX_ISIN"].astype("string").str.strip().str.upper()
        if has_source_isin else pd.Series(pd.NA, index=out.index, dtype="string")
    )
    valid_source_isin = source_isins.str.fullmatch(r"INE[A-Z0-9]{9}", na=False)

    out["ISIN"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["MARKET_CAP_CLASS"] = pd.Series("Unverified", index=out.index, dtype="string")
    out["PIT_SNAPSHOT_ID"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["PIT_VALID_FROM"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["PIT_VALID_TO"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["PIT_MAPPING_STATUS"] = pd.Series("no_valid_snapshot", index=out.index, dtype="string")
    out["PIT_IDENTITY_METHOD"] = pd.Series("unmatched", index=out.index, dtype="string")
    out["PIT_ELIGIBLE"] = False

    prepared = []
    for snapshot in snapshots:
        start = date.fromisoformat(str(snapshot["valid_from_conservative"]))
        end = date.fromisoformat(str(snapshot["valid_to"]))
        by_isin, ambiguous_isins, by_symbol, ambiguous_symbols = _snapshot_index(snapshot)
        prepared.append((start, end, str(snapshot.get("snapshot_id")),
                         by_isin, ambiguous_isins, by_symbol, ambiguous_symbols))

    for session_date, group_indices in dates.groupby(dates).groups.items():
        idx = group_indices
        selected = [item for item in prepared if item[0] <= session_date <= item[1]]
        if len(selected) > 1:
            raise ValueError(f"Overlapping AMFI validity intervals for {session_date}")
        if not selected:
            out.loc[idx, "PIT_MAPPING_STATUS"] = "no_valid_snapshot"
            continue
        start, end, snapshot_id, by_isin, ambiguous_isins, by_symbol, ambiguous_symbols = selected[0]
        out.loc[idx, "PIT_SNAPSHOT_ID"] = snapshot_id
        out.loc[idx, "PIT_VALID_FROM"] = start.isoformat()
        out.loc[idx, "PIT_VALID_TO"] = end.isoformat()

        day_symbols = symbols.loc[idx]
        day_series = series.loc[idx]
        day_source_isins = source_isins.loc[idx]
        use_isin = valid_source_isin.loc[idx]
        mapped_categories_by_isin = day_source_isins.map(by_isin).astype("string")
        mapped_isins = day_source_isins.where(mapped_categories_by_isin.notna(), pd.NA).astype("string")
        symbol_isin_index = {key: value[0] for key, value in by_symbol.items()}
        symbol_category_index = {key: value[1] for key, value in by_symbol.items()}
        symbol_isins = day_symbols.map(symbol_isin_index).astype("string")
        symbol_categories = day_symbols.map(symbol_category_index).astype("string")

        day_isins = mapped_isins.where(use_isin, symbol_isins)
        day_categories = mapped_categories_by_isin.where(use_isin, symbol_categories)
        ambiguous_mask = (
            (use_isin & day_source_isins.isin(ambiguous_isins))
            | (~use_isin & day_symbols.isin(ambiguous_symbols))
        )
        known_mask = day_isins.notna() & ~ambiguous_mask
        out.loc[idx, "ISIN"] = day_isins
        out.loc[idx, "MARKET_CAP_CLASS"] = day_categories.fillna("Unverified")
        out.loc[idx, "PIT_IDENTITY_METHOD"] = pd.Series(
            ["upstox_isin" if flag else "exact_symbol" for flag in use_isin],
            index=idx, dtype="string"
        )
        status = pd.Series("symbol_not_in_snapshot", index=idx, dtype="string")
        status.loc[use_isin & ~day_source_isins.isin(by_isin) & ~day_source_isins.isin(ambiguous_isins)] = "isin_not_in_snapshot"
        status.loc[ambiguous_mask] = "ambiguous_identity_mapping"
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
        "method": "Exact Upstox ISIN joined to the AMFI snapshot where available; exact NSE symbol fallback only when source ISIN is absent.",
        "snapshots_available": len(snapshots),
        "rows_total": int(len(out)),
        "rows_with_isin": int(mapped.sum()),
        "rows_small_mid_eq_eligible": int(eligible.sum()),
        "rows_not_eligible": int((~eligible).sum()),
        "mapping_status_counts": status_counts,
        "identity_methods": {str(k): int(v) for k, v in out["PIT_IDENTITY_METHOD"].value_counts().items()},
        "validity_policy": "First five calendar days after each AMFI half-year data boundary are deliberately unclassified.",
        "identity_warning": "ISIN is preferred to avoid ticker-change and symbol-collision errors; ambiguous or unmatched mappings remain ineligible.",
    }
    return out, metadata
