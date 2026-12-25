"""Auditable corporate-action adjustment factors for Athena.

Raw candles are never mutated. This module builds a separate adjusted view.
It deliberately refuses to infer ratio direction from provider strings such as
"2:1": a verified source must provide event-specific explicit share counts
and source evidence before an adjustment can be applied.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date
from typing import Any, Iterable

import pandas as pd


PRICE_COLUMNS = ("OPEN", "HIGH", "LOW", "CLOSE")
SHARE_RATIO_TYPES = {"bonus", "split", "rights"}


@dataclass(frozen=True)
class AdjustmentDecision:
    isin: str
    ex_date: str
    event_type: str
    status: str
    price_factor: float | None
    volume_factor: float | None
    reason: str
    source_ids: tuple[str, ...] = ()


def _positive_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 and pd.notna(number) else None


def split_price_continuity_ok(
    previous_close: float,
    ex_date_open: float,
    lower_ratio: float = 0.6,
    upper_ratio: float = 1.6,
) -> bool:
    """Heuristic continuity check, not a price adjustment or coverage proof.

    Upstox support has stated that daily historical candles are split-adjusted,
    while the current V3 API reference does not specify the adjustment basis.
    Large ex-date discontinuities are treated as unresolved and excluded.
    """
    previous = _positive_number(previous_close)
    opening = _positive_number(ex_date_open)
    if previous is None or opening is None:
        return False
    ratio = opening / previous
    return lower_ratio <= ratio <= upper_ratio


def _event_factor(event: dict[str, Any], previous_close: float) -> tuple[float, float | None]:
    """Return (historical-price multiplier, historical-volume multiplier).

    Explicit normalized fields are required. No source-specific ratio string is
    interpreted here. A price factor below one scales pre-event prices down.
    """
    kind = str(event.get("event_type", "")).strip().lower()
    if kind in {"bonus", "split"}:
        old = _positive_number(event.get("old_shares"))
        new = _positive_number(event.get("new_shares"))
        if old is None or new is None:
            raise ValueError("explicit old_shares and new_shares are required")
        new_total = old + new if kind == "bonus" else new
        factor = old / new_total
        return factor, 1.0 / factor
    if kind == "dividend":
        cash = event.get("cash_amount_per_share")
        try:
            cash = float(cash)
        except (TypeError, ValueError):
            raise ValueError("cash_amount_per_share is required")
        if cash <= 0 or cash >= previous_close:
            raise ValueError("dividend amount must be positive and below previous close")
        return (previous_close - cash) / previous_close, None
    if kind == "rights":
        old = _positive_number(event.get("old_shares"))
        new = _positive_number(event.get("new_shares"))
        subscription = _positive_number(event.get("subscription_price"))
        if old is None or new is None or subscription is None:
            raise ValueError("rights require old_shares, new_shares and subscription_price")
        terp = (old * previous_close + new * subscription) / (old + new)
        return terp / previous_close, (old + new) / old
    raise ValueError(f"unsupported event_type: {kind or 'missing'}")


def build_adjustment_decisions(
    events: Iterable[dict[str, Any]],
    previous_closes: dict[tuple[str, str], float],
) -> list[AdjustmentDecision]:
    """Calculate factors only for independently verified normalized events.

    Required provenance: either an independently verified source or the
    authenticated Upstox Company Fundamentals API, a non-empty source_ids list,
    explicit normalized share counts for share events, and a prior close.
    """
    decisions: list[AdjustmentDecision] = []
    for event in events:
        isin = str(event.get("isin", "")).strip().upper()
        event_type = str(event.get("event_type", "")).strip().lower()
        try:
            ex_date = date.fromisoformat(str(event.get("ex_date", ""))).isoformat()
        except ValueError:
            ex_date = ""
        sources = tuple(sorted({str(x).strip() for x in event.get("source_ids", []) if str(x).strip()}))
        if not isin or len(isin) != 12 or not ex_date:
            decisions.append(AdjustmentDecision(isin, ex_date, event_type, "rejected", None, None, "invalid ISIN or ex_date", sources))
            continue
        if event.get("source_status") not in {"independently_verified", "upstox_official_api_verified"} or not sources:
            decisions.append(AdjustmentDecision(isin, ex_date, event_type, "unverified", None, None, "authenticated provider provenance and source_ids are required", sources))
            continue
        if event_type in SHARE_RATIO_TYPES and event.get("ratio_semantics") != "normalized_old_to_new":
            decisions.append(AdjustmentDecision(isin, ex_date, event_type, "unverified", None, None, "ratio direction and event-specific share semantics have not been normalized", sources))
            continue
        previous_close = _positive_number(previous_closes.get((isin, ex_date)))
        if previous_close is None:
            decisions.append(AdjustmentDecision(isin, ex_date, event_type, "unverified", None, None, "verified prior-session close is missing", sources))
            continue
        try:
            price_factor, volume_factor = _event_factor(event, previous_close)
        except ValueError as exc:
            decisions.append(AdjustmentDecision(isin, ex_date, event_type, "unverified", None, None, str(exc), sources))
            continue
        decisions.append(AdjustmentDecision(isin, ex_date, event_type, "verified", price_factor, volume_factor, "factor calculated from normalized event terms", sources))
    return decisions


def apply_adjustments(
    candles: pd.DataFrame,
    decisions: Iterable[AdjustmentDecision],
    *,
    include_dividends: bool = False,
) -> pd.DataFrame:
    """Return a new backward-adjusted OHLCV frame; leave input unchanged.

    Events affect sessions strictly before their ex-date. Dividends are
    excluded by default because price-only and total-return targets must not be
    silently mixed. Set include_dividends=True only for a total-return series.
    """
    required = {"ISIN", "DATE", *PRICE_COLUMNS, "VOLUME"}
    missing = required - set(candles.columns)
    if missing:
        raise ValueError(f"candle frame missing columns: {sorted(missing)}")
    out = candles.copy(deep=True)
    out["DATE"] = pd.to_datetime(out["DATE"], errors="raise").dt.normalize()
    out["ADJUSTMENT_FACTOR"] = 1.0
    out["VOLUME_ADJUSTMENT_FACTOR"] = 1.0
    verified = [d for d in decisions if d.status == "verified"]
    for isin, group in out.groupby("ISIN", sort=False):
        price_factor = pd.Series(1.0, index=group.index)
        volume_factor = pd.Series(1.0, index=group.index)
        for decision in verified:
            if decision.isin != str(isin).upper():
                continue
            if decision.event_type == "dividend" and not include_dividends:
                continue
            mask = group["DATE"] < pd.Timestamp(decision.ex_date)
            if mask.any():
                price_factor.loc[mask.index[mask]] *= float(decision.price_factor)
                if decision.volume_factor is not None:
                    volume_factor.loc[mask.index[mask]] *= float(decision.volume_factor)
        out.loc[group.index, "ADJUSTMENT_FACTOR"] = price_factor
        out.loc[group.index, "VOLUME_ADJUSTMENT_FACTOR"] = volume_factor
    for column in PRICE_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="raise") * out["ADJUSTMENT_FACTOR"]
    out["VOLUME"] = pd.to_numeric(out["VOLUME"], errors="raise") * out["VOLUME_ADJUSTMENT_FACTOR"]
    return out


def decisions_as_records(decisions: Iterable[AdjustmentDecision]) -> list[dict[str, Any]]:
    return [asdict(item) for item in decisions]
