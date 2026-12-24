"""High-recall, independent-agent discovery ensemble for NSE cash equities.

This module produces a transparent research ranking, not a trained prediction
probability. Each agent is scored independently; correlated agents are grouped
into four evidence families before aggregation and evidence counting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from types import SimpleNamespace


AGENT_NAMES = (
    "Momentum",
    "Volume ignition",
    "Breakout",
    "Turnover ignition",
    "Early reversal",
    "Emerging trend",
)

# Prevent correlated indicators from masquerading as independent confirmation.
EVIDENCE_GROUPS = {
    "Momentum": "Price trend",
    "Emerging trend": "Price trend",
    "Volume ignition": "Participation",
    "Turnover ignition": "Participation",
    "Breakout": "Breakout structure",
    "Early reversal": "Reversal structure",
}


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[name], errors="coerce")


def _pct_rank(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    ranked = values.rank(pct=True)
    return ranked.fillna(0.0).clip(0.0, 1.0)


def build_discovery_ensemble(active: pd.DataFrame, record_fn, limit: int = 50) -> list[dict]:
    """Return a high-recall union ranked by an uncalibrated ensemble score.

    Agent scores are cross-sectional percentiles on the eligible universe.
    Non-triggered agents contribute zero; positive evidence is counted once
    per independent agent family. Missing data never counts as evidence.
    """
    if active.empty:
        return []

    frame = active.copy()
    ret1, ret5, ret20 = (_numeric(frame, c) for c in ("RET1", "RET5", "RET20"))
    relvol, relturn = (_numeric(frame, c) for c in ("REL_VOL20", "REL_TURN20"))
    breakout = _numeric(frame, "BREAK20").eq(1)
    high, low, close = (_numeric(frame, c) for c in ("HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE"))
    day_range = (high - low).where((high - low) > 0)
    close_location = ((close - low) / day_range).clip(0, 1)

    masks = {
        "Momentum": ret1.gt(0) & ret5.gt(0),
        "Volume ignition": ret1.gt(0) & relvol.ge(1.25),
        "Breakout": breakout,
        "Turnover ignition": ret1.gt(0) & relturn.ge(1.25),
        # This is a price-action proxy, not proof of a technical support reclaim.
        "Early reversal": ret1.gt(0) & ret5.lt(0) & close_location.ge(0.70),
        "Emerging trend": ret1.gt(0) & ret5.gt(0) & ret20.gt(0),
    }
    scores = {
        "Momentum": (_pct_rank(ret1) + _pct_rank(ret5)) / 2,
        "Volume ignition": _pct_rank(np.log1p(relvol.clip(lower=0))),
        "Breakout": (_pct_rank(ret1) + _pct_rank(np.log1p(relvol.clip(lower=0)))) / 2,
        "Turnover ignition": _pct_rank(np.log1p(relturn.clip(lower=0))),
        "Early reversal": (_pct_rank(ret1) + _pct_rank(close_location)) / 2,
        "Emerging trend": (_pct_rank(ret1) + _pct_rank(ret5) + _pct_rank(ret20)) / 3,
    }

    triggered = pd.DataFrame({name: mask.fillna(False) for name, mask in masks.items()}, index=frame.index)
    score_frame = pd.DataFrame({
        name: scores[name].where(triggered[name], 0.0) for name in AGENT_NAMES
    }, index=frame.index)
    group_masks = {
        group: triggered[[agent for agent in AGENT_NAMES if EVIDENCE_GROUPS[agent] == group]].any(axis=1)
        for group in dict.fromkeys(EVIDENCE_GROUPS.values())
    }
    group_scores = {}
    for group in group_masks:
        members = [agent for agent in AGENT_NAMES if EVIDENCE_GROUPS[agent] == group]
        member_scores = score_frame[members].where(triggered[members])
        group_scores[group] = member_scores.mean(axis=1).fillna(0.0).where(group_masks[group], 0.0)
    group_score_frame = pd.DataFrame(group_scores, index=frame.index)
    evidence_count = pd.DataFrame(group_masks, index=frame.index).sum(axis=1).astype(int)
    candidate_mask = evidence_count.gt(0)
    ensemble_score = group_score_frame.sum(axis=1).div(evidence_count.replace(0, np.nan)).fillna(0.0) * 100.0

    frame["__ENSEMBLE_SCORE"] = ensemble_score
    frame["__EVIDENCE_COUNT"] = evidence_count
    frame["__CANDIDATE"] = candidate_mask
    frame["__AGENT_SCORES"] = score_frame.to_dict(orient="records")
    frame["__AGENT_NAMES"] = [
        [name for name in AGENT_NAMES if bool(triggered.at[idx, name])]
        for idx in frame.index
    ]

    results = []
    ordered = frame.loc[candidate_mask].sort_values(
        ["__ENSEMBLE_SCORE", "__EVIDENCE_COUNT", "RET1"],
        ascending=[False, False, False],
        na_position="last",
    ).head(limit)
    for idx, row in ordered.iterrows():
        item = record_fn(SimpleNamespace(**row.to_dict()))
        agents = row["__AGENT_NAMES"]
        evidence_families = list(dict.fromkeys(EVIDENCE_GROUPS[name] for name in agents))
        agent_scores = row["__AGENT_SCORES"]
        item["score"] = round(float(row["__ENSEMBLE_SCORE"]), 2)
        item["ensembleScore"] = item["score"]
        item["scoreType"] = "Uncalibrated cross-sectional discovery score (0-100)"
        item["evidenceComponents"] = int(row["__EVIDENCE_COUNT"])
        item["evidenceFamilies"] = evidence_families
        item["evidenceAgents"] = agents
        item["agentScores"] = {
            name: round(float(agent_scores[name]) * 100, 2) for name in AGENT_NAMES
        }
        item["signalTypes"] = agents
        item["rationale"] = [
            {
                "Momentum": "Positive 1-session and 5-session returns.",
                "Volume ignition": "Positive 1-session return with relative volume at least 1.25× its prior-session baseline.",
                "Breakout": "Closed above the prior 20-session high.",
                "Turnover ignition": "Positive 1-session return with relative turnover at least 1.25× its prior-session baseline.",
                "Early reversal": "Positive 1-session return after a negative 5-session return, with a strong close-location proxy.",
                "Emerging trend": "Positive 1-, 5- and 20-session returns.",
            }[name]
            for name in agents
        ]
        item["riskFlags"] = []
        if item.get("liquidity") in {"Very thin", "Thin", "Very thin liquidity", "Thin liquidity"}:
            item["riskFlags"].append("Thin liquidity")
        if item.get("series") == "BZ":
            item["riskFlags"].append("BZ trade-to-trade series: research visibility only")
        if item.get("ret1") is not None and item["ret1"] >= 8:
            item["riskFlags"].append("Sharp one-session move: continuation and exhaustion both possible")
        if item.get("relVol") is None or item.get("relTurn") is None:
            item["riskFlags"].append("Activity baseline incomplete")

        turnover = item.get("medianTurnover")
        if item.get("series") == "BZ":
            tier = "Tier 3 · Radar only"
        elif item["score"] >= 70 and len(evidence_families) >= 4 and turnover is not None and turnover >= 5:
            tier = "Tier 1 · Exceptional"
        elif item["score"] >= 45 and len(evidence_families) >= 2 and turnover is not None and turnover >= 0.25:
            tier = "Tier 2 · Speculative"
        else:
            tier = "Tier 3 · Radar only"
        item["candidateTier"] = tier
        # User-selected operating mode is research-only. No tier is executable.
        item["paperTradeEligible"] = False
        item["tradeabilityStatus"] = "Not assessed for execution · research mode"
        item["requiredControls"] = [
            "Verify point-in-time AMFI category and NSE symbol/ISIN mapping",
            "Check official price band, surveillance and corporate actions",
            "Obtain spread/depth data before any future execution assessment",
            "Validate gap risk and realistic exit feasibility",
        ]
        results.append(item)
    return results
