"""Leakage-aware ML challengers for five-session Indian cash-equity ranking.

This module consumes a separately prepared, audited panel. It does not create
corporate-action-adjusted labels or point-in-time AMFI memberships itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

IDENTITY = ["DATE", "SYMBOL", "SERIES", "ISIN"]
# NSE-only features. DELIVERY_PREMIUM is not present in the current UDiFF
# normalized archive, sector classifications are not historically certified,
# and official NIFTY/VIX time series are not yet ingested. Use explicitly named
# universe/cap-bucket proxies rather than fabricating those unavailable inputs.
FEATURES = [
    "RET1", "RET3", "RET5", "RET10", "RET20", "RET60", "REL_VOL20",
    "REL_TURN20", "BREAK20", "CLOSE_LOCATION", "RSI14", "MACD_HIST",
    "ATR_PCT", "BB_ZSCORE", "STOCH_K", "OBV_TREND20",
    "BROAD_MARKET_RET5", "CAP_BUCKET_RET5", "MARKET_VOL20",
]
TARGET = "FWD5_OPEN_TO_CLOSE"
MIN_MODEL_FEATURE_COVERAGE = 0.75


@dataclass(frozen=True)
class ModelPolicy:
    min_train_sessions: int = 120
    min_test_sessions: int = 20
    embargo_sessions: int = 5
    top_k: int = 5
    random_state: int = 42
    max_train_sessions: int = 500
    max_folds: int = 6

    def __post_init__(self):
        if (
            self.min_train_sessions < 30
            or self.min_test_sessions < 1
            or self.embargo_sessions < 1
            or self.top_k < 1
            or self.max_train_sessions < self.min_train_sessions
            or self.max_folds < 1
        ):
            raise ValueError("Invalid chronological validation policy")


def _strict_bool(series: pd.Series) -> pd.Series:
    """Parse eligibility flags conservatively; unknown strings never become True."""
    true_values = {"true", "1", "yes", "y"}
    false_values = {"false", "0", "no", "n", "", "none", "nan"}
    def parse(value: Any) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if value is None or pd.isna(value):
            return False
        if isinstance(value, (int, np.integer, float, np.floating)):
            return bool(value == 1)
        normalised = str(value).strip().lower()
        if normalised in true_values:
            return True
        if normalised in false_values:
            return False
        return False
    return series.map(parse).astype(bool)


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    required = set(
        IDENTITY + [
            "PIT_ELIGIBLE", "PIT_MAPPING_STATUS", "MARKET_CAP_CLASS", "ASSET_CLASS",
            "CORPORATE_ACTION_ADJUSTED", "DATA_RIGHTS_VERIFIED",
            "DATA_RIGHTS_EVIDENCE", TARGET,
        ] + FEATURES
    )
    missing = required - set(panel.columns)
    if missing:
        raise ValueError("Missing model-panel fields: " + ", ".join(sorted(missing)))

    out = panel.copy()
    out["DATE"] = pd.to_datetime(out["DATE"], errors="coerce").dt.normalize()
    if out["DATE"].isna().any():
        raise ValueError("Invalid DATE")
    for column in ("SYMBOL", "SERIES", "ISIN", "MARKET_CAP_CLASS", "ASSET_CLASS"):
        out[column] = out[column].astype("string").str.strip()
    out["SYMBOL"] = out["SYMBOL"].str.upper()
    out["SERIES"] = out["SERIES"].str.upper()
    out["ISIN"] = out["ISIN"].str.upper()
    out["PIT_MAPPING_STATUS"] = out["PIT_MAPPING_STATUS"].astype("string").str.strip()
    # ISIN is part of the canonical security identity. Distinct securities can
    # legitimately share a ticker string in historical or transitional mappings.
    # Reject only duplicate rows for the same security/session identity.
    if out.duplicated(IDENTITY).any():
        raise ValueError("Duplicate DATE/SYMBOL/SERIES/ISIN rows")

    # A valid ISIN is not enough to publish a usable candidate: the ticker
    # must also be known on that session. Empty/stale identity rows are excluded
    # before fitting and cannot leak into the latest research ranking.
    symbol_ok = out["SYMBOL"].notna() & out["SYMBOL"].str.len().gt(0)
    eligible = (
        symbol_ok
        & _strict_bool(out["PIT_ELIGIBLE"])
        & out["PIT_MAPPING_STATUS"].eq("verified_small_mid_eq")
        & _strict_bool(out["CORPORATE_ACTION_ADJUSTED"])
        # The model boundary independently enforces Upstox's published private-use
        # policy evidence. Do not rely only on CLI preflight or a caller-supplied flag.
        & _strict_bool(out["DATA_RIGHTS_VERIFIED"])
        & out["DATA_RIGHTS_EVIDENCE"].notna()
        & out["DATA_RIGHTS_EVIDENCE"].astype("string").str.strip().ne("")
        & out["SERIES"].eq("EQ")
        & out["ASSET_CLASS"].eq("Equity")
        & out["MARKET_CAP_CLASS"].isin(["Small Cap", "Mid Cap"])
        & out["ISIN"].str.fullmatch(r"INE[A-Z0-9]{9}", na=False)
    )
    out = out.loc[eligible].copy()
    for column in FEATURES + [TARGET]:
        out[column] = pd.to_numeric(out[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    # Keep a row-level coverage audit. Median imputation is only used for the
    # remaining missing values after at least 75% of the 19 inputs are present.
    # Sparse rows are excluded from both fitting and current-session scoring.
    required_feature_count = int(np.ceil(len(FEATURES) * MIN_MODEL_FEATURE_COVERAGE))
    out["MODEL_FEATURE_COVERAGE"] = (
        out[FEATURES].notna().sum(axis=1) / float(len(FEATURES))
    ).clip(0.0, 1.0)
    out["MODEL_FEATURE_COVERAGE_GATE_PASSED"] = (
        out[FEATURES].notna().sum(axis=1) >= required_feature_count
    )
    out = out.loc[out["MODEL_FEATURE_COVERAGE_GATE_PASSED"]].copy()
    # A trainable label and a complete identity are mandatory; fold-local
    # median imputation handles only the residual feature gaps within the gate.
    return out


def _models(seed: int) -> dict[str, Any]:
    return {
        "ridge": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10)
        ),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesRegressor(
                n_estimators=100, min_samples_leaf=5, max_features=0.8,
                n_jobs=-1, random_state=seed,
            ),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=100, min_samples_leaf=5, max_features=0.8,
                n_jobs=-1, random_state=seed,
            ),
        ),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(
                max_iter=80, learning_rate=0.05, max_leaf_nodes=15,
                l2_regularization=2, random_state=seed,
            ),
        ),
    }


def _ndcg_at_k(day: pd.DataFrame, score: pd.Series, k: int) -> float | None:
    """NDCG using positive realised return as gain, discounted by predicted rank."""
    aligned = day[TARGET].notna() & score.reindex(day.index).notna()
    sample = day.loc[aligned].copy()
    if sample.empty:
        return None
    k = min(k, len(sample))
    gains = sample[TARGET].clip(lower=0.0)
    predicted_order = score.reindex(sample.index).sort_values(ascending=False).index[:k]
    ideal_order = gains.sort_values(ascending=False).index[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    predicted_dcg = float(np.dot(gains.loc[predicted_order].to_numpy(), discounts))
    ideal_dcg = float(np.dot(gains.loc[ideal_order].to_numpy(), discounts))
    return predicted_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def _metric(day: pd.DataFrame, score: pd.Series, k: int) -> dict[str, Any]:
    aligned = day[TARGET].notna() & score.reindex(day.index).notna()
    sample = day.loc[aligned].copy()
    sample["_score"] = score.reindex(sample.index)
    if sample.empty:
        return {"n": 0}
    k = min(k, len(sample))
    chosen = sample.nlargest(k, "_score")
    actual_top_k = set(sample.nlargest(k, TARGET).index)
    overlap = len(actual_top_k.intersection(chosen.index)) / k
    returns = chosen[TARGET]
    rank_ic = sample["_score"].corr(sample[TARGET], method="spearman")
    top_1pct_n = max(1, int(np.ceil(len(sample) * 0.01)))
    top_5pct_n = max(1, int(np.ceil(len(sample) * 0.05)))
    actual_top_1pct = set(sample.nlargest(top_1pct_n, TARGET).index)
    actual_top_5pct = set(sample.nlargest(top_5pct_n, TARGET).index)
    top_1pct_hits = len(actual_top_1pct.intersection(chosen.index))
    top_5pct_hits = len(actual_top_5pct.intersection(chosen.index))
    return {
        "n": len(sample),
        "selected_count": k,
        "top_k_overlap_rate": float(overlap),
        "top_1pct_precision_at_k": float(top_1pct_hits / k),
        "top_1pct_recall_at_k": float(top_1pct_hits / len(actual_top_1pct)),
        "top_5pct_precision_at_k": float(top_5pct_hits / k),
        "top_5pct_recall_at_k": float(top_5pct_hits / len(actual_top_5pct)),
        "ndcg_at_k": _ndcg_at_k(sample, sample["_score"], k),
        "rank_ic_spearman": None if pd.isna(rank_ic) else float(rank_ic),
        "mean_forward_return_pct_gross": float(returns.mean() * 100),
        "positive_hit_rate": float((returns > 0).mean()),
        "gt3_hit_rate": float((returns > 0.03).mean()),
        "gt5_hit_rate": float((returns > 0.05).mean()),
    }


def _rank_within_sessions(values: pd.Series, session_dates: pd.Series | None = None) -> pd.Series:
    """Return percentile ranks within each exchange session, never across days."""
    numeric = pd.to_numeric(values, errors="coerce")
    if session_dates is None:
        return numeric.rank(method="average", pct=True)
    dates = session_dates.reindex(numeric.index)
    if dates.isna().any():
        raise ValueError("Session dates must be present for every ranked observation")
    return numeric.groupby(dates, sort=False).rank(method="average", pct=True)


def cross_sectional_percentile_ensemble(
    predictions: dict[str, pd.Series],
    session_dates: pd.Series,
) -> pd.Series:
    """Equal-weight percentile-rank ensemble normalised independently per date."""
    if not predictions:
        raise ValueError("At least one model prediction series is required")
    expected_index = session_dates.index
    ranked = {}
    for name, scores in predictions.items():
        if not scores.index.equals(expected_index):
            raise ValueError(f"Prediction index for {name!r} does not match session dates")
        ranked[name] = _rank_within_sessions(scores, session_dates)
    return pd.DataFrame(ranked, index=expected_index).mean(axis=1, skipna=True)


def high_activity_pullback_score(day: pd.DataFrame) -> pd.Series:
    """Score a fixed, research-only high-activity pullback hypothesis.

    The signal looks for a non-positive prior session inside a positive
    5/20-session trend, with both relative volume and relative turnover at
    least 2x. It is a deliberately separate benchmark, not an order-entry
    signal: daily OHLCV cannot distinguish absorption from distribution.
    """
    ret1 = pd.to_numeric(day["RET1"], errors="coerce")
    ret5 = pd.to_numeric(day["RET5"], errors="coerce")
    ret20 = pd.to_numeric(day["RET20"], errors="coerce")
    rel_volume = pd.to_numeric(day["REL_VOL20"], errors="coerce")
    rel_turnover = pd.to_numeric(day["REL_TURN20"], errors="coerce")

    qualifies = (
        ret1.le(0.0)
        & ret5.ge(0.05)
        & ret20.gt(0.0)
        & rel_volume.ge(2.0)
        & rel_turnover.ge(2.0)
    )
    session_dates = day["DATE"] if "DATE" in day.columns else None
    components = pd.DataFrame({
        "five_session_trend": _rank_within_sessions(ret5, session_dates),
        "relative_volume": _rank_within_sessions(np.log1p(rel_volume.clip(lower=0)), session_dates),
        "relative_turnover": _rank_within_sessions(np.log1p(rel_turnover.clip(lower=0)), session_dates),
    }, index=day.index)
    score = components.mean(axis=1, skipna=False)
    return score.where(qualifies, 0.0).fillna(0.0)

def walk_forward_validate(
    panel: pd.DataFrame, policy: ModelPolicy = ModelPolicy()
) -> dict[str, Any]:
    data = validate_panel(panel)
    if data.empty:
        return {"status": "blocked_no_audited_indian_equity_panel", "sessions": 0, "methods": {}}
    dates = sorted(data.DATE.unique())
    required_sessions = (
        policy.min_train_sessions + policy.embargo_sessions + policy.min_test_sessions
    )
    if len(dates) < required_sessions:
        return {
            "status": "blocked_insufficient_chronological_history",
            "sessions": len(dates),
            "required_sessions": required_sessions,
            "methods": {},
        }

    names = [
        "previous_session_momentum", "five_session_momentum",
        "volume_surprise", "breakout_only", "high_activity_pullback",
        "ridge", "extra_trees", "random_forest", "hist_gradient_boosting",
        "ensemble",
    ]
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    splits = []
    # Keep the final partial test window so the newest sessions are evaluated;
    # test windows remain non-overlapping and are capped to a small fixed count.
    candidate_starts = list(range(
        policy.min_train_sessions + policy.embargo_sessions,
        len(dates),
        policy.min_test_sessions,
    ))
    if len(candidate_starts) > policy.max_folds:
        selected = np.linspace(0, len(candidate_starts) - 1, policy.max_folds, dtype=int)
        candidate_starts = [candidate_starts[index] for index in selected]
    for start in candidate_starts:
        train_end = start - policy.embargo_sessions
        train_start = max(0, train_end - policy.max_train_sessions)
        train_dates = dates[train_start:train_end]
        test_dates = dates[start : start + policy.min_test_sessions]
        train = data.loc[data.DATE.isin(train_dates)].dropna(subset=[TARGET])
        test = data.loc[data.DATE.isin(test_dates)].copy()
        if train.DATE.nunique() < policy.min_train_sessions or test.empty:
            continue

        predictions = {}
        for name, model in _models(policy.random_state).items():
            model.fit(train[FEATURES], train[TARGET])
            predictions[name] = pd.Series(model.predict(test[FEATURES]), index=test.index)
        predictions["ensemble"] = cross_sectional_percentile_ensemble(
            predictions, test["DATE"]
        )
        predictions.update({
            "previous_session_momentum": test.RET1,
            "five_session_momentum": test.RET5,
            "volume_surprise": test.REL_VOL20,
            "breakout_only": test.BREAK20,
            "high_activity_pullback": high_activity_pullback_score(test),
        })
        for date, day in test.groupby("DATE", sort=True):
            for name, score in predictions.items():
                rows[name].append({
                    "date": str(pd.Timestamp(date).date()),
                    **_metric(day, score.reindex(day.index), policy.top_k),
                })
        splits.append({
            "train_end": str(pd.Timestamp(max(train_dates)).date()),
            "test_start": str(pd.Timestamp(min(test_dates)).date()),
            "train_rows": len(train),
            "train_sessions": train.DATE.nunique(),
            "test_rows": len(test),
            "test_sessions": test.DATE.nunique(),
        })

    aggregate_metrics = [
        "top_k_overlap_rate", "top_1pct_precision_at_k", "top_1pct_recall_at_k",
        "top_5pct_precision_at_k", "top_5pct_recall_at_k",
        "ndcg_at_k", "rank_ic_spearman", "mean_forward_return_pct_gross",
        "positive_hit_rate", "gt3_hit_rate", "gt5_hit_rate",
    ]
    summary = {}
    for name, values in rows.items():
        valid = [row for row in values if row["n"]]
        summary[name] = {"test_sessions": len(valid)}
        for metric in aggregate_metrics:
            metric_values = [row[metric] for row in valid if row.get(metric) is not None]
            summary[name][metric] = (
                float(np.mean(metric_values)) if metric_values else None
            )

    # Include every simple, fixed research baseline before comparing the ML
    # ensemble. This prevents a new heuristic from being ignored by the gate.
    baseline_names = names[:5]
    baselines = [
        summary[name]["mean_forward_return_pct_gross"]
        for name in baseline_names
        if summary[name]["mean_forward_return_pct_gross"] is not None
    ]
    ensemble_gross = summary["ensemble"]["mean_forward_return_pct_gross"]
    beats_gross = bool(
        ensemble_gross is not None and baselines and ensemble_gross > max(baselines)
    )
    summary["ensemble"]["beats_best_baseline_gross"] = beats_gross
    top5_baselines = [
        summary[name]["top_5pct_recall_at_k"]
        for name in baseline_names
        if summary[name]["top_5pct_recall_at_k"] is not None
    ]
    ensemble_top5_recall = summary["ensemble"]["top_5pct_recall_at_k"]
    beats_top5_recall = bool(
        ensemble_top5_recall is not None and top5_baselines
        and ensemble_top5_recall > max(top5_baselines)
    )
    summary["ensemble"]["beats_best_baseline_top5pct_recall"] = beats_top5_recall

    return {
        "status": "evaluated" if splits else "blocked_no_valid_splits",
        "sessions": len(dates),
        "top_k": policy.top_k,
        "max_train_sessions": policy.max_train_sessions,
        "max_folds": policy.max_folds,
        "target": "five-session executable return (close at t+5 / open at t+1 - 1)",
        "prediction_horizon_sessions": 5,
        "entry_convention": "signal at t close; enter t+1 open; exit t+5 close",
        "baseline_definitions": {
            "simple_baselines": baseline_names,
            "high_activity_pullback": {
                "prior_session_return_max_inclusive": 0.0,
                "five_session_return_min_inclusive": 0.05,
                "twenty_session_return_min_exclusive": 0.0,
                "relative_volume_min_inclusive": 2.0,
                "relative_turnover_min_inclusive": 2.0,
                "ranking": "mean of cross-sectional percentile ranks for 5-session return, log relative volume and log relative turnover",
                "scope": "walk-forward research benchmark only; not a trade-entry signal",
            },
        },
        "feature_columns": FEATURES,
        "methods": summary,
        "splits": splits,
        "comparison_basis": "Gross selected returns before fees, taxes, spread, slippage and market impact.",
        "warning": (
            "Research validation only. Gross baseline superiority is not a profitability "
            "release gate; strategy promotion requires a locked holdout and realistic "
            "Indian execution costs."
        ),
    }


def fit_latest_ensemble(
    panel: pd.DataFrame, policy: ModelPolicy = ModelPolicy()
) -> dict[str, Any]:
    data = validate_panel(panel)
    dates = sorted(data.DATE.unique())
    required_sessions = policy.min_train_sessions + policy.embargo_sessions
    if len(dates) < required_sessions:
        return {"status": "blocked_insufficient_history", "candidates": []}

    latest = dates[-1]
    train_dates = dates[
        max(0, len(dates) - policy.embargo_sessions - policy.max_train_sessions)
        : len(dates) - policy.embargo_sessions
    ]
    train = data.loc[data.DATE.isin(train_dates)].dropna(subset=[TARGET])
    current = data.loc[data.DATE.eq(latest)].copy()
    if train.DATE.nunique() < policy.min_train_sessions or current.empty:
        return {
            "status": "blocked_no_eligible_training_or_current_cross_section",
            "candidates": [],
        }

    ranked_predictions = []
    for model in _models(policy.random_state).values():
        model.fit(train[FEATURES], train[TARGET])
        scores = pd.Series(model.predict(current[FEATURES]), index=current.index)
        ranked_predictions.append(scores.rank(pct=True))
    current["RANK_SCORE"] = pd.concat(ranked_predictions, axis=1).mean(axis=1)
    current["RANK"] = current.RANK_SCORE.rank(
        ascending=False, method="first"
    ).astype(int)
    current = current.sort_values(["RANK", "SYMBOL"])
    return {
        "status": "research_rank_only",
        "forecast_date": str(pd.Timestamp(latest).date()),
        "probabilities": None,
        "predicted_returns": None,
        "training_sessions": int(train.DATE.nunique()),
        "candidates": current.head(policy.top_k)[
            ["SYMBOL", "ISIN", "MARKET_CAP_CLASS", "RANK", "RANK_SCORE"]
        ].to_dict("records"),
    }


def release_gate(
    *,
    point_in_time_universe_audited: bool,
    corporate_actions_adjusted: bool,
    out_of_sample_sessions: int,
    beats_best_baseline: bool,
    beats_best_baseline_top5pct_recall: bool,
    locked_holdout_passed: bool,
    data_rights_verified: bool = False,
    expected_returns_validated: bool = False,
    calibrated_probabilities_passed: bool = False,
) -> dict[str, Any]:
    reasons = []
    if not data_rights_verified:
        reasons.append("Written data-use authorisation is not verified at the model boundary")
    if not point_in_time_universe_audited:
        reasons.append("Point-in-time AMFI universe audit incomplete")
    if not corporate_actions_adjusted:
        reasons.append("Corporate-action-adjusted labels not verified")
    if out_of_sample_sessions < 60:
        reasons.append("Fewer than 60 out-of-sample sessions")
    if not beats_best_baseline:
        reasons.append("Ensemble has not beaten strongest simple baseline")
    if not beats_best_baseline_top5pct_recall:
        reasons.append("Ensemble has not improved top-5%-gainer recall over the strongest simple baseline")
    if not locked_holdout_passed:
        reasons.append("Locked chronological holdout has not passed")
    return {
        "ready": not reasons,
        "reasons": reasons,
        "expected_returns_allowed": bool(not reasons and expected_returns_validated),
        "probabilities_allowed": bool(not reasons and calibrated_probabilities_passed),
    }
