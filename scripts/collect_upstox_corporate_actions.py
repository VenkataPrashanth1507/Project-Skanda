#!/usr/bin/env python3
"""Collect Upstox corporate-action responses for the private research universe.

Raw responses stay in the local workflow workspace and are never committed or
uploaded as workflow artifacts. Ratio strings are never guessed: share events
are normalised only when the API returns explicit old/new share-count fields.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

API = "https://api.upstox.com/v2/fundamentals"
TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN")
MASTER = Path(os.environ.get("INSTRUMENTS_FILE", "data/instruments.csv"))
OUT = Path(os.environ.get("CORPORATE_ACTIONS_FILE", "data/raw/upstox_corporate_actions.json"))
MANIFEST = OUT.with_name("corporate_actions_manifest.json")
REQUEST_PAUSE = max(1.05, float(os.environ.get("UPSTOX_REQUEST_PAUSE", "1.05")))
MAX_WORKERS = max(1, min(8, int(os.environ.get("UPSTOX_MAX_WORKERS", "4"))))
MAX_RETRIES = 5
_lock = Lock()
_last_request = 0.0


def fail(message: str) -> None:
    print("ERROR: " + message, file=sys.stderr)
    raise SystemExit(1)


def load_isins() -> list[str]:
    if not MASTER.is_file():
        fail(f"Missing instrument master: {MASTER}")
    with MASTER.open(newline="", encoding="utf-8-sig") as handle:
        values = sorted({
            str(row.get("isin") or "").strip().upper()
            for row in csv.DictReader(handle)
            if re.fullmatch(r"INE[A-Z0-9]{9}", str(row.get("isin") or "").strip().upper())
        })
    if not values:
        fail("No valid ISINs found in the Upstox collection universe.")
    return values


def _throttle() -> None:
    global _last_request
    with _lock:
        wait = REQUEST_PAUSE - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def fetch_one(session: requests.Session, isin: str) -> tuple[str, list[dict], str | None]:
    url = f"{API}/{isin}/corporate-actions"
    for attempt in range(MAX_RETRIES):
        _throttle()
        response = session.get(url, timeout=45)
        if response.status_code == 429:
            time.sleep(min(120, 10 * (2 ** attempt)))
            continue
        if response.status_code >= 500:
            time.sleep(min(60, 2 ** attempt))
            continue
        if response.status_code != 200:
            return isin, [], f"HTTP {response.status_code}: {response.text[:300]}"
        payload = response.json()
        if payload.get("status") != "success":
            return isin, [], "Upstox response status was not success"
        data = payload.get("data")
        if data is None:
            data = []
        if not isinstance(data, list):
            return isin, [], "Corporate-actions response data was not a list"
        return isin, data, None
    return isin, [], "Retry limit exceeded"


def _detail_map(event: dict) -> dict[str, str]:
    result = {}
    for item in event.get("event_details") or []:
        if not isinstance(item, dict):
            continue
        key = re.sub(r"[^a-z0-9]+", "_", str(item.get("name") or "").lower()).strip("_")
        value = str(item.get("value") or "").strip()
        if key and value:
            result[key] = value
    return result


def _number(details: dict[str, str], keys: tuple[str, ...]):
    for key in keys:
        value = details.get(key)
        if value is None:
            continue
        match = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", ""))
        if match:
            return float(match.group(0))
    return None


def normalize_event(isin: str, event: dict, index: int) -> dict:
    name = str(event.get("name") or "").strip().lower()
    if "bonus" in name:
        kind = "bonus"
    elif "split" in name or "sub-division" in name or "sub division" in name:
        kind = "split"
    elif "right" in name:
        kind = "rights"
    elif "dividend" in name:
        kind = "dividend"
    else:
        kind = "unsupported"

    details = _detail_map(event)
    ex_text = event.get("expiry_date")
    if not ex_text:
        for key, value in details.items():
            if "ex" in key and ("date" in key):
                ex_text = value
                break
    ex_date = None
    if ex_text:
        for fmt in ("%d %b %Y", "%d %B %Y", "%Y-%m-%d"):
            try:
                ex_date = datetime.strptime(str(ex_text).strip(), fmt).date().isoformat()
                break
            except ValueError:
                pass

    normalized = {
        "isin": isin,
        "event_type": kind,
        "raw_event_name": event.get("name"),
        "ex_date": ex_date,
        "ratio_raw": event.get("ratio"),
        "amount_raw": event.get("amount"),
        "details": details,
        "source_status": "upstox_official_api_verified",
        "source_ids": [f"upstox:corporate-actions:{isin}:{index}"],
        "normalization_status": "verified",
    }

    if not ex_date or kind == "unsupported":
        normalized["normalization_status"] = "unverified"
        normalized["normalization_reason"] = "Missing ex-date or unsupported event type."
        return normalized

    if kind == "dividend":
        amount = event.get("amount")
        if amount is None:
            amount = _number(details, ("amount", "dividend_amount", "dividend_per_share"))
        normalized["cash_amount_per_share"] = amount
        if amount is None:
            normalized["normalization_status"] = "unverified"
            normalized["normalization_reason"] = "Dividend amount is missing."
        return normalized

    old_shares = _number(details, ("old_shares", "old_share_count", "existing_shares", "existing_share_count"))
    subscription = _number(details, ("subscription_price", "rights_issue_price", "issue_price"))
    if kind == "bonus":
        # Bonus shares are additional shares, not total post-event shares.
        new_shares = _number(details, ("bonus_shares", "additional_shares"))
    elif kind == "split":
        # Split shares must explicitly mean the total number after the split.
        new_shares = _number(details, ("post_split_shares", "total_new_shares", "shares_after_split"))
    else:
        # Rights shares are the additional shares allotted under the rights issue.
        new_shares = _number(details, ("rights_shares", "new_rights_shares", "allotted_shares"))
    if old_shares is None or new_shares is None:
        normalized["normalization_status"] = "unverified"
        normalized["normalization_reason"] = (
            "Upstox did not provide event-specific old and new share-count semantics; "
            "ratio strings and generic New Shares labels are not guessed."
        )
        return normalized
    normalized["old_shares"] = old_shares
    normalized["new_shares"] = new_shares
    normalized["ratio_semantics"] = "normalized_old_to_new"
    if kind == "rights":
        if subscription is None:
            normalized["normalization_status"] = "unverified"
            normalized["normalization_reason"] = "Rights subscription price is missing."
        else:
            normalized["subscription_price"] = subscription
    return normalized


def main() -> None:
    if not TOKEN:
        fail("UPSTOX_ACCESS_TOKEN secret is not configured.")
    isins = load_isins()
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {TOKEN}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    })
    raw_by_isin: dict[str, list[dict]] = {}
    failures = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_one, session, isin): isin for isin in isins}
        for count, future in enumerate(as_completed(futures), 1):
            isin, events, error = future.result()
            if error:
                failures.append({"isin": isin, "reason": error})
            else:
                raw_by_isin[isin] = events
            print(f"Corporate actions {count}/{len(isins)} | success={len(raw_by_isin)} failed={len(failures)}")

    normalized = []
    for isin, events in sorted(raw_by_isin.items()):
        for index, event in enumerate(events):
            normalized.append(normalize_event(isin, event, index))

    unresolved = [x for x in normalized if x["normalization_status"] != "verified"]
    share_events = [x for x in normalized if x["event_type"] in {"bonus", "split", "rights"}]
    unresolved_share_events = [x for x in share_events if x["normalization_status"] != "verified"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "provider": "UPSTOX_COMPANY_FUNDAMENTALS_CORPORATE_ACTIONS",
        "requested_isins": len(isins),
        "responses_received": len(raw_by_isin),
        "raw_events": raw_by_isin,
        "normalized_events": normalized,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "provider": "UPSTOX_COMPANY_FUNDAMENTALS_CORPORATE_ACTIONS",
        "endpoint": "GET /v2/fundamentals/{isin}/corporate-actions",
        "requested_isins": len(isins),
        "successful_isin_responses": len(raw_by_isin),
        "failed_isin_responses": len(failures),
        "events_received": len(normalized),
        "share_events": len(share_events),
        "unresolved_events": len(unresolved),
        "unresolved_share_events": len(unresolved_share_events),
        "request_pause_seconds": REQUEST_PAUSE,
        "complete_requests": not failures and len(raw_by_isin) == len(isins),
        "event_normalization_complete": not unresolved,
        "historical_coverage_attested_by_docs": False,
        "historical_coverage_note": "Upstox documents the corporate-actions endpoint and event fields but does not specify a historical start date; request completeness is not treated as proof of full historical coverage.",
        "failures": failures,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "failures"}, indent=2))
    if failures:
        print(json.dumps({
            "status":"partial_corporate_action_collection",
            "failed_isin_responses":len(failures),
            "model_training_allowed_for_missing_responses":False,
        },indent=2))


if __name__ == "__main__":
    main()
