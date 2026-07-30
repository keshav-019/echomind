from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# (label, start_hour_inclusive, end_hour_exclusive); "night" wraps past midnight.
TIME_BUCKETS = [
    ("morning", 5, 11),
    ("afternoon", 11, 17),
    ("evening", 17, 22),
    ("night", 22, 5),
]


def _bucket_for_hour(hour: int) -> str:
    for name, start, end in TIME_BUCKETS:
        if start < end:
            if start <= hour < end:
                return name
        elif hour >= start or hour < end:
            return name
    return "unknown"


def detect_routine_candidates(
    audit_log_path: Path, min_days: int = 3, tool_name: str = "application.open"
) -> list[dict[str, Any]]:
    """Scans the JSONL audit log (already populated by every tool call since
    Phase 1 -- see app/audit.py) for sets of applications opened together on
    at least min_days distinct days in the same rough time-of-day window.
    Returns candidates for the model to *propose* as a routine, matching the
    roadmap's own example ("started this same group of applications every
    weekday morning") -- nothing here auto-creates a routine.
    """
    if not audit_log_path.exists():
        return []

    day_bucket_apps: dict[tuple[str, str], set[str]] = defaultdict(set)

    with audit_log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if record.get("tool") != tool_name:
                continue

            app_name = (record.get("arguments") or {}).get("application")
            started_at = record.get("started_at")
            if not app_name or not started_at:
                continue

            try:
                timestamp = datetime.fromisoformat(started_at)
            except ValueError:
                continue

            day_key = timestamp.date().isoformat()
            bucket = _bucket_for_hour(timestamp.hour)
            day_bucket_apps[(day_key, bucket)].add(app_name)

    days_by_pattern: dict[tuple[str, frozenset], set[str]] = defaultdict(set)
    for (day_key, bucket), apps in day_bucket_apps.items():
        if len(apps) < 2:
            continue
        days_by_pattern[(bucket, frozenset(apps))].add(day_key)

    candidates = [
        {"time_of_day": bucket, "applications": sorted(apps), "days_observed": len(days)}
        for (bucket, apps), days in days_by_pattern.items()
        if len(days) >= min_days
    ]
    candidates.sort(key=lambda item: item["days_observed"], reverse=True)
    return candidates
