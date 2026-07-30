import json
from datetime import datetime, timedelta, timezone

from app.memory.pattern_detection import detect_routine_candidates


def _write_audit_log(path, entries):
    lines = [json.dumps(entry) for entry in entries]
    path.write_text("\n".join(lines), encoding="utf-8")


def test_no_audit_log_returns_no_candidates(tmp_path):
    candidates = detect_routine_candidates(tmp_path / "missing.log")
    assert candidates == []


def test_detects_apps_repeated_across_several_mornings(tmp_path):
    base = datetime(2026, 7, 20, 8, 30, tzinfo=timezone.utc)
    entries = []
    for day_offset in range(5):
        day = base + timedelta(days=day_offset)
        for app in ("Slack", "Outlook"):
            entries.append(
                {"tool": "application.open", "arguments": {"application": app}, "started_at": day.isoformat()}
            )
    # A single unrelated evening open shouldn't count toward the morning pattern.
    entries.append(
        {
            "tool": "application.open",
            "arguments": {"application": "Spotify"},
            "started_at": (base + timedelta(hours=11)).isoformat(),
        }
    )

    log_path = tmp_path / "audit.log"
    _write_audit_log(log_path, entries)

    candidates = detect_routine_candidates(log_path, min_days=3)

    assert len(candidates) == 1
    assert candidates[0]["applications"] == ["Outlook", "Slack"]
    assert candidates[0]["time_of_day"] == "morning"
    assert candidates[0]["days_observed"] == 5


def test_pattern_below_min_days_is_not_reported(tmp_path):
    base = datetime(2026, 7, 20, 8, 30, tzinfo=timezone.utc)
    entries = []
    for day_offset in range(2):
        day = base + timedelta(days=day_offset)
        for app in ("Slack", "Outlook"):
            entries.append(
                {"tool": "application.open", "arguments": {"application": app}, "started_at": day.isoformat()}
            )

    log_path = tmp_path / "audit.log"
    _write_audit_log(log_path, entries)

    candidates = detect_routine_candidates(log_path, min_days=3)

    assert candidates == []


def test_ignores_records_for_other_tools(tmp_path):
    base = datetime(2026, 7, 20, 8, 30, tzinfo=timezone.utc)
    entries = [
        {"tool": "terminal.run", "arguments": {"executable": "git"}, "started_at": base.isoformat()},
    ]

    log_path = tmp_path / "audit.log"
    _write_audit_log(log_path, entries)

    candidates = detect_routine_candidates(log_path, min_days=1)

    assert candidates == []
