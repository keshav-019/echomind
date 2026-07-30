import sys

from app.policy import PolicyEngine, RiskLevel

POLICY_DATA = {
    "tool_risk": {
        "filesystem.read": 0,
        "application.open": 1,
        "terminal.run": 2,
        "smarthome.call_service": 1,
    },
    "terminal_denylist": [
        {"pattern": "(?i)^shutdown$", "reason": "Blocked system power command."},
        {"pattern": "(?i)^rm$", "argument_pattern": "(?i)^-rf$", "reason": "Blocked recursive/forced delete."},
    ],
    "restricted_paths": {
        "windows": ["C:\\Windows"],
        "posix": ["/etc"],
    },
    "smarthome_sensitive_domains": ["lock", "alarm_control_panel", "camera", "cover"],
}


def make_engine() -> PolicyEngine:
    return PolicyEngine(POLICY_DATA)


def test_read_only_tool_does_not_require_approval():
    decision = make_engine().evaluate("filesystem.read", {"path": "foo.txt"})
    assert decision.risk == RiskLevel.READ_ONLY
    assert not decision.requires_approval
    assert not decision.blocked


def test_sensitive_tool_requires_approval():
    decision = make_engine().evaluate("terminal.run", {"executable": "git", "arguments": ["status"]})
    assert decision.risk == RiskLevel.SENSITIVE
    assert decision.requires_approval
    assert not decision.blocked


def test_unknown_tool_defaults_to_sensitive():
    decision = make_engine().evaluate("some.unregistered.tool", {})
    assert decision.risk == RiskLevel.SENSITIVE
    assert decision.requires_approval


def test_terminal_denylist_blocks_shutdown():
    decision = make_engine().evaluate("terminal.run", {"executable": "shutdown", "arguments": ["/s"]})
    assert decision.blocked
    assert "power" in decision.reason.lower()


def test_terminal_denylist_matches_argument_pattern():
    decision = make_engine().evaluate("terminal.run", {"executable": "rm", "arguments": ["-rf", "/"]})
    assert decision.blocked


def test_terminal_denylist_requires_matching_argument():
    decision = make_engine().evaluate("terminal.run", {"executable": "rm", "arguments": ["file.txt"]})
    assert not decision.blocked


def test_restricted_path_is_blocked():
    platform_key = "windows" if sys.platform.startswith("win") else "posix"
    restricted_dir = POLICY_DATA["restricted_paths"][platform_key][0]
    reason = make_engine().restricted_path_reason(restricted_dir)
    assert reason is not None


def test_unrestricted_path_is_allowed(tmp_path):
    reason = make_engine().restricted_path_reason(str(tmp_path))
    assert reason is None


def test_smarthome_everyday_domain_uses_static_risk():
    decision = make_engine().evaluate(
        "smarthome.call_service", {"domain": "light", "service": "turn_off", "entity_id": "light.kitchen"}
    )
    assert decision.risk == RiskLevel.REVERSIBLE
    assert not decision.requires_approval
    assert not decision.blocked


def test_smarthome_sensitive_domain_is_forced_to_destructive():
    decision = make_engine().evaluate(
        "smarthome.call_service", {"domain": "lock", "service": "unlock", "entity_id": "lock.front_door"}
    )
    assert decision.risk == RiskLevel.DESTRUCTIVE
    assert decision.requires_approval
    assert not decision.blocked  # Level 3 means "always ask", not "never allowed"


def test_smarthome_sensitive_domain_overrides_static_config():
    # Even if someone (mis)configured a lower static risk for the tool, the
    # sensitive-domain check still forces approval.
    engine = PolicyEngine({**POLICY_DATA, "tool_risk": {**POLICY_DATA["tool_risk"], "smarthome.call_service": 0}})
    decision = engine.evaluate(
        "smarthome.call_service", {"domain": "camera", "service": "disable", "entity_id": "camera.front"}
    )
    assert decision.risk == RiskLevel.DESTRUCTIVE
    assert decision.requires_approval
