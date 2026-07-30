from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any


class RiskLevel(IntEnum):
    READ_ONLY = 0
    REVERSIBLE = 1
    SENSITIVE = 2
    DESTRUCTIVE = 3


DEFAULT_RISK = RiskLevel.SENSITIVE


@dataclass(frozen=True)
class PolicyDecision:
    risk: RiskLevel
    requires_approval: bool
    blocked: bool
    reason: str = ""


class PolicyEngine:
    """Decides whether a tool call runs automatically, needs approval, or is denied outright."""

    def __init__(self, policy_data: dict[str, Any]) -> None:
        self._tool_risk = {
            name: RiskLevel(level) for name, level in (policy_data.get("tool_risk") or {}).items()
        }
        self._terminal_denylist: list[dict[str, str]] = policy_data.get("terminal_denylist") or []
        platform_key = "windows" if sys.platform.startswith("win") else "posix"
        restricted = (policy_data.get("restricted_paths") or {}).get(platform_key, [])
        self._restricted_paths = [Path(p) for p in restricted]
        self._smarthome_sensitive_domains: set[str] = set(policy_data.get("smarthome_sensitive_domains") or [])

    def risk_for(self, tool_name: str) -> RiskLevel:
        return self._tool_risk.get(tool_name, DEFAULT_RISK)

    def evaluate(self, tool_name: str, arguments: dict[str, Any]) -> PolicyDecision:
        risk = self.risk_for(tool_name)

        if tool_name == "terminal.run":
            denylist_reason = self._match_terminal_denylist(arguments)
            if denylist_reason:
                return PolicyDecision(
                    risk=RiskLevel.DESTRUCTIVE,
                    requires_approval=False,
                    blocked=True,
                    reason=denylist_reason,
                )

        if tool_name == "smarthome.call_service":
            # Risk here isn't uniform across the tool -- it depends on which
            # domain is being controlled. Locks/alarms/cameras/garage doors
            # always require approval (Level 3, "always ask" -- not
            # "never allowed") regardless of the tool's own static config,
            # same shape as the terminal denylist check above but forcing
            # approval rather than blocking outright.
            domain = str(arguments.get("domain", ""))
            if domain in self._smarthome_sensitive_domains:
                return PolicyDecision(
                    risk=RiskLevel.DESTRUCTIVE,
                    requires_approval=True,
                    blocked=False,
                    reason=f"{domain!r} is a security-sensitive domain and always requires approval.",
                )

        return PolicyDecision(risk=risk, requires_approval=risk >= RiskLevel.SENSITIVE, blocked=False)

    def _match_terminal_denylist(self, arguments: dict[str, Any]) -> str | None:
        executable = str(arguments.get("executable", ""))
        args = [str(a) for a in (arguments.get("arguments") or [])]
        for rule in self._terminal_denylist:
            if not re.search(rule["pattern"], executable):
                continue
            arg_pattern = rule.get("argument_pattern")
            if not arg_pattern or any(re.search(arg_pattern, a) for a in args):
                return rule["reason"]
        return None

    def restricted_path_reason(self, path_value: str | Path) -> str | None:
        try:
            resolved = Path(path_value).expanduser().resolve()
        except OSError:
            return None
        for restricted in self._restricted_paths:
            try:
                resolved.relative_to(restricted.resolve())
                return f"Access to {resolved} is restricted by policy."
            except (ValueError, OSError):
                continue
        return None


_engine: PolicyEngine | None = None


def get_policy_engine() -> PolicyEngine:
    global _engine
    if _engine is None:
        from .config import get_settings

        _engine = PolicyEngine(get_settings().policy_data)
    return _engine
