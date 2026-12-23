"""Strict YAML Schema Validator, Admission Policy Engine & Rate Limiter (FR-5, FR-6).

Mitigates formal threat categories defined in Table 4 of the SentinelScale IEEE Report:
- T1 (Excessive Scaling)   : Replica floors/ceilings and `max_change_per_action`
- T2 (Oscillation)         : 6 actions/hr cap, mandatory 300s cooldown, direction dampening
- T3 (Invalid Actions)     : Strict pre-policy YAML schema & unknown-field rejection
- T5 (Unauthorized Access) : Namespace/kind allowlists and MVP `scale`-only restriction
"""

from __future__ import annotations

from collections import defaultdict, deque
import time
from typing import Any, Callable
import uuid

from sentinelscale.models import (
    ActionConstraints,
    ActionParameters,
    ActionPlan,
    GuardrailDecision,
    RollbackCondition,
    SIGNAL_NAMES,
    TargetResource,
    utc_now_iso,
)
from sentinelscale.settings import GuardrailConfig
from sentinelscale.yaml_compat import YAMLError, safe_load_yaml


_VALID_ACTION_ENUM = {"scale", "migrate", "reroute"}
_VALID_KIND_ENUM = {"Deployment", "StatefulSet", "Service"}
_VALID_ROLLBACK_METRICS = set(SIGNAL_NAMES) | {
    "error_rate",
    "http_5xx",
    "p95_latency",
    "latency_p95",
    "cpu",
    "memory",
    "restarts",
    "node_not_ready",
    "throttling",
}

_ALLOWED_PLAN_KEYS = {
    "id",
    "timestamp",
    "action_type",
    "target",
    "parameters",
    "constraints",
    "rollback_condition",
    "rationale",
}
_ALLOWED_TARGET_KEYS = {"kind", "name", "namespace"}
_ALLOWED_PARAM_KEYS = {"replicas_delta", "max_surge"}
_ALLOWED_CONSTRAINT_KEYS = {"max_change_per_action", "cooldown_seconds"}
_ALLOWED_ROLLBACK_KEYS = {"metric", "threshold"}


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def parse_and_validate_yaml_schema(
    raw_yaml: str,
    default_namespace: str = "default",
    planner_source: str = "unknown",
    latency_seconds: float = 0.0,
) -> tuple[ActionPlan | None, GuardrailDecision]:
    """Step 6: Validate candidate YAML against Listing 1 schema (Threat T3)."""
    if not isinstance(raw_yaml, str) or not raw_yaml.strip():
        return None, GuardrailDecision(
            approved=False,
            reason="Empty YAML action plan output",
            threat_category="T3",
        )

    try:
        parsed = safe_load_yaml(raw_yaml)
    except YAMLError as exc:
        return None, GuardrailDecision(
            approved=False,
            reason=f"Malformed YAML syntax: {exc}",
            threat_category="T3",
        )

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"action_plan"}:
        return None, GuardrailDecision(
            approved=False,
            reason="Top-level YAML must contain strictly the 'action_plan' mapping",
            threat_category="T3",
        )

    body = parsed["action_plan"]
    if not isinstance(body, dict):
        return None, GuardrailDecision(
            approved=False,
            reason="'action_plan' body must be a mapping",
            threat_category="T3",
        )

    unknown_top = set(body.keys()) - _ALLOWED_PLAN_KEYS
    if unknown_top:
        return None, GuardrailDecision(
            approved=False,
            reason=f"Hallucinated/unsupported fields in action_plan: {sorted(unknown_top)}",
            threat_category="T3",
        )

    required = {
        "action_type",
        "target",
        "parameters",
        "constraints",
        "rollback_condition",
        "rationale",
    }
    missing = required - set(body.keys())
    if missing:
        return None, GuardrailDecision(
            approved=False,
            reason=f"Missing required action_plan fields: {sorted(missing)}",
            threat_category="T3",
        )

    action_type = body["action_type"]
    if not isinstance(action_type, str) or action_type not in _VALID_ACTION_ENUM:
        return None, GuardrailDecision(
            approved=False,
            reason=f"Invalid action_type '{action_type}'; schema requires scale|migrate|reroute",
            threat_category="T3",
        )

    target_raw = body["target"]
    if not isinstance(target_raw, dict):
        return None, GuardrailDecision(
            approved=False,
            reason="'target' must be a mapping",
            threat_category="T3",
        )
    unknown_target = set(target_raw.keys()) - _ALLOWED_TARGET_KEYS
    if unknown_target:
        return None, GuardrailDecision(
            approved=False,
            reason=f"Unsupported fields in target: {sorted(unknown_target)}",
            threat_category="T3",
        )
    kind = target_raw.get("kind")
    name = target_raw.get("name")
    namespace = target_raw.get("namespace", default_namespace)
    if (
        not isinstance(kind, str)
        or kind not in _VALID_KIND_ENUM
        or not isinstance(name, str)
        or not name.strip()
        or not isinstance(namespace, str)
        or not namespace.strip()
    ):
        return None, GuardrailDecision(
            approved=False,
            reason="Invalid target kind, name, or namespace in YAML schema",
            threat_category="T3",
        )

    params_raw = body["parameters"]
    if not isinstance(params_raw, dict) or (set(params_raw.keys()) - _ALLOWED_PARAM_KEYS):
        return None, GuardrailDecision(
            approved=False,
            reason="Invalid or unsupported keys in 'parameters'",
            threat_category="T3",
        )
    replicas_delta = params_raw.get("replicas_delta")
    max_surge = str(params_raw.get("max_surge", "25%"))
    if not _is_strict_int(replicas_delta):
        return None, GuardrailDecision(
            approved=False,
            reason="'parameters.replicas_delta' must be an integer",
            threat_category="T3",
        )

    constraints_raw = body["constraints"]
    if not isinstance(constraints_raw, dict) or (
        set(constraints_raw.keys()) - _ALLOWED_CONSTRAINT_KEYS
    ):
        return None, GuardrailDecision(
            approved=False,
            reason="Invalid or unsupported keys in 'constraints'",
            threat_category="T3",
        )
    max_change = constraints_raw.get("max_change_per_action")
    cooldown_sec = constraints_raw.get("cooldown_seconds")
    if (
        not _is_strict_int(max_change)
        or max_change <= 0
        or not _is_strict_int(cooldown_sec)
        or cooldown_sec < 0
    ):
        return None, GuardrailDecision(
            approved=False,
            reason="'constraints' fields must be positive integers",
            threat_category="T3",
        )

    rb_raw = body["rollback_condition"]
    if not isinstance(rb_raw, dict) or (set(rb_raw.keys()) - _ALLOWED_ROLLBACK_KEYS):
        return None, GuardrailDecision(
            approved=False,
            reason="Invalid or unsupported keys in 'rollback_condition'",
            threat_category="T3",
        )
    rb_metric = rb_raw.get("metric")
    rb_threshold = rb_raw.get("threshold")
    if (
        not isinstance(rb_metric, str)
        or rb_metric not in _VALID_ROLLBACK_METRICS
        or not _is_strict_number(rb_threshold)
        or float(rb_threshold) <= 0.0
    ):
        return None, GuardrailDecision(
            approved=False,
            reason="Invalid rollback_condition metric or non-positive threshold",
            threat_category="T3",
        )

    rationale = body["rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        return None, GuardrailDecision(
            approved=False,
            reason="'rationale' must be a non-empty explanation string",
            threat_category="T3",
        )

    plan_id = str(body.get("id") or uuid.uuid4())
    timestamp = str(body.get("timestamp") or utc_now_iso())

    plan = ActionPlan(
        id=plan_id,
        timestamp=timestamp,
        action_type=action_type,
        target=TargetResource(kind=kind, name=name.strip(), namespace=namespace.strip()),
        parameters=ActionParameters(
            replicas_delta=int(replicas_delta), max_surge=max_surge
        ),
        constraints=ActionConstraints(
            max_change_per_action=int(max_change), cooldown_seconds=int(cooldown_sec)
        ),
        rollback_condition=RollbackCondition(
            metric=rb_metric, threshold=float(rb_threshold)
        ),
        rationale=rationale.strip(),
        planner_source=planner_source,
        planning_latency_seconds=latency_seconds,
    )
    return plan, GuardrailDecision(
        approved=True,
        reason="YAML schema valid",
        checks_passed=("schema",),
    )


class GuardrailValidator:
    """Enforces schema (T3), RBAC/scope policy (T5), replica bounds (T1), and rate/cooldowns (T2)."""

    def __init__(
        self,
        config: GuardrailConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or GuardrailConfig()
        self._clock = clock or time.monotonic
        self._action_timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._last_action_direction: dict[str, tuple[float, int]] = {}

    def _prune_old_actions(self, target_key: str, now: float) -> deque[float]:
        history = self._action_timestamps[target_key]
        one_hour_ago = now - 3600.0
        while history and history[0] <= one_hour_ago:
            history.popleft()
        return history

    def validate(
        self,
        raw_yaml: str,
        current_replicas: int,
        default_namespace: str = "default",
        planner_source: str = "unknown",
        latency_seconds: float = 0.0,
    ) -> tuple[ActionPlan | None, GuardrailDecision]:
        """Execute Step 6 (YAML Schema) and Step 7 (Policy, Bounds, Rate Limit & Cooldown)."""
        plan, schema_verdict = parse_and_validate_yaml_schema(
            raw_yaml=raw_yaml,
            default_namespace=default_namespace,
            planner_source=planner_source,
            latency_seconds=latency_seconds,
        )
        if not schema_verdict.approved or plan is None:
            return None, schema_verdict

        return plan, self.validate_plan_policy(plan, current_replicas=current_replicas)

    def validate_plan_policy(
        self, plan: ActionPlan, current_replicas: int
    ) -> GuardrailDecision:
        """Step 7: Deterministic admission policy checks against Threats T5, T1, and T2."""
        # --- Threat T5: Unauthorized Access (Action Type, Namespace & Resource Kind) ---
        if plan.action_type not in self.config.allowed_action_types:
            return GuardrailDecision(
                approved=False,
                reason=(
                    f"Action type '{plan.action_type}' rejected by MVP policy; "
                    f"allowed={list(self.config.allowed_action_types)}"
                ),
                threat_category="T5",
            )
        if plan.target.namespace not in self.config.allowed_namespaces:
            return GuardrailDecision(
                approved=False,
                reason=(
                    f"Target namespace '{plan.target.namespace}' is outside permitted "
                    f"allowlist {list(self.config.allowed_namespaces)}"
                ),
                threat_category="T5",
            )
        if plan.target.kind not in self.config.allowed_kinds:
            return GuardrailDecision(
                approved=False,
                reason=(
                    f"Target kind '{plan.target.kind}' is not permitted for scaling; "
                    f"allowed={list(self.config.allowed_kinds)}"
                ),
                threat_category="T5",
            )

        # --- Threat T1: Excessive Scaling (Zero Delta, Step Cap, Replica Floor & Ceiling) ---
        delta = plan.parameters.replicas_delta
        if delta == 0:
            return GuardrailDecision(
                approved=False,
                reason="replicas_delta cannot be 0 for a scaling action",
                threat_category="T1",
            )
        effective_max_step = min(
            self.config.max_change_per_action, plan.constraints.max_change_per_action
        )
        if abs(delta) > effective_max_step:
            return GuardrailDecision(
                approved=False,
                reason=(
                    f"|replicas_delta|={abs(delta)} exceeds max_change_per_action "
                    f"({effective_max_step})"
                ),
                threat_category="T1",
            )
        projected = current_replicas + delta
        if projected < self.config.min_replicas:
            return GuardrailDecision(
                approved=False,
                reason=(
                    f"Projected replicas ({projected}) breaches minimum floor "
                    f"({self.config.min_replicas})"
                ),
                threat_category="T1",
            )
        if projected > self.config.max_replicas:
            return GuardrailDecision(
                approved=False,
                reason=(
                    f"Projected replicas ({projected}) exceeds maximum ceiling "
                    f"({self.config.max_replicas})"
                ),
                threat_category="T1",
            )

        # --- Threat T2: Oscillation (300s Cooldown, 6/hr Rate Limit & Direction Dampening) ---
        now = self._clock()
        key = plan.target.key()
        history = self._prune_old_actions(key, now)
        effective_cooldown = max(
            self.config.cooldown_seconds, plan.constraints.cooldown_seconds
        )

        if history:
            elapsed_since_last = now - history[-1]
            if elapsed_since_last < effective_cooldown:
                remaining = round(effective_cooldown - elapsed_since_last, 1)
                return GuardrailDecision(
                    approved=False,
                    reason=(
                        f"Mandatory {effective_cooldown}s cooldown active "
                        f"({remaining}s remaining)"
                    ),
                    threat_category="T2",
                    actions_in_last_hour=len(history),
                    cooldown_remaining_seconds=remaining,
                )

        if len(history) >= self.config.max_actions_per_hour:
            return GuardrailDecision(
                approved=False,
                reason=(
                    f"Hourly rate limit reached: {len(history)}/"
                    f"{self.config.max_actions_per_hour} actions in last 60m"
                ),
                threat_category="T2",
                actions_in_last_hour=len(history),
            )

        if self.config.enable_direction_dampening and key in self._last_action_direction:
            last_ts, last_dir = self._last_action_direction[key]
            curr_dir = 1 if delta > 0 else -1
            if curr_dir != last_dir and (now - last_ts) < (2 * effective_cooldown):
                return GuardrailDecision(
                    approved=False,
                    reason=(
                        "Direction-change dampening blocked rapid scale-up/scale-down "
                        f"reversal within {2 * effective_cooldown}s stabilization window"
                    ),
                    threat_category="T2",
                    actions_in_last_hour=len(history),
                )

        return GuardrailDecision(
            approved=True,
            reason=(
                f"PASS (schema | policy | rate {len(history) + 1}/"
                f"{self.config.max_actions_per_hour} | cooldown)"
            ),
            threat_category=None,
            actions_in_last_hour=len(history) + 1,
            cooldown_remaining_seconds=0.0,
            checks_passed=("schema", "policy", "rate_limit", "cooldown"),
        )

    def record_execution(self, target: TargetResource, replicas_delta: int) -> None:
        """Record an executed scaling operation to activate cooldown and rate-limit counters."""
        now = self._clock()
        key = target.key()
        history = self._prune_old_actions(key, now)
        history.append(now)
        self._last_action_direction[key] = (now, 1 if replicas_delta > 0 else -1)
