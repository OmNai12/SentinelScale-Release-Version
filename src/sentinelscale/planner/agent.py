"""Agentic Planner with CrewAI + Ollama (Llama 3.1) and Deterministic Rule Fallback (FR-4, FR-8).

==============================================================================
[PLUG-IN POINT 4] Connecting Local Ollama + CrewAI
------------------------------------------------------------------------------
1. Install and start Ollama locally:
     `ollama serve`
     `ollama pull llama3.1`
2. Install optional agent dependencies:
     `pip install -e ".[agent]"`
3. Set `SENTINELSCALE_PLANNER_MODE=crewai_ollama` (or `ollama_http` for direct
   zero-overhead HTTP inference) and `SENTINELSCALE_OLLAMA_MODEL=llama3.1`.
4. If Ollama is stopped or times out, `AgenticPlanner` automatically falls back
   to `DeterministicRulePlanner` (FR-8) with zero interruption!
==============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import time
from typing import Callable
import urllib.error
import urllib.request
import uuid

from sentinelscale.models import (
    ActionConstraints,
    ActionParameters,
    ActionPlan,
    IncidentMemoryRecord,
    IncidentOutcome,
    RiskAssessment,
    RiskBand,
    RollbackCondition,
    TelemetrySnapshot,
    utc_now_iso,
)
from sentinelscale.planner.prompts import (
    SRE_AGENT_BACKSTORY,
    SRE_AGENT_GOAL,
    SRE_AGENT_ROLE,
    build_sre_planning_prompt,
)
from sentinelscale.settings import (
    CanaryConfig,
    GuardrailConfig,
    PlannerConnectionConfig,
)
from sentinelscale.yaml_compat import safe_dump_yaml


_FENCED_YAML_RE = re.compile(r"```(?:yaml|yml)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_yaml_block(raw_text: str) -> str:
    """Extract clean YAML payload from LLM markdown fences or preamble prose."""
    match = _FENCED_YAML_RE.search(raw_text)
    if match:
        return match.group(1).strip()
    idx = raw_text.find("action_plan:")
    if idx != -1:
        return raw_text[idx:].strip()
    return raw_text.strip()


@dataclass(frozen=True)
class PlanDraft:
    """Raw YAML plan string + metadata produced by Step 5 before Step 6 schema validation."""

    raw_yaml: str
    planner_source: str
    latency_seconds: float
    structured_plan: ActionPlan | None = None


class DeterministicRulePlanner:
    """Auditable deterministic rule-based planner used as standalone or FR-8 automatic fallback."""

    def __init__(
        self,
        guardrails: GuardrailConfig | None = None,
        canary: CanaryConfig | None = None,
    ) -> None:
        self.guardrails = guardrails or GuardrailConfig()
        self.canary = canary or CanaryConfig()

    def generate_plan(
        self,
        snapshot: TelemetrySnapshot,
        risk: RiskAssessment,
        similar_incidents: list[IncidentMemoryRecord] | None = None,
    ) -> PlanDraft:
        t0 = time.perf_counter()
        incidents = similar_incidents or []

        # Base scale-up step determined by risk band
        if risk.band == RiskBand.CRITICAL:
            delta = min(3, self.guardrails.max_change_per_action)
        elif risk.band == RiskBand.HIGH:
            delta = min(2, self.guardrails.max_change_per_action)
        elif risk.band == RiskBand.MEDIUM:
            delta = (
                2
                if (snapshot.p95_latency_ms > 200.0 or snapshot.queue_depth >= 25.0)
                else 1
            )
            delta = min(delta, self.guardrails.max_change_per_action)
        else:
            delta = 0

        # Adapt from top Qdrant incident memory if highly similar
        rag_note = ""
        for inc in incidents:
            if inc.similarity_score >= 0.80:
                ap = inc.action_plan.get("action_plan", inc.action_plan)
                hist_delta = ap.get("parameters", {}).get("replicas_delta")
                if (
                    inc.outcome == IncidentOutcome.COMMITTED
                    and isinstance(hist_delta, int)
                    and 1 <= hist_delta <= self.guardrails.max_change_per_action
                ):
                    delta = hist_delta
                    rag_note = f" (matched Qdrant precedent score={inc.similarity_score:.2f})"
                    break
                if inc.outcome == IncidentOutcome.ROLLED_BACK and hist_delta == delta:
                    delta = max(1, delta - 1)
                    rag_note = " (conservative delta after prior rollback in Qdrant)"
                    break

        # Clamp within replica ceiling so rule fallback never violates T1 bounds
        headroom = max(0, self.guardrails.max_replicas - snapshot.current_replicas)
        if headroom > 0:
            delta = min(delta, headroom)
        delta = max(1, delta) if headroom > 0 else 1

        reasons: list[str] = []
        if snapshot.p95_latency_ms > 200.0:
            reasons.append(f"p95={snapshot.p95_latency_ms:.0f}ms > 200ms")
        if snapshot.error_rate_5xx > 0.01:
            reasons.append(f"5xx={snapshot.error_rate_5xx * 100:.1f}% > 1.0%")
        if snapshot.queue_depth >= 20.0:
            reasons.append(f"queue={snapshot.queue_depth:.0f}")
        if snapshot.pod_restart_count >= 2.0:
            reasons.append(f"restarts={snapshot.pod_restart_count:.0f}")
        if snapshot.node_not_ready_events >= 1.0:
            reasons.append(f"node_not_ready={snapshot.node_not_ready_events:.0f}")
        if snapshot.throttling_events >= 10.0:
            reasons.append(f"throttling={snapshot.throttling_events:.0f}")
        if not reasons:
            reasons.append(f"smoothed risk R(t)={risk.smoothed_risk:.2f} [{risk.band.value}]")

        rationale = f"{' & '.join(reasons)}; proactive +{delta} scale{rag_note}"
        elapsed = round(time.perf_counter() - t0, 4)

        plan = ActionPlan(
            id=str(uuid.uuid4()),
            timestamp=utc_now_iso(),
            action_type="scale",
            target=snapshot.target,
            parameters=ActionParameters(replicas_delta=delta, max_surge="25%"),
            constraints=ActionConstraints(
                max_change_per_action=self.guardrails.max_change_per_action,
                cooldown_seconds=self.guardrails.cooldown_seconds,
            ),
            rollback_condition=RollbackCondition(
                metric=self.canary.default_rollback_metric,
                threshold=self.canary.default_rollback_threshold,
            ),
            rationale=rationale,
            planner_source="rule_fallback",
            planning_latency_seconds=elapsed,
        )
        raw_yaml = safe_dump_yaml(plan.to_yaml_dict())
        return PlanDraft(
            raw_yaml=raw_yaml,
            planner_source="rule_fallback",
            latency_seconds=elapsed,
            structured_plan=plan,
        )


class AgenticPlanner:
    """Orchestrates CrewAI + Ollama (Llama 3.1) with automatic FR-8 rule-based fallback."""

    def __init__(
        self,
        config: PlannerConnectionConfig | None = None,
        guardrails: GuardrailConfig | None = None,
        canary: CanaryConfig | None = None,
        llm_callable: Callable[[str], str] | None = None,
    ) -> None:
        self.config = config or PlannerConnectionConfig()
        self.guardrails = guardrails or GuardrailConfig()
        self.canary = canary or CanaryConfig()
        self.rule_planner = DeterministicRulePlanner(
            guardrails=self.guardrails, canary=self.canary
        )
        self._llm_callable = llm_callable

    def _invoke_crewai_ollama(self, prompt: str) -> str:
        """Execute CrewAI single-agent SRE reasoning over local Ollama Llama 3.1."""
        from crewai import Agent, Crew, LLM, Process, Task  # type: ignore[import-untyped]

        model_id = self.config.ollama_model
        if not model_id.startswith("ollama/"):
            model_id = f"ollama/{model_id}"

        llm = LLM(
            model=model_id,
            base_url=self.config.ollama_base_url,
            temperature=self.config.temperature,
        )
        agent = Agent(
            role=SRE_AGENT_ROLE,
            goal=SRE_AGENT_GOAL,
            backstory=SRE_AGENT_BACKSTORY,
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        task = Task(
            description=prompt,
            expected_output="A strictly valid YAML document starting with `action_plan:`.",
            agent=agent,
        )
        crew = Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
        )
        result = crew.kickoff()
        return str(result)

    def _invoke_ollama_http(self, prompt: str) -> str:
        """Direct local Ollama `/api/generate` call (zero framework overhead)."""
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/generate"
        model_name = self.config.ollama_model.removeprefix("ollama/")
        body = {
            "model": model_name,
            "system": f"{SRE_AGENT_ROLE}. {SRE_AGENT_BACKSTORY}",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.config.temperature},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload.get("response", ""))

    def generate_plan(
        self,
        snapshot: TelemetrySnapshot,
        risk: RiskAssessment,
        similar_incidents: list[IncidentMemoryRecord] | None = None,
    ) -> PlanDraft:
        """Synthesize YAML action_plan via LLM or fall back deterministically on endpoint failure."""
        incidents = similar_incidents or []
        mode = self.config.mode.lower()

        if mode == "rule_only" and self._llm_callable is None:
            return self.rule_planner.generate_plan(snapshot, risk, incidents)

        prompt = build_sre_planning_prompt(snapshot, risk, incidents, self.guardrails)
        t0 = time.perf_counter()

        try:
            if self._llm_callable is not None:
                raw_output = self._llm_callable(prompt)
                source = f"Ollama/{self.config.ollama_model}"
            elif mode == "crewai_ollama":
                try:
                    raw_output = self._invoke_crewai_ollama(prompt)
                    source = f"CrewAI/Ollama/{self.config.ollama_model}"
                except ImportError:
                    # CrewAI extra not yet installed; try direct local Ollama HTTP before rule fallback
                    raw_output = self._invoke_ollama_http(prompt)
                    source = f"Ollama/{self.config.ollama_model}"
            elif mode == "ollama_http":
                raw_output = self._invoke_ollama_http(prompt)
                source = f"Ollama/{self.config.ollama_model}"
            else:
                return self.rule_planner.generate_plan(snapshot, risk, incidents)

            elapsed = round(time.perf_counter() - t0, 4)
            cleaned_yaml = extract_yaml_block(raw_output)
            if not cleaned_yaml:
                raise RuntimeError("Empty response from LLM endpoint")
            return PlanDraft(
                raw_yaml=cleaned_yaml,
                planner_source=source,
                latency_seconds=elapsed,
                structured_plan=None,
            )
        except (
            OSError,
            TimeoutError,
            urllib.error.URLError,
            RuntimeError,
            ConnectionError,
        ):
            # FR-8: Automatic deterministic rule-based fallback when Ollama is offline/unreachable
            return self.rule_planner.generate_plan(snapshot, risk, incidents)
