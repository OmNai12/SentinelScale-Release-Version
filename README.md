# SentinelScale: An Agentic, Fault-Aware Auto-Scaler for Cloud Clusters

**Author:** Om Nai (Master of Science, Computer Science — California State University, Fresno)  
**Course:** CSCI 298 Research Project — **Advisor:** Dr. Athanasios (Thanos) Aris Panagopoulos  

SentinelScale is an intelligent, closed-loop Kubernetes autoscaling control layer that unifies **eight operational telemetry signals** across performance, infrastructure health, and reliability with **Qdrant RAG incident memory**, **local agentic reasoning (CrewAI + Ollama Llama 3.1 with deterministic rule fallback)**, **defense-in-depth admission guardrails (Threats T1–T5)**, and **50% canary execution with automatic rollback**.

---

## Key Capabilities (FR-1 through FR-8)

1. **Multi-Signal Telemetry (`src/sentinelscale/telemetry/`)**: Polls Prometheus, cAdvisor, `kube-state-metrics`, and the Kubernetes API every **15 seconds** across 8 signals:
   - *Performance (50%)*: `p95_latency_ms` (0.20), `error_rate_5xx` (0.20), `queue_depth` (0.10)
   - *Health (30%)*: `cpu_utilization` (0.15), `memory_utilization` (0.10), `throttling_events` (0.05)
   - *Reliability (20%)*: `pod_restart_count` (0.10), `node_not_ready_events` (0.10)
2. **Composite Risk Score (`src/sentinelscale/risk/`)**: Min-max clip normalization to $[0, 1]$, weighted aggregation $R(t) = \sum_{i=1}^8 w_i \tilde{s}_i(t)$, rolling-window smoothing $\bar{R}(t)$, and risk band classification (`LOW < 0.30`, `MEDIUM 0.30–0.60`, `HIGH 0.60–0.80`, `CRITICAL > 0.80`).
3. **Qdrant RAG Incident Memory (`src/sentinelscale/feedback/`)**: Encodes incident snapshots, YAML plans, outcomes (`committed`, `rolled_back`, `rejected_by_guardrail`), and post-action recovery deltas into Qdrant (`incident_memory` collection) using local privacy-preserving embeddings.
4. **Agentic Planner & Automatic Fallback (`src/sentinelscale/planner/`)**: Orchestrates CrewAI + local Ollama (`llama3.1`) conditioned on live risk and top-$k$ retrieved Qdrant precedents to emit an auditable YAML `action_plan`. Automatically falls back to deterministic rule-based scaling if Ollama is offline.
5. **Multi-Layer Guardrails (`src/sentinelscale/guardrails/`)**: Mitigates Threats **T1–T5** via strict pre-policy YAML schema checks (T3), namespace/kind/`scale`-only allowlists (T5), hard replica floors/ceilings & `max_change_per_action` (T1), **6 actions/hour** rate cap, **300-second mandatory cooldown**, and direction-change dampening (T2).
6. **Canary Execution & Auto-Rollback (`src/sentinelscale/execution/`)**: Applies **50%** of `replicas_delta` via the Kubernetes `AppsV1` scale subresource, observes `rollback_condition` over the observation window, and either commits the full delta or reverts immediately on breach (T4).

---

## Repository Structure

```text
SentiScale/
├── configs/sentinelscale.yaml          # Centralized weights, risk bands, guardrails & plug-in endpoints
├── .env.example                        # Environment overrides for Minikube, Qdrant, Prometheus & Ollama
├── docker-compose.local.yml            # Local Qdrant container stack (port 6333)
├── src/sentinelscale/
│   ├── settings.py                     # Typed YAML + ENV config loader
│   ├── models.py                       # Domain models (Tables 2-4 & Listing 1 schemas)
│   ├── telemetry/                      # Module 1: Prometheus HTTP + K8s collector + fakes
│   ├── risk/                           # Module 2: Eq. (1)-(2) normalization, weights & smoothing
│   ├── planner/                        # Module 3: CrewAI + Ollama Llama 3.1 + rule fallback
│   ├── guardrails/                     # Module 4: YAML schema, T1-T5 policy, 6/hr cap & 300s cooldown
│   ├── execution/                      # Module 5: 50% canary rollout & automatic rollback
│   ├── feedback/                       # Module 6: Qdrant `incident_memory` store & local embeddings
│   └── controller/                     # 12-step closed-loop orchestrator, CLI & `kopf` operator
├── demo/
│   ├── demo_service/                   # Fault-injectable FastAPI microservice + Dockerfile
│   └── load_generator/                 # Scenario S1 3x traffic spike & fault generator
├── deploy/kubernetes/                  # Least-privilege RBAC, Prometheus, Qdrant, demo-service & controller YAMLs
├── simulations/run_simulation.py       # Reproducible S1-S5 discrete-event benchmark vs Default/Custom HPA
├── docs/INTEGRATION_GUIDE.md           # Step-by-step guide to connect Minikube, Qdrant, Prometheus & Ollama
└── tests/                              # 88 offline unit & pipeline tests across all 6 modules
```

---

## Quickstart (Works Immediately Offline — Zero Cluster Required)

### 1. Run All 88 Unit & Pipeline Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 2. Replay the S1 3x Load-Spike Closed-Loop Pipeline (Listing 2 Trace)
```bash
PYTHONPATH=src python3 -m sentinelscale simulate --scenario S1
```
You can also replay `S2` (Diurnal), `S3` (Noisy Neighbor), `S4` (Node Degradation), or `S5` (Pod Crash Loops):
```bash
PYTHONPATH=src python3 -m sentinelscale simulate --scenario S4
```

### 3. Run the 60-Minute (240-Tick) S1–S5 Multi-Baseline Simulation (Table 5)
```bash
PYTHONPATH=src python3 simulations/run_simulation.py
```
Exports structured benchmark tables to `simulations/output/s1_s5_benchmark_results.{json,csv}`.

### 4. Check Readiness of Local Minikube, Prometheus, Qdrant & Ollama
```bash
PYTHONPATH=src python3 -m sentinelscale check-connections
```

---

## Connecting Your Local Minikube, Qdrant & Ollama Later

When you are ready to connect your live local **Minikube** cluster, **Qdrant** vector database, **Prometheus** scraper, and **Ollama (`llama3.1`)**, follow **[`docs/INTEGRATION_GUIDE.md`](docs/INTEGRATION_GUIDE.md)**. Every connection point is marked with `[PLUG-IN POINT 1..4]` in:
- `.env.example`
- `configs/sentinelscale.yaml`
- `src/sentinelscale/execution/canary.py` (`LiveKubernetesScaleClient`)
- `src/sentinelscale/telemetry/collector.py` (`PrometheusKubernetesCollector`)
- `src/sentinelscale/feedback/store.py` (`QdrantIncidentStore`)
- `src/sentinelscale/planner/agent.py` (`AgenticPlanner`)
