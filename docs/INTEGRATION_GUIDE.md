# Local Integration Guide: Plugging In Minikube, Qdrant, Prometheus & Ollama

SentinelScale is designed so that **every module runs offline out-of-the-box** (for unit testing and dry-run simulation), and switches to **live cluster orchestration** by flipping four configuration switches in `.env` or `configs/sentinelscale.yaml`.

Run the built-in readiness checker at any time to verify what is currently online:

```bash
PYTHONPATH=src python3 -m sentinelscale check-connections
```

---

## 1. Where Every Plug-In Point Lives in Code & Config

| External System | Config Section (`configs/sentinelscale.yaml`) | Env Variable Override (`.env`) | Adapter Class in `src/sentinelscale/` |
| :--- | :--- | :--- | :--- |
| **1. Minikube / Kubernetes API** | `kubernetes.mode` (`mock` $\rightarrow$ `live`), `kubernetes.kubeconfig_path`, `kubernetes.context` | `SENTINELSCALE_K8S_MODE=live`<br>`SENTINELSCALE_K8S_CONTEXT=minikube` | `execution/canary.py` (`LiveKubernetesScaleClient`) & `telemetry/collector.py` |
| **2. Prometheus Scraper** | `prometheus.mode` (`mock` $\rightarrow$ `live`), `prometheus.url` | `SENTINELSCALE_TELEMETRY_MODE=live`<br>`SENTINELSCALE_PROMETHEUS_URL=http://localhost:9090` | `telemetry/collector.py` (`PrometheusKubernetesCollector` + `DEFAULT_PROMQL_TEMPLATES`) |
| **3. Qdrant Vector DB** | `qdrant.backend` (`memory` $\rightarrow$ `qdrant`), `qdrant.url`, `qdrant.collection_name` | `SENTINELSCALE_RAG_BACKEND=qdrant`<br>`SENTINELSCALE_QDRANT_URL=http://localhost:6333` | `feedback/store.py` (`QdrantIncidentStore`) & `feedback/embeddings.py` |
| **4. Ollama (Llama 3.1) + CrewAI** | `planner.mode` (`crewai_ollama` / `ollama_http` / `rule_only`), `planner.ollama_base_url` | `SENTINELSCALE_PLANNER_MODE=crewai_ollama`<br>`SENTINELSCALE_OLLAMA_MODEL=llama3.1` | `planner/agent.py` (`AgenticPlanner` + automatic `DeterministicRulePlanner` fallback) |

---

## 2. Step-by-Step Setup When You Spin Up Minikube & Qdrant

### Step A — Install Python Environment & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[agent,operator,demo,simulation,dev]"
cp .env.example .env
```

### Step B — Start Local Qdrant (`incident_memory` Vector Store)
You can run Qdrant **either** via Docker on your laptop **or** inside Minikube:

**Option 1: Local Docker Compose (Recommended for laptop development)**
```bash
docker compose -f docker-compose.local.yml up -d qdrant
sentinelscale init-qdrant
```

**Option 2: Inside Minikube**
```bash
kubectl apply -f deploy/kubernetes/02-qdrant.yaml
kubectl port-forward svc/qdrant 6333:6333
sentinelscale init-qdrant
```

Then update `.env`:
```env
SENTINELSCALE_RAG_BACKEND=qdrant
SENTINELSCALE_QDRANT_URL=http://localhost:6333
```

### Step C — Start Local Ollama (Llama 3.1) for CrewAI Reasoning
```bash
ollama serve
# In a second terminal:
ollama pull llama3.1
```
> **Note (FR-8 Fallback):** Even if Ollama is not running, `SENTINELSCALE_PLANNER_MODE=crewai_ollama` will automatically detect that `localhost:11434` is offline and fall back to `DeterministicRulePlanner` without crashing.

### Step D — Start Minikube, Build `demo-service` & Deploy Manifests
```bash
minikube start --cpus=4 --memory=6144
minikube addons enable metrics-server

# Point Docker CLI to Minikube's internal image daemon and build demo-service
eval $(minikube docker-env)
docker build -t sentinelscale/demo-service:latest -f demo/demo_service/Dockerfile .

# Apply least-privilege RBAC, Prometheus (15s scrape), Qdrant, and demo-service
kubectl apply -f deploy/kubernetes/01-rbac.yaml
kubectl apply -f deploy/kubernetes/02-qdrant.yaml
kubectl apply -f deploy/kubernetes/03-prometheus.yaml
kubectl apply -f deploy/kubernetes/04-demo-service.yaml

# Wait for pods to reach Ready
kubectl get pods -w
```

### Step E — Port-Forward Prometheus & Demo-Service, Flip `.env` to `live`, and Launch!
Open three terminals:

**Terminal 1 — Port-forwards:**
```bash
kubectl port-forward svc/prometheus 9090:9090 &
kubectl port-forward svc/demo-service 8080:8080 &
```

**Terminal 2 — Update `.env` to `live` and run SentinelScale:**
```env
SENTINELSCALE_K8S_MODE=live
SENTINELSCALE_K8S_CONTEXT=minikube
SENTINELSCALE_TELEMETRY_MODE=live
SENTINELSCALE_PROMETHEUS_URL=http://localhost:9090
SENTINELSCALE_RAG_BACKEND=qdrant
SENTINELSCALE_QDRANT_URL=http://localhost:6333
SENTINELSCALE_PLANNER_MODE=crewai_ollama
SENTINELSCALE_OLLAMA_MODEL=llama3.1
```
```bash
sentinelscale check-connections
sentinelscale run --namespace default --deployment demo-service --interval 15s
```

**Terminal 3 — Trigger Scenario S1 (2-Minute 3x Load Spike & Fault Injection):**
```bash
python3 demo/load_generator/load_generator.py \
  --target-url http://localhost:8080 \
  --duration 120 \
  --inject-fault
```
Watch Terminal 2 capture the rising risk score $\bar{R}(t) \ge 0.30$ in ~30 seconds, retrieve similar S1 incidents from Qdrant, generate a validated YAML `action_plan`, scale `demo-service` via a 50% canary step (`2 -> 3 -> 4` replicas), and log the `COMMITTED` outcome back into Qdrant!
