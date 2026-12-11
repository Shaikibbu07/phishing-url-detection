import math
import time
from collections import deque
from typing import Any

from src.interpretability import explain_url_prediction

MITRE_STAGES: dict[str, dict[str, Any]] = {
    "Stage 1: Reconnaissance": {"order": 1, "weight": 0.20, "color": "#38bdf8"},
    "Stage 2: Initial Intrusion": {"order": 2, "weight": 0.40, "color": "#0ea5e9"},
    "Stage 3: Privilege Escalation": {"order": 3, "weight": 0.65, "color": "#f59e0b"},
    "Stage 4: Lateral Movement": {"order": 4, "weight": 0.85, "color": "#f43f5e"},
    "Stage 5: Data Exfiltration": {"order": 5, "weight": 1.00, "color": "#dc2626"},
}


def _compute_betweenness_centrality(node_ids: list[str], adjacency: dict[str, list[str]]) -> dict[str, float]:
    """Compute normalized directed betweenness centrality (Brandes algorithm) without external graph dependencies."""
    n = len(node_ids)
    centrality = {v: 0.0 for v in node_ids}
    if n <= 2:
        return centrality

    for s in node_ids:
        stack: list[str] = []
        pred: dict[str, list[str]] = {w: [] for w in node_ids}
        sigma: dict[str, float] = {w: 0.0 for w in node_ids}
        dist: dict[str, int] = {w: -1 for w in node_ids}
        sigma[s] = 1.0
        dist[s] = 0
        queue: deque[str] = deque([s])

        while queue:
            v = queue.popleft()
            stack.append(v)
            for w in adjacency.get(v, []):
                if dist[w] < 0:
                    queue.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)

        delta: dict[str, float] = {w: 0.0 for w in node_ids}
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                centrality[w] += delta[w]

    scale = 1.0 / ((n - 1) * (n - 2))
    for v in centrality:
        centrality[v] = round(min(1.0, centrality[v] * scale), 4)
    return centrality


def correlate_events(
    events: list[dict[str, Any]],
    pipeline_package: dict | None = None,
    delta_t_sec: float = 1800.0,
    tau_corr: float = 0.35,
    weights: tuple[float, float, float] = (0.45, 0.25, 0.30),
) -> dict[str, Any]:
    """
    Correlate heterogeneous security events (URL clicks, auth logs, escalations)
    using Eq. (8) exponential temporal decay + entity matching and Eq. (9)
    Knowledge Graph node criticality scoring.
    """
    start_t = time.perf_counter()
    if not events:
        return {
            "nodes": [],
            "edges": [],
            "attack_chains": [],
            "summary": {
                "total_events": 0,
                "correlated_edges": 0,
                "active_chains": 0,
                "max_risk_score": 0.0,
                "correlation_time_ms": 0.0,
            },
        }

    w1, w2, w3 = weights
    delta_t = max(1.0, float(delta_t_sec))

    # Normalize & score incoming events chronologically
    sorted_events = sorted(events, key=lambda e: float(e.get("timestamp", 0.0)))
    nodes: list[dict[str, Any]] = []
    for idx, ev in enumerate(sorted_events):
        node_id = str(ev.get("id") or f"E{idx + 1}")
        stage = ev.get("stage", "Stage 1: Reconnaissance")
        stage_meta = MITRE_STAGES.get(stage, {"order": 1, "weight": 0.20, "color": "#38bdf8"})

        url = ev.get("url")
        shap_factors: list[dict[str, Any]] = []
        if url and pipeline_package is not None:
            exp = explain_url_prediction(str(url), pipeline_package)
            threat_prob = float(exp["phishing_probability"]) / 100.0
            shap_factors = exp.get("top_risk_factors", [])
        else:
            threat_prob = float(ev.get("threat_prob", 0.5))
            threat_prob = max(0.0, min(1.0, threat_prob))

        entities = ev.get("entities")
        if isinstance(entities, list) and entities:
            entity_set = {str(x).strip().lower() for x in entities if str(x).strip()}
        else:
            primary = str(ev.get("entity", "unknown")).strip().lower()
            entity_set = {primary}

        nodes.append({
            "id": node_id,
            "timestamp": float(ev.get("timestamp", idx * 60.0)),
            "time_label": str(ev.get("time_label") or f"T+{int(float(ev.get('timestamp', idx * 60.0)))}s"),
            "event_type": str(ev.get("event_type", "Security Alert")),
            "stage": stage,
            "stage_order": stage_meta["order"],
            "mitre_weight": stage_meta["weight"],
            "stage_color": stage_meta["color"],
            "entity": str(ev.get("entity", next(iter(entity_set)))),
            "entity_set": entity_set,
            "url": url,
            "threat_prob": round(threat_prob, 4),
            "shap_factors": shap_factors,
            "details": str(ev.get("details", "")),
        })

    # Eq. (8): Sliding temporal window correlation + entity matching
    edges: list[dict[str, Any]] = []
    adjacency: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    undirected: dict[str, set[str]] = {n["id"]: set() for n in nodes}

    for i in range(len(nodes)):
        for j in range(i):
            ni, nj = nodes[i], nodes[j]
            dt = abs(ni["timestamp"] - nj["timestamp"])
            if dt > delta_t:
                continue
            shared_entities = ni["entity_set"].intersection(nj["entity_set"])
            if not shared_entities:
                continue

            c_temporal = math.exp(-dt / delta_t)
            if c_temporal >= tau_corr:
                edges.append({
                    "source": nj["id"],
                    "target": ni["id"],
                    "weight": round(c_temporal, 4),
                    "shared_entities": sorted(shared_entities),
                    "dt_seconds": round(dt, 1),
                })
                adjacency[nj["id"]].append(ni["id"])
                undirected[nj["id"]].add(ni["id"])
                undirected[ni["id"]].add(nj["id"])

    # Eq. (9): Betweenness centrality + Risk Prioritization Score
    node_ids = [n["id"] for n in nodes]
    centrality = _compute_betweenness_centrality(node_ids, adjacency)

    for n in nodes:
        cb = centrality[n["id"]]
        r_node = (w1 * n["threat_prob"]) + (w2 * cb) + (w3 * n["mitre_weight"])
        n["betweenness_centrality"] = cb
        n["risk_score"] = round(r_node, 4)
        n["risk_percent"] = round(r_node * 100.0, 1)
        n["priority"] = "CRITICAL" if r_node >= 0.72 else ("HIGH" if r_node >= 0.50 else ("MEDIUM" if r_node >= 0.30 else "LOW"))
        n.pop("entity_set", None)

    # Extract connected attack chains
    visited: set[str] = set()
    node_map = {n["id"]: n for n in nodes}
    attack_chains: list[dict[str, Any]] = []

    for nid in node_ids:
        if nid in visited:
            continue
        comp: list[str] = []
        q = deque([nid])
        visited.add(nid)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in undirected[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)

        if len(comp) >= 2:
            comp_nodes = sorted((node_map[cid] for cid in comp), key=lambda x: x["timestamp"])
            stages_hit = sorted({cn["stage"] for cn in comp_nodes}, key=lambda s: MITRE_STAGES.get(s, {}).get("order", 99))
            max_risk = max(cn["risk_score"] for cn in comp_nodes)
            attack_chains.append({
                "chain_id": f"CHAIN-{len(attack_chains) + 1}",
                "node_ids": [cn["id"] for cn in comp_nodes],
                "stages_covered": stages_hit,
                "stage_count": len(stages_hit),
                "max_risk_score": round(max_risk, 4),
                "max_risk_percent": round(max_risk * 100.0, 1),
                "duration_sec": round(comp_nodes[-1]["timestamp"] - comp_nodes[0]["timestamp"], 1),
            })

    attack_chains.sort(key=lambda c: c["max_risk_score"], reverse=True)
    ranked_nodes = sorted(nodes, key=lambda n: n["risk_score"], reverse=True)
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 3)

    return {
        "nodes": nodes,
        "ranked_nodes": ranked_nodes,
        "edges": edges,
        "attack_chains": attack_chains,
        "summary": {
            "total_events": len(nodes),
            "correlated_edges": len(edges),
            "active_chains": len(attack_chains),
            "max_risk_score": round(max((n["risk_score"] for n in nodes), default=0.0), 4),
            "correlation_time_ms": elapsed_ms,
        },
    }


def get_sample_attack_scenarios() -> dict[str, dict[str, Any]]:
    """Return realistic multi-stage APT + phishing attack scenarios for demonstration."""
    return {
        "apt_phishing_chain": {
            "name": "APT Phishing-to-Exfiltration Kill Chain (5 Stages)",
            "description": "Coordinated external recon and credential-harvesting phishing URL escalating into internal lateral movement, alongside an unrelated benign alert.",
            "delta_t_sec": 1800,
            "tau_corr": 0.35,
            "events": [
                {
                    "id": "E1",
                    "timestamp": 0,
                    "time_label": "10:02:10",
                    "event_type": "External Port Scan",
                    "stage": "Stage 1: Reconnaissance",
                    "entity": "185.220.101.45",
                    "entities": ["185.220.101.45", "edge-fw-01"],
                    "threat_prob": 0.68,
                    "details": "TCP SYN sweep against perimeter HTTPS/SSH ports from external IP 185.220.101.45.",
                },
                {
                    "id": "E2",
                    "timestamp": 210,
                    "time_label": "10:05:40",
                    "event_type": "Phishing URL Click",
                    "stage": "Stage 2: Initial Intrusion",
                    "entity": "emp.rahul@corp",
                    "entities": ["185.220.101.45", "emp.rahul@corp", "ws-fin-14"],
                    "url": "http://paypal.com.verify-billing-account.suspicious-domain.top/signin?secure=1",
                    "details": "Endpoint ws-fin-14 accessed high-risk credential-harvesting phishing URL.",
                },
                {
                    "id": "E3",
                    "timestamp": 480,
                    "time_label": "10:10:10",
                    "event_type": "Token Replay & Sudo Escalation",
                    "stage": "Stage 3: Privilege Escalation",
                    "entity": "ws-fin-14",
                    "entities": ["emp.rahul@corp", "ws-fin-14"],
                    "threat_prob": 0.84,
                    "details": "Captured session token replayed; anomalous privilege escalation on ws-fin-14.",
                },
                {
                    "id": "E4",
                    "timestamp": 820,
                    "time_label": "10:15:50",
                    "event_type": "SMB Lateral Movement",
                    "stage": "Stage 4: Lateral Movement",
                    "entity": "db-srv-02",
                    "entities": ["ws-fin-14", "db-srv-02"],
                    "threat_prob": 0.89,
                    "details": "Lateral SMB/WinRM authentication pivot from ws-fin-14 to finance server db-srv-02.",
                },
                {
                    "id": "E5",
                    "timestamp": 1140,
                    "time_label": "10:21:10",
                    "event_type": "Staged Archive Exfiltration",
                    "stage": "Stage 5: Data Exfiltration",
                    "entity": "db-srv-02",
                    "entities": ["db-srv-02", "185.220.101.45"],
                    "threat_prob": 0.96,
                    "details": "Outbound encrypted archive transfer initiated from db-srv-02 toward 185.220.101.45 (blocked).",
                },
                {
                    "id": "E6",
                    "timestamp": 600,
                    "time_label": "10:12:10",
                    "event_type": "Benign Portal Access (Noise)",
                    "stage": "Stage 1: Reconnaissance",
                    "entity": "ws-dev-09",
                    "entities": ["ws-dev-09", "emp.anita@corp"],
                    "url": "https://github.com/python/cpython",
                    "details": "Routine developer access to trusted repository; unlinked to active attack chain.",
                },
            ],
        }
    }
