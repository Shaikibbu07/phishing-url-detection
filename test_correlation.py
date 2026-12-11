import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import app

client = TestClient(app)


def test_health_and_correlation():
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "healthy"
    assert h["feature_count"] == 26
    print("✓ /health check passed:", h)

    r_sample = client.get("/api/correlate/sample")
    assert r_sample.status_code == 200
    data = r_sample.json()
    assert data["summary"]["total_events"] == 6
    assert data["summary"]["correlated_edges"] >= 4
    assert data["summary"]["active_chains"] == 1
    chain = data["attack_chains"][0]
    assert chain["stage_count"] == 5
    print("✓ /api/correlate/sample passed! Chain:", chain["node_ids"], "Stages:", chain["stage_count"])

    r_post = client.post("/api/correlate", json={
        "delta_t_sec": 1200,
        "tau_corr": 0.4,
        "events": [
            {"id": "A1", "timestamp": 0, "stage": "Stage 1: Reconnaissance", "entity": "host-1", "threat_prob": 0.7},
            {"id": "A2", "timestamp": 120, "stage": "Stage 2: Initial Intrusion", "entity": "host-1", "url": "http://paypal.com.verify.top/login"},
            {"id": "A3", "timestamp": 300, "stage": "Stage 4: Lateral Movement", "entity": "host-1", "threat_prob": 0.9},
        ],
    })
    assert r_post.status_code == 200
    p_data = r_post.json()
    assert p_data["summary"]["active_chains"] == 1
    assert p_data["ranked_nodes"][0]["risk_score"] > 0.5
    print("✓ /api/correlate POST passed! Max risk:", p_data["summary"]["max_risk_score"])

    # Dataset info & Sample CSV download
    r_info = client.get("/api/dataset/info")
    assert r_info.status_code == 200
    assert r_info.json()["builtin_datasets"]["multi_source_available"] is True
    r_csv = client.get("/api/dataset/sample-csv")
    assert r_csv.status_code == 200
    assert "URL,Label" in r_csv.text
    print("✓ /api/dataset/info and /api/dataset/sample-csv passed!")

    # Upload CSV & Retrain endpoint
    csv_payload = (
        "URL,Label\n"
        "https://demo-phish-portal.vercel.app/login,phishing\n"
        "https://secure-bank-kyc-update.pages.dev/auth,phishing\n"
        "https://docs.python.org/3/tutorial/,legitimate\n"
        "https://fastapi.tiangolo.com/,legitimate\n"
    )
    r_up = client.post(
        "/api/train/upload",
        json={
            "csv_text": csv_payload,
            "filename": "custom_test.csv",
            "merge_builtin": True,
        },
    )
    assert r_up.status_code == 200
    up_data = r_up.json()
    assert up_data["status"] == "trained"
    assert up_data["dataset_summary"]["total_samples"] >= 10084
    print("✓ /api/train/upload passed! Best model:", up_data["best_model"], "Samples:", up_data["dataset_summary"]["total_samples"])


if __name__ == "__main__":
    test_health_and_correlation()
