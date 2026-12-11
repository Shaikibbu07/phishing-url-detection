import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import app

client = TestClient(app)

def test_v2_endpoints():
    # 1. Single Predict Endpoint
    url = "http://paypal.com.verify-billing-account.suspicious-domain.top/signin?secure=1"
    r1 = client.get(f"/api/predict?url={url}")
    assert r1.status_code == 200
    data1 = r1.json()
    assert data1["prediction"] == "Phishing"
    assert "sanitized_url" in data1
    print("✓ /api/predict test passed!")

    # 2. Attack Simulation Endpoint
    r2 = client.get(f"/api/robustness-simulate?url={url}&attack_type=Typosquatting")
    assert r2.status_code == 200
    data2 = r2.json()
    assert "perturbed_url" in data2
    print("✓ /api/robustness-simulate test passed!")

    # 3. Benchmark Matrix Endpoint
    r3 = client.get("/api/benchmark-matrix")
    assert r3.status_code == 200
    data3 = r3.json()
    assert "models" in data3
    print("✓ /api/benchmark-matrix test passed!")

    # 4. Batch Predict Endpoint
    r4 = client.post("/api/batch-predict", json={"urls": ["https://google.com", url]})
    assert r4.status_code == 200
    data4 = r4.json()
    assert len(data4["results"]) == 2
    print("✓ /api/batch-predict test passed!")

    print("\n🎉 ALL V2.0 ENDPOINTS TESTED SUCCESSFULLY!")

if __name__ == "__main__":
    test_v2_endpoints()
