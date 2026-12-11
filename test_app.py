import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import app

client = TestClient(app)

def test_prediction_api():
    url = "http://paypal.com.verify-billing-account.suspicious-domain.top/signin?secure=1"
    response = client.get(f"/api/predict?url={url}")
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "Phishing"
    assert data["risk_level"] == "High Risk"
    assert "inference_latency_ms" in data
    print("API Test Passed! Prediction:", data["prediction"], "Latency:", data["inference_latency_ms"], "ms")

if __name__ == "__main__":
    test_prediction_api()
