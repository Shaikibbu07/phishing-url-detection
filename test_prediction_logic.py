import joblib
import numpy as np
import math

from src.interpretability import explain_url_prediction
from src.feature_extractor import extract_url_features

pipeline = joblib.load('model_pipeline.joblib')

test_suite = [
    # Legitimate URLs
    ("https://google.com", "Legitimate"),
    ("https://www.wikipedia.org", "Legitimate"),
    ("https://github.com/shaikibbu07", "Legitimate"),
    ("https://www.amazon.com/dp/B08N5WRWNW", "Legitimate"),
    ("https://stackoverflow.com/questions/123456/python", "Legitimate"),
    ("https://youtube.com/watch?v=dQw4w9WgXcQ", "Legitimate"),
    ("https://microsoft.com/en-us/windows", "Legitimate"),
    
    # Phishing URLs
    ("http://paypal.com.verify-billing.suspicious-domain.xyz/login", "Phishing"),
    ("http://myxxxcollection.com/v1/js/jih321/bpd.com.do/do/l.popular.php", "Phishing"),
    ("http://192.168.1.1/secure/login.php", "Phishing"),
    ("http://bankofamerica-login-verify.top", "Phishing"),
    ("http://chase.com.security-alert-urgent-notice.click/netbanking", "Phishing"),
    ("http://login.microsoft.com-office365-verification.cloud-app.xyz/auth/login", "Phishing"),
    ("http://secure-apple-id.account-recovery-system.ru/signin?ssl=0", "Phishing")
]

print("=" * 85)
print(f"{'URL':65s} | {'ML Pred':10s} | {'ML Prob':7s}")
print("=" * 85)

for url, expected in test_suite:
    res = explain_url_prediction(url, pipeline)
    print(f"{url:65s} | {res['prediction']:10s} | {res['phishing_probability']:6.2f}%")

print("=" * 85)
