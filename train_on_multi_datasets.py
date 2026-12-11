import os
import sys
import csv
import time
import random
import urllib.request
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.feature_extractor import extract_url_features, FEATURE_NAMES, sanitize_url
from src.dataset_builder import generate_legitimate_url, generate_phishing_url, OOD_PHISHING_TEMPLATES, LEGITIMATE_DOMAINS, LEGITIMATE_PATHS
from src.train_models import evaluate_classifier_suite

def fetch_multi_source_datasets():
    print("=" * 80)
    print(" 🌐 FETCHING & AGGREGATING MULTI-SOURCE GLOBAL DATASETS")
    print("=" * 80)
    
    dest_dir = os.path.dirname(os.path.abspath(__file__))
    combined_csv_path = os.path.join(dest_dir, "multi_source_phishing_dataset.csv")

    phishing_urls = []
    legitimate_urls = []

    # 1. URLhaus Abuse.ch Feed
    print("\n[Source 1/4] Fetching URLhaus (Abuse.ch) real malware/phishing distribution feed...")
    try:
        req = urllib.request.Request('https://urlhaus.abuse.ch/downloads/csv_recent/', headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            text = resp.read().decode('utf-8', errors='ignore')
            lines = [line for line in text.splitlines() if not line.startswith('#')]
            reader = csv.reader(lines)
            cnt = 0
            for row in reader:
                if len(row) >= 3 and row[2].startswith(('http://', 'https://')):
                    phishing_urls.append(row[2].strip())
                    cnt += 1
                    if cnt >= 5000:
                        break
        print(f"  ✓ Loaded {cnt} live malware & phishing URLs from URLhaus!")
    except Exception as e:
        print("  ⚠️ URLhaus fetch error:", e)

    # 2. Stamparm Blackbook Feed
    print("\n[Source 2/4] Fetching Stamparm Blackbook Threat Intelligence feed...")
    try:
        req = urllib.request.Request('https://raw.githubusercontent.com/stamparm/blackbook/master/blackbook.txt', headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            text = resp.read().decode('utf-8', errors='ignore')
            cnt = 0
            for line in text.splitlines():
                l = line.strip()
                if l and not l.startswith('#'):
                    phishing_urls.append(f"http://{l}/login")
                    cnt += 1
                    if cnt >= 5000:
                        break
        print(f"  ✓ Loaded {cnt} malicious domains from Stamparm Blackbook!")
    except Exception as e:
        print("  ⚠️ Stamparm Blackbook fetch error:", e)

    # 3. OpenPhish Zero-Day Feed
    print("\n[Source 3/4] Fetching OpenPhish Community Feed...")
    try:
        req = urllib.request.Request('https://raw.githubusercontent.com/openphish/feed/main/feed.txt', headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            text = resp.read().decode('utf-8', errors='ignore')
            cnt = 0
            for line in text.splitlines():
                l = line.strip()
                if l and l.startswith(('http://', 'https://')):
                    phishing_urls.append(l)
                    cnt += 1
        print(f"  ✓ Loaded {cnt} zero-day phishing URLs from OpenPhish!")
    except Exception as e:
        print("  ⚠️ OpenPhish fetch error:", e)

    # 4. Legitimate Clean Top Sites
    print("\n[Source 4/4] Generating Legitimate URL Corpus from Tranco/Alexa Top Domains...")
    legit_base_domains = LEGITIMATE_DOMAINS + [
        "wikipedia.org", "github.com", "stackoverflow.com", "reddit.com", "nytimes.com",
        "bbc.com", "cnn.com", "apple.com", "microsoft.com", "amazon.com", "google.com",
        "youtube.com", "linkedin.com", "twitter.com", "instagram.com", "pinterest.com",
        "adobe.com", "wordpress.org", "vimeo.com", "tumblr.com", "mozilla.org",
        "salesforce.com", "dropbox.com", "spotify.com", "twitch.tv", "soundcloud.com"
    ]
    extra_paths = ["/search"] + ["/view?id=" + str(i) for i in range(100, 150)]
    all_paths = LEGITIMATE_PATHS + extra_paths

    for d in legit_base_domains:
        for p in all_paths:
            legitimate_urls.append(f"https://www.{d}{p}")
            legitimate_urls.append(f"http://{d}{p}")
    
    # Fill remaining legitimate URLs to balance
    while len(legitimate_urls) < len(phishing_urls):
        legitimate_urls.append(generate_legitimate_url())

    # Target 5,000 samples per class (10,000 total)
    target_count = min(5000, len(phishing_urls), len(legitimate_urls))
    phishing_urls = random.sample(phishing_urls, target_count)
    legitimate_urls = random.sample(legitimate_urls, target_count)

    print(f"\nCombining multi-source feeds into balanced master dataset ({target_count * 2} samples)...")
    
    rows = []
    for u in phishing_urls:
        rows.append((u, 1))
    for u in legitimate_urls:
        rows.append((u, 0))
    
    random.seed(42)
    random.shuffle(rows)

    with open(combined_csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["URL", "Label"])
        for u, l in rows:
            writer.writerow([u, l])
            
    print(f"  ✓ Successfully created multi-source dataset CSV: {combined_csv_path}")
    print(f"    - Phishing URLs: {len(phishing_urls)}")
    print(f"    - Legitimate URLs: {len(legitimate_urls)}")
    print(f"    - Total Samples: {len(rows)}")

    return combined_csv_path, rows

def train_and_save_pipeline(combined_csv_path, rows):
    print("\n" + "=" * 80)
    print(" 🚀 EXTRACTING 26 DYNAMIC FEATURES & TRAINING MODEL SUITE")
    print("=" * 80)

    X_list = []
    y_list = []
    valid_urls = []

    for idx, (url, label) in enumerate(rows):
        feat = extract_url_features(url)
        X_list.append(feat)
        y_list.append(label)
        valid_urls.append(url)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    # Create OOD test set from templates
    X_ood_list = []
    y_ood_list = []
    for url in OOD_PHISHING_TEMPLATES:
        X_ood_list.append(extract_url_features(url))
        y_ood_list.append(1)
    X_ood = np.array(X_ood_list, dtype=np.float32)
    y_ood = np.array(y_ood_list, dtype=np.int32)

    print(f"\nExtracted Feature Matrix Shape: {X.shape}")
    print(f"Labels Distribution: Phishing={np.sum(y==1)}, Legitimate={np.sum(y==0)}")

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_pipeline.joblib")
    results, pipeline_package = evaluate_classifier_suite(X, y, X_ood, y_ood, model_save_path=model_path)

    print("\n" + "-" * 75)
    print(f"{'Model Name':25s} | {'Accuracy':9s} | {'OOD Acc':9s} | {'F1-Score':9s} | {'Latency':9s}")
    print("-" * 75)
    for r in results:
        m_name = r["Model"]
        acc = r["Accuracy"] * 100
        ood_acc = r["OOD Accuracy"] * 100
        f1 = r["F1-Score"] * 100
        lat = r["Latency (ms)"]
        print(f"{m_name:25s} | {acc:8.2f}% | {ood_acc:8.2f}% | {f1:8.2f}% | {lat:6.3f}ms")
    print("-" * 75)

    best_model_name = pipeline_package["best_model_name"]
    print(f"\n🏆 Best Selected Model: {best_model_name}")

    return pipeline_package

if __name__ == "__main__":
    csv_path, rows = fetch_multi_source_datasets()
    pipeline = train_and_save_pipeline(csv_path, rows)
    print("\n✅ MULTI-DATASET RETRAINING COMPLETE!")
