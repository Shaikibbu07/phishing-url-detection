import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset_builder import build_dataset, generate_legitimate_url, generate_phishing_url
from src.train_models import evaluate_classifier_suite
from src.robustness_eval import evaluate_robustness
from src.interpretability import get_global_feature_importance, explain_url_prediction

def print_markdown_table(dicts: list[dict]):
    if not dicts:
        return
    headers = list(dicts[0].keys())
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    print(header_line)
    print(sep_line)
    for row in dicts:
        vals = [str(row[h]) for h in headers]
        print("| " + " | ".join(vals) + " |")

def main():
    print("=" * 80)
    print(" 🚀 RUNNING LIGHTWEIGHT PHISHING URL DETECTION EXPERIMENTS")
    print("=" * 80)

    # 1. Dataset Generation
    print("\n[Step 1/4] Building In-Distribution (10,000 URLs) & Out-of-Distribution (1,000 URLs) Datasets...")
    start_time = time.time()
    X, y, X_ood, y_ood = build_dataset(num_samples=10000, seed=42)
    print(f"✓ Dataset constructed in {round(time.time() - start_time, 2)}s.")
    print(f"  - In-Distribution Shape: {X.shape} (Balance: {sum(y==0)} Legitimate / {sum(y==1)} Phishing)")
    print(f"  - Out-of-Distribution Shape: {X_ood.shape} (Balance: {sum(y_ood==0)} Legitimate / {sum(y_ood==1)} Phishing)")

    # 2. Train & Benchmark Lightweight Classifiers
    print("\n[Step 2/4] Training & Benchmarking 6 Lightweight Machine Learning Models...")
    model_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_pipeline.joblib")
    results, pipeline_package = evaluate_classifier_suite(X, y, X_ood, y_ood, model_save_path=model_save_path)

    print("\n" + "=" * 80)
    print(" 📊 MODEL PERFORMANCE & GENERALIZATION COMPARISON TABLE")
    print("=" * 80)
    print_markdown_table(results)

    # 3. Robustness Evaluation
    print("\n[Step 3/4] Evaluating Adversarial Robustness under 5 Perturbation Attack Types...")
    test_urls = [generate_legitimate_url() for _ in range(250)] + [generate_phishing_url() for _ in range(250)]
    y_test_robust = np.array([0] * 250 + [1] * 250, dtype=np.int32)

    robustness_results = evaluate_robustness(pipeline_package, test_urls, y_test_robust)
    print("\n" + "=" * 80)
    print(f" 🛡️ ADVERSARIAL ROBUSTNESS RESULTS ({pipeline_package['best_model_name']})")
    print("=" * 80)
    print_markdown_table(robustness_results)

    # 4. Interpretability & Local Explanation
    print("\n[Step 4/4] Computing Global Feature Importance & Sample URL Interpretability...")
    feat_imp = get_global_feature_importance(pipeline_package)
    print("\n" + "=" * 80)
    print(" 🔍 TOP 10 GLOBAL FEATURE IMPORTANCES")
    print("=" * 80)
    print_markdown_table(feat_imp[:10])

    # Sample URL Explanation Test
    sample_phishing_url = "http://paypal.com.verify-billing-account.suspicious-domain.top/signin?secure=1"
    explanation = explain_url_prediction(sample_phishing_url, pipeline_package)
    print("\n" + "=" * 80)
    print(f" 💡 EXPLAINABLE AI (XAI) PER-URL INTERPRETABILITY DEMO")
    print("=" * 80)
    print(f"URL: {explanation['url']}")
    print(f"Prediction: {explanation['prediction']} ({explanation['phishing_probability']}% Risk Score - {explanation['risk_level']})")
    print("\nTop Risk Factors Contributing to Phishing Flag:")
    for rf in explanation['top_risk_factors']:
        print(f"  • {rf['feature']}: value = {rf['raw_value']} (Impact Score: +{round(rf['impact_score'], 4)})")

    print("\n" + "=" * 80)
    print(" 🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()
