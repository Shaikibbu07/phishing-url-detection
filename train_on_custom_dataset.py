import os
import sys
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset_builder import load_custom_csv_dataset, build_dataset
from src.train_models import evaluate_classifier_suite

def main():
    parser = argparse.ArgumentParser(description="Universal CSV Dataset Retraining Tool")
    parser.add_argument("--csv", type=str, help="Path to custom CSV dataset file (e.g., phishing_site_urls.csv)")
    parser.add_argument("--max-samples", type=int, default=50000, help="Maximum number of rows to ingest from CSV")
    args = parser.parse_args()

    print("=" * 80)
    print(" 🚀 UNIVERSAL DATASET RETRAINING ENGINE")
    print("=" * 80)

    if args.csv and os.path.exists(args.csv):
        print(f"\n[Step 1/3] Loading Custom CSV Dataset: '{args.csv}'...")
        X, y, _ = load_custom_csv_dataset(args.csv, max_samples=args.max_samples)
    else:
        print("\n[Step 1/3] No custom CSV specified or file not found. Generating default benchmark dataset...")
        X, y, _, _ = build_dataset(num_samples=10000, seed=42)

    # Build OOD dataset for generalization testing
    _, _, X_ood, y_ood = build_dataset(num_samples=1000, seed=99)

    print(f"\n[Step 2/3] Training 6 Lightweight Models on Dataset ({X.shape[0]} samples)...")
    model_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_pipeline.joblib")
    results, pipeline_package = evaluate_classifier_suite(X, y, X_ood, y_ood, model_save_path=model_save_path)

    print("\n" + "=" * 80)
    print(f" 📊 TRAINED MODEL MATRIX (Best: {pipeline_package['best_model_name']})")
    print("=" * 80)
    for r in results:
        print(f"• {r['Model']:20s} | Acc: {r['Accuracy']:.4f} | F1: {r['F1-Score']:.4f} | OOD Acc: {r['OOD Accuracy']:.4f} | Latency: {r['Latency (ms)']:.4f} ms")

    print("\n" + "=" * 80)
    print(f" 🎉 SUCCESSFULLY RETRAINED & SAVED TO 'model_pipeline.joblib'")
    print("=" * 80)

if __name__ == "__main__":
    main()
