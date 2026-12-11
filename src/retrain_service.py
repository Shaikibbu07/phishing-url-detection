import csv
import io
import os
import time
from typing import Any

import numpy as np

from src.dataset_builder import build_dataset, load_custom_csv_dataset
from src.feature_extractor import extract_url_features
from src.interpretability import explain_url_prediction
from src.train_models import evaluate_classifier_suite

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MULTI_SOURCE_CSV = os.path.join(BASE_DIR, "multi_source_phishing_dataset.csv")
MODERN_CSV = os.path.join(BASE_DIR, "sample_modern_phishing_dataset.csv")
OPENPHISH_TXT = os.path.join(BASE_DIR, "openphish_feed.txt")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "model_pipeline.joblib")

PHISHING_TOKENS = {"bad", "phishing", "1", "malicious", "yes", "true", "fake", "1.0", "spam", "phish"}
LEGIT_TOKENS = {"good", "legitimate", "0", "benign", "no", "false", "safe", "0.0", "ham", "clean", "legit"}


def parse_csv_text(text: str, max_samples: int = 50000) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Parse CSV text with flexible header/label matching into feature matrix X and label vector y."""
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        raise ValueError("Uploaded CSV is empty.")

    first_row_lower = [c.strip().lower() for c in rows[0]]
    has_header = any(
        tok in first_row_lower
        for tok in ["url", "urls", "site", "domain", "link", "label", "labels", "type", "class", "status", "target"]
    )

    url_idx, label_idx = 0, 1
    data_rows = rows
    if has_header:
        url_idx, label_idx = -1, -1
        for idx, col in enumerate(first_row_lower):
            if col in {"url", "urls", "site", "domain", "link", "web_page", "phishing_url"}:
                url_idx = idx
            elif col in {"label", "labels", "type", "class", "status", "target", "result", "phishing"}:
                label_idx = idx
        if url_idx == -1:
            url_idx = 0
        if label_idx == -1:
            label_idx = 1 if len(first_row_lower) > 1 else 0
        data_rows = rows[1:]

    urls: list[str] = []
    numeric_labels: list[int] = []
    skipped = 0

    for row in data_rows:
        if len(row) <= max(url_idx, label_idx):
            skipped += 1
            continue
        u_str = row[url_idx].strip()
        l_str = row[label_idx].strip().lower()
        if not u_str or not l_str:
            skipped += 1
            continue
        if l_str in PHISHING_TOKENS:
            numeric_labels.append(1)
            urls.append(u_str)
        elif l_str in LEGIT_TOKENS:
            numeric_labels.append(0)
            urls.append(u_str)
        else:
            skipped += 1
            continue
        if len(urls) >= max_samples:
            break

    if len(urls) < 2:
        raise ValueError("Need at least 2 valid labeled URL rows (e.g., 'URL,Label' with phishing/legitimate or 1/0).")

    features = [extract_url_features(u) for u in urls]
    X = np.array(features, dtype=np.float64)
    y = np.array(numeric_labels, dtype=np.int32)

    stats = {
        "parsed_rows": len(urls),
        "phishing_count": int(np.sum(y == 1)),
        "legitimate_count": int(np.sum(y == 0)),
        "skipped_rows": skipped,
    }
    return X, y, urls, stats


def _load_builtin_corpus() -> tuple[np.ndarray, np.ndarray, list[str]]:
    X_parts, y_parts = [], []
    sources: list[str] = []

    if os.path.exists(MULTI_SOURCE_CSV):
        X_m, y_m, _ = load_custom_csv_dataset(MULTI_SOURCE_CSV, max_samples=50000)
        X_parts.append(X_m)
        y_parts.append(y_m)
        sources.append(f"multi_source_phishing_dataset.csv ({len(y_m)})")

    if os.path.exists(MODERN_CSV):
        X_mod, y_mod, _ = load_custom_csv_dataset(MODERN_CSV, max_samples=50000)
        X_parts.append(X_mod)
        y_parts.append(y_mod)
        sources.append(f"sample_modern_phishing_dataset.csv ({len(y_mod)})")

    if not X_parts:
        X_b, y_b, _, _ = build_dataset(num_samples=10000, seed=42)
        return X_b, y_b, ["synthetic_benchmark (10000)"]

    return np.vstack(X_parts), np.concatenate(y_parts), sources


def _load_ood_eval_set() -> tuple[np.ndarray, np.ndarray, str]:
    if os.path.exists(OPENPHISH_TXT):
        with open(OPENPHISH_TXT, "r", encoding="utf-8", errors="ignore") as f:
            ood_urls = [line.strip() for line in f if line.strip()]
        if ood_urls:
            X_ood = np.array([extract_url_features(u) for u in ood_urls], dtype=np.float64)
            y_ood = np.ones(len(ood_urls), dtype=np.int32)
            return X_ood, y_ood, f"openphish_feed.txt ({len(ood_urls)} zero-day URLs)"

    _, _, X_ood, y_ood = build_dataset(num_samples=1000, seed=99)
    return X_ood, y_ood, "synthetic_ood (1000)"


def retrain_pipeline(
    X_custom: np.ndarray | None = None,
    y_custom: np.ndarray | None = None,
    merge_builtin: bool = True,
    custom_stats: dict[str, Any] | None = None,
    model_save_path: str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Train all 6 lightweight classifiers and persist the best generalized pipeline."""
    start_t = time.perf_counter()
    sources_used: list[str] = []

    if X_custom is not None and y_custom is not None:
        if merge_builtin:
            X_base, y_base, base_sources = _load_builtin_corpus()
            X_all = np.vstack([X_base, X_custom])
            y_all = np.concatenate([y_base, y_custom])
            sources_used.extend(base_sources)
            sources_used.append(f"custom_upload ({len(y_custom)})")
        else:
            if len(y_custom) < 10:
                raise ValueError("Standalone training requires at least 10 rows; enable 'Merge with built-in corpus' for smaller uploads.")
            if len(np.unique(y_custom)) < 2:
                raise ValueError("Standalone training requires both phishing (1) and legitimate (0) labels; enable 'Merge with built-in corpus' for single-class uploads.")
            X_all, y_all = X_custom, y_custom
            sources_used.append(f"custom_upload_only ({len(y_custom)})")
    else:
        X_all, y_all, sources_used = _load_builtin_corpus()

    X_ood, y_ood, ood_source = _load_ood_eval_set()
    results, pipeline_package = evaluate_classifier_suite(X_all, y_all, X_ood, y_ood, model_save_path=model_save_path)
    elapsed_sec = round(time.perf_counter() - start_t, 2)

    return {
        "status": "trained",
        "best_model": pipeline_package["best_model_name"],
        "models": results,
        "training_time_sec": elapsed_sec,
        "dataset_summary": {
            "total_samples": int(len(y_all)),
            "phishing_samples": int(np.sum(y_all == 1)),
            "legitimate_samples": int(np.sum(y_all == 0)),
            "sources": sources_used,
            "ood_eval_source": ood_source,
            "custom_upload_stats": custom_stats,
        },
    }
