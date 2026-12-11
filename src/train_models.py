import time
import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from src.feature_extractor import FEATURE_NAMES

def evaluate_classifier_suite(X: np.ndarray, y: np.ndarray, X_ood: np.ndarray, y_ood: np.ndarray, model_save_path: str = None) -> tuple[list[dict], dict]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_ood_scaled = scaler.transform(X_ood)

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        "Linear SVM": SVC(kernel='linear', probability=True, random_state=42),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42)
    }

    results = []
    trained_models = {}
    best_combined_score = -1.0
    best_model_name = ""

    for name, model in classifiers.items():
        # Train
        model.fit(X_train_scaled, y_train)

        # In-Distribution Test
        start_inf = time.perf_counter()
        y_pred = model.predict(X_test_scaled)
        inf_time_per_sample = ((time.perf_counter() - start_inf) / len(X_test)) * 1000

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))

        try:
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
            auc = float(roc_auc_score(y_test, y_prob))
        except Exception:
            auc = 0.5

        # OOD (Generalization) Test
        y_pred_ood = model.predict(X_ood_scaled)
        ood_acc = float(accuracy_score(y_ood, y_pred_ood))
        ood_f1 = float(f1_score(y_ood, y_pred_ood, zero_division=0))

        # Model Size
        dummy_path = f"/tmp/temp_model_{name.replace(' ', '_')}.joblib"
        joblib.dump(model, dummy_path)
        model_size_kb = float(os.path.getsize(dummy_path) / 1024.0)
        if os.path.exists(dummy_path):
            os.remove(dummy_path)

        # Ranks models by both in-distribution performance and out-of-distribution generalization
        combined_score = (f1 * 0.4) + (ood_f1 * 0.6)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "OOD Accuracy": round(ood_acc, 4),
            "OOD F1-Score": round(ood_f1, 4),
            "Latency (ms)": round(inf_time_per_sample, 4),
            "Model Size (KB)": round(model_size_kb, 2)
        })

        trained_models[name] = model

        if combined_score > best_combined_score:
            best_combined_score = combined_score
            best_model_name = name

    # Save Best Model Package
    best_model_obj = trained_models[best_model_name]
    pipeline_package = {
        "best_model_name": best_model_name,
        "model": best_model_obj,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES
    }

    if model_save_path:
        joblib.dump(pipeline_package, model_save_path)
        print(f"Saved best generalized model ({best_model_name}) to: {model_save_path}")

    return results, pipeline_package
