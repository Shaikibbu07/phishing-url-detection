import os
import sys
import time
import joblib
from fastapi import FastAPI, Query, Body
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.feature_extractor import FEATURE_NAMES, sanitize_url
from src.interpretability import explain_url_prediction, get_global_feature_importance
from src.robustness_eval import PERTURBATIONS
from src.train_models import evaluate_classifier_suite
from src.correlation_engine import correlate_events, get_sample_attack_scenarios, MITRE_STAGES
from src.retrain_service import (
    parse_csv_text,
    retrain_pipeline,
    _load_builtin_corpus,
    _load_ood_eval_set,
    MULTI_SOURCE_CSV,
    MODERN_CSV,
    OPENPHISH_TXT,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_pipeline.joblib")
DASHBOARD_PATH = os.path.join(BASE_DIR, "templates", "dashboard.html")
BENCHMARK_CACHE = None

app = FastAPI(
    title="CyberGuard AI - Phishing URL & Multi-Stage Threat Correlation Platform",
    description="Zero-dependency 26-vector phishing URL detection with XAI attribution and Temporal Knowledge Graph attack correlation.",
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_pipeline():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    retrain_pipeline(model_save_path=MODEL_PATH)
    return joblib.load(MODEL_PATH)


def get_benchmark_results():
    global BENCHMARK_CACHE
    if BENCHMARK_CACHE is None:
        X, y, _ = _load_builtin_corpus()
        X_ood, y_ood, _ = _load_ood_eval_set()
        results, _ = evaluate_classifier_suite(X, y, X_ood, y_ood)
        BENCHMARK_CACHE = results
    return BENCHMARK_CACHE


@app.get("/health")
def health_check():
    pipeline = get_pipeline()
    return JSONResponse(content={
        "status": "healthy",
        "version": "3.1.0",
        "model": pipeline["best_model_name"],
        "feature_count": len(FEATURE_NAMES),
    })


@app.get("/api/predict")
def predict_url(url: str = Query(..., description="The URL string to analyze")):
    start_time = time.perf_counter()
    pipeline = get_pipeline()
    explanation = explain_url_prediction(url, pipeline)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
    explanation["inference_latency_ms"] = latency_ms
    explanation["model_used"] = pipeline["best_model_name"]
    explanation["sanitized_url"] = sanitize_url(url)
    return JSONResponse(content=explanation)


@app.get("/api/robustness-simulate")
def simulate_attack(url: str = Query(...), attack_type: str = Query("Typosquatting")):
    pipeline = get_pipeline()
    clean_explanation = explain_url_prediction(url, pipeline)

    p_func = PERTURBATIONS.get(attack_type)
    if not p_func:
        return JSONResponse(status_code=400, content={"error": "Invalid attack type"})

    perturbed_url = p_func(url)
    perturbed_explanation = explain_url_prediction(perturbed_url, pipeline)

    return JSONResponse(content={
        "attack_type": attack_type,
        "original_url": url,
        "perturbed_url": perturbed_url,
        "original_prediction": clean_explanation["prediction"],
        "original_score": clean_explanation["phishing_probability"],
        "perturbed_prediction": perturbed_explanation["prediction"],
        "perturbed_score": perturbed_explanation["phishing_probability"],
        "attack_resisted": (clean_explanation["prediction"] == perturbed_explanation["prediction"]),
        "risk_delta": round(perturbed_explanation["phishing_probability"] - clean_explanation["phishing_probability"], 2),
    })


@app.get("/api/benchmark-matrix")
def get_benchmarks():
    results = get_benchmark_results()
    pipeline = get_pipeline()
    feature_imp = get_global_feature_importance(pipeline)
    return JSONResponse(content={
        "models": results,
        "best_model": pipeline["best_model_name"],
        "global_feature_importance": feature_imp,
    })


@app.post("/api/batch-predict")
def batch_predict(payload: dict = Body(...)):
    urls = payload.get("urls", [])
    if not urls:
        return JSONResponse(content={"results": []})

    pipeline = get_pipeline()
    results = []
    for u in urls[:50]:
        if u.strip():
            start_t = time.perf_counter()
            exp = explain_url_prediction(u.strip(), pipeline)
            exp["latency_ms"] = round((time.perf_counter() - start_t) * 1000, 3)
            results.append(exp)

    return JSONResponse(content={"results": results})


@app.get("/api/correlate/sample")
def get_sample_correlation(
    delta_t_sec: float = Query(1800.0, ge=10.0, le=86400.0),
    tau_corr: float = Query(0.35, ge=0.0, le=1.0),
):
    pipeline = get_pipeline()
    scenarios = get_sample_attack_scenarios()
    scenario = scenarios["apt_phishing_chain"]
    result = correlate_events(
        scenario["events"],
        pipeline_package=pipeline,
        delta_t_sec=delta_t_sec,
        tau_corr=tau_corr,
    )
    result["scenario_name"] = scenario["name"]
    result["scenario_description"] = scenario["description"]
    result["raw_events"] = scenario["events"]
    result["mitre_stages"] = list(MITRE_STAGES.keys())
    return JSONResponse(content=result)


@app.post("/api/correlate")
def run_correlation(payload: dict = Body(...)):
    events = payload.get("events", [])
    delta_t_sec = float(payload.get("delta_t_sec", 1800.0))
    tau_corr = float(payload.get("tau_corr", 0.35))
    pipeline = get_pipeline()
    result = correlate_events(
        events,
        pipeline_package=pipeline,
        delta_t_sec=delta_t_sec,
        tau_corr=tau_corr,
    )
    return JSONResponse(content=result)


@app.get("/api/dataset/info")
def get_dataset_info():
    pipeline = get_pipeline()
    model_size_kb = round(os.path.getsize(MODEL_PATH) / 1024.0, 2) if os.path.exists(MODEL_PATH) else 0.0
    return JSONResponse(content={
        "active_model": pipeline["best_model_name"],
        "model_size_kb": model_size_kb,
        "feature_count": len(FEATURE_NAMES),
        "builtin_datasets": {
            "multi_source_available": os.path.exists(MULTI_SOURCE_CSV),
            "modern_sample_available": os.path.exists(MODERN_CSV),
            "openphish_ood_available": os.path.exists(OPENPHISH_TXT),
        },
    })


@app.get("/api/dataset/sample-csv")
def download_sample_csv():
    if not os.path.exists(MODERN_CSV):
        return JSONResponse(status_code=404, content={"error": "Sample dataset not found"})
    return FileResponse(
        MODERN_CSV,
        media_type="text/csv",
        filename="sample_modern_phishing_dataset.csv",
    )


@app.post("/api/train/upload")
def train_from_uploaded_csv(payload: dict = Body(...)):
    global BENCHMARK_CACHE
    try:
        text = str(payload.get("csv_text") or "")
        filename = str(payload.get("filename") or "uploaded.csv")
        merge_builtin = bool(payload.get("merge_builtin", True))
        max_samples = int(payload.get("max_samples", 50000))
        if not text.strip():
            raise ValueError("Uploaded CSV content is empty.")

        X_custom, y_custom, _, custom_stats = parse_csv_text(text, max_samples=max_samples)
        report = retrain_pipeline(
            X_custom=X_custom,
            y_custom=y_custom,
            merge_builtin=merge_builtin,
            custom_stats=custom_stats,
            model_save_path=MODEL_PATH,
        )
        BENCHMARK_CACHE = report["models"]
        report["uploaded_filename"] = filename
        return JSONResponse(content=report)
    except ValueError as ve:
        return JSONResponse(status_code=400, content={"error": str(ve)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Training failed: {exc}"})


@app.post("/api/train/builtin")
def train_from_builtin_or_text(payload: dict = Body(default={})):
    global BENCHMARK_CACHE
    try:
        urls_text = (payload.get("urls_text") or "").strip()
        merge_builtin = bool(payload.get("merge_builtin", True))

        X_custom, y_custom, custom_stats = None, None, None
        if urls_text:
            X_custom, y_custom, _, custom_stats = parse_csv_text(urls_text)

        report = retrain_pipeline(
            X_custom=X_custom,
            y_custom=y_custom,
            merge_builtin=merge_builtin,
            custom_stats=custom_stats,
            model_save_path=MODEL_PATH,
        )
        BENCHMARK_CACHE = report["models"]
        return JSONResponse(content=report)
    except ValueError as ve:
        return JSONResponse(status_code=400, content={"error": str(ve)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Training failed: {exc}"})


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    with open(DASHBOARD_PATH, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())
