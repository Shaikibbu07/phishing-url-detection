import math
import numpy as np
from src.feature_extractor import extract_url_features


def _logit(p: float) -> float:
    p_clipped = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p_clipped / (1.0 - p_clipped))


def get_global_feature_importance(pipeline_package: dict) -> list[dict]:
    model = pipeline_package["model"]
    feature_names = pipeline_package["feature_names"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        importances = np.ones(len(feature_names)) / len(feature_names)

    total_imp = np.sum(importances)
    if total_imp > 0:
        rel_imp = (importances / total_imp) * 100.0
    else:
        rel_imp = importances

    items = []
    for name, imp, rel in zip(feature_names, importances, rel_imp):
        items.append({
            "Feature": name,
            "Importance": round(float(imp), 4),
            "Relative Importance (%)": round(float(rel), 2)
        })

    items.sort(key=lambda x: x["Importance"], reverse=True)
    return items


def explain_url_prediction(url: str, pipeline_package: dict) -> dict:
    model = pipeline_package["model"]
    scaler = pipeline_package["scaler"]
    feature_names = pipeline_package["feature_names"]

    raw_features = extract_url_features(url)
    scaled_features = scaler.transform(np.array([raw_features], dtype=np.float64))[0]

    if hasattr(model, "predict_proba"):
        prob_phishing = float(model.predict_proba([scaled_features])[0][1])
    else:
        prob_phishing = float(model.predict([scaled_features])[0])

    prediction_label = "Phishing" if prob_phishing >= 0.5 else "Legitimate"

    # Compute true directional feature contributions:
    # For linear models with coef_, use exact log-odds contribution w_i * x_i.
    # For tree ensembles / probabilistic models, use vectorized leave-one-out
    # baseline ablation (replacing feature i with standardized mean 0.0)
    # in log-odds space so protective flags (e.g., has_https=1) remain negative.
    if hasattr(model, "coef_"):
        impacts = scaled_features * model.coef_[0]
    elif hasattr(model, "predict_proba"):
        n_feat = len(feature_names)
        masked_batch = np.tile(scaled_features, (n_feat, 1))
        np.fill_diagonal(masked_batch, 0.0)
        masked_probs = model.predict_proba(masked_batch)[:, 1]
        full_logit = _logit(prob_phishing)
        impacts = np.array([full_logit - _logit(mp) for mp in masked_probs], dtype=np.float64)
    else:
        impacts = scaled_features

    feature_impacts = []
    for i, name in enumerate(feature_names):
        feature_impacts.append({
            "feature": name,
            "raw_value": raw_features[i],
            "impact_score": float(impacts[i])
        })

    sorted_risk = sorted(feature_impacts, key=lambda x: x["impact_score"], reverse=True)
    top_risk_factors = [f for f in sorted_risk if f["impact_score"] > 1e-4][:4]
    top_safety_factors = [f for f in sorted(feature_impacts, key=lambda x: x["impact_score"]) if f["impact_score"] < -1e-4][:4]

    return {
        "url": url,
        "prediction": prediction_label,
        "phishing_probability": round(prob_phishing * 100, 2),
        "risk_level": "High Risk" if prob_phishing >= 0.75 else ("Medium Risk" if prob_phishing >= 0.4 else "Low Risk"),
        "top_risk_factors": top_risk_factors,
        "top_safety_factors": top_safety_factors,
        "raw_features": dict(zip(feature_names, raw_features))
    }
