import random
import numpy as np
from sklearn.metrics import accuracy_score
from src.feature_extractor import extract_url_features

def apply_typosquatting(url: str) -> str:
    subs = {'o': '0', 'l': '1', 'e': '3', 'a': '4', 'i': '1', 's': '5'}
    chars = list(url)
    modified = False
    for i, c in enumerate(chars):
        if c.lower() in subs and random.random() > 0.6:
            chars[i] = subs[c.lower()]
            modified = True
    return "".join(chars) if modified else url + "1"

def apply_subdomain_inflation(url: str) -> str:
    if "://" in url:
        scheme, rest = url.split("://", 1)
        return f"{scheme}://login.verify.user.account-update.{rest}"
    return f"login.verify.user.account-update.{url}"

def apply_character_noise(url: str) -> str:
    return url.replace("-", "--").replace(".", "..", 1)

def apply_shortener_wrapping(url: str) -> str:
    return f"http://bit.ly/short?redirect={url}"

def apply_parameter_obfuscation(url: str) -> str:
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}token_auth=992837482347&sys_check=true&sec_override=1"

PERTURBATIONS = {
    "Typosquatting": apply_typosquatting,
    "Subdomain Inflation": apply_subdomain_inflation,
    "Character Noise": apply_character_noise,
    "Shortener Wrapping": apply_shortener_wrapping,
    "Parameter Obfuscation": apply_parameter_obfuscation
}

def evaluate_robustness(pipeline_package: dict, test_urls: list[str], y_test: np.ndarray) -> list[dict]:
    model = pipeline_package["model"]
    scaler = pipeline_package["scaler"]

    clean_features = np.array([extract_url_features(u) for u in test_urls], dtype=np.float64)
    clean_scaled = scaler.transform(clean_features)
    clean_acc = float(accuracy_score(y_test, model.predict(clean_scaled)))

    robustness_results = [{
        "Attack Type": "Clean (No Attack)",
        "Perturbed Accuracy": round(clean_acc, 4),
        "Accuracy Drop (%)": 0.0
    }]

    for p_name, p_func in PERTURBATIONS.items():
        perturbed_urls = [p_func(u) for u in test_urls]
        p_features = np.array([extract_url_features(u) for u in perturbed_urls], dtype=np.float64)
        p_scaled = scaler.transform(p_features)
        p_preds = model.predict(p_scaled)
        p_acc = float(accuracy_score(y_test, p_preds))
        drop = (clean_acc - p_acc) * 100.0

        robustness_results.append({
            "Attack Type": p_name,
            "Perturbed Accuracy": round(p_acc, 4),
            "Accuracy Drop (%)": round(max(0.0, drop), 2)
        })

    return robustness_results
