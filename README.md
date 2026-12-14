# CyberGuard AI — Phishing URL Detection & Multi-Stage Cyber Threat Correlation

[![Live SOC Demo](https://img.shields.io/badge/GitHub_Pages-Live_Interactive_SOC_Demo-00f0ff?style=for-the-badge&logo=githubpages&logoColor=black)](https://shaikibbu07.github.io/phishing-url-detection/)

> **Live Interactive Demo:** 👉 https://shaikibbu07.github.io/phishing-url-detection/ (runs the 100-tree Random Forest + 26-vector extractor + Temporal Knowledge Graph engine directly in the browser)

Real-time **26-vector phishing URL detection**, **XAI feature attribution**, **adversarial evasion testing**, and **Temporal Knowledge Graph multi-stage attack correlation** backed by FastAPI and `scikit-learn`.

---

## Core Architecture

- `src/feature_extractor.py` — Zero-dependency 26-dimensional lexical, protocol, Shannon-entropy, and path-spoofing feature extractor.
- `src/train_models.py` — Evaluates 6 lightweight classifiers (Gaussian Naive Bayes, Decision Tree, Random Forest, Extra Trees, Linear SVM, Logistic Regression) across in-distribution and OOD feeds.
- `src/interpretability.py` — Global Gini feature importances and directional leave-one-out log-odds attribution per URL.
- `src/retrain_service.py` — Live custom CSV upload parser (up to 50,000 rows) and 6-model OOD retraining pipeline.
- `src/robustness_eval.py` — Adversarial perturbation testing (Typosquatting, Subdomain Inflation, Character Noise, Shortener Wrapping, Parameter Obfuscation).
- `src/correlation_engine.py` — Sliding temporal window correlation ($C_{\mathrm{temporal}}(e_i, e_j) = \exp(-|t_i - t_j|/\Delta t) \cdot \mathbb{I}(\mathrm{entity}_i = \mathrm{entity}_j)$) and Knowledge Graph node criticality ranking ($R_{\mathrm{node}}(v)$).
- `app.py` — FastAPI server + interactive 6-tab Cyber-Funk SOC dashboard (`Single Inspector`, `Knowledge Graph`, `Train & Upload`, `Attack Simulator`, `Model Matrix`, `Batch Scanner`).

---

## Local Run & Verification

```bash
pip install -r requirements.txt
python3 test_app.py && python3 test_v2_app.py && python3 test_correlation.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser. Health check endpoint: `GET /health`.

---

## Cloud / Container Deployment

### Option 1: Docker
```bash
docker build -t cyberguard-ai .
docker run -p 8000:8000 cyberguard-ai
```

### Option 2: Render.com (Python Web Service)
1. Push this directory to GitHub.
2. In Render, click **New + -> Blueprint** (or **Web Service**) and select the repository.
3. Render automatically reads `render.yaml` (`pip install -r requirements.txt` and `uvicorn app:app --host 0.0.0.0 --port $PORT`).

### Option 3: Railway / Heroku
- `Procfile` (`web: uvicorn app:app --host 0.0.0.0 --port $PORT`) is preconfigured for instant deployment.

---

## Conference Manuscript & Overleaf Export
- `AI_Based_Phishing_URL_Detection_Paper.pdf` (6-page IEEE conference paper)
- `main.tex` + `plots_v2/` (Overleaf-ready `IEEEtran` LaTeX source and 300-DPI figures)
- `AI_Based_Phishing_URL_Detection_Paper.html` & `generate_neat_paper.py`
