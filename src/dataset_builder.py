import random
import csv
import numpy as np
from src.feature_extractor import extract_url_features, FEATURE_NAMES

LEGITIMATE_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "wikipedia.org", "amazon.com",
    "apple.com", "microsoft.com", "netflix.com", "github.com", "linkedin.com",
    "twitter.com", "reddit.com", "nytimes.com", "cnn.com", "bbc.com",
    "stackoverflow.com", "medium.com", "spotify.com", "dropbox.com", "adobe.com",
    "salesforce.com", "quora.com", "zoom.us", "cloudflare.com", "etsy.com",
    "chase.com", "bankofamerica.com", "wellsfargo.com", "paypal.com", "ebay.com"
]

LEGITIMATE_PATHS = [
    "", "/", "/about", "/contact-us", "/pricing", "/products/view?id=102",
    "/news/2026/04/technology-update", "/docs/guide/overview", "/user/profile",
    "/api/v1/status", "/search?q=machine+learning", "/category/cybersecurity",
    "/help/center/faq", "/dashboard/settings", "/download/version-2.4.0.zip"
]

PHISHING_TARGET_KEYWORDS = [
    "paypal", "bankofamerica", "wellsfargo", "chase", "appleid", "netflix",
    "microsoft365", "google-login", "facebook-verify", "amazon-security",
    "crypto-wallet", "binance-auth", "metamask-fix", "outlook-update", "bpd"
]

SUSPICIOUS_SUFFIXES = [
    "account-verification.xyz", "secure-login-update.top", "auth-portal-check.work",
    "login-verify-now.click", "security-alert-center.site", "client-update-service.club",
    "online-banking-portal.ru", "user-verification-auth.cn", "account-billing-fix.gq"
]

OOD_PHISHING_TEMPLATES = [
    "http://192.168.1.105/secure/update/login.php?user=victim",
    "http://10.0.0.1/bank/verify-details.html",
    "http://paypal.com.verify-billing-account.suspicious-domain.top/signin",
    "http://chase.com.security-alert-urgent-notice.click/netbanking",
    "http://bit.ly/3xYz9aK?redirect=fakebanklogin",
    "http://tinyurl.com/pass-reset-paypal-2026",
    "http://login.microsoft.com-office365-verification.cloud-app.xyz/auth/login",
    "http://secure-apple-id.account-recovery-system.ru/signin?ssl=0",
    "http://myxxxcollection.com/v1/js/jih321/bpd.com.do/do/l.popular.php",
    "http://compromised-site.org/v1/js/auth/paypal.com/signin.php"
]

def generate_legitimate_url() -> str:
    domain = random.choice(LEGITIMATE_DOMAINS)
    sub = "www." if random.random() > 0.3 else ("sub." if random.random() > 0.8 else "")
    scheme = "https://" if random.random() > 0.05 else "http://"
    path = random.choice(LEGITIMATE_PATHS)
    return f"{scheme}{sub}{domain}{path}"

def generate_phishing_url() -> str:
    r = random.random()
    if r < 0.30:
        target = random.choice(PHISHING_TARGET_KEYWORDS)
        suffix = random.choice(SUSPICIOUS_SUFFIXES)
        scheme = "http://" if random.random() > 0.2 else "https://"
        path = random.choice(["/login", "/verify?token=" + str(random.randint(1000, 9999)), "/auth/signin.php"])
        return f"{scheme}{target}-{suffix}{path}"
    elif r < 0.55:
        target = random.choice(PHISHING_TARGET_KEYWORDS)
        subdomains = f"{target}.login.account.security-check"
        domain = random.choice(["service-online.xyz", "portal-update.top", "verify-user.work"])
        return f"http://{subdomains}.{domain}/index.php?id={random.randint(100, 999)}"
    elif r < 0.75:
        # Domain-in-path spoofing
        target_domain = random.choice(["bpd.com.do", "paypal.com", "chase.com", "bankofamerica.com"])
        host = random.choice(["myxxxcollection.com", "compromised-host.org", "fake-portal.info"])
        return f"http://{host}/v1/js/auth/{target_domain}/do/l.popular.php"
    elif r < 0.90:
        ip = f"{random.randint(11, 200)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}"
        path = random.choice(["/paypal/login.htm", "/bank/verify.php", "/secure/signin"])
        return f"http://{ip}{path}"
    else:
        shortener = random.choice(["bit.ly", "tinyurl.com", "cutt.ly"])
        code = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=7))
        return f"http://{shortener}/{code}?secure_login=1"

def build_dataset(num_samples: int = 10000, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    random.seed(seed)
    np.random.seed(seed)

    half = num_samples // 2
    urls = []
    labels = []

    for _ in range(half):
        urls.append(generate_legitimate_url())
        labels.append(0)

    for _ in range(half):
        urls.append(generate_phishing_url())
        labels.append(1)

    features = [extract_url_features(url) for url in urls]
    X = np.array(features, dtype=np.float64)
    y = np.array(labels, dtype=np.int32)

    # Build Out-Of-Distribution (OOD) dataset
    ood_urls = []
    ood_labels = []
    for _ in range(500):
        tld = random.choice(["co.uk", "org.au", "gov.in", "edu.sg"])
        domain = f"university-dept-{random.randint(1, 50)}.{tld}"
        ood_urls.append(f"https://{domain}/research/paper?id={random.randint(10, 99)}")
        ood_labels.append(0)

        temp = random.choice(OOD_PHISHING_TEMPLATES)
        ood_urls.append(temp + f"?rnd={random.randint(10000, 99999)}")
        ood_labels.append(1)

    ood_features = [extract_url_features(url) for url in ood_urls]
    X_ood = np.array(ood_features, dtype=np.float64)
    y_ood = np.array(ood_labels, dtype=np.int32)

    return X, y, X_ood, y_ood

def load_custom_csv_dataset(csv_file_path: str, max_samples: int = 50000) -> tuple[np.ndarray, np.ndarray, list[str]]:
    urls = []
    raw_labels = []

    with open(csv_file_path, mode='r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError("CSV file is empty")

        url_idx = -1
        label_idx = -1

        for idx, col in enumerate(header):
            c_clean = col.strip().lower()
            if c_clean in ["url", "urls", "site", "domain", "link", "web_page", "phishing_url"]:
                url_idx = idx
            elif c_clean in ["label", "labels", "type", "class", "status", "target", "result", "phishing"]:
                label_idx = idx

        if url_idx == -1:
            url_idx = 0
        if label_idx == -1:
            label_idx = 1 if len(header) > 1 else 0

        count = 0
        for row in reader:
            if len(row) > max(url_idx, label_idx):
                u_str = row[url_idx].strip()
                l_str = row[label_idx].strip().lower()
                if u_str and l_str:
                    urls.append(u_str)
                    raw_labels.append(l_str)
                    count += 1
                    if count >= max_samples:
                        break

    numeric_labels = []
    phishing_tokens = {"bad", "phishing", "1", "malicious", "yes", "true", "fake", "1.0", "spam"}
    for l in raw_labels:
        if l in phishing_tokens:
            numeric_labels.append(1)
        else:
            numeric_labels.append(0)

    features = [extract_url_features(u) for u in urls]
    X = np.array(features, dtype=np.float64)
    y = np.array(numeric_labels, dtype=np.int32)

    return X, y, urls
