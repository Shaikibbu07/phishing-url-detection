import re
import math
from urllib.parse import urlparse

FEATURE_NAMES = [
    "url_length",
    "domain_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slash",
    "num_question_marks",
    "num_equals",
    "num_at",
    "num_digits",
    "digit_ratio",
    "num_subdomains",
    "has_ip",
    "has_https",
    "has_http",
    "shannon_entropy",
    "num_suspicious_words",
    "tld_risk_score",
    "is_shortened",
    "double_slash_in_path",
    "has_domain_in_path",
    "path_dots",
    "path_depth",
    "has_script_extension"
]

SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "verification", "account", "update",
    "banking", "secure", "security", "ebay", "paypal", "amazon",
    "netflix", "apple", "google", "microsoft", "confirm", "validation",
    "support", "free", "bonus", "reward", "credential", "webmail", "auth",
    "xxx", "popular", "bpd", "php", "js", "session", "token", "redirect"
]

SUSPICIOUS_TLDS = [
    "xyz", "top", "work", "click", "zip", "link", "club", "site",
    "gq", "cf", "tk", "ml", "ga", "ru", "cn", "download", "stream", "do"
]

SHORTENER_DOMAINS = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at"
]

TRUSTED_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "wikipedia.org", "amazon.com",
    "apple.com", "microsoft.com", "netflix.com", "github.com", "linkedin.com",
    "twitter.com", "reddit.com", "nytimes.com", "cnn.com", "bbc.com",
    "stackoverflow.com", "medium.com", "spotify.com", "dropbox.com", "adobe.com",
    "salesforce.com", "quora.com", "zoom.us", "cloudflare.com", "etsy.com",
    "chase.com", "bankofamerica.com", "wellsfargo.com", "paypal.com", "ebay.com",
    "instagram.com", "wordpress.org", "vimeo.com", "tumblr.com", "mozilla.org"
]

def sanitize_url(raw_url: str) -> str:
    url = str(raw_url).strip()
    match = re.search(r'https?://[^\s\'">]+', url)
    if match:
        url = match.group(0)
    url = url.rstrip(")]}.,;'\"")
    return url

def calculate_entropy(text: str) -> float:
    if not text:
        return 0.0
    entropy = 0.0
    length = len(text)
    char_counts = {}
    for char in text:
        char_counts[char] = char_counts.get(char, 0) + 1
    for count in char_counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return float(entropy)

def extract_url_features(raw_url: str) -> list[float]:
    url = sanitize_url(raw_url)
    if not url.startswith("http://") and not url.startswith("https://"):
        parsed = urlparse("http://" + url)
    else:
        parsed = urlparse(url)

    url_len = len(url)
    netloc = parsed.netloc or parsed.path.split('/')[0]
    path = parsed.path
    query = parsed.query

    domain_len = len(netloc)
    path_len = len(path)
    query_len = len(query)

    num_dots = url.count('.')
    num_hyphens = url.count('-')
    num_underscores = url.count('_')
    num_slash = url.count('/')
    num_question_marks = url.count('?')
    num_equals = url.count('=')
    num_at = url.count('@')

    digits = sum(c.isdigit() for c in url)
    digit_ratio = digits / url_len if url_len > 0 else 0.0

    domain_parts = netloc.split(':')[0].split('.')
    num_subdomains = max(0, len(domain_parts) - 2)

    ip_pattern = r'^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$'
    has_ip = 1.0 if re.match(ip_pattern, domain_parts[0] if domain_parts else "") or re.match(ip_pattern, netloc) else 0.0

    has_https = 1.0 if url.lower().startswith("https://") else 0.0
    has_http = 1.0 if url.lower().startswith("http://") else 0.0

    entropy = calculate_entropy(url)

    # Check registered domain against trusted whitelist
    reg_domain = ".".join(domain_parts[-2:]).lower() if len(domain_parts) >= 2 else netloc.lower()
    is_trusted = reg_domain in TRUSTED_DOMAINS and num_subdomains <= 1 and has_ip == 0.0

    # Suspicious words calculation
    url_lower = url.lower()
    if is_trusted:
        # For trusted domains, check suspicious words ONLY in path and query (e.g. /login)
        search_target = (path + "?" + query).lower()
    else:
        search_target = url_lower

    num_suspicious_words = float(sum(1 for word in SUSPICIOUS_KEYWORDS if word in search_target))

    tld = domain_parts[-1].lower() if len(domain_parts) > 0 else ""
    tld_risk_score = 1.0 if (tld in SUSPICIOUS_TLDS and not is_trusted) else 0.0

    is_shortened = 1.0 if any(shortener in netloc.lower() for shortener in SHORTENER_DOMAINS) else 0.0
    double_slash_in_path = 1.0 if "//" in path else 0.0

    # Domain-in-path detection (e.g. bpd.com.do or paypal.com inside path)
    has_domain_in_path = 1.0 if re.search(r'/(?:[a-z0-9-]+\.)+(?:com|org|net|do|xyz|info|top)/', path.lower()) else 0.0

    # Path Dots & Depth
    path_dots = float(path.count('.'))
    path_depth = float(path.count('/'))

    # Script execution extensions (.php, .asp, .js, .exe, .cgi)
    has_script_extension = 1.0 if re.search(r'\.(php|asp|aspx|js|exe|cgi|pl|py|bin)$', path.lower()) else 0.0

    return [
        float(url_len),
        float(domain_len),
        float(path_len),
        float(query_len),
        float(num_dots),
        float(num_hyphens),
        float(num_underscores),
        float(num_slash),
        float(num_question_marks),
        float(num_equals),
        float(num_at),
        float(digits),
        float(digit_ratio),
        float(num_subdomains),
        float(has_ip),
        float(has_https),
        float(has_http),
        float(entropy),
        float(num_suspicious_words),
        float(tld_risk_score),
        float(is_shortened),
        float(double_slash_in_path),
        float(has_domain_in_path),
        float(path_dots),
        float(path_depth),
        float(has_script_extension)
    ]
