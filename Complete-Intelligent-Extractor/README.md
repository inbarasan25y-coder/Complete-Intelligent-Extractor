# 🧠 CompleteIntelligentExtractor

> **Async Python web scraper with 100-worker concurrency, ML-based company name detection, 7-domain extraction methods, and RFC-compliant email validation — extracts emails, domains, company names, phones, and social signals in one pass.**

---

## ✨ What It Does

Scrapes hundreds of URLs simultaneously with async I/O, then classifies every domain it finds as either a **unique company domain** or a **common platform** (LinkedIn, Cloudflare, Mimecast, etc.) — using frequency analysis and exact-match pattern sets that prevent false positives like `vertix.com` matching `x.com`.

| Feature | Detail |
|---|---|
| ⚡ **Concurrency** | `asyncio.gather` + `aiohttp` + `Semaphore(100)` |
| 📧 **Email Extraction** | 3-method: text regex, raw HTML scan, `mailto:` links |
| 🌐 **Domain Extraction** | 7 methods: href, src, data-attr, text, raw HTML, meta, email |
| 🏢 **Company Detection** | scikit-learn `GradientBoostingClassifier` on H1 + title tags |
| 🧩 **Domain Classification** | Frequency analysis + exact-match sets (no substring false-positives) |
| 📞 **Phone Extraction** | US/International regex patterns |
| 📊 **Export** | Excel (`.xlsx`) with 11 columns |

---

## 🏗️ Architecture

```
CompleteIntelligentExtractor
├── Step 1 — Fetch (async)
│   └── aiohttp.ClientSession + asyncio.gather + Semaphore(100)
│
├── Step 2 — Extract (per URL)
│   ├── Email extractor      → 3 methods (text, HTML, mailto)
│   ├── Domain extractor     → 7 methods (href, src, data, text, html, meta, email)
│   ├── Company detector     → ML model on H1 tags + page title
│   └── Phone/social scanner → Regex + keyword check
│
├── Step 3 — Classify Domains
│   ├── Frequency analysis   → domains on >25% of pages = common
│   ├── Exact-match sets     → social, CDN, event platforms (NO substring matching)
│   └── Output: unique_domains vs common_domains per page
│
└── Export → pandas DataFrame → Excel
```

---

## 🔑 Key Design Decision: Exact-Match Domain Classification

Most scrapers use `if pattern in domain` which causes false positives:
- `x.com` incorrectly matches `vertix.com`, `matrix.com`, `helix.com`

This extractor uses **exact + subdomain matching only**:
```python
def is_exact_common_domain(self, domain, exact_set):
    for pattern in exact_set:
        if domain == pattern:          # exact: x.com == x.com ✅
            return True
        if domain.endswith('.' + pattern):  # subdomain: m.facebook.com ✅
            return True
    return False
    # 'x.com' in 'vertix.com' → NEVER happens ✅
```

---

## 🚀 Quick Start

### 1. Install

```bash
pip install aiohttp beautifulsoup4 pandas scikit-learn openpyxl nest_asyncio
```

### 2. Add your URLs

Open `complete_intelligent_extractor.py` and paste your URLs:

```python
urls_text = """
https://company1.com/contact
https://company2.com/about
https://company3.com
"""
```

### 3. Run

```bash
python complete_intelligent_extractor.py
```

---

## 📤 Output (Excel)

| Column | Content |
|---|---|
| `url` | Source URL |
| `page_title` | `<title>` tag content |
| `h1_tags` | All H1 headings (pipe-separated) |
| `company` | ML-detected company name |
| `emails` | All emails found |
| `unique_domains` | Company-specific domains |
| `common_domains` | Social, CDN, platform domains |
| `phones` | Phone numbers |
| `has_contact_form` | Yes / No |
| `has_social_media` | Yes / No |
| `status` | `success` / `failed` |

---

## ⚙️ Configuration

```python
extractor = CompleteIntelligentExtractor(
    max_concurrent=100,   # simultaneous requests (Semaphore)
    timeout=30,           # per-request timeout in seconds
    verbose=True          # print progress logs
)
```

**Domain classification threshold:**
```python
# Domains appearing on >25% of pages → classified as "common"
common_domains, domain_info = extractor.classify_domains(
    results,
    frequency_threshold=0.25
)
```

---

## 🧠 ML: Company Name Detection

Trained on company names vs generic page headings using `GradientBoostingClassifier`:

```python
features = {
    'length':             len(text),
    'num_words':          len(text.split()),
    'num_capitals':       sum(1 for c in text if c.isupper()),
    'starts_with_capital': 1 if text[0].isupper() else 0,
}
```

Filters out: `"Home"`, `"Welcome"`, `"Exhibitor Details"`, `"Contact Us"` → keeps real company names.

---

## 📦 Dependencies

```
aiohttp
beautifulsoup4
pandas
numpy
scikit-learn
openpyxl
nest_asyncio
```

---

## 🔗 Related Projects

| Project | Description |
|---|---|
| [BulletproofScraper](https://github.com/inbarasan25y-coder/BulletproofScraper) | Selenium scraper for JS-rendered sites + OCR |
| [GrandmasterEngine](https://github.com/inbarasan25y-coder/grandmaster-engine) | 3-layer SMTP email verifier |
| [MasterMailer](https://github.com/inbarasan25y-coder/email-marketing-automation) | Bulk email campaign engine |
| [MailOS](https://github.com/inbarasan25y-coder/mailos-desktop) | Full-stack desktop email client |

---

## 👤 Author

**Inbarasan A** — Python & Java Developer, Bangalore  
[GitHub](https://github.com/inbarasan25y-coder) · [LinkedIn](https://www.linkedin.com/in/inbarasan-a-686627242/) · [Portfolio](https://inbarasan25y-coder.github.io)

---

## 📄 License

MIT License — free to use, modify, and distribute.