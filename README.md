# costumer-proof-fact-checker
# Customer Proof, Logos & Ecosystem Fact-Checker

Python project that:
- Crawls a vendor website for customer/trusted-by/case-study/partner pages.
- Extracts logo image URLs and likely company names from image alt text and nearby text.
- Uses Tavily search to gather customer and marketplace evidence.
- Uses Gemini to classify the collected evidence.
- Exports JSON, CSV, and HTML reports.

## 1. Setup

Use Python 3.10+.

```bash
python -m venv .venv
```

Activate:
- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install:

```bash
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and enter your API keys. Do not put API keys in Python code.

## 2. Run

```bash
python agent.py https://vendor.example --vendor "Vendor Name"
```

Optional output directory:

```bash
python agent.py https://vendor.example --vendor "Vendor Name" --output results
```

## 3. Outputs

- `output/report.json` — full results and evidence snippets
- `output/customers.csv` — customer claims, status and proof links
- `output/report.html` — readable report with clickable links

## Important limitations

- A logo is a vendor claim, not independent proof of a customer relationship.
- Search absence does not prove that a relationship does not exist.
- `VERIFIED` is intended to require direct, relevant evidence; review results manually before relying on them.
- The initial crawler is bounded and lightweight. It does not execute JavaScript, bypass access controls, or crawl the entire site.
- Domain guessing is intentionally disabled; a wrong guessed domain can produce misleading evidence.
- Marketplace checks use search results. The analyst should open the proof URL and confirm that it is an official listing for the exact vendor/product.
- Respect site terms, robots.txt, and rate limits.
