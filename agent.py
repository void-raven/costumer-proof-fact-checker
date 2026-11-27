"""
Customer Proof, Logos & Ecosystem Fact-Checker
A cautious evidence-gathering assistant for customer, case-study and marketplace claims.

Run:
    python agent.py https://vendor.example --vendor "Vendor Name"

Notes:
- Search results are leads, not proof by themselves.
- The tool does not bypass logins, CAPTCHAs or access controls.
- Respect website terms, robots.txt and reasonable request rates.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse, urldefrag

import requests
import tldextract
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google import genai
from tavily import TavilyClient

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("customer-proof")

USER_AGENT = "CustomerProofFactChecker/1.0 (research; contact: configure-in-env)"
REQUEST_TIMEOUT = 20
MAX_PAGES = int(os.getenv("MAX_PAGES", "12"))
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
CRAWL_DELAY_SECONDS = float(os.getenv("CRAWL_DELAY_SECONDS", "0.6"))

TARGET_PATH_TERMS = (
    "customer", "customers", "trusted", "case-study", "case_study",
    "customer-story", "customer-stories", "testimonial", "partner",
    "integration", "marketplace", "success-story",
)

MARKETPLACES = {
    "AWS Marketplace": "site:aws.amazon.com/marketplace",
    "Salesforce AppExchange": "site:appexchange.salesforce.com",
    "Slack App Directory": "site:slack.com/apps",
    "HubSpot Marketplace": "site:ecosystem.hubspot.com/marketplace/apps",
    "GitHub Marketplace": "site:github.com/marketplace",
}

STATUS_VERIFIED = "VERIFIED"
STATUS_UNVERIFIED = "UNVERIFIED"
STATUS_CONTRADICTED = "CONTRADICTED"
STATUS_INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class LogoClaim:
    company_name: str
    logo_url: str
    source_page: str
    alt_text: str = ""
    customer_domain: str = ""
    claim_type: str = "customer"


@dataclass
class Evidence:
    title: str
    url: str
    snippet: str
    source_domain: str
    query: str
    source_type: str = "search_result"


@dataclass
class Verification:
    subject: str
    claim_type: str
    status: str
    confidence: str
    rationale: str
    proof_urls: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)


class FactChecker:
    def __init__(self, vendor_name: str, vendor_url: str):
        self.vendor_name = vendor_name.strip()
        self.vendor_url = normalize_url(vendor_url)
        self.vendor_domain = registrable_domain(self.vendor_url)

        gemini_key = os.getenv("GEMINI_API_KEY")
        tavily_key = os.getenv("TAVILY_API_KEY")
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY missing. Add it to your .env file.")
        if not tavily_key:
            raise RuntimeError("TAVILY_API_KEY missing. Add it to your .env file.")

        self.gemini = genai.Client(api_key=gemini_key)
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.tavily = TavilyClient(api_key=tavily_key)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def scan_vendor_site(self) -> tuple[list[str], list[LogoClaim]]:
        """Crawl a bounded set of relevant same-domain pages and extract logo-like images."""
        pages = discover_pages(self.vendor_url, self.session, MAX_PAGES)
        claims: list[LogoClaim] = []
        seen = set()

        for page_url in pages:
            try:
                response = self.session.get(page_url, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")
                page_text = soup.get_text(" ", strip=True).lower()

                # Logo/customer images: alt/title or nearby link/text often contains company name.
                for img in soup.find_all("img"):
                    src = img.get("src") or img.get("data-src") or img.get("data-lazy-src")
                    if not src:
                        continue
                    alt = (img.get("alt") or img.get("title") or "").strip()
                    parent_text = ""
                    parent = img.parent
                    if parent:
                        parent_text = parent.get_text(" ", strip=True)[:160]
                    combined = f"{alt} {parent_text}".strip()
                    if not combined:
                        continue

                    name = clean_company_name(alt) or clean_company_name(parent_text)
                    if not name or is_generic_label(name):
                        continue

                    logo_url = urljoin(page_url, src)
                    key = (name.lower(), logo_url)
                    if key in seen:
                        continue
                    seen.add(key)

                    claims.append(
                        LogoClaim(
                            company_name=name,
                            logo_url=logo_url,
                            source_page=page_url,
                            alt_text=alt,
                            claim_type=infer_claim_type(page_url, page_text),
                        )
                    )
                time.sleep(CRAWL_DELAY_SECONDS)
            except requests.RequestException as exc:
                logger.warning("Could not scan %s: %s", page_url, exc)

        logger.info("Scanned %d pages; extracted %d logo claims", len(pages), len(claims))
        return pages, claims

    def search(self, query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[Evidence]:
        """Use Tavily to collect search evidence and retain direct result URLs."""
        try:
            response = self.tavily.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_answer=False,
            )
        except Exception as exc:
            logger.warning("Tavily search failed for %r: %s", query, exc)
            return []

        evidence = []
        for item in response.get("results", []):
            url = item.get("url", "")
            evidence.append(
                Evidence(
                    title=item.get("title", ""),
                    url=url,
                    snippet=item.get("content", ""),
                    source_domain=registrable_domain(url) if url else "",
                    query=query,
                )
            )
        return evidence

    def verify_customer(self, claim: LogoClaim) -> Verification:
        company = claim.company_name
        domain = claim.customer_domain or ""
        queries = [
            f'"{self.vendor_name}" site:{domain}' if domain else
            f'"{self.vendor_name}" "{company}"',
            f'"{company}" "{self.vendor_name}" (case study OR testimonial OR partner)',
            f'"{company}" "{self.vendor_name}" customer',
        ]
        evidence = []
        for query in queries:
            evidence.extend(self.search(query))

        return self.classify_claim(
            subject=company,
            claim_type="customer",
            claim_text=f"{company} is a customer of {self.vendor_name}",
            queries=queries,
            evidence=evidence,
            official_domains={domain} if domain else set(),
        )

    def verify_marketplace(self, marketplace_name: str) -> Verification:
        prefix = MARKETPLACES[marketplace_name]
        query = f'{prefix} "{self.vendor_name}"'
        evidence = self.search(query, max_results=7)
        return self.classify_claim(
            subject=marketplace_name,
            claim_type="marketplace_listing",
            claim_text=f"{self.vendor_name} has an official listing on {marketplace_name}",
            queries=[query],
            evidence=evidence,
            official_domains=set(),
            marketplace_name=marketplace_name,
        )

    def classify_claim(
        self,
        subject: str,
        claim_type: str,
        claim_text: str,
        queries: list[str],
        evidence: list[Evidence],
        official_domains: set[str],
        marketplace_name: str | None = None,
    ) -> Verification:
        """Ask Gemini to classify supplied evidence; no evidence is not proof of absence."""
        evidence_payload = [
            {
                "title": e.title,
                "url": e.url,
                "snippet": e.snippet[:1200],
                "source_domain": e.source_domain,
                "query": e.query,
            }
            for e in evidence
        ]

        prompt = f"""
You are a careful corporate-claims fact-checking analyst.
Assess ONLY the evidence supplied below. Do not invent sources or facts.
Claim: {claim_text}
Claim type: {claim_type}
Vendor website domain: {self.vendor_domain}
Official customer domain(s): {sorted(official_domains)}
Marketplace: {marketplace_name or "N/A"}

Return JSON with exactly these keys:
status, confidence, rationale, proof_urls

Allowed status values:
VERIFIED, UNVERIFIED, CONTRADICTED, INCONCLUSIVE

Rules:
- VERIFIED requires direct, relevant evidence from an official customer domain,
  official vendor case study, or official marketplace listing.
- A vendor marketing page alone is not independent customer confirmation.
- UNVERIFIED means the search did not find adequate proof; it does NOT mean false.
- CONTRADICTED requires explicit reliable evidence that conflicts with the claim.
- INCONCLUSIVE is for ambiguous, weak, irrelevant or conflicting evidence.
- Confidence must be LOW, MEDIUM, or HIGH.
- proof_urls must contain only URLs present in the evidence.
- Be concise and explain what the evidence actually establishes.

Evidence:
{json.dumps(evidence_payload, ensure_ascii=False)}
"""
        try:
            response = self.gemini.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            parsed = json.loads(response.text)
            status = parsed.get("status", STATUS_INCONCLUSIVE)
            if status not in {
                STATUS_VERIFIED, STATUS_UNVERIFIED,
                STATUS_CONTRADICTED, STATUS_INCONCLUSIVE,
            }:
                status = STATUS_INCONCLUSIVE

            allowed_urls = {e.url for e in evidence}
            proof_urls = [u for u in parsed.get("proof_urls", []) if u in allowed_urls]
            return Verification(
                subject=subject,
                claim_type=claim_type,
                status=status,
                confidence=parsed.get("confidence", "LOW"),
                rationale=parsed.get("rationale", "No rationale returned."),
                proof_urls=proof_urls,
                search_queries=queries,
                evidence=evidence_payload,
            )
        except Exception as exc:
            logger.warning("Gemini classification failed: %s", exc)
            return Verification(
                subject=subject,
                claim_type=claim_type,
                status=STATUS_INCONCLUSIVE,
                confidence="LOW",
                rationale=f"Could not classify evidence automatically: {exc}",
                proof_urls=[],
                search_queries=queries,
                evidence=evidence_payload,
            )

    def run(self) -> dict[str, Any]:
        pages, claims = self.scan_vendor_site()
        verified_customers = []
        for claim in claims:
            claim.customer_domain = guess_company_domain(claim.company_name)
            result = self.verify_customer(claim)
            verified_customers.append({
                "claim": asdict(claim),
                "verification": asdict(result),
            })

        marketplace_results = []
        for marketplace in MARKETPLACES:
            marketplace_results.append(asdict(self.verify_marketplace(marketplace)))

        return {
            "vendor": self.vendor_name,
            "vendor_url": self.vendor_url,
            "vendor_domain": self.vendor_domain,
            "scan_pages": pages,
            "customer_claims": verified_customers,
            "marketplace_checks": marketplace_results,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "methodology_note": (
                "Search results are evidence leads. Lack of a result is not proof "
                "that a customer or partnership does not exist."
            ),
        }


def normalize_url(url: str) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if not parsed.netloc:
        raise ValueError(f"Invalid website URL: {url}")
    return url


def registrable_domain(url: str) -> str:
    try:
        extracted = tldextract.extract(url)
        if not extracted.domain or not extracted.suffix:
            return urlparse(url).netloc.lower()
        return f"{extracted.domain}.{extracted.suffix}".lower()
    except Exception:
        return urlparse(url).netloc.lower()


def discover_pages(start_url: str, session: requests.Session, limit: int) -> list[str]:
    """Discover relevant internal pages from homepage links, with a hard page limit."""
    domain = registrable_domain(start_url)
    queue = [start_url]
    discovered = []
    seen = set()

    while queue and len(discovered) < limit:
        current = urldefrag(queue.pop(0))[0]
        if current in seen:
            continue
        seen.add(current)

        try:
            response = session.get(current, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            if "text/html" not in response.headers.get("Content-Type", ""):
                continue
            soup = BeautifulSoup(response.text, "html.parser")
        except requests.RequestException:
            continue

        discovered.append(current)
        links = []
        for anchor in soup.find_all("a", href=True):
            target = urldefrag(urljoin(current, anchor["href"]))[0]
            if urlparse(target).scheme not in {"http", "https"}:
                continue
            if registrable_domain(target) != domain:
                continue
            text = (anchor.get_text(" ", strip=True) + " " + target).lower()
            if any(term in text for term in TARGET_PATH_TERMS):
                links.append(target)

        # Relevant pages first; keep bounded and avoid crawling the whole site.
        for link in links:
            if link not in seen and link not in queue:
                queue.append(link)
        time.sleep(CRAWL_DELAY_SECONDS)

    return discovered


def clean_company_name(value: str) -> str:
    value = re.sub(r"\s+", " ", value or "").strip()
    value = re.sub(r"\b(logo|icon|image|customer|partner)\b", "", value, flags=re.I)
    value = re.sub(r"\s+", " ", value).strip(" -|_")
    if len(value) < 2 or len(value) > 100:
        return ""
    return value


def is_generic_label(name: str) -> bool:
    generic = {
        "logo", "customer logo", "partner logo", "trusted by",
        "our customers", "customer", "partner", "company logo",
    }
    return name.lower() in generic


def infer_claim_type(page_url: str, page_text: str) -> str:
    path = page_url.lower()
    if "partner" in path or "partner" in page_text:
        return "partner"
    if "integration" in path or "marketplace" in path:
        return "integration"
    if "case" in path or "story" in path or "testimonial" in path:
        return "case_study"
    return "customer"


def guess_company_domain(company_name: str) -> str:
    """Best-effort domain guess; deliberately leave empty rather than inventing."""
    # Domain guessing is not reliable for many brands. Search results and Gemini
    # can still verify without this domain-specific query.
    return ""


def save_reports(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = output_dir / "customers.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "company_name", "logo_url", "source_page", "claim_type",
                "status", "confidence", "rationale", "proof_urls",
            ],
        )
        writer.writeheader()
        for item in report.get("customer_claims", []):
            claim = item["claim"]
            verification = item["verification"]
            writer.writerow({
                "company_name": claim.get("company_name", ""),
                "logo_url": claim.get("logo_url", ""),
                "source_page": claim.get("source_page", ""),
                "claim_type": claim.get("claim_type", ""),
                "status": verification.get("status", ""),
                "confidence": verification.get("confidence", ""),
                "rationale": verification.get("rationale", ""),
                "proof_urls": " | ".join(verification.get("proof_urls", [])),
            })

    html_path = output_dir / "report.html"
    html_path.write_text(render_html(report), encoding="utf-8")
    logger.info("Reports saved to %s", output_dir.resolve())


def render_html(report: dict[str, Any]) -> str:
    """Create a simple local HTML report with clickable evidence URLs."""
    rows = []
    for item in report.get("customer_claims", []):
        claim = item["claim"]
        verification = item["verification"]
        proof = "".join(
            f'<li><a href="{escape_html(url)}" target="_blank" rel="noopener">{escape_html(url)}</a></li>'
            for url in verification.get("proof_urls", [])
        ) or "<li>No direct proof URL selected</li>"
        rows.append(f"""
        <tr>
          <td>{escape_html(claim.get("company_name", ""))}</td>
          <td><a href="{escape_html(claim.get("logo_url", ""))}">Logo</a></td>
          <td>{escape_html(verification.get("status", ""))}</td>
          <td>{escape_html(verification.get("confidence", ""))}</td>
          <td>{escape_html(verification.get("rationale", ""))}<ul>{proof}</ul></td>
        </tr>
        """)

    marketplace_rows = []
    for item in report.get("marketplace_checks", []):
        links = "".join(
            f'<li><a href="{escape_html(url)}" target="_blank" rel="noopener">{escape_html(url)}</a></li>'
            for url in item.get("proof_urls", [])
        ) or "<li>No direct listing proof found</li>"
        marketplace_rows.append(
            f"<tr><td>{escape_html(item.get('subject',''))}</td>"
            f"<td>{escape_html(item.get('status',''))}</td>"
            f"<td>{escape_html(item.get('rationale',''))}<ul>{links}</ul></td></tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Proof Report - {escape_html(report.get('vendor',''))}</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#17202a}}
h1,h2{{line-height:1.2}} table{{border-collapse:collapse;width:100%;margin:18px 0}}
th,td{{border:1px solid #d9dee5;padding:10px;text-align:left;vertical-align:top}}
th{{background:#f3f5f7}} td{{overflow-wrap:anywhere}} .note{{background:#fff8df;padding:12px;border-radius:8px}}
</style>
</head>
<body>
<h1>Customer Proof & Ecosystem Report</h1>
<p><strong>Vendor:</strong> {escape_html(report.get('vendor',''))} |
<strong>Website:</strong> <a href="{escape_html(report.get('vendor_url',''))}">{escape_html(report.get('vendor_url',''))}</a></p>
<p><strong>Generated:</strong> {escape_html(report.get('generated_at',''))}</p>
<p class="note">{escape_html(report.get('methodology_note',''))}</p>
<h2>Customer / Logo Claims</h2>
<table><thead><tr><th>Company</th><th>Logo</th><th>Status</th><th>Confidence</th><th>Rationale & proof</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>Marketplace Checks</h2>
<table><thead><tr><th>Marketplace</th><th>Status</th><th>Rationale & proof</th></tr></thead>
<tbody>{''.join(marketplace_rows)}</tbody></table>
</body></html>"""


def escape_html(value: str) -> str:
    return (
        str(value).replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract customer logos and fact-check customer/marketplace claims."
    )
    parser.add_argument("website", help="Vendor website, e.g. https://vendor.com")
    parser.add_argument("--vendor", required=True, help="Vendor/company name")
    parser.add_argument("--output", default="output", help="Output directory")
    args = parser.parse_args()

    checker = FactChecker(args.vendor, args.website)
    report = checker.run()
    save_reports(report, Path(args.output))

    total = len(report.get("customer_claims", []))
    verified = sum(
        item["verification"]["status"] == STATUS_VERIFIED
        for item in report.get("customer_claims", [])
    )
    print(f"Finished. Logo/customer claims: {total} | Verified: {verified}")
    print(f"Reports: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
