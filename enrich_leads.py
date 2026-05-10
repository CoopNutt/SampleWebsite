#!/usr/bin/env python3
"""Enrich a Google Places (Apify) JSON dataset with email addresses scraped
from each lead's website.

Input:  a JSON array of records as produced by Apify's "Google Places Crawler"
        (each record is expected to have at least a "website" field; other
        fields like title/address/phone are passed through).
Output: an enriched JSON file plus a flat CSV summary.

Usage
-----
    python enrich_leads.py INPUT.json [-o OUTPUT.json] [-c OUTPUT.csv] \
        [--workers 24] [--timeout 8]

Notes
-----
* Visits the homepage, then up to 4 same-domain "contact"/"about" links it
  finds on the homepage, then a few common contact paths.
* Pulls emails from raw HTML (regex) and from <a href="mailto:..."> links.
* Skips well-known social-only domains (facebook, instagram, ...).
* Filters obvious false positives (image filenames, sentry/wix tracking, etc.).
* Designed to run from a host with normal outbound internet access -- it does
  not work inside sandboxes that block arbitrary HTTP egress.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup


EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", re.IGNORECASE
)

CONTACT_PATHS = ["", "contact", "contact-us", "contacts", "about", "about-us"]

SKIP_DOMAINS = {
    "www.facebook.com", "facebook.com", "m.facebook.com",
    "www.instagram.com", "instagram.com",
    "twitter.com", "x.com", "www.twitter.com", "www.x.com",
    "www.yelp.com", "yelp.com",
    "linktr.ee", "linkin.bio",
}

EMAIL_BLOCKLIST_SUFFIX = (
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
    ".js", ".css", ".woff", ".woff2", ".ttf",
)
EMAIL_BLOCKLIST_CONTAINS = (
    "sentry.io", "wixpress.com", "wix.com", "@example.", "@email.com",
    "@domain.com", "@sentry-next.", "u003e", "u003c",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def clean_email(e: str) -> str | None:
    e = e.strip().rstrip(".").lower()
    if any(e.endswith(s) for s in EMAIL_BLOCKLIST_SUFFIX):
        return None
    if any(b in e for b in EMAIL_BLOCKLIST_CONTAINS):
        return None
    if len(e) > 80 or e.count("@") != 1:
        return None
    local, domain = e.split("@", 1)
    if not local or not domain or "." not in domain:
        return None
    return e


def extract_emails_from_html(html: str) -> set[str]:
    emails: set[str] = set()
    for m in EMAIL_RE.findall(html):
        ce = clean_email(m)
        if ce:
            emails.add(ce)
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        return emails
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.lower().startswith("mailto:"):
            addr = href.split(":", 1)[1].split("?")[0]
            ce = clean_email(addr)
            if ce:
                emails.add(ce)
    return emails


def normalize_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def site_root(url: str) -> str:
    p = urlparse(url)
    return urlunparse((p.scheme, p.netloc, "", "", "", ""))


def fetch(url: str, session: requests.Session, timeout: int) -> str | None:
    try:
        resp = session.get(
            url, headers=HEADERS, timeout=timeout, allow_redirects=True
        )
    except Exception:
        return None
    if resp.status_code != 200 or not resp.text:
        return None
    ct = resp.headers.get("Content-Type", "")
    if ct and "text" not in ct and "html" not in ct:
        return None
    return resp.text


def scrape_emails(website: str, timeout: int = 8) -> tuple[list[str], str]:
    website = normalize_url(website)
    if not website:
        return [], "no_url"
    netloc = urlparse(website).netloc.lower()
    if netloc in SKIP_DOMAINS:
        return [], f"skipped_social:{netloc}"

    root = site_root(website)
    emails: set[str] = set()
    pages_tried = 0
    pages_ok = 0
    session = requests.Session()

    html = fetch(website, session, timeout)
    pages_tried += 1
    if html:
        pages_ok += 1
        emails |= extract_emails_from_html(html)
        # Crawl same-domain contact/about links from homepage
        try:
            soup = BeautifulSoup(html, "lxml")
            extra: set[str] = set()
            for a in soup.find_all("a", href=True):
                txt = (a.get_text() or "").strip().lower()
                href = a["href"]
                if any(k in txt for k in ("contact", "about")) or any(
                    k in href.lower() for k in ("contact", "about")
                ):
                    full = urljoin(website, href)
                    if urlparse(full).netloc.lower() == netloc:
                        extra.add(full)
                if len(extra) >= 4:
                    break
            for u in list(extra)[:4]:
                if len(emails) >= 5:
                    break
                h = fetch(u, session, timeout)
                pages_tried += 1
                if h:
                    pages_ok += 1
                    emails |= extract_emails_from_html(h)
        except Exception:
            pass

    # Fall back to common contact paths if homepage gave us nothing
    if not emails:
        for path in CONTACT_PATHS:
            url = urljoin(root + "/", path)
            if url == website or url.rstrip("/") == website.rstrip("/"):
                continue
            h = fetch(url, session, timeout)
            pages_tried += 1
            if h:
                pages_ok += 1
                emails |= extract_emails_from_html(h)
                if emails:
                    break

    status = (
        f"ok({pages_ok}/{pages_tried})" if pages_ok else f"unreachable(0/{pages_tried})"
    )
    return sorted(emails), status


def process_record(rec: dict, timeout: int) -> dict:
    website = rec.get("website") or ""
    emails, status = scrape_emails(website, timeout=timeout)
    out = dict(rec)
    out["emails"] = emails
    out["primary_email"] = emails[0] if emails else None
    out["scrape_status"] = status
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="Path to Apify Google Places JSON")
    p.add_argument(
        "-o", "--output-json", default="enriched_leads.json",
        help="Output enriched JSON path",
    )
    p.add_argument(
        "-c", "--output-csv", default="enriched_leads.csv",
        help="Output flat CSV path",
    )
    p.add_argument("--workers", type=int, default=24, help="Concurrent workers")
    p.add_argument("--timeout", type=int, default=8, help="Per-request timeout (s)")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    with open(args.input) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} records from {args.input}", file=sys.stderr)

    results: list[dict | None] = [None] * len(data)
    start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(process_record, rec, args.timeout): i
            for i, rec in enumerate(data)
        }
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                rec = dict(data[i])
                rec["emails"] = []
                rec["primary_email"] = None
                rec["scrape_status"] = f"error:{type(e).__name__}"
                results[i] = rec
            done += 1
            if done % 50 == 0:
                elapsed = time.time() - start
                print(f"  {done}/{len(data)}  ({elapsed:.0f}s)", file=sys.stderr)

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)

    with open(args.output_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "title", "categoryName", "address", "city", "state",
            "phone", "website", "primary_email", "all_emails", "scrape_status",
        ])
        for r in results:
            assert r is not None
            w.writerow([
                r.get("title", ""), r.get("categoryName", ""),
                r.get("address", ""), r.get("city", ""), r.get("state", ""),
                r.get("phone", ""), r.get("website", ""),
                r.get("primary_email") or "",
                "; ".join(r.get("emails") or []),
                r.get("scrape_status", ""),
            ])

    total = len(results)
    with_site = sum(1 for r in results if r and r.get("website"))
    with_email = sum(1 for r in results if r and r.get("primary_email"))
    print(
        f"Done. {total} records, {with_site} had websites, "
        f"{with_email} now have at least one email.",
        file=sys.stderr,
    )
    print(f"Wrote {args.output_json} and {args.output_csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
