"""Fetch paper PDFs / HTML for every supported reference type.

Supported resolution strategies (tried in order):

* ``arxiv:<id>`` → ``https://arxiv.org/pdf/<id>.pdf``.
* ``doi:<doi>`` →
    1. Unpaywall ``https://api.unpaywall.org/v2/{doi}?email=<email>`` (if
       the caller provides an email),
    2. Semantic Scholar ``graph/v1/paper/DOI:{doi}?fields=openAccessPdf``,
    3. DOI resolver landing page fetched as HTML (last-resort text dump).
* ``wiki:<slug>`` → Wikipedia REST ``page/pdf/{slug}`` with HTML fallback
  at ``page/html/{slug}``.
* ``url:<url>`` → plain GET; content-type decides PDF vs HTML.

Results are cached on disk (``pdfs/<paper_slug>.pdf`` /
``html/<paper_slug>.html``) so re-running the pipeline is idempotent and
polite to remote servers.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scidatapipe.common.utils.paper_ids import PaperRef, paper_slug, resolve

logger = logging.getLogger("scidatapipe.download")

USER_AGENT = "SciHistPipeline/1.0 (+research)"
ARXIV_PDF_URL = "https://arxiv.org/pdf/{id}.pdf"
UNPAYWALL_URL = "https://api.unpaywall.org/v2/{doi}"
S2_PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}?fields=openAccessPdf,title,year"
WIKI_PDF_URL = "https://{lang}.wikipedia.org/api/rest_v1/page/pdf/{slug}"
WIKI_HTML_URL = "https://{lang}.wikipedia.org/api/rest_v1/page/html/{slug}"
DOI_LANDING_URL = "https://doi.org/{doi}"

RATE_LIMIT_SEC = 0.8
REQUEST_TIMEOUT = 45


@dataclass
class DownloadResult:
    """Outcome of :func:`download_paper`."""

    ref: PaperRef
    slug: str
    pdf_path: Path | None = None
    html_path: Path | None = None
    source: str = ""  # which strategy succeeded
    error: str = ""


def _requests():
    try:
        import requests  # type: ignore

        return requests
    except ImportError:
        logger.error("requests is required for paper downloads")
        return None


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _looks_like_pdf(content: bytes, content_type: str = "") -> bool:
    if content_type and "pdf" in content_type.lower():
        return True
    return content[:5] == b"%PDF-"


def _get(url: str, requests_mod, *, stream: bool = False) -> Any:
    try:
        response = requests_mod.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            stream=stream,
            allow_redirects=True,
        )
        response.raise_for_status()
        return response
    except Exception as exc:  # pragma: no cover - network flakiness
        logger.debug("GET %s failed: %s", url, exc)
        return None


def _download_arxiv(
    ref: PaperRef, pdf_dir: Path, slug: str, requests_mod
) -> DownloadResult:
    dest = pdf_dir / f"{slug}.pdf"
    if dest.exists() and dest.stat().st_size > 0:
        return DownloadResult(ref=ref, slug=slug, pdf_path=dest, source="cache")
    url = ARXIV_PDF_URL.format(id=ref.arxiv_id or ref.id.split(":", 1)[1])
    response = _get(url, requests_mod)
    if response is None:
        return DownloadResult(ref=ref, slug=slug, error="arxiv: no response")
    time.sleep(RATE_LIMIT_SEC)
    if not _looks_like_pdf(response.content, response.headers.get("Content-Type", "")):
        return DownloadResult(ref=ref, slug=slug, error="arxiv: not a PDF")
    _write_bytes(dest, response.content)
    return DownloadResult(ref=ref, slug=slug, pdf_path=dest, source="arxiv")


def _download_doi(
    ref: PaperRef,
    pdf_dir: Path,
    html_dir: Path,
    slug: str,
    requests_mod,
    unpaywall_email: str | None,
) -> DownloadResult:
    doi = ref.id.split(":", 1)[1]
    dest_pdf = pdf_dir / f"{slug}.pdf"
    dest_html = html_dir / f"{slug}.html"
    if dest_pdf.exists() and dest_pdf.stat().st_size > 0:
        return DownloadResult(ref=ref, slug=slug, pdf_path=dest_pdf, source="cache")
    if dest_html.exists() and dest_html.stat().st_size > 0:
        return DownloadResult(ref=ref, slug=slug, html_path=dest_html, source="cache")

    candidate_urls: list[tuple[str, str]] = []  # (source_name, url)

    if unpaywall_email:
        meta_url = UNPAYWALL_URL.format(doi=doi) + f"?email={unpaywall_email}"
        response = _get(meta_url, requests_mod)
        time.sleep(RATE_LIMIT_SEC)
        if response is not None:
            try:
                payload = response.json()
                best = payload.get("best_oa_location") or {}
                url = best.get("url_for_pdf") or best.get("url")
                if url:
                    candidate_urls.append(("unpaywall", url))
            except ValueError:
                pass

    meta_url = S2_PAPER_URL.format(doi=doi)
    response = _get(meta_url, requests_mod)
    time.sleep(RATE_LIMIT_SEC)
    if response is not None:
        try:
            payload = response.json()
            url = (payload.get("openAccessPdf") or {}).get("url")
            if url:
                candidate_urls.append(("semanticscholar", url))
        except ValueError:
            pass

    for source, url in candidate_urls:
        response = _get(url, requests_mod)
        time.sleep(RATE_LIMIT_SEC)
        if response is None:
            continue
        if _looks_like_pdf(response.content, response.headers.get("Content-Type", "")):
            _write_bytes(dest_pdf, response.content)
            return DownloadResult(ref=ref, slug=slug, pdf_path=dest_pdf, source=source)

    landing_response = _get(DOI_LANDING_URL.format(doi=doi), requests_mod)
    time.sleep(RATE_LIMIT_SEC)
    if landing_response is not None:
        ct = landing_response.headers.get("Content-Type", "")
        if _looks_like_pdf(landing_response.content, ct):
            _write_bytes(dest_pdf, landing_response.content)
            return DownloadResult(ref=ref, slug=slug, pdf_path=dest_pdf, source="doi_landing")
        if "html" in ct.lower() or landing_response.text:
            _write_text(dest_html, landing_response.text)
            return DownloadResult(ref=ref, slug=slug, html_path=dest_html, source="doi_landing_html")

    return DownloadResult(ref=ref, slug=slug, error="doi: no accessible PDF/HTML")


def _download_wiki(
    ref: PaperRef, pdf_dir: Path, html_dir: Path, slug: str, requests_mod
) -> DownloadResult:
    body = ref.id.split(":", 1)[1]
    # Slugs look like ``Word2vec`` or ``en:Word2vec``; default to English.
    lang = "en"
    if ":" in body and len(body.split(":", 1)[0]) <= 3:
        lang, body = body.split(":", 1)
    dest_pdf = pdf_dir / f"{slug}.pdf"
    dest_html = html_dir / f"{slug}.html"
    if dest_pdf.exists() and dest_pdf.stat().st_size > 0:
        return DownloadResult(ref=ref, slug=slug, pdf_path=dest_pdf, source="cache")
    if dest_html.exists() and dest_html.stat().st_size > 0:
        return DownloadResult(ref=ref, slug=slug, html_path=dest_html, source="cache")

    pdf_url = WIKI_PDF_URL.format(lang=lang, slug=body)
    response = _get(pdf_url, requests_mod)
    time.sleep(RATE_LIMIT_SEC)
    if response is not None and _looks_like_pdf(response.content, response.headers.get("Content-Type", "")):
        _write_bytes(dest_pdf, response.content)
        return DownloadResult(ref=ref, slug=slug, pdf_path=dest_pdf, source="wiki_pdf")

    html_url = WIKI_HTML_URL.format(lang=lang, slug=body)
    response = _get(html_url, requests_mod)
    time.sleep(RATE_LIMIT_SEC)
    if response is not None and response.text:
        _write_text(dest_html, response.text)
        return DownloadResult(ref=ref, slug=slug, html_path=dest_html, source="wiki_html")

    return DownloadResult(ref=ref, slug=slug, error="wiki: no content")


def _download_url(
    ref: PaperRef, pdf_dir: Path, html_dir: Path, slug: str, requests_mod
) -> DownloadResult:
    url = ref.raw or ref.id.split(":", 1)[1]
    dest_pdf = pdf_dir / f"{slug}.pdf"
    dest_html = html_dir / f"{slug}.html"
    if dest_pdf.exists() and dest_pdf.stat().st_size > 0:
        return DownloadResult(ref=ref, slug=slug, pdf_path=dest_pdf, source="cache")
    if dest_html.exists() and dest_html.stat().st_size > 0:
        return DownloadResult(ref=ref, slug=slug, html_path=dest_html, source="cache")

    response = _get(url, requests_mod)
    time.sleep(RATE_LIMIT_SEC)
    if response is None:
        return DownloadResult(ref=ref, slug=slug, error="url: no response")
    ct = response.headers.get("Content-Type", "")
    if _looks_like_pdf(response.content, ct):
        _write_bytes(dest_pdf, response.content)
        return DownloadResult(ref=ref, slug=slug, pdf_path=dest_pdf, source="url")
    if response.text:
        _write_text(dest_html, response.text)
        return DownloadResult(ref=ref, slug=slug, html_path=dest_html, source="url_html")
    return DownloadResult(ref=ref, slug=slug, error=f"url: unknown content-type {ct}")


def download_paper(
    ref: PaperRef | str,
    pdf_dir: Path,
    html_dir: Path,
    *,
    unpaywall_email: str | None = None,
) -> DownloadResult:
    """Resolve a single paper reference to a local PDF or HTML dump."""
    if isinstance(ref, str):
        ref = resolve(ref)
    slug = paper_slug(ref)
    requests_mod = _requests()
    if requests_mod is None:
        return DownloadResult(ref=ref, slug=slug, error="requests not installed")

    pdf_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    if ref.paper_type == "arxiv":
        return _download_arxiv(ref, pdf_dir, slug, requests_mod)
    if ref.paper_type == "doi":
        return _download_doi(ref, pdf_dir, html_dir, slug, requests_mod, unpaywall_email)
    if ref.paper_type == "wiki":
        return _download_wiki(ref, pdf_dir, html_dir, slug, requests_mod)
    return _download_url(ref, pdf_dir, html_dir, slug, requests_mod)
