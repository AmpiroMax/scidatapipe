"""Per-submission PDF download + figure/table extraction.

For each normalized submission (Task 1 YAML or Task 2 bundle) the pipeline
touches only that submission's ``data/`` folder. PDFs, HTML dumps, figures
and tables live directly inside ``<submission_id>/data/``, with one
sub-folder per paper slug, e.g.::

    normalized_task1/papai_…/
      papai_….yaml
      data/
        pdfs/arxiv_1701.07875.pdf
        images/
          arxiv_1701.07875/
            fig1.png
            fig1.caption.txt
            tab1.png
            p5_emb1.png
          index.json
        html/…

For Wikipedia / DOI / plain-URL references that resolve to HTML, we skip
figure extraction and just store the HTML as provenance for the
SFT/GRPO prompts.

Usage::

    python -m scripts.extract_images \\
        data/processed/normalized_task1 data/processed/normalized_task2 \\
        [--unpaywall-email you@example.com]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Iterable

import yaml

from scidatapipe.common.utils.paper_ids import PaperRef, paper_slug, resolve
from scidatapipe.common.utils.paths import (
    paper_images_dir,
    submission_cache_dir,
    submission_data_dir,
    submission_html_dir,
    submission_images_dir,
    submission_pdfs_dir,
)
from scidatapipe.download_images.downloader import DownloadResult, download_paper

logger = logging.getLogger("scidatapipe.extract_images")

CAPTION_RE = re.compile(
    r"\b(?P<kind>Figure|Fig\.?|Table|Tab\.?)\s+(?P<num>\d+)\b",
    re.IGNORECASE,
)


def _caption_kind(raw: str) -> str:
    return "table" if raw.lower().startswith("tab") else "figure"


def _collect_refs_task1(yaml_path: Path) -> list[PaperRef]:
    doc = yaml.safe_load(yaml_path.read_text()) or {}
    refs: dict[str, PaperRef] = {}
    for paper in doc.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        raw = paper.get("raw") or paper.get("id") or ""
        if not raw:
            continue
        ref = resolve(str(raw))
        if ref.id:
            refs.setdefault(ref.id, ref)
    for step in doc.get("steps", []) or []:
        for src in (step or {}).get("sources", []) or []:
            raw = (src or {}).get("source") or ""
            if not raw:
                continue
            ref = resolve(str(raw))
            if ref.id:
                refs.setdefault(ref.id, ref)
    return list(refs.values())


def _collect_refs_task2(submission_dir: Path) -> list[PaperRef]:
    refs: dict[str, PaperRef] = {}
    for candidate in ("gold.json", "auto.json"):
        p = submission_dir / candidate
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        for assertion in doc.get("assertions", []) or []:
            for pid in assertion.get("paper_ids", []) or []:
                if not isinstance(pid, str) or not pid:
                    continue
                ref = resolve(pid)
                if ref.id:
                    refs.setdefault(ref.id, ref)
            evidence_paper = (assertion.get("evidence") or {}).get("paper_id") or ""
            if evidence_paper:
                ref = resolve(evidence_paper)
                if ref.id:
                    refs.setdefault(ref.id, ref)
    return list(refs.values())


def _extract_from_pdf(
    pdf_path: Path, out_dir: Path
) -> list[dict]:
    """Extract embedded images + caption crops from ``pdf_path``.

    ``out_dir`` is the per-paper folder (``data/images/<paper_slug>/``).
    """
    try:
        import fitz  # PyMuPDF  # type: ignore
    except ImportError:
        logger.error("PyMuPDF (pymupdf) is required; install via `pip install pymupdf`")
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        logger.warning("unable to open %s: %s", pdf_path, exc)
        return []
    try:
        for page_idx, page in enumerate(doc, start=1):
            for emb_idx, image in enumerate(page.get_images(full=True), start=1):
                xref = image[0]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n > 4:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    out = out_dir / f"p{page_idx}_emb{emb_idx}.png"
                    pix.save(out)
                    pix = None
                    records.append(
                        {
                            "page": page_idx,
                            "kind": "embedded",
                            "index": emb_idx,
                            "path": str(out),
                        }
                    )
                except Exception as exc:
                    logger.debug(
                        "embedded image failed (p%d #%d): %s", page_idx, emb_idx, exc
                    )

            text_dict = page.get_text("dict")
            captions: list[tuple[str, int, fitz.Rect, str]] = []
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_text = "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    ).strip()
                    if not line_text:
                        continue
                    m = CAPTION_RE.match(line_text)
                    if not m:
                        continue
                    bbox = line.get("bbox") or block.get("bbox")
                    if not bbox:
                        continue
                    captions.append(
                        (m.group("kind"), int(m.group("num")), fitz.Rect(bbox), line_text)
                    )
            if not captions:
                continue
            captions.sort(key=lambda item: item[2].y0)
            page_rect = page.rect
            prev_bottom = page_rect.y0
            for kind_raw, number, rect, text in captions:
                kind = _caption_kind(kind_raw)
                top = prev_bottom
                bottom = min(rect.y1 + 10, page_rect.y1)
                clip = fitz.Rect(page_rect.x0, top, page_rect.x1, bottom)
                if clip.height < 40:
                    clip = fitz.Rect(
                        page_rect.x0,
                        max(page_rect.y0, rect.y0 - 200),
                        page_rect.x1,
                        min(page_rect.y1, rect.y1 + 30),
                    )
                try:
                    pix = page.get_pixmap(clip=clip, dpi=150)
                    stem = f"{'tab' if kind == 'table' else 'fig'}{number}"
                    png_path = out_dir / f"{stem}.png"
                    pix.save(png_path)
                    (out_dir / f"{stem}.caption.txt").write_text(
                        f"page: {page_idx}\ncaption: {text}\n", encoding="utf-8"
                    )
                    records.append(
                        {
                            "page": page_idx,
                            "kind": kind,
                            "figure_number": number,
                            "caption": text,
                            "path": str(png_path),
                        }
                    )
                except Exception as exc:
                    logger.debug("crop failed (p%d %s %d): %s", page_idx, kind, number, exc)
                prev_bottom = rect.y1
    finally:
        doc.close()
    return records


def _lookup_key(paper_slug_value: str, kind: str, number: int) -> str:
    return f"{paper_slug_value}|{kind}|{number}"


def _write_index(
    submission_dir: Path, ref_records: dict[str, list[dict]]
) -> Path:
    lookup: dict[str, dict] = {}
    flat: list[dict] = []
    for slug, records in ref_records.items():
        for rec in records:
            enriched = {"paper_slug": slug, **rec}
            flat.append(enriched)
            if rec.get("figure_number") is not None:
                key = _lookup_key(slug, rec["kind"], int(rec["figure_number"]))
                lookup[key] = enriched
    index_path = submission_images_dir(submission_dir) / "index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps({"records": flat, "lookup": lookup}, ensure_ascii=False, indent=2)
    )
    return index_path


def process_submission(
    submission_dir: Path,
    refs: list[PaperRef],
    *,
    skip_download: bool,
    unpaywall_email: str | None,
    force: bool = False,
) -> dict:
    """Download + extract for a single submission. Returns stats.

    If ``force`` is False and the submission's ``data/`` folder already has
    a populated ``cache/downloads.json`` + ``images/index.json`` we skip the
    whole stage — useful when the pipeline is re-run after new raw inputs
    arrive.
    """
    pdfs_dir = submission_pdfs_dir(submission_dir)
    html_dir = submission_html_dir(submission_dir)
    cache_dir = submission_cache_dir(submission_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    download_log_path = cache_dir / "downloads.json"
    index_path = submission_images_dir(submission_dir) / "index.json"
    if (
        not force
        and download_log_path.exists()
        and index_path.exists()
    ):
        logger.info("%s: skip extract (already processed)", submission_dir.name)
        return {
            "refs": len(refs),
            "pdfs_downloaded": 0,
            "html_downloaded": 0,
            "images_extracted": 0,
            "index_path": str(index_path),
            "skipped": True,
        }

    ref_records: dict[str, list[dict]] = {}
    download_entries: list[dict] = []

    for ref in refs:
        slug = paper_slug(ref)
        if skip_download:
            cached_pdf = pdfs_dir / f"{slug}.pdf"
            cached_html = html_dir / f"{slug}.html"
            result = DownloadResult(
                ref=ref,
                slug=slug,
                pdf_path=cached_pdf if cached_pdf.exists() else None,
                html_path=cached_html if cached_html.exists() else None,
                source="cache" if (cached_pdf.exists() or cached_html.exists()) else "",
                error="" if (cached_pdf.exists() or cached_html.exists()) else "skip_download",
            )
        else:
            result = download_paper(
                ref, pdfs_dir, html_dir, unpaywall_email=unpaywall_email
            )
        download_entries.append(
            {
                "paper_id": ref.id,
                "paper_type": ref.paper_type,
                "slug": slug,
                "pdf_path": str(result.pdf_path) if result.pdf_path else "",
                "html_path": str(result.html_path) if result.html_path else "",
                "source": result.source,
                "error": result.error,
            }
        )
        if result.pdf_path:
            records = _extract_from_pdf(
                result.pdf_path, paper_images_dir(submission_dir, slug)
            )
            ref_records[slug] = records
            logger.info(
                "%s [%s] %s -> %d assets",
                submission_dir.name,
                ref.paper_type,
                ref.id,
                len(records),
            )
        else:
            ref_records[slug] = []
            if result.error and result.error != "skip_download":
                logger.info("%s [%s] %s: %s", submission_dir.name, ref.paper_type, ref.id, result.error)

    download_log_path.write_text(
        json.dumps(download_entries, ensure_ascii=False, indent=2)
    )
    index_path = _write_index(submission_dir, ref_records)

    return {
        "refs": len(refs),
        "pdfs_downloaded": sum(1 for r in download_entries if r["pdf_path"]),
        "html_downloaded": sum(1 for r in download_entries if r["html_path"] and not r["pdf_path"]),
        "images_extracted": sum(len(v) for v in ref_records.values()),
        "index_path": str(index_path),
    }


def _iter_task1_submissions(root: Path) -> Iterable[tuple[Path, list[PaperRef]]]:
    if not root.exists():
        return
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        yaml_candidates = [p for p in sub.glob("*.yaml") if p.stem == sub.name]
        if not yaml_candidates:
            yaml_candidates = list(sub.glob("*.yaml"))
        if not yaml_candidates:
            continue
        yield sub, _collect_refs_task1(yaml_candidates[0])


def _iter_task2_submissions(root: Path) -> Iterable[tuple[Path, list[PaperRef]]]:
    if not root.exists():
        return
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        if not ((sub / "gold.json").exists() or (sub / "auto.json").exists()):
            continue
        yield sub, _collect_refs_task2(sub)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download + extract images per submission")
    parser.add_argument("task1_dir", type=Path, help="processed/normalized_task1")
    parser.add_argument("task2_dir", type=Path, help="processed/normalized_task2")
    parser.add_argument("--unpaywall-email", default=os.environ.get("UNPAYWALL_EMAIL", ""))
    parser.add_argument("--skip-download", action="store_true", help="Use cached PDFs/HTML only")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download + re-extract even if a submission already has a populated data/ folder",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    totals = {"submissions": 0, "skipped": 0, "pdfs": 0, "html": 0, "images": 0}
    for iterator in (
        _iter_task1_submissions(args.task1_dir),
        _iter_task2_submissions(args.task2_dir),
    ):
        for sub_dir, refs in iterator:
            stats = process_submission(
                sub_dir,
                refs,
                skip_download=args.skip_download,
                unpaywall_email=args.unpaywall_email or None,
                force=args.force,
            )
            totals["submissions"] += 1
            if stats.get("skipped"):
                totals["skipped"] += 1
                continue
            totals["pdfs"] += stats["pdfs_downloaded"]
            totals["html"] += stats["html_downloaded"]
            totals["images"] += stats["images_extracted"]
    logger.info("extract_images totals: %s", json.dumps(totals, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
