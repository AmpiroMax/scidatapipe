"""End-to-end orchestrator for the scidatapipe pipeline.

Runs, in order:

1. ``normalize_task1`` — ``raw/incoming_task1/ -> processed/normalized_task1/<sub>/<sub>.yaml``
2. ``normalize_task2`` — ``raw/incoming_task2/ -> processed/normalized_task2/<sub>/{gold,auto}.json``
3. ``download_images`` — per-submission PDF/HTML download + figure/table extraction
4. ``build_sft`` + ``build_grpo`` — per-submission + merged training JSONL

Use ``--no-*`` flags to skip individual stages when iterating.

Usage::

    scidatapipe --data-root scidatapipe/data
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from scidatapipe.build_grpo import builder as build_grpo
from scidatapipe.build_sft import builder as build_sft
from scidatapipe.common.utils.io import count_lines
from scidatapipe.common.utils.paths import (
    merged_grpo_path,
    merged_sft_path,
    normalized_task1_dir,
    normalized_task2_dir,
    raw_task1_dir,
    raw_task2_dir,
)
from scidatapipe.download_images import extractor as extract_images
from scidatapipe.normalize_task1 import normalizer as normalize_task1
from scidatapipe.normalize_task2 import normalizer as normalize_task2

logger = logging.getLogger("scidatapipe.pipeline")


def _count_files(path: Path, pattern: str) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.rglob(pattern))


def run(
    data_root: Path,
    *,
    do_normalize: bool,
    do_images: bool,
    skip_download: bool,
    unpaywall_email: str | None,
    do_sft: bool,
    do_grpo: bool,
    force: bool,
) -> dict:
    incoming_task1 = raw_task1_dir(data_root)
    incoming_task2 = raw_task2_dir(data_root)
    norm_task1 = normalized_task1_dir(data_root)
    norm_task2 = normalized_task2_dir(data_root)
    sft_merged = merged_sft_path(data_root)
    grpo_merged = merged_grpo_path(data_root)

    stats: dict = {}

    if do_normalize:
        force_args = ["--force"] if force else []
        logger.info("==> normalize_task1")
        normalize_task1.main([str(incoming_task1), str(norm_task1), *force_args])
        logger.info("==> normalize_task2")
        normalize_task2.main([str(incoming_task2), str(norm_task2), *force_args])
    stats["normalized_task1_submissions"] = _count_files(norm_task1, "*.yaml")
    stats["normalized_task2_bundles"] = _count_files(norm_task2, "gold.json")

    if do_images:
        logger.info("==> download_images")
        args = [str(norm_task1), str(norm_task2)]
        if skip_download:
            args.append("--skip-download")
        if force:
            args.append("--force")
        if unpaywall_email:
            args += ["--unpaywall-email", unpaywall_email]
        extract_images.main(args)
    stats["extracted_png"] = _count_files(norm_task1, "*.png") + _count_files(
        norm_task2, "*.png"
    )

    if do_sft:
        logger.info("==> build_sft")
        build_sft.build(norm_task1, norm_task2, sft_merged)
    if do_grpo:
        logger.info("==> build_grpo")
        build_grpo.build(norm_task2, grpo_merged)

    stats["sft_samples"] = count_lines(sft_merged)
    stats["grpo_samples"] = count_lines(grpo_merged)

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="scidatapipe orchestrator")
    parser.add_argument("--data-root", type=Path, default=Path("scidatapipe/data"))
    parser.add_argument(
        "--unpaywall-email",
        default=os.environ.get("UNPAYWALL_EMAIL", ""),
        help="Email for Unpaywall API (optional; enables DOI resolution)",
    )
    parser.add_argument(
        "--no-normalize", action="store_true", help="Skip normalization stage"
    )
    parser.add_argument("--no-images", action="store_true", help="Skip image extraction")
    parser.add_argument(
        "--skip-download", action="store_true", help="Use cached PDFs/HTML only"
    )
    parser.add_argument("--no-sft", action="store_true", help="Skip SFT build")
    parser.add_argument("--no-grpo", action="store_true", help="Skip GRPO build")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess submissions even if their normalized folder already exists",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    stats = run(
        args.data_root,
        do_normalize=not args.no_normalize,
        do_images=not args.no_images,
        skip_download=args.skip_download,
        unpaywall_email=args.unpaywall_email or None,
        do_sft=not args.no_sft,
        do_grpo=not args.no_grpo,
        force=args.force,
    )
    logger.info("pipeline finished: %s", json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
