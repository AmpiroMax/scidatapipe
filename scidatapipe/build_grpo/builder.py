"""Build GRPO / RL JSONL (per bundle + merged).

Only auto-assertions with a non-empty expert verdict become training samples.
Each row is a pydantic :class:`GRPOSample` dumped with ``exclude_none=True``.

Output::

    processed/normalized_task2/<sub>/grpo.jsonl
    processed/grpo.jsonl

Usage::

    python -m scidatapipe.build_grpo \\
        data/processed/normalized_task2 data/processed/grpo.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from scidatapipe.build_sft.builder import _image_for_assertion, _load_submission_index
from scidatapipe.common.datacls import (
    Chat,
    ExpertSignals,
    GRPOMetadata,
    GRPOSample,
    ImageContent,
    SystemMessage,
    TextContent,
    UserMessage,
)
from scidatapipe.common.utils.io import write_jsonl
from scidatapipe.common.utils.prompts import GRPO_SYSTEM_PROMPT, build_grpo_user_prompt

logger = logging.getLogger("scidatapipe.build_grpo")

ACCEPTED_VERDICTS = {
    "accepted",
    "rejected",
    "needs_time_fix",
    "needs_evidence_fix",
    "uncertain",
    "added",
    "confirmed",
    "modified",
}


_EXPERT_FIELDS = (
    "semantic_correctness",
    "evidence_sufficiency",
    "scope_match",
    "hypothesis_role",
    "causal_status",
    "severity",
    "leakage_risk",
    "time_confidence",
    "mm_verdict",
)


def _iter_samples(auto_path: Path, submission_dir: Path) -> list[GRPOSample]:
    doc = json.loads(auto_path.read_text())
    assertions = doc.get("assertions") or []
    index = _load_submission_index(submission_dir)
    submission_id = doc.get("submission_id") or auto_path.parent.name
    topic = doc.get("topic") or ""
    domain = doc.get("domain") or ""
    reviewer_id = doc.get("reviewer_id", "")

    samples: list[GRPOSample] = []
    for assertion in assertions:
        expert = assertion.get("expert") or {}
        verdict = (expert.get("verdict") or "").strip().lower()
        if not verdict or verdict not in ACCEPTED_VERDICTS:
            continue

        user_prompt = build_grpo_user_prompt(doc, assertion)
        image = _image_for_assertion(assertion, index)

        user_content: list[TextContent | ImageContent] = [TextContent(text=user_prompt)]
        if image:
            user_content.append(
                ImageContent(image=image, meta={"role": "evidence_figure"})
            )

        prompt_chat = Chat(
            messages=[
                SystemMessage(content=[TextContent(text=GRPO_SYSTEM_PROMPT)]),
                UserMessage(content=user_content),
            ]
        )

        evidence = assertion.get("evidence") or {}
        reference_json = json.dumps(
            {"verdict": verdict, "rationale": expert.get("rationale", "")},
            ensure_ascii=False,
        )
        reference_assertions_json = json.dumps(
            [
                {
                    "subject": assertion.get("subject", ""),
                    "predicate": assertion.get("predicate", ""),
                    "object": assertion.get("object", ""),
                }
            ],
            ensure_ascii=False,
        )
        reference_temporal_json = json.dumps(
            {
                "start_date": assertion.get("start_date"),
                "end_date": assertion.get("end_date"),
            },
            ensure_ascii=False,
        )

        samples.append(
            GRPOSample(
                id=f"assertion_review_rl:{submission_id}:{assertion['assertion_id']}",
                sample_id=f"assertion_review:{submission_id}:{assertion['assertion_id']}",
                domain=domain,
                topic=topic,
                expert_key=reviewer_id,
                source_file=str(auto_path),
                prompt_chat=prompt_chat,
                reference_json=reference_json,
                reference_assertions_json=reference_assertions_json,
                reference_temporal_json=reference_temporal_json,
                expected_verdict=verdict,
                evidence_text=(evidence.get("text") or "").strip(),
                metadata=GRPOMetadata(
                    submission_id=submission_id,
                    assertion_id=assertion["assertion_id"],
                    importance_score=assertion.get("importance_score"),
                    expert=ExpertSignals(
                        **{key: expert.get(key, "") for key in _EXPERT_FIELDS}
                    ),
                ),
            )
        )
    return samples


def _dump(samples: list[GRPOSample]) -> list[dict]:
    return [s.model_dump(exclude_none=True) for s in samples]


def build(task2_dir: Path, merged_path: Path) -> dict[str, int]:
    stats = {"assertion_review_rl": 0, "bundles": 0}
    merged: list[dict] = []

    if task2_dir.exists():
        for sub_dir in sorted(task2_dir.iterdir()):
            auto_path = sub_dir / "auto.json"
            if not auto_path.exists():
                continue
            samples = _iter_samples(auto_path, sub_dir)
            dumped = _dump(samples)
            write_jsonl(sub_dir / "grpo.jsonl", dumped)
            merged.extend(dumped)
            stats["assertion_review_rl"] += len(samples)
            stats["bundles"] += 1

    write_jsonl(merged_path, merged)
    logger.info("wrote %s: %s", merged_path, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build GRPO JSONL")
    parser.add_argument("task2_dir", type=Path)
    parser.add_argument("merged_path", type=Path)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    build(args.task2_dir, args.merged_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
