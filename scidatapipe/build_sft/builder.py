"""Build SFT JSONL corpora (per submission + merged).

Samples are first assembled as :class:`scidatapipe.common.datacls.SFTSample`
pydantic objects and then serialised via ``model_dump(exclude_none=True)``.

Two task families populate SFT today:

* ``trajectory_reasoning`` — one sample per Task 1 step,
* ``assertion_reconstruction`` — one sample per Task 2 gold assertion.

Each sample's ``chat`` field is a :class:`Chat` with system / user / assistant
messages; images attached to a sample live inside the user message as
``ImageContent`` blocks (no separate top-level ``image`` field).

Output::

    processed/normalized_task1/<sub>/sft.jsonl
    processed/normalized_task2/<sub>/sft.jsonl
    processed/sft.jsonl

Usage::

    python -m scidatapipe.build_sft \\
        data/processed/normalized_task1 data/processed/normalized_task2 \\
        data/processed/sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

from scidatapipe.common.datacls import (
    AssistantMessage,
    Chat,
    ImageContent,
    SFTMetadata,
    SFTSample,
    SystemMessage,
    TextContent,
    UserMessage,
)
from scidatapipe.common.utils.io import write_jsonl
from scidatapipe.common.utils.paper_ids import paper_slug, resolve
from scidatapipe.common.utils.paths import submission_images_dir
from scidatapipe.common.utils.prompts import (
    SFT_SYSTEM_PROMPT,
    build_gold_assertion_sft_prompt,
    build_sft_user_prompt,
)

logger = logging.getLogger("scidatapipe.build_sft")


def _load_submission_index(submission_dir: Path) -> dict[str, Any]:
    path = submission_images_dir(submission_dir) / "index.json"
    if not path.exists():
        return {"records": [], "lookup": {}}
    return json.loads(path.read_text())


def _image_for_step(
    step: dict[str, Any], index: dict[str, Any]
) -> tuple[str | None, list[str]]:
    """Return ``(primary, extras)`` image paths for a trajectory step."""
    lookup = index.get("lookup") or {}
    records = index.get("records") or []
    primary: str | None = None
    extras: list[str] = []
    for src in step.get("sources", []) or []:
        ref_id = src.get("paper_ref_id") or ""
        if not ref_id:
            continue
        slug = paper_slug(resolve(ref_id))
        number = src.get("figure_number")
        kind = src.get("figure_kind") or (
            "figure"
            if src.get("type") == "image"
            else ("table" if src.get("type") == "table" else "")
        )
        if number and kind in {"figure", "table"}:
            record = lookup.get(f"{slug}|{kind}|{number}")
            if record:
                if primary is None:
                    primary = record["path"]
                else:
                    extras.append(record["path"])
                continue
        if primary is None:
            for rec in records:
                if rec.get("paper_slug") == slug and rec.get("kind") == "embedded":
                    primary = rec["path"]
                    break
    return primary, extras


def _image_for_assertion(
    assertion: dict[str, Any], index: dict[str, Any]
) -> str | None:
    """Return one image path for an assertion (or None)."""
    evidence = assertion.get("evidence") or {}
    lookup = index.get("lookup") or {}
    records = index.get("records") or []
    figure_text = (evidence.get("figure_or_table") or "").strip()
    m = re.search(r"(figure|fig\.?|table|tab\.?)\s*(\d+)", figure_text, re.IGNORECASE)
    number = int(m.group(2)) if m else None
    kind = (
        "table"
        if (m and m.group(1).lower().startswith("tab"))
        else ("figure" if m else None)
    )

    paper_ids = list(assertion.get("paper_ids") or [])
    paper_id = evidence.get("paper_id") or ""
    if paper_id and paper_id not in paper_ids:
        paper_ids.insert(0, paper_id)

    for paper in paper_ids:
        if not isinstance(paper, str) or not paper:
            continue
        slug = paper_slug(resolve(paper))
        if number and kind:
            record = lookup.get(f"{slug}|{kind}|{number}")
            if record:
                return record["path"]
        for rec in records:
            if rec.get("paper_slug") == slug and rec.get("kind") == "embedded":
                return rec["path"]
    return None


def _expert_key(expert: dict[str, Any] | None) -> str:
    expert = expert or {}
    return (expert.get("latin_slug") or expert.get("full_name") or "").strip()


def _user_message(
    prompt_text: str, image_path: str | None, extras: Iterable[str] = ()
) -> UserMessage:
    content: list[TextContent | ImageContent] = [TextContent(text=prompt_text)]
    if image_path:
        content.append(
            ImageContent(image=image_path, meta={"role": "primary_figure"})
        )
    for extra in extras:
        content.append(ImageContent(image=extra, meta={"role": "extra_figure"}))
    return UserMessage(content=content)


def _trajectory_samples(yaml_path: Path, submission_dir: Path) -> list[SFTSample]:
    doc = yaml.safe_load(yaml_path.read_text()) or {}
    if not isinstance(doc, dict):
        return []
    index = _load_submission_index(submission_dir)
    expert_key = _expert_key(doc.get("expert"))
    submission_id = doc.get("submission_id") or yaml_path.stem
    topic = doc.get("topic") or ""
    domain = doc.get("domain") or ""
    steps = doc.get("steps") or []

    samples: list[SFTSample] = []
    for idx, step in enumerate(steps):
        previous = steps[:idx]
        user_prompt = build_sft_user_prompt(doc, step, previous)
        primary, extras = _image_for_step(step, index)

        assistant_text = json.dumps(
            {
                "inference": step.get("inference", ""),
                "next_question": step.get("next_question", ""),
            },
            ensure_ascii=False,
        )

        chat = Chat(
            messages=[
                SystemMessage(content=[TextContent(text=SFT_SYSTEM_PROMPT)]),
                _user_message(user_prompt, primary, extras),
                AssistantMessage(
                    content=[TextContent(text=assistant_text, trainable=True)]
                ),
            ]
        )

        samples.append(
            SFTSample(
                id=f"trajectory:{submission_id}:{step['step_id']}",
                task_family="trajectory_reasoning",
                domain=domain,
                topic=topic,
                expert_key=expert_key,
                source_file=str(yaml_path),
                chat=chat,
                metadata=SFTMetadata(
                    submission_id=submission_id,
                    step_id=step["step_id"],
                    assertion_id=f"{submission_id}:step{step['step_id']}",
                    cutoff_year=doc.get("cutoff_year"),
                    importance=step.get("importance"),
                    start_date=step.get("start_date"),
                    end_date=step.get("end_date"),
                    time_source=step.get("time_source"),
                ),
            )
        )
    return samples


def _gold_assertion_samples(
    bundle_path: Path, submission_dir: Path
) -> list[SFTSample]:
    doc = json.loads(bundle_path.read_text())
    assertions = doc.get("assertions") or []
    index = _load_submission_index(submission_dir)
    submission_id = doc.get("submission_id") or bundle_path.parent.name
    topic = doc.get("topic") or ""
    domain = doc.get("domain") or ""

    samples: list[SFTSample] = []
    for assertion in assertions:
        user_prompt = build_gold_assertion_sft_prompt(doc, assertion)
        image = _image_for_assertion(assertion, index)
        assistant_text = json.dumps(
            {
                "subject": assertion.get("subject", ""),
                "predicate": assertion.get("predicate", ""),
                "object": assertion.get("object", ""),
                "start_date": assertion.get("start_date"),
                "end_date": assertion.get("end_date"),
            },
            ensure_ascii=False,
        )

        chat = Chat(
            messages=[
                SystemMessage(content=[TextContent(text=SFT_SYSTEM_PROMPT)]),
                _user_message(user_prompt, image),
                AssistantMessage(
                    content=[TextContent(text=assistant_text, trainable=True)]
                ),
            ]
        )

        samples.append(
            SFTSample(
                id=f"assertion_reconstruction:{submission_id}:{assertion['assertion_id']}",
                task_family="assertion_reconstruction",
                domain=domain,
                topic=topic,
                expert_key=doc.get("reviewer_id", ""),
                source_file=str(bundle_path),
                chat=chat,
                metadata=SFTMetadata(
                    submission_id=submission_id,
                    assertion_id=assertion["assertion_id"],
                    graph_kind=assertion.get("graph_kind"),
                    importance_score=assertion.get("importance_score"),
                    start_date=assertion.get("start_date"),
                    end_date=assertion.get("end_date"),
                ),
            )
        )
    return samples


def _dump_samples(samples: list[SFTSample]) -> list[dict]:
    return [s.model_dump(exclude_none=True) for s in samples]


def build(
    task1_dir: Path,
    task2_dir: Path,
    merged_path: Path,
) -> dict[str, int]:
    stats = {
        "trajectory_reasoning": 0,
        "assertion_reconstruction": 0,
        "submissions": 0,
    }
    merged: list[dict] = []

    if task1_dir.exists():
        for sub_dir in sorted(task1_dir.iterdir()):
            if not sub_dir.is_dir():
                continue
            yaml_candidates = [p for p in sub_dir.glob("*.yaml") if p.stem == sub_dir.name]
            if not yaml_candidates:
                yaml_candidates = list(sub_dir.glob("*.yaml"))
            if not yaml_candidates:
                continue
            samples = _trajectory_samples(yaml_candidates[0], sub_dir)
            dumped = _dump_samples(samples)
            write_jsonl(sub_dir / "sft.jsonl", dumped)
            merged.extend(dumped)
            stats["trajectory_reasoning"] += len(samples)
            stats["submissions"] += 1

    if task2_dir.exists():
        for sub_dir in sorted(task2_dir.iterdir()):
            gold_path = sub_dir / "gold.json"
            if not gold_path.exists():
                continue
            samples = _gold_assertion_samples(gold_path, sub_dir)
            dumped = _dump_samples(samples)
            write_jsonl(sub_dir / "sft.jsonl", dumped)
            merged.extend(dumped)
            stats["assertion_reconstruction"] += len(samples)

    write_jsonl(merged_path, merged)
    logger.info("wrote %s: %s", merged_path, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build SFT JSONL")
    parser.add_argument("task1_dir", type=Path)
    parser.add_argument("task2_dir", type=Path)
    parser.add_argument("merged_path", type=Path)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    build(args.task1_dir, args.task2_dir, args.merged_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
