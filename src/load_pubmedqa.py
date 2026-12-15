"""Day 2: load PubMedQA (pqa_labeled, 1,000 expert-labelled questions) and
write the Gold and None prompt files.

Usage:
    python src/load_pubmedqa.py            # downloads from Hugging Face
    python src/load_pubmedqa.py --limit 20 # quick check

Writes:
    data/pubmedqa_labeled.jsonl   one question per line (id, question, evidence, label, long_answer, meshes)
    data/prompts_gold.jsonl       prompt with the question's own abstract
    data/prompts_none.jsonl       prompt with no evidence
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from prompts import build_prompt

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def format_evidence(context: dict) -> str:
    """Join the abstract's sections, keeping their labels (BACKGROUND, METHODS, ...)."""
    parts = []
    labels = context.get("labels") or []
    for i, text in enumerate(context["contexts"]):
        label = labels[i] if i < len(labels) and labels[i] else None
        parts.append(f"{label}: {text}" if label else text)
    return "\n".join(parts)


def to_record(row: dict) -> dict:
    return {
        "id": str(row["pubid"]),
        "question": row["question"].strip(),
        "evidence": format_evidence(row["context"]),
        "label": row["final_decision"],  # yes / no / maybe
        "long_answer": row["long_answer"].strip(),
        "meshes": list(row["context"].get("meshes") or []),
    }


def load_rows(limit: int | None = None) -> list[dict]:
    from datasets import load_dataset  # imported here so tests need no download

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    rows = [to_record(r) for r in ds]
    return rows[:limit] if limit else rows


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_prompts(records: list[dict], condition: str) -> list[dict]:
    out = []
    for r in records:
        evidence = r["evidence"] if condition == "gold" else None
        out.append({
            "id": r["id"],
            "condition": condition,
            "label": r["label"],
            "prompt": build_prompt(r["question"], evidence),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    records = load_rows(args.limit)
    write_jsonl(DATA_DIR / "pubmedqa_labeled.jsonl", records)
    for cond in ("gold", "none"):
        write_jsonl(DATA_DIR / f"prompts_{cond}.jsonl", make_prompts(records, cond))

    counts = Counter(r["label"] for r in records)
    print(f"Loaded {len(records)} questions. Labels: {dict(counts)}")
    print(f"Wrote {DATA_DIR}/pubmedqa_labeled.jsonl, prompts_gold.jsonl, prompts_none.jsonl")


if __name__ == "__main__":
    main()
