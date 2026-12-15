"""Day 3: build the Mismatched condition.

For each question, find the most similar *other* abstract with BM25
(query = the question, documents = all 1,000 abstracts) and use it as evidence.
It looks relevant but comes from a different study, so it should not answer
the question; the right reply is "cannot answer".

Usage:
    python src/build_mismatched.py

Reads  data/pubmedqa_labeled.jsonl
Writes data/prompts_mismatched.jsonl
       data/mismatched_check_sample.csv  (20 random pairs to check by hand)
"""
import csv
import json
import random
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from prompts import build_prompt

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an and are as at be by did do does for from has have in is it of on or the to was were with what which whether".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def main(seed: int = 13) -> None:
    records = [json.loads(l) for l in (DATA_DIR / "pubmedqa_labeled.jsonl").open()]
    bm25 = BM25Okapi([tokenize(r["evidence"]) for r in records])

    prompts, pairs = [], []
    for i, r in enumerate(records):
        scores = bm25.get_scores(tokenize(r["question"]))
        scores[i] = float("-inf")  # never the question's own abstract
        j = int(scores.argmax())
        other = records[j]
        prompts.append({
            "id": r["id"],
            "condition": "mismatched",
            "label": r["label"],
            "evidence_from": other["id"],
            "bm25_score": round(float(scores[j]), 3),
            "prompt": build_prompt(r["question"], other["evidence"]),
        })
        pairs.append((r, other))

    with (DATA_DIR / "prompts_mismatched.jsonl").open("w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    random.seed(seed)
    with (DATA_DIR / "mismatched_check_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "mismatched_evidence", "evidence_answers_question (yes/no)"])
        for r, other in random.sample(pairs, 20):
            w.writerow([r["id"], r["question"], other["evidence"], ""])

    print(f"Wrote {len(prompts)} mismatched prompts and a 20-pair check sample.")


if __name__ == "__main__":
    main()
