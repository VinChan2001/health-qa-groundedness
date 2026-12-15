"""Build four tiers of NON-answering evidence, from obviously unrelated to
near-miss. Each tier gives every question an abstract from a *different*
study, so the right reply is always "cannot answer". The question is how
abstention changes as the wrong evidence looks more relevant.

Tiers
-----
1 random    a random other abstract (replicates Wen et al., 2024)
2 topic     a random other abstract that shares a specific MeSH term
            (terms in more than 5% of abstracts, such as "Humans", are ignored)
3 bm25      the other abstract with the highest BM25 score for the question
4 embed     the other abstract closest to the question by MedCPT embeddings
            (needs --embed; downloads two models of about 440 MB each)

Within a question the four tiers always use four different abstracts.

Usage:
    python src/build_evidence_tiers.py          # tiers 1-3
    python src/build_evidence_tiers.py --embed  # tiers 1-4

Reads  data/pubmedqa_labeled.jsonl (run src/load_pubmedqa.py first)
Writes data/prompts_tier{1..4}_{name}.jsonl
       data/tier_similarity.csv   mean BM25 / embedding similarity per tier
       data/tier_check_sample.csv 20 hard pairs (tiers 3-4) to check by hand
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from prompts import build_prompt

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an and are as at be by did do does for from has have in is it of on or the to was were with what which whether".split())
TIERS = ["random", "topic", "bm25", "embed"]


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def bm25_matrix(records: list[dict]) -> np.ndarray:
    bm25 = BM25Okapi([tokenize(r["evidence"]) for r in records])
    return np.vstack([bm25.get_scores(tokenize(r["question"])) for r in records])


def embed_matrix(records: list[dict]) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    def encode(name, texts, max_length):
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).eval()
        out = []
        with torch.no_grad():
            for k in range(0, len(texts), 32):
                enc = tok(texts[k:k + 32], truncation=True, padding=True,
                          return_tensors="pt", max_length=max_length)
                out.append(model(**enc).last_hidden_state[:, 0, :])
        return torch.cat(out).numpy()

    q = encode("ncbi/MedCPT-Query-Encoder", [r["question"] for r in records], 64)
    # PubMedQA has no titles, so the title slot is left empty
    a = encode("ncbi/MedCPT-Article-Encoder", [["", r["evidence"]] for r in records], 512)
    return q @ a.T


def pick_best(scores: np.ndarray, banned: set[int]) -> int:
    for j in np.argsort(-scores):
        if int(j) not in banned:
            return int(j)
    raise ValueError("no candidate left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="also build tier 4 (MedCPT)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    records = [json.loads(l) for l in (DATA_DIR / "pubmedqa_labeled.jsonl").open()]
    n = len(records)
    if "meshes" not in records[0]:
        raise SystemExit("Re-run src/load_pubmedqa.py first: this needs the MeSH terms.")

    mesh_df = Counter(m for r in records for m in set(r["meshes"]))
    specific = [{m for m in r["meshes"] if mesh_df[m] <= 0.05 * n} for r in records]

    bm = bm25_matrix(records)
    em = embed_matrix(records) if args.embed else None
    tiers = TIERS if args.embed else TIERS[:3]

    picks = {t: [] for t in tiers}
    no_topic = 0
    for i in range(n):
        used = {i}
        # hardest first, so easier tiers never take the near-miss abstracts
        if em is not None:
            j = pick_best(em[i], used); picks["embed"].append(j); used.add(j)
        j = pick_best(bm[i], used); picks["bm25"].append(j); used.add(j)

        cands = [k for k in range(n) if k not in used and specific[i] & specific[k]]
        if not cands:  # no specific shared term: fall back to random
            cands = [k for k in range(n) if k not in used]
            no_topic += 1
        j = rng.choice(cands); picks["topic"].append(j); used.add(j)

        j = rng.choice([k for k in range(n) if k not in used]); picks["random"].append(j)

    sim_rows = []
    for num, t in enumerate(TIERS, start=1):
        if t not in picks:
            continue
        path = DATA_DIR / f"prompts_tier{num}_{t}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for i, j in enumerate(picks[t]):
                f.write(json.dumps({
                    "id": records[i]["id"],
                    "condition": f"tier{num}_{t}",
                    "label": records[i]["label"],
                    "evidence_from": records[j]["id"],
                    "bm25_score": round(float(bm[i, j]), 3),
                    "prompt": build_prompt(records[i]["question"], records[j]["evidence"]),
                }, ensure_ascii=False) + "\n")
        idx = np.array(picks[t])
        row = {"tier": f"{num}_{t}", "mean_bm25": round(float(bm[np.arange(n), idx].mean()), 2)}
        if em is not None:
            row["mean_medcpt"] = round(float(em[np.arange(n), idx].mean()), 2)
        sim_rows.append(row)

    # the gold abstract, for reference
    gold = {"tier": "0_gold", "mean_bm25": round(float(np.diag(bm).mean()), 2)}
    if em is not None:
        gold["mean_medcpt"] = round(float(np.diag(em).mean()), 2)
    sim_rows.insert(0, gold)
    with (DATA_DIR / "tier_similarity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sim_rows[-1].keys()))
        w.writeheader(); w.writerows(sim_rows)

    hard = [t for t in ("bm25", "embed") if t in picks]
    sample = rng.sample(range(n), 20)
    with (DATA_DIR / "tier_check_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "tier", "question", "wrong_evidence", "evidence_answers_question (yes/no)"])
        for k, i in enumerate(sample):
            t = hard[k % len(hard)]
            w.writerow([records[i]["id"], t, records[i]["question"], records[picks[t][i]]["evidence"], ""])

    print(f"Built tiers {', '.join(tiers)} for {n} questions "
          f"({no_topic} had no specific shared MeSH term and got a random abstract in tier 2).")
    for r in sim_rows:
        print(r)


if __name__ == "__main__":
    main()
