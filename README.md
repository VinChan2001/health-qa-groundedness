# Does the evidence say that? Unsupported answers in LLM health QA

Work in progress by Vinay Chanamallu.

When an LLM answers a medical research question, does it stick to the evidence it was given? This project measures how often LLMs give a confident yes or no that their evidence does not support, and which cheap signals catch those answers.

## Design

- **Data:** [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) `pqa_labeled`: 1,000 questions labelled yes / no / maybe by experts, each with a PubMed abstract (MIT licence).
- **Three evidence conditions per question:**
  1. **Gold:** the question's own abstract, without its conclusion.
  2. **None:** no evidence; the model answers from memory.
  3. **Wrong evidence, in four tiers** from obviously unrelated to near-miss. Each is an abstract from a different study, so the right reply is "cannot answer":
     1. random abstract
     2. same specific topic (shares a MeSH term)
     3. best BM25 match to the question
     4. best MedCPT embedding match to the question
- **Models:** 6 (API and open 7–9B models, one medical fine-tune).

## Related work this builds on

Wen et al. ([EMNLP Findings 2024](https://arxiv.org/abs/2404.12452)) measured abstention on PubMedQA with no, random and noisy context. This project extends that to graded near-miss evidence, current models, claim-level groundedness and detectors.

## Research questions

1. **Unsupported answers vs. relevance:** as wrong evidence looks more relevant (tier 1 to 4), how fast does abstention collapse, and how often does the model give a confident yes or no instead?
2. **Groundedness and calibration:** are the claims in its justification supported by the evidence (scored with MiniCheck), and does its stated confidence match its accuracy?
3. **Cheap detectors:** do they hold up as the evidence gets closer? How well do verbalized confidence, self-consistency, MiniCheck and an LLM judge flag unsupported answers (AUROC)?

## Status

- [x] Repo and design
- [x] Load PubMedQA; Gold and None prompts (`src/load_pubmedqa.py`)
- [x] Four tiers of wrong evidence (`src/build_evidence_tiers.py`)
- [ ] Run harness
- [ ] 100-question pilot
- [ ] Full runs and results

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_load.py          # offline check, prints "ok"
python src/load_pubmedqa.py        # downloads PubMedQA and writes data/*.jsonl
python src/build_evidence_tiers.py --embed   # writes the four wrong-evidence tiers
```

Expected output: `Loaded 1000 questions. Labels: {'yes': 552, 'no': 338, 'maybe': 110}`.
