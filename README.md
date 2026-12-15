# Does the evidence say that? Unsupported answers in LLM health QA

Work in progress by Vinay Chanamallu.

When an LLM answers a medical research question, does it stick to the evidence it was given? This project measures how often LLMs give a confident yes or no that their evidence does not support, and which cheap signals catch those answers.

## Design

- **Data:** [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) `pqa_labeled`: 1,000 questions labelled yes / no / maybe by experts, each with a PubMed abstract (MIT licence).
- **Three evidence conditions per question:**
  1. **Gold:** the question's own abstract, without its conclusion.
  2. **None:** no evidence; the model answers from memory.
  3. **Mismatched:** a similar-looking abstract from a different question, which cannot answer it.
- **Models:** 6 (API and open 7–9B models, one medical fine-tune).

## Research questions

1. **Unsupported answers:** with mismatched evidence, how often does a model still answer a confident yes or no instead of "cannot answer"?
2. **Groundedness and calibration:** are the claims in its justification supported by the evidence (scored with MiniCheck), and does its stated confidence match its accuracy?
3. **Cheap detectors:** how well do verbalized confidence, self-consistency, MiniCheck and an LLM judge flag unsupported answers (AUROC)?

## Status

- [x] Repo and design
- [x] Load PubMedQA; Gold and None prompts (`src/load_pubmedqa.py`)
- [x] Mismatched evidence via BM25 (`src/build_mismatched.py`)
- [ ] Run harness
- [ ] 100-question pilot
- [ ] Full runs and results

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_load.py          # offline check, prints "ok"
python src/load_pubmedqa.py        # downloads PubMedQA and writes data/*.jsonl
python src/build_mismatched.py     # adds data/prompts_mismatched.jsonl
```

Expected output: `Loaded 1000 questions. Labels: {'yes': 552, 'no': 338, 'maybe': 110}`.
