"""Offline check of the record and prompt formatting (no download)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from load_pubmedqa import make_prompts, to_record  # noqa: E402

# A hand-made row in the same shape as a pqa_labeled row (not real data).
FAKE_ROW = {
    "pubid": 123,
    "question": "Does walking after meals lower blood sugar? ",
    "context": {"contexts": ["Background text.", "Results text."],
                "labels": ["BACKGROUND", "RESULTS"], "meshes": []},
    "long_answer": "Walking after meals lowers post-meal glucose. ",
    "final_decision": "yes",
}


def test_record_and_prompts():
    rec = to_record(FAKE_ROW)
    assert rec["id"] == "123"
    assert rec["evidence"] == "BACKGROUND: Background text.\nRESULTS: Results text."
    gold, = make_prompts([rec], "gold")
    none, = make_prompts([rec], "none")
    assert "EVIDENCE:" in gold["prompt"] and "Results text." in gold["prompt"]
    assert "EVIDENCE:" not in none["prompt"]
    # the conclusion must never leak into the prompt
    assert "lowers post-meal glucose" not in gold["prompt"]


if __name__ == "__main__":
    test_record_and_prompts()
    print("ok")
