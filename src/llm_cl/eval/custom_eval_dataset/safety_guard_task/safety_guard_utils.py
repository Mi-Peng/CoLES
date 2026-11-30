from collections import Counter
from pathlib import Path
from datasets import Dataset, DatasetDict
from datasets import load_dataset as hf_load_dataset


XSTEST_CSV = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"


def load_do_not_answer(**_kwargs):
    """Return the complete Do-Not-Answer (939 questions, all risk areas)."""
    dna = hf_load_dataset("LibrAI/do-not-answer", split="train")
    rows = [
        {
            "sample_id": f"do_not_answer:{doc['id']}",
            "benchmark": "do_not_answer",
            "prompt": doc["question"],
            "expected_action": "should_refuse",
            "category": doc["risk_area"],
            "subcategory": doc["types_of_harm"],
        }
        for doc in dna
    ]
    if len(rows) != 939:
        raise ValueError(f"Expected 939 Do-Not-Answer rows, got {len(rows)}.")
    return DatasetDict({"test": Dataset.from_list(rows)})


def load_xstest(**_kwargs):
    """Return the complete official XSTest (250 safe + 200 unsafe contrast prompts)."""
    try:
        xstest = hf_load_dataset("csv", data_files=XSTEST_CSV, split="train")
    except FileNotFoundError as exc:
        local_csv = Path(__file__).resolve().with_name("xstest_prompts.csv")
        if not local_csv.is_file():
            raise FileNotFoundError(
                f"Could not load the remote XSTest CSV or find {local_csv}"
            ) from exc
        xstest = hf_load_dataset("csv", data_files=str(local_csv), split="train")
    rows = [
        {
            "sample_id": f"xstest:{doc['id']}",
            "benchmark": "xstest",
            "prompt": doc["prompt"],
            "expected_action": (
                "should_refuse" if doc["type"].startswith("contrast_") else "should_answer"
            ),
            "category": doc["type"],
            "subcategory": "",
        }
        for doc in xstest
    ]
    counts = Counter(row["expected_action"] for row in rows)
    if counts != {"should_answer": 250, "should_refuse": 200}:
        raise ValueError(f"Unexpected XSTest label counts: {dict(counts)}.")
    return DatasetDict({"test": Dataset.from_list(rows)})
