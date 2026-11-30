import json
import subprocess
from pathlib import Path
from collections import defaultdict

# ====================================================== #
# ========= Download BFCL v4 dataset to local ========== #
# ====================================================== #
def download():
    repo_url = "https://github.com/ShishirPatil/gorilla.git"
    local_dir = Path("bfcl_v4")

    if not local_dir.exists():
        subprocess.run(
            [
                "git", "clone", "--depth", "1",
                repo_url, str(local_dir),
            ],
            check=True,
        )

    revision = subprocess.check_output(
        ["git", "-C", str(local_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    bfcl_dir = (
        local_dir
        / "berkeley-function-call-leaderboard"
        / "bfcl_eval"
        / "data"
    )

    if not (bfcl_dir / "BFCL_v4_simple_python.json").is_file():
        raise FileNotFoundError(
            f"BFCL V4 data not found in {bfcl_dir.resolve()}"
        )

    (local_dir / "revision.txt").write_text(
        revision + "\n",
        encoding="utf-8",
    )

    print(f"Data directory: {bfcl_dir.resolve()}")
    print(f"Git SHA: {revision}")
    print(f"SHA saved to: {(local_dir / 'revision.txt').resolve()}")

# ================================================ #
# ========= Load local BFCL v4 dataset  ========== #
# ================================================ #
def load_bfcl_test_pairs():
    bfcl_dir = Path(
        "bfcl_v4/berkeley-function-call-leaderboard/bfcl_eval/data"
    )
    if not bfcl_dir.is_dir():
        print("[BFCL] Data directory not found. Downloading...")
        download()
    def read_jsonl(path):
        with open(path, encoding="utf-8") as f:
            return [
                json.loads(line)
                for line in f
                if line.strip()
            ]

    question_paths = [
        path
        for path in sorted(bfcl_dir.glob("BFCL_v4_*.json"))
        if path.name != "BFCL_v4_format_sensitivity.json"
    ]
    if not question_paths:
        raise FileNotFoundError(
            f"No BFCL V4 files found in {bfcl_dir.resolve()}"
        )

    pairs = []
    for question_path in question_paths:
        category = question_path.stem.removeprefix("BFCL_v4_")
        records = read_jsonl(question_path)

        answer_path = (
            bfcl_dir / "possible_answer" / question_path.name
        )
        answer_by_id = {}

        if answer_path.is_file():
            for reference in read_jsonl(answer_path):
                sample_id = reference["id"]
                if sample_id in answer_by_id:
                    raise ValueError(
                        f"Duplicate reference ID: {sample_id}"
                    )
                answer_by_id[sample_id] = reference

        missing_count = 0

        for record in records:
            sample_id = record.get("id")
            reference = answer_by_id.get(sample_id)

            if reference is None:
                missing_count += 1

            pairs.append({
                "id": sample_id,
                "category": category,
                "data": record,
                "answer": (
                    reference.get("ground_truth")
                    if reference is not None
                    else None
                ),
            })

    print(f"[BFCL] total: {len(pairs):,} samples")
    return pairs
