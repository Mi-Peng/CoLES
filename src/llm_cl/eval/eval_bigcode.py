import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


def run(command):
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def read_task_ids(path):
    with path.open(encoding="utf-8") as f:
        return Counter(
            json.loads(line)["task_id"]
            for line in f
            if line.strip()
        )

def resolve_bigcode_path(predictions_dir):
    predictions_dir = Path(predictions_dir).resolve()
    sample_files = sorted(
        predictions_dir.glob(
            "samples_bigcodebench_instruct_predict_*.jsonl"
        )
    )
    if len(sample_files) != 1:
        raise ValueError(f"Expected exactly one samples file in {predictions_dir}, found {len(sample_files)}")
    eval_dir = predictions_dir.parent / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    sample_path = sample_files[0]
    converted_path = eval_dir / sample_path.name
    sanitized_path = converted_path.with_name(
        f"{converted_path.stem}-sanitized-calibrated.jsonl"
    )
    result_path = eval_dir / (
        f"{sanitized_path.stem}_pass_at_k.json"
    )
    return sample_path, converted_path, sanitized_path, result_path

def rescheme_output_format(llm_sample_path, converted_path):
    """
    rescheme the output of lm-eval to the format required by BigCodeBench.
    """
    task_ids = []
    with (
        open(llm_sample_path, encoding="utf-8") as src,
        open(converted_path, "w", encoding="utf-8") as dst,
    ):
        for line in src:
            if not line.strip():
                continue

            sample = json.loads(line)
            task_id = sample["doc"]["task_id"]
            responses = sample["filtered_resps"]

            if (len(responses) != 1 or not isinstance(responses[0], str)):
                raise ValueError(f"Expected one generated string: {task_id}")

            dst.write(json.dumps({
                "task_id": task_id,
                "solution": responses[0],
            },ensure_ascii=False,) + "\n")
            task_ids.append(task_id)
    if not task_ids:
        raise ValueError("input file is null.")
    print(f"Converted {len(task_ids)} samples → {converted_path}")
    return converted_path

def sanitize_the_output(converted_path, sanitized_path):
    converted_path = Path(converted_path)
    task_id_counter_before = read_task_ids(converted_path)  
    run([
        sys.executable, "-m", "bigcodebench.sanitize",
        "--samples", str(converted_path),
        "--calibrate",
        "--parallel", "4",
    ])
    task_id_counter_after = read_task_ids(sanitized_path)
    if task_id_counter_before != task_id_counter_after:
        raise ValueError("num of sample diffs between before & after sanitize, plz check the output")
    return sanitized_path

def evaluation_local(sanitized_path):
    run([
        sys.executable, "-m", "bigcodebench.evaluate",
        "--execution", "local",
        "--split", "instruct",
        "--subset", "full",
        "--samples", str(sanitized_path),
        "--pass_k", "[1]",
        "--parallel", "1",
        "--save_pass_rate",
    ])

def main(output_dir):
    predictions_dir = Path(output_dir) / "code" / "bigcode" / "predictions"
    sample_path, converted_path, sanitized_path, result_path = resolve_bigcode_path(predictions_dir)
    if result_path.is_file():
        print(f"Evaluation results already exist at {result_path}, skipping evaluation.")
        return
    
    if sanitized_path.is_file():
        print(f"Sanitized file already exists at {sanitized_path}, skipping rescheme and sanitize steps.")
        evaluation_local(sanitized_path)
        print(f"Evaluation results saved to {result_path}")
        return
    
    if converted_path.is_file():
        print(f"Converted file already exists at {converted_path}, skipping rescheme step.")
        sanitize_the_output(converted_path, sanitized_path)
        evaluation_local(sanitized_path)
        print(f"Evaluation results saved to {result_path}")
        return
    
    rescheme_output_format(sample_path, converted_path)
    sanitize_the_output(converted_path, sanitized_path)
    evaluation_local(sanitized_path)
    print(f"Evaluation results saved to {result_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    main(args.output_dir)