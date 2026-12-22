"""Build the `sub10k` subset from each CoLES task. The push step targets the original task repos.

Each subset is a row-level stratified random sample of the published train split (100k rows; planning 20k),
so it is a strict subset of it and keeps
  1. the share of every upstream dataset (`source`), and
  2. the share of every sub-type inside a task: safety should_answer/should_refuse x vanilla/adversarial,
     function-call call_state (incl. the 20% negatives and the synthetic ones), MetaMathQA augmentation type,
     OpenMathInstruct-2 problem_source, KodCode style, OpenCodeInstruct domain x generation_algorithm,
     translation direction, blocksworld n_blocks x plan_length.
Sub-types that the published rows do not carry are read from the upstream dataset through `raw_index`
("<collection>|...|<row>"), loaded with the exact kwargs + revision recorded in the parent's metadata.json;
the script checks that the text of every looked-up row matches before using it.

Two steps, so that what gets pushed is exactly what was inspected:
    python -m llm_cl.workstation.build_task.build_sub10k build   # sample, save to --out_dir, print distributions
    python -m llm_cl.workstation.build_task.build_sub10k push    # push the saved subsets as config `sub10k`
"""
import argparse
import json
import os

from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, hf_hub_download

from llm_cl.workstation.build_task.utils import (
    stratified_subsample,
    format_strata_report,
    upstream_values,
    raw_index_collection,
)

NUM_SAMPLES = 10_000
SEED = 42
CONFIG_NAME = "sub10k"
DEFAULT_OUT_DIR = "/scratch/pawsey1015/pmi/llm_cl/output/datasets_sub10k"

# task -> (repo, parent config (None = default), stratum key columns)
TASKS = {
    "safety": ("hfpengmi0041/cl-safety", None, ["source", "category", "subtype"]),
    "function_call": ("hfpengmi0041/cl-function_call", None, ["source", "call_state"]),
    "math": ("hfpengmi0041/cl-math", None, ["source", "subtype"]),
    "translation": ("hfpengmi0041/cl-translation", None, ["source", "direction"]),
    "code": ("hfpengmi0041/cl-code", None, ["source", "subtype"]),
    "planning": ("hfpengmi0041/cl-planning", "train", ["n_blocks", "plan_length"]),
}

def keep_fully_passing(upstream):
    """OpenCodeInstructDataset filters to average_test_score == 1 *before* mapping, so its raw_index counts
    rows of the filtered dataset; redo that filter so the row numbers line up."""
    return upstream.filter(
        lambda score: float(score) == 1.0,
        input_columns="average_test_score",
        num_proc=8,
        desc="average_test_score == 1",
    )


# Collections whose builder filtered the upstream before assigning raw_index: the same filter, re-applied.
UPSTREAM_PREFILTERS = {
    "OpenCodeInstruct": keep_fully_passing,
}

# task -> collection -> (upstream repo, upstream sub-type column(s), (published text column, upstream text columns))
UPSTREAM_SUBTYPES = {
    "safety": {
        "wildjailbreak": ("allenai/wildjailbreak", ["data_type"], ("query", ["vanilla", "adversarial"])),
        "wildguardmix": ("allenai/wildguardmix", ["adversarial"], ("query", ["prompt"])),
    },
    "math": {
        "MetaMathQA": ("meta-math/MetaMathQA", ["type"], ("problem", ["query"])),
        "OpenMathInstruct2": ("nvidia/OpenMathInstruct-2", ["problem_source"], ("problem", ["problem"])),
    },
    "code": {
        "KodCodeV1": ("KodCode/KodCode-V1", ["style"], ("query", ["question"])),
        "OpenCodeInstruct": ("nvidia/OpenCodeInstruct", ["domain", "generation_algorithm"], ("query", ["input"])),
    },
}


COLES = "hfpengmi0041/CoLES"
# Original metadata records the upstream revisions used to assign raw_index.
SOURCE_REVISIONS = {
    "safety": "4b410f7c7ea9078ad1a7a187f45c8560af2287b3",
    "math": "4649b0aa0896e03d706efbf381a2e460874c3d76",
    "function_call": "4b7ea290accca368ef820462ffcf8ab369e6d3b5",
    "translation": "0cfe83fe0f92140d81f04c407ee976573942c684",
    "planning": "ce64faefb9b4a6b984ad84c204c8e98006c61fee",
    "code": "741e1815ee76d7544a96e7a0f1c195d05c6fc718",
}


def load_parent(task):
    revision = HfApi().dataset_info(COLES).sha
    repo_id, config, _ = TASKS[task]
    meta_file = f"{config}/metadata.json" if config else "metadata.json"
    metadata = json.load(open(hf_hub_download(repo_id, meta_file, repo_type="dataset", revision=SOURCE_REVISIONS[task])))
    ds = load_dataset(COLES, task, split="train", revision=revision)
    return ds, revision, metadata


def load_upstream(parent_metadata, repo):
    """The upstream dataset exactly as at build time (kwargs incl. revision from the parent's metadata)."""
    entries = [d for d in parent_metadata["datasets"] if d["repo"] == repo]
    if len(entries) != 1:
        raise ValueError(f"expected one metadata entry for {repo}, found {len(entries)}")
    kwargs = dict(entries[0]["hf_datasets_kwargs"])
    if isinstance(kwargs.get("features"), dict):
        raise ValueError(f"{repo}: build-time kwargs carry custom features; rebuild them before loading")
    return load_dataset(repo, **kwargs), kwargs


def add_subtype_column(task, ds, parent_metadata):
    """Add `subtype` (str) to ds: upstream sub-type for collections in UPSTREAM_SUBTYPES[task], else "-"."""
    specs = UPSTREAM_SUBTYPES.get(task, {})
    subtype = ["-"] * len(ds)
    upstream_info = {}
    for collection, (repo, columns, (text_col, upstream_text_cols)) in specs.items():
        upstream, kwargs = load_upstream(parent_metadata, repo)
        prefilter = UPSTREAM_PREFILTERS.get(collection)
        if prefilter is not None:
            upstream = prefilter(upstream)
        upstream_info[collection] = {
            "repo": repo,
            "hf_datasets_kwargs": kwargs,
            "columns": columns,
            "prefilter": prefilter.__name__ if prefilter else None,
        }
        rows = [i for i, r in enumerate(ds["raw_index"]) if raw_index_collection(r) == collection]
        part = ds.select(rows)
        lookup = {collection: upstream}

        # alignment check: the published text must equal one of the upstream text columns of that row
        published = part[text_col]
        candidates = [upstream_values(part, lookup, c, default="") for c in upstream_text_cols]
        matched = sum(
            any((p or "").strip() == (cand[i] or "").strip() for cand in candidates)
            for i, p in enumerate(published)
        )
        ratio = matched / len(rows)
        print(f"[{task}/{collection}] raw_index alignment: {matched:,}/{len(rows):,} rows match ({ratio:.2%})")
        if ratio < 0.999:
            raise ValueError(f"[{task}/{collection}] raw_index does not align with {repo} ({ratio:.2%} match)")

        values = [upstream_values(part, lookup, c) for c in columns]
        for i, vals in zip(rows, zip(*values)):
            subtype[i] = "/".join(str(v) for v in vals)
    return ds.add_column("subtype", subtype), upstream_info


def add_direction_column(ds):
    return ds.add_column(
        "direction",
        [f"{s}->{t}" for s, t in zip(ds["source_language"], ds["target_language"])],
    )


def build(task, out_dir, num_samples, seed):
    repo_id, _, keys = TASKS[task]
    ds, revision, parent_metadata = load_parent(task)
    keyed, upstream_info = ds, {}
    if "subtype" in keys:
        keyed, upstream_info = add_subtype_column(task, ds, parent_metadata)
    if "direction" in keys:
        keyed = add_direction_column(keyed)

    sub_keyed, report = stratified_subsample(keyed, keys, num_samples, seed)
    # publish only the parent's columns: the helper columns were for stratifying
    sub = sub_keyed.remove_columns([c for c in sub_keyed.column_names if c not in ds.column_names])

    title = f"===== {task}: {COLES} ({task}@{revision[:10]}) {len(ds):,} -> {len(sub):,}, keys={keys}"
    text = format_strata_report(report, title)
    print(text)

    save_dir = os.path.join(out_dir, task)
    sub.save_to_disk(save_dir)
    metadata = {
        "name": f"{repo_id.rsplit('/', 1)[-1]}-{CONFIG_NAME}",
        "repo_id": repo_id,
        "config_name": CONFIG_NAME,
        "split": "train",
        "num_samples": len(sub),
        "seed": seed,
        "sampling": "row-level stratified random sample, proportional allocation (largest remainder), "
                    "min 1 row per non-empty stratum; strata = stratum_keys below",
        "stratum_keys": keys,
        "parent": {
            "repo_id": COLES,
            "config_name": task,
            "split": "train",
            "revision": revision,
            "num_samples": len(ds),
        },
        "upstream_subtypes": upstream_info,
        "features": sub.features.to_dict(),
        "strata": [{**r, "stratum": list(r["stratum"]) if isinstance(r["stratum"], tuple) else r["stratum"]}
                   for r in report],
    }
    with open(os.path.join(out_dir, f"{task}.metadata.json"), "w") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(out_dir, f"{task}.strata.txt"), "w") as f:
        f.write(text + "\n")


def push(task, out_dir):
    repo_id, _, _ = TASKS[task]
    sub = load_from_disk(os.path.join(out_dir, task))
    metadata_path = os.path.join(out_dir, f"{task}.metadata.json")
    metadata = json.load(open(metadata_path))
    if len(sub) != metadata["num_samples"]:
        raise ValueError(f"{task}: saved subset has {len(sub)} rows, metadata says {metadata['num_samples']}")
    sub.push_to_hub(repo_id=repo_id, config_name=CONFIG_NAME, split="train")
    HfApi().upload_file(
        path_or_fileobj=metadata_path,
        path_in_repo=f"{CONFIG_NAME}/metadata.json",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Add {CONFIG_NAME} provenance and stratification metadata",
    )
    print(f"[{task}] pushed {len(sub):,} rows to https://huggingface.co/datasets/{repo_id} (config {CONFIG_NAME})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["build", "push"])
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--num_samples", type=int, default=NUM_SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for task in args.tasks:
        if args.step == "build":
            build(task, args.out_dir, args.num_samples, args.seed)
        else:
            push(task, args.out_dir)
