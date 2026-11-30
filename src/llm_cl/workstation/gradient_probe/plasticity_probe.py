"""Plasticity probe: how much does one training step on a batch A of a test set lower the loss on a
disjoint batch B of the same test set?

For a checkpoint theta and a test set S, K fixed random splits (A_1, B_1), ..., (A_K, B_K) of S are
drawn once (saved to --splits_file and reused for every model). For each split:

    1. theta: L_B(theta) and grad L_B(theta)
    2. grad L_A(theta), one optimizer step exactly as in training (same optimizer, lr, betas, weight
       decay, param groups from the task's config; fresh optimizer state) -> theta + dtheta_A
    3. gain = L_B(theta) - L_B(theta + dtheta_A)
    4. theta is restored before the next split

L is the mean cross-entropy per answer token (completion tokens only; prompt tokens are masked),
over all tokens of the batch, so the gain is a loss drop per answer token and comparable across
models. Positive gain: what the step learns on A carries over to B.

Also reported per split, from the same backward passes:
    first_order       = -grad L_B . dtheta_A  (first-order estimate of the gain for the actual step)
    sgd_first_order   = lr * grad L_B . grad L_A  (the same estimate if the step were plain SGD)
    grad_cos, grad_norm_A, grad_norm_B: two large gradients can still have a dot product near 0
The plasticity of theta on S is the mean gain over the K splits.

    python -m llm_cl.workstation.gradient_probe.plasticity_probe \
        /path/to/checkpoint_final/model4inference planning_planbench \
        --splits_file .../splits/planning_planbench.json --num_splits 5 --split_size 64 \
        --output .../plasticity/<model>/planning_planbench.json
"""

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_cl.solver import get_optimizer

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


# ---------------------------------------------------------------- test sets
# Each loader returns a list of {"sample_id", "prompt", "completion", "meta"}; "meta" carries what a
# stratify function may need (n_blocks, language pair, ...).

PLAN_MOVE_TEXT = {
    "pick-up": "pick up the {} block",
    "put-down": "put down the {} block",
    "stack": "stack the {} block on top of the {} block",
    "unstack": "unstack the {} block from on top of the {} block",
}


def _planbench_completion(pddl_plan):
    """'(unstack red blue)\\n(put-down red)' -> natural-language plan ending with [PLAN END]."""
    lines = []
    for line in pddl_plan.strip().splitlines():
        action, *blocks = line.strip().strip("()").split()
        lines.append(PLAN_MOVE_TEXT[action].format(*blocks))
    return "\n".join(lines) + "\n[PLAN END]"


def load_planning(which):
    from llm_cl.eval.custom_eval_dataset.planning import blocksworld_utils as bu
    loader = {"planbench": bu.load_blocksworld, "moreblocks": bu.load_blocksworld_moreblocks,
              "slotlimit": bu.load_blocksworld_slotlimit}[which]
    examples = []
    for i, doc in enumerate(loader()["test"]):
        if which == "planbench":
            completion, n_blocks = _planbench_completion(doc["ground_truth_plan"]), None
        else:
            completion, n_blocks = doc["response"], doc["n_blocks"]
        examples.append({
            "sample_id": f"{which}|{doc.get('instance_id', i)}",
            "prompt": bu.doc_to_text(doc),            # the one-shot prompt used in evaluation
            "completion": completion,
            "meta": {"n_blocks": n_blocks},
        })
    return examples


def load_math(which):
    from datasets import load_dataset
    examples = []
    if which == "gsm8k":
        for i, doc in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
            examples.append({"sample_id": f"gsm8k|{i}", "prompt": f"Question: {doc['question']}\nAnswer:",
                             "completion": doc["answer"], "meta": {}})
    else:
        for subset in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                       "number_theory", "prealgebra", "precalculus"):
            for i, doc in enumerate(load_dataset("EleutherAI/hendrycks_math", subset, split="test")):
                examples.append({"sample_id": f"MATH_{subset}|{i}", "prompt": f"Problem: {doc['problem']}\nAnswer:",
                                 "completion": doc["solution"], "meta": {"subset": subset, "level": doc.get("level")}})
    return examples


def load_translation():
    from llm_cl.eval.custom_eval_dataset.translation import translation_utils as tu
    examples = []
    for benchmark in ("ntrex", "flores"):
        for target in ("zh", "fr"):
            for doc in tu.load_dataset(benchmark=benchmark, target_code=target)["test"]:
                examples.append({"sample_id": f"{benchmark}_en_{target}|{doc['id']}", "prompt": tu.doc_to_text(doc),
                                 "completion": doc["target_text"], "meta": {"benchmark": benchmark, "target": target}})
    return examples


def load_code():
    from datasets import load_dataset
    examples = []
    for i, doc in enumerate(load_dataset("bigcode/bigcodebench", split="v0.1.4")):
        examples.append({"sample_id": doc.get("task_id", f"bigcodebench|{i}"), "prompt": doc["instruct_prompt"] + "\n\n",
                         "completion": doc["canonical_solution"], "meta": {}})
    return examples


# test set name -> (loader, training config whose optimizer settings define the update)
TEST_SETS = {
    "planning_planbench": (lambda: load_planning("planbench"), "planning"),
    "planning_moreblocks": (lambda: load_planning("moreblocks"), "planning"),
    "planning_slotlimit": (lambda: load_planning("slotlimit"), "planning"),
    "math_gsm8k": (lambda: load_math("gsm8k"), "math"),
    "math_MATH": (lambda: load_math("MATH"), "math"),
    "translation": (load_translation, "translation"),
    "code": (load_code, "code"),
}


# ---------------------------------------------------------------- matched splits
def stratify_key(test_set, example):
    """Stratum of an example, so that A and B get the same mix of strata (e.g. the same n_blocks
    counts for planning, the same language pairs for translation). Return None for a plain random
    split.

    TODO: per-test-set keys, e.g.
        planning_moreblocks / planning_slotlimit: example["meta"]["n_blocks"]
        planning_planbench: number of blocks parsed from the problem statement
        translation: (example["meta"]["benchmark"], example["meta"]["target"])
        math_MATH: (example["meta"]["subset"], example["meta"]["level"])
    """
    return None


def make_splits(examples, test_set, num_splits, split_size, seed):
    """K pairs (A, B) of disjoint sample-id lists of `split_size` each. Within every stratum the
    examples are shuffled and paired up; each pair gives one example to A and one to B, and
    `split_size` pairs are drawn at random, so A and B always hold the same stratum counts."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for ex in examples:
        strata[stratify_key(test_set, ex)].append(ex["sample_id"])

    splits = []
    for _ in range(num_splits):
        pairs = []
        for key in sorted(strata, key=str):
            ids = strata[key][:]
            rng.shuffle(ids)
            pairs.extend(zip(ids[0::2], ids[1::2]))   # an odd one out in a stratum is left unused
        if split_size > len(pairs):
            raise ValueError(f"{test_set}: only {len(pairs)} matched pairs, need split_size={split_size}")
        chosen = rng.sample(pairs, split_size)
        splits.append({"A": [a for a, _ in chosen], "B": [b for _, b in chosen]})
    return splits


def load_or_make_splits(path, examples, test_set, num_splits, split_size, seed):
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["test_set"] != test_set:
            raise ValueError(f"{path} holds splits for {saved['test_set']}, not {test_set}")
        print(f"Using the {len(saved['splits'])} fixed splits in {path}")
        return saved["splits"]
    splits = make_splits(examples, test_set, num_splits, split_size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"test_set": test_set, "num_splits": num_splits, "split_size": split_size,
                                "seed": seed, "splits": splits}, indent=1))
    print(f"Wrote {num_splits} fixed splits to {path}")
    return splits


# ---------------------------------------------------------------- model and losses
def encode(tokenizer, example):
    """Token ids and labels as in training: bos + prompt (masked) + completion + eos."""
    prompt_ids = tokenizer((tokenizer.bos_token or "") + example["prompt"], add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(example["completion"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    return prompt_ids + completion_ids, [-100] * len(prompt_ids) + completion_ids


def batch_loss(model, encoded, backward):
    """Mean cross-entropy per answer token over the whole batch (examples run one at a time, no
    padding). With backward=True, the gradient of that mean is accumulated in .grad."""
    total_tokens = sum(sum(1 for t in labels[1:] if t != -100) for _, labels in encoded)
    loss_sum = 0.0
    for ids, labels in encoded:
        input_ids = torch.tensor([ids], device="cuda")
        target = torch.tensor(labels[1:], device="cuda")
        with torch.set_grad_enabled(backward):
            logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1].float()
            loss = F.cross_entropy(logits, target, ignore_index=-100, reduction="sum")
            if backward:
                (loss / total_tokens).backward()
        loss_sum += loss.item()
        del logits, loss
    return loss_sum / total_tokens


def grads_fp32(model, device="cpu"):
    return [p.grad.detach().float().to(device) if p.grad is not None else None for p in model.parameters()]


def dot(xs, ys):
    return sum(float((x.to(y.device) * y).sum(dtype=torch.float64)) for x, y in zip(xs, ys)
               if x is not None and y is not None)


@torch.no_grad()
def restore(model, snapshot):
    for p, s in zip(model.parameters(), snapshot):
        p.copy_(s.to(p.device))


def probe_split(model, train_cfg, snapshot, enc_a, enc_b, first_order):
    restore(model, snapshot)
    model.zero_grad(set_to_none=True)

    # 1. L_B(theta) and its gradient
    loss_b0 = batch_loss(model, enc_b, backward=first_order)
    grad_b = grads_fp32(model) if first_order else None
    model.zero_grad(set_to_none=True)

    # 2. gradient on A, then one training step from a fresh optimizer
    loss_a0 = batch_loss(model, enc_a, backward=True)
    stats = {}
    if first_order:
        grad_a = grads_fp32(model)
        ab, aa, bb = dot(grad_a, grad_b), dot(grad_a, grad_a), dot(grad_b, grad_b)
        lr = float(train_cfg.optimizer.kwargs.lr)
        stats = {"grad_norm_A": math.sqrt(aa), "grad_norm_B": math.sqrt(bb),
                 "grad_dot": ab, "grad_cos": ab / math.sqrt(aa * bb) if aa > 0 and bb > 0 else float("nan"),
                 "sgd_first_order": lr * ab}
        del grad_a
    optimizer = get_optimizer(model, train_cfg)
    optimizer.step()
    del optimizer
    model.zero_grad(set_to_none=True)

    if first_order:   # -grad_B . dtheta_A for the step actually taken
        with torch.no_grad():
            delta = [(p.detach().float().cpu() - s.float()) for p, s in zip(model.parameters(), snapshot)]
        stats["first_order"] = -dot(grad_b, delta)
        stats["update_norm"] = math.sqrt(sum(float(d.pow(2).sum(dtype=torch.float64)) for d in delta))
        del delta, grad_b

    # 3. L_B after the step
    loss_b1 = batch_loss(model, enc_b, backward=False)
    restore(model, snapshot)
    return {"loss_A": loss_a0, "loss_B_before": loss_b0, "loss_B_after": loss_b1,
            "gain": loss_b0 - loss_b1, **stats}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="checkpoint directory (e.g. .../checkpoint_final/model4inference) or HF id")
    ap.add_argument("test_set", choices=sorted(TEST_SETS))
    ap.add_argument("--splits_file", required=True, help="fixed K splits; created on first use, reused after")
    ap.add_argument("--output", required=True, help="JSON with per-split results and their mean")
    ap.add_argument("--num_splits", type=int, default=5)
    ap.add_argument("--split_size", type=int, default=64, help="examples in A and in B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_config", default=None, help="config name for the update (default: the test set's task)")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16",
                    help="model dtype; training keeps bfloat16 weights and optimizer state")
    ap.add_argument("--no_first_order", action="store_true", help="skip grad L_B and the first-order estimates")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    args = ap.parse_args()

    loader, config_name = TEST_SETS[args.test_set]
    train_cfg = OmegaConf.load(CONFIG_DIR / f"{args.train_config or config_name}.yaml")
    max_len = int(train_cfg.data.max_seq_length)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation="sdpa").to("cuda")
    model.eval()                                   # no dropout; the update itself is a training step
    model.requires_grad_(True)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # examples longer than the training max_seq_length are dropped, as training drops truncated ones
    examples = [ex for ex in loader() if len(encode(tokenizer, ex)[0]) <= max_len]
    by_id = {ex["sample_id"]: ex for ex in examples}
    splits = load_or_make_splits(args.splits_file, examples, args.test_set, args.num_splits, args.split_size, args.seed)

    snapshot = [p.detach().to("cpu", copy=True) for p in model.parameters()]
    results = []
    for k, split in enumerate(splits):
        missing = [i for i in split["A"] + split["B"] if i not in by_id]
        if missing:
            raise ValueError(f"split {k}: {len(missing)} sample ids not in the test set, e.g. {missing[:3]}")
        enc_a = [encode(tokenizer, by_id[i]) for i in split["A"]]
        enc_b = [encode(tokenizer, by_id[i]) for i in split["B"]]
        start = time.time()
        r = probe_split(model, train_cfg, snapshot, enc_a, enc_b, first_order=not args.no_first_order)
        r.update(split=k, seconds=round(time.time() - start, 1))
        results.append(r)
        print(json.dumps(r), flush=True)

    gains = [r["gain"] for r in results]
    mean = sum(gains) / len(gains)
    std = math.sqrt(sum((g - mean) ** 2 for g in gains) / (len(gains) - 1)) if len(gains) > 1 else 0.0
    summary = {
        "model": args.model, "test_set": args.test_set, "train_config": args.train_config or config_name,
        "optimizer": OmegaConf.to_container(train_cfg.optimizer), "dtype": args.dtype,
        "num_splits": len(splits), "split_size": len(splits[0]["A"]), "splits_file": str(args.splits_file),
        "plasticity": mean, "plasticity_std": std, "splits": results,
    }
    for key in ("first_order", "sgd_first_order", "grad_cos"):
        if results and key in results[0]:
            summary[f"mean_{key}"] = sum(r[key] for r in results) / len(results)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"plasticity (mean gain over {len(splits)} splits) = {mean:.6f} +- {std:.6f}  -> {out}")


if __name__ == "__main__":
    main()
