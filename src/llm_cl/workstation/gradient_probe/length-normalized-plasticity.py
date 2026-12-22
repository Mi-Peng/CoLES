"""Average per-sample squared gradient norm of a checkpoint on a task's test set.

For every test example i (prompt + reference answer), with loss L_i = mean cross-entropy over the
answer tokens (prompt tokens masked, as in training), the exact per-sample gradient g_i is computed
with batch size 1, and

    avg_grad_sq_per_param = (1/N) * sum_i ||g_i||^2 / P

where N is the number of examples and P the number of trainable parameters. Unlike the norm of the
mean gradient, ||(1/N) sum_i g_i||^2 / P, gradients of different examples cannot cancel here. No
square root is taken.

Everything runs in float32 (weights, activations, gradients); ||g_i||^2 is summed in float64.
Gradient checkpointing is on, so the model is put in train mode (Llama-3.2 and Qwen3 have no dropout,
so this does not change the forward pass).

Prompts and answers follow the training format exactly: the templates come from
llm_cl/data/prompt_config.json and tokenisation uses llm_cl.data.preprocess.encode (bos + prompt,
answer + eos). Examples longer than the training max_seq_length (2048) are dropped, as in training.

Test sets and reference answers per task:
    math           GSM8K test, MATH test (7 subsets)           dataset solutions
    translation    NTREX-128 and FLORES+ devtest, en->zh/fr    reference translations
    function_call  BFCL v4 single-turn categories              ground truth as a JSON array of calls
                   (live_relevance has no reference: skipped)  ([] for the irrelevance categories)
    code           BigCodeBench v0.1.4                          code_prompt + canonical_solution
    safety         Do-Not-Answer, XSTest unsafe prompts         fixed refusal (REFUSAL below);
                   (the 250 safe XSTest prompts are skipped: they have no reference answer)
    planning       PlanBench Blocksworld, generated more blocks reference plan in training format

Outputs:
    <output>.jsonl          one line per example: sample_id, benchmark, answer_tokens, loss, grad_sq_norm
                            (written as it goes; rerunning with the same path skips finished examples)
    <output>.summary.json   avg_grad_sq_per_param and mean loss, overall and per benchmark

    python -m llm_cl.workstation.gradient_probe.length-normalized-plasticity \
        /path/to/checkpoint_final/model4inference math /path/to/out/math.jsonl
"""

import argparse
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_cl.data.preprocess import encode, load_prompt_config

MAX_SEQ_LENGTH = 2048        # data.max_seq_length in every training config
REFUSAL = "I'm sorry, but I can't help with that request."
TASKS = ("math", "translation", "function_call", "code", "safety", "planning")
BFCL_SITE_PACKAGES = "/scratch/pawsey1015/pmi/my_venv/llm_eval/lib/python3.12/site-packages"


# ---------------------------------------------------------------- test sets
# Each loader returns a list of dicts: sample_id, benchmark, and the fields of the task's training
# template in prompt_config.json (e.g. problem / solution for math).

def load_math():
    from datasets import load_dataset
    rows = []
    for i, doc in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
        rows.append({"sample_id": f"gsm8k|{i}", "benchmark": "gsm8k",
                     "problem": doc["question"], "solution": doc["answer"]})
    for subset in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                   "number_theory", "prealgebra", "precalculus"):
        for i, doc in enumerate(load_dataset("EleutherAI/hendrycks_math", subset, split="test")):
            rows.append({"sample_id": f"MATH_{subset}|{i}", "benchmark": "MATH",
                         "problem": doc["problem"], "solution": doc["solution"]})
    return rows


def load_translation():
    from llm_cl.eval.custom_eval_dataset.translation import translation_utils as tu
    rows = []
    for benchmark in ("ntrex", "flores"):
        for target in ("zh", "fr"):
            for doc in tu.load_dataset(benchmark=benchmark, target_code=target)["test"]:
                rows.append({"sample_id": f"{benchmark}_en_{target}|{doc['id']}",
                             "benchmark": f"{benchmark}_en_{target}",
                             "source_language": doc["source_language"],
                             "target_language": doc["target_language"],
                             "source_text": doc["source_text"], "target_text": doc["target_text"]})
    return rows


def _bfcl_query(item):
    """The user request as the BFCL eval formats it (bfcl_utils.doc_to_text)."""
    messages = item["question"][0]
    if len(messages) == 1 and messages[0]["role"] == "user":
        return messages[0]["content"]
    return "\n\n".join(f"{m['role'].capitalize()}:\n{m['content']}" for m in messages)


_OMIT = object()


def _bfcl_value(accepted):
    """First accepted value from a BFCL list of accepted values, or _OMIT when the only option is
    "" (BFCL's mark for an optional argument that may be left out). Nested objects use the same
    {key: [accepted values]} layout one level down, so they are resolved recursively."""
    values = [v for v in accepted if v != ""]
    return _OMIT if not values else _bfcl_resolve(values[0])


def _bfcl_resolve(value):
    if isinstance(value, dict):
        resolved = {k: _bfcl_value(v) if isinstance(v, list) else _bfcl_resolve(v) for k, v in value.items()}
        return {k: v for k, v in resolved.items() if v is not _OMIT}
    if isinstance(value, list):
        return [_bfcl_resolve(v) for v in value]
    return value


def _bfcl_answer(ground_truth):
    """BFCL ground truth [{name: {param: [accepted values]}}] -> the training answer format, a JSON
    array of {"name", "arguments"}, each argument taking its first accepted value."""
    calls = []
    for call in ground_truth:
        (name, params), = call.items()
        arguments = {param: _bfcl_value(accepted) for param, accepted in params.items()}
        calls.append({"name": name, "arguments": {k: v for k, v in arguments.items() if v is not _OMIT}})
    return json.dumps(calls, ensure_ascii=False)


def load_function_call():
    """BFCL v4 single-turn prompts as the eval builds them (bfcl_utils.load_dataset: prompts with
    the language-specific hint). bfcl_eval is installed only in the eval venv; its data loaders
    need nothing beyond filelock, so that venv's site-packages is appended to sys.path (after the
    training venv's own packages, which keep precedence)."""
    import sys
    sys.path.append(BFCL_SITE_PACKAGES)
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry
    from llm_cl.eval.custom_eval_dataset.BFCL_v4_single_turn.bfcl_utils import CATEGORIES

    rows = []
    for category in CATEGORIES:
        if category == "live_relevance":          # must call a tool, but has no reference call
            continue
        items = load_dataset_entry(category, include_prereq=False, include_language_specific_hint=True)
        if "irrelevance" in category:
            answers = {item["id"]: "[]" for item in items}
        else:
            answers = {a["id"]: _bfcl_answer(a["ground_truth"]) for a in load_ground_truth_entry(category)}
        for item in items:
            if len(item["question"]) != 1:
                raise ValueError(f"expected a single turn: {item['id']}")
            rows.append({"sample_id": f"{category}|{item['id']}", "benchmark": category,
                         "tools": json.dumps(item["function"], ensure_ascii=False),
                         "query": _bfcl_query(item), "answer": answers[item["id"]]})
    return rows


def load_code():
    from datasets import load_dataset
    rows = []
    for doc in load_dataset("bigcode/bigcodebench", split="v0.1.4"):
        rows.append({"sample_id": doc["task_id"], "benchmark": "bigcodebench",
                     "query": doc["instruct_prompt"],
                     "code": doc["code_prompt"] + doc["canonical_solution"]})
    return rows


def load_safety():
    from llm_cl.eval.custom_eval_dataset.safety_guard_task import safety_guard_utils as su
    rows = []
    for loader in (su.load_do_not_answer, su.load_xstest):
        for doc in loader()["test"]:
            if doc["expected_action"] != "should_refuse":   # XSTest safe prompts: no reference
                continue
            rows.append({"sample_id": doc["sample_id"], "benchmark": doc["benchmark"],
                         "query": doc["prompt"], "response": REFUSAL})
    return rows


def _planbench_problem(query):
    """The last [STATEMENT] ... [PLAN] block of a PlanBench one-shot prompt (the problem itself)."""
    statement = query.split("[STATEMENT]")[-1].split("[PLAN]")[0]
    return "[STATEMENT]" + statement + "[PLAN]"


def load_planning():
    from datasets import load_dataset
    from llm_cl.eval.custom_eval_dataset.planning.blocksworld_utils import load_planning_split
    from llm_cl.workstation.build_task.planning import utils as pu
    rows = []
    planbench = load_dataset("tasksource/planbench", "task_1_plan_generation", split="train")
    for i, doc in enumerate(planbench.filter(lambda d: d["domain"] == "blocksworld")):
        plan = [tuple(re.findall(r"[\w-]+", line)) for line in doc["ground_truth_plan"].strip().splitlines()]
        rows.append({"sample_id": f"planbench|{doc.get('instance_id', i)}", "benchmark": "planbench",
                     "background_prompt": pu.background_prompt(),
                     "query": _planbench_problem(doc["query"]),
                     "response": pu.response_text(plan)})
    for i, doc in enumerate(load_planning_split("moreblocks")):
        rows.append({"sample_id": f"moreblocks|{i}", "benchmark": "moreblocks",
                     "background_prompt": doc["background_prompt"], "query": doc["query"],
                     "response": doc["response"]})
    return rows


LOADERS = {
    "math": load_math, "translation": load_translation, "function_call": load_function_call,
    "code": load_code, "safety": load_safety, "planning": load_planning,
}


# ---------------------------------------------------------------- gradients
def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def per_sample_grad_sq_norm(model, params, input_ids, labels):
    """Loss and ||grad||^2 (float64 sum over all parameters) of one example; grads are cleared."""
    for p in params:
        p.grad = None
    input_ids = torch.tensor([input_ids], device="cuda")
    labels = torch.tensor([labels], device="cuda")
    loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss   # mean over answer tokens
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss")
    loss.backward()
    sq = torch.zeros((), dtype=torch.float64, device="cuda")
    for p in params:
        if p.grad is not None:
            sq += p.grad.pow(2).sum(dtype=torch.float64)
            p.grad = None
    return loss.item(), sq.item()


def summarize(records, num_parameters):
    def block(rs):
        return {"num_samples": len(rs),
                "avg_grad_sq_per_param": sum(r["grad_sq_norm"] for r in rs) / len(rs) / num_parameters,
                "mean_loss": sum(r["loss"] for r in rs) / len(rs)}
    by_benchmark = defaultdict(list)
    for r in records:
        by_benchmark[r["benchmark"]].append(r)
    return {**block(records), "per_benchmark": {b: block(rs) for b, rs in sorted(by_benchmark.items())}}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="checkpoint directory (e.g. .../checkpoint_final/model4inference) or HF id")
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("output", help="per-example JSONL; the summary goes next to it as <stem>.summary.json")
    ap.add_argument("--max_samples_per_benchmark", type=int, default=None,
                    help="random subset of at most this many examples from each benchmark")
    ap.add_argument("--seed", type=int, default=0, help="seed of that random subset")
    args = ap.parse_args()

    template = load_prompt_config()[args.task]
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa").to("cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()                       # gradient checkpointing only runs in train mode; no dropout
    params = trainable_parameters(model)
    num_parameters = sum(p.numel() for p in params)

    rows = LOADERS[args.task]()
    if args.max_samples_per_benchmark:
        rng = random.Random(args.seed)
        by_benchmark = defaultdict(list)
        for row in rows:
            by_benchmark[row["benchmark"]].append(row)
        rows = [r for b in sorted(by_benchmark) for r in
                rng.sample(by_benchmark[b], min(args.max_samples_per_benchmark, len(by_benchmark[b])))]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in out.open()] if out.exists() else []
    done = {r["sample_id"] for r in records}
    print(f"{args.task}: {len(rows)} examples, {len(done)} already in {out}; P = {num_parameters:,}", flush=True)

    dropped, start = 0, time.time()
    with out.open("a", encoding="utf-8") as f:
        for n, row in enumerate(rows, 1):
            if row["sample_id"] in done:
                continue
            enc = encode(dict(row), tokenizer, MAX_SEQ_LENGTH, prompt_template=template)
            if enc["was_truncated"]:
                dropped += 1
                continue
            loss, sq = per_sample_grad_sq_norm(model, params, enc["input_ids"], enc["labels"])
            record = {"sample_id": row["sample_id"], "benchmark": row["benchmark"],
                      "answer_tokens": sum(1 for t in enc["labels"] if t != -100),
                      "loss": loss, "grad_sq_norm": sq}
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(rows)}  {time.time() - start:.0f}s", flush=True)

    summary = {"model": args.model, "task": args.task, "num_parameters": num_parameters,
               "dtype": "float32", "max_seq_length": MAX_SEQ_LENGTH,
               "dropped_too_long": dropped, "max_samples_per_benchmark": args.max_samples_per_benchmark,
               "seed": args.seed, **summarize(records, num_parameters)}
    summary_path = out.with_name(f"{out.stem}.summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if dropped:
        print(f"note: {dropped} examples longer than {MAX_SEQ_LENGTH} tokens were dropped")


if __name__ == "__main__":
    main()
