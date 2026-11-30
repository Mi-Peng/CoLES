"""Parameter norm of a checkpoint, and its distance from a reference (base) checkpoint.

Reads the safetensors files tensor by tensor on the CPU (no model is built, no GPU needed) and
reports totals over all parameters:

    param_norm               ||theta||                 (L2 over all parameters)
    param_sq_norm            ||theta||^2
    param_sq_norm_per_param  ||theta||^2 / P

and, with --reference, over the parameters the two checkpoints share (P_shared):

    delta_norm               ||theta - theta_ref||
    delta_sq_norm            ||theta - theta_ref||^2
    delta_sq_norm_per_param  ||theta - theta_ref||^2 / P_shared
    relative_delta_norm      ||theta - theta_ref|| / ||theta_ref||   (both over the shared parameters)

Values are upcast to float64 before squaring and subtracting. A tied lm_head (tie_word_embeddings)
is the same tensor as the input embedding, so it is counted once. When SFT added tokens, the
embedding has extra rows: they count in P and ||theta||, but have no reference and are left out
of the delta (their number is reported as added_params).

    python -m llm_cl.workstation.gradient_probe.param_norm MODEL_DIR OUTPUT_JSON [--reference BASE_DIR]
"""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open


def tensor_names(model_dir):
    """{parameter name: safetensors file} for a single-file or sharded checkpoint."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        return {name: model_dir / f for name, f in weight_map.items()}
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files in {model_dir}")
    names = {}
    for f in files:
        with safe_open(f, framework="pt") as sf:
            names.update({name: f for name in sf.keys()})
    return names


def is_tied(model_dir):
    config = json.loads((Path(model_dir) / "config.json").read_text())
    return bool(config.get("tie_word_embeddings", False))


def parameters(model_dir):
    """{name: file} without a tied lm_head, which duplicates the input embedding."""
    names = tensor_names(model_dir)
    if is_tied(model_dir):
        names.pop("lm_head.weight", None)
    return names


def load(file, name):
    with safe_open(file, framework="pt") as sf:
        return sf.get_tensor(name).to(torch.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="checkpoint directory with config.json and *.safetensors")
    ap.add_argument("output", help="output JSON")
    ap.add_argument("--reference", default=None, help="reference (base) checkpoint directory")
    args = ap.parse_args()

    params = parameters(args.model)
    ref = parameters(args.reference) if args.reference else None
    if ref is not None:
        missing = sorted(set(ref) - set(params))
        extra = sorted(set(params) - set(ref))
        if missing or extra:
            raise ValueError(f"parameter names differ: missing {missing[:3]}, extra {extra[:3]}")

    num_params = num_shared = added = 0
    sq = delta_sq = ref_sq = 0.0
    for name in sorted(params):
        theta = load(params[name], name)
        num_params += theta.numel()
        sq += float(theta.pow(2).sum())
        if ref is None:
            continue
        base = load(ref[name], name)
        if theta.shape != base.shape:
            # Only an embedding / lm_head grown by added tokens is expected: extra rows at the end.
            if theta.shape[1:] != base.shape[1:] or theta.shape[0] < base.shape[0]:
                raise ValueError(f"{name}: shape {tuple(theta.shape)} vs reference {tuple(base.shape)}")
            added += theta[base.shape[0]:].numel()
            theta = theta[:base.shape[0]]
        num_shared += base.numel()
        delta_sq += float((theta - base).pow(2).sum())
        ref_sq += float(base.pow(2).sum())
        del theta, base

    result = {
        "model": str(args.model),
        "num_parameters": num_params,
        "param_norm": math.sqrt(sq),
        "param_sq_norm": sq,
        "param_sq_norm_per_param": sq / num_params,
    }
    if ref is not None:
        result.update({
            "reference": str(args.reference),
            "num_shared_parameters": num_shared,
            "added_params": added,
            "delta_norm": math.sqrt(delta_sq),
            "delta_sq_norm": delta_sq,
            "delta_sq_norm_per_param": delta_sq / num_shared,
            "relative_delta_norm": math.sqrt(delta_sq) / math.sqrt(ref_sq),
        })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
