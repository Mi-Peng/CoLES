
import argparse
import json
import math
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
from huggingface_hub import snapshot_download
from llm_cl.workstation.modelsoup.utils import load_state, save_state, copy_meta, check_compatible, DEFAULT_SFT_PATH, DEFAULT_BASE_PATH

_ALLOW = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"]
_IGNORE = ["original/*", "*.pth", "*.bin"]
def resolve_model_dir(path_or_id: str) -> Path:
    p = Path(path_or_id)
    if p.is_dir():
        return p
    return Path(
        snapshot_download(
            repo_id=path_or_id,
            allow_patterns=_ALLOW,
            ignore_patterns=_IGNORE,
        )
    )

VOCAB_KEYS = ("model.embed_tokens.weight", "lm_head.weight")
def align_vocab(state, base):
    for key in VOCAB_KEYS:
        if key not in state or key not in base:
            continue

        w = state[key]
        n = w.shape[0]
        target_vocab = base[key].shape[0]
        if n > target_vocab:
            state[key] = w[:target_vocab].contiguous()
        elif n < target_vocab:
            pad = base[key][n:].to(device=w.device, dtype=w.dtype)
            state[key] = torch.cat([w, pad], dim=0)
    return state

@torch.no_grad()
def do_ta(base_dir, models, out, lam, device="cuda:0"):
    if not models:
        raise SystemExit("no task checkpoints given")

    base = load_state(base_dir)
    shapes = {name: tuple(param.shape) for name, param in base.items()}
    target_vocab = base["model.embed_tokens.weight"].shape[0]

    task_weight = {
        name: torch.zeros(param.shape, dtype=torch.float32, device=device)
        for name, param in base.items()
    }

    for i, path in enumerate(models, start=1):
        weights = load_state(path)
        align_vocab(weights, target_vocab)
        check_compatible(shapes, weights, str(path))

        for name in tqdm(
            weights,
            desc=f"[{i}/{len(models)}] Computing task vector",
            unit="tensor",
        ):
            delta = weights[name].to(
                device=device, dtype=torch.float32, copy=True
            )
            delta.sub_(base[name].to(device=device, dtype=torch.float32))
            task_weight[name].add_(delta)
            del delta

        del weights
        print(f"[{i}/{len(models)}] {path} - base", flush=True)

    merged = {}
    for name, base_param in base.items():
        accum = task_weight.pop(name)
        accum.mul_(lam).add_(base_param.to(device=device, dtype=torch.float32))
        merged[name] = accum.to(device="cpu", dtype=base_param.dtype)
        del accum

    del base, base_param
    save_state(merged, out, base_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_arch", default="llama1b")
    ap.add_argument("--model_paths", nargs="+", default=None, type=Path, help="checkpoint directories")
    ap.add_argument("--base_dir", type=Path)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--lam", type=float, required=True)
    args = ap.parse_args()
    
    if DEFAULT_SFT_PATH.get(args.model_arch, None) is not None:
        base_dir = resolve_model_dir(DEFAULT_BASE_PATH[args.model_arch])
        model_paths = []
        for path in DEFAULT_SFT_PATH.get(args.model_arch, None):
            model_paths.append( path / "checkpoint_final" / "model4inference" )
    else:
        base_dir = args.base_dir
        model_paths = args.model_paths
    for p in model_paths:
        if not p.is_dir():
            raise SystemExit(f"not a directory: {p}")
    
    do_ta(base_dir, model_paths, args.output_dir, args.lam)

if __name__ == "__main__":
    main()