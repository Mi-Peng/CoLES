"""Angles between the task vectors of fine-tuned models that share a base model.

    task vector  tau_X = theta_X - theta_base
    cos(tau_A, tau_B) = <tau_A, tau_B> / (|tau_A| |tau_B|),  angle = arccos(cos)

For N models one pass over the tensors fills the N x N Gram matrix G[i][j] = <tau_i, tau_j>, from
which every pairwise cosine follows. Reported for all parameters together (every tensor
flattened into one vector) and per parameter type (q_proj, mlp.down_proj, embed_tokens, ...).

Tensors are read one at a time with safetensors. Fine-tuned Llama models carry a few extra
vocabulary rows (the <pad> token added for training); embed_tokens / lm_head are compared on
the rows every model has.

    # two models
    python -m llm_cl.workstation.modelsoup.task_vector_angle --model_arch llama1b \
        --model_dirs A/checkpoint_final/model4inference B/checkpoint_final/model4inference
    # the six single-task SFT models of output/new_sft, all pairs
    python -m llm_cl.workstation.modelsoup.task_vector_angle --model_arch llama1b --sft_matrix \
        --output_dir /scratch/pawsey1015/pmi/llm_cl/output/analysis/task_vector_angle
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from llm_cl.workstation.modelsoup.task_arith import resolve_model_dir
from llm_cl.workstation.modelsoup.utils import DEFAULT_BASE_PATH

VOCAB_KEYS = ("model.embed_tokens.weight", "lm_head.weight")
SFT_ROOT = Path("/scratch/pawsey1015/pmi/llm_cl/output/new_sft")
SFT_TASKS = {   # task -> folder name pattern after "<arch>_"
    "safety": "safety_*",
    "math": "math_main_*",
    "function_call": "function_call_*",
    "translation": "translation_*",
    "code": "code_*",
    "planning": "planning_*",
}


class Checkpoint:
    """Lazy tensor access to a single-file or sharded safetensors checkpoint."""

    def __init__(self, ckpt_dir):
        ckpt_dir = Path(ckpt_dir)
        index = ckpt_dir / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
        elif (ckpt_dir / "model.safetensors").is_file():
            with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as f:
                weight_map = {key: "model.safetensors" for key in f.keys()}
        else:
            raise SystemExit(f"{ckpt_dir}: no model.safetensors[.index.json] found")
        self.dir, self.weight_map, self._open = ckpt_dir, weight_map, {}

    def keys(self):
        return set(self.weight_map)

    def get(self, key):
        shard = self.weight_map[key]
        if shard not in self._open:
            self._open[shard] = safe_open(str(self.dir / shard), framework="pt")
        return self._open[shard].get_tensor(key)


def param_type(key):
    """'model.layers.12.self_attn.q_proj.weight' -> 'self_attn.q_proj.weight'."""
    return re.sub(r"^model\.layers\.\d+\.", "", key)


def cosines(gram):
    """Gram matrix -> cosine matrix (nan where a task vector is zero)."""
    n = len(gram)
    return [[gram[i][j] / math.sqrt(gram[i][i] * gram[j][j]) if gram[i][i] > 0 and gram[j][j] > 0
             else float("nan") for j in range(n)] for i in range(n)]


def angle_deg(cos):
    return float("nan") if math.isnan(cos) else math.degrees(math.acos(max(-1.0, min(1.0, cos))))


@torch.no_grad()
def task_vector_gram(base_dir, model_dirs, device, key_limit=None):
    """Gram matrices of the task vectors: (total, {param_type: gram}), as float64 nested lists."""
    base = Checkpoint(base_dir)
    models = [Checkpoint(d) for d in model_dirs]
    all_keys = base.keys().union(*(m.keys() for m in models))
    keys = base.keys().intersection(*(m.keys() for m in models))
    if all_keys - keys:   # e.g. lm_head absent where input/output embeddings are tied
        print(f"[warn] {len(all_keys - keys)} tensor(s) not in every checkpoint, skipped: "
              f"{sorted(all_keys - keys)[:5]}")
    keys = sorted(keys)[:key_limit]

    n = len(models)
    total = [[0.0] * n for _ in range(n)]
    by_type = defaultdict(lambda: [[0.0] * n for _ in range(n)])
    for k, key in enumerate(keys, 1):
        w0 = base.get(key).to(device=device, dtype=torch.float32)
        ws = [m.get(key) for m in models]
        rows = min([w0.shape[0], *(w.shape[0] for w in ws)]) if key in VOCAB_KEYS else None
        taus = []
        for m, w in zip(models, ws):
            w = w.to(device=device, dtype=torch.float32)
            ref = w0
            if rows is not None:                            # keep the rows every model has
                w, ref = w[:rows], w0[:rows]
            if w.shape != ref.shape:
                raise SystemExit(f"shape mismatch at {key}: base {tuple(ref.shape)} vs {tuple(w.shape)} in {m.dir}")
            taus.append((w - ref).flatten())
        flat = torch.stack(taus)                            # n x numel
        g = (flat.double() @ flat.double().T) if flat.numel() < 2**27 else _chunked_gram(flat)
        for acc in (total, by_type[param_type(key)]):
            for i in range(n):
                for j in range(n):
                    acc[i][j] += float(g[i, j])
        del w0, ws, taus, flat, g
        if k % 50 == 0 or k == len(keys):
            print(f"  {k}/{len(keys)} tensors", flush=True)
    return total, dict(by_type)


def _chunked_gram(flat, chunk=2**24):
    """Gram of a large n x numel matrix in float64 without materialising a float64 copy."""
    g = torch.zeros(flat.shape[0], flat.shape[0], dtype=torch.float64, device=flat.device)
    for start in range(0, flat.shape[1], chunk):
        part = flat[:, start:start + chunk].double()
        g += part @ part.T
    return g


def report(names, total, by_type, header):
    lines = [header, ""]

    def matrix(title, gram):
        cos = cosines(gram)
        width = max(len(x) for x in names) + 2
        lines.append(title)
        lines.append(" " * width + "".join(f"{x[:12]:>13}" for x in names) + f"{'|tau|':>11}")
        for i, a in enumerate(names):
            cells = "".join(f"{cos[i][j]:13.4f}" for j in range(len(names)))
            lines.append(f"{a:<{width}}{cells}{math.sqrt(gram[i][i]):11.3f}")
        lines.append("")

    matrix("cosine, ALL parameters", total)
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    lines.append("angle (degrees), ALL parameters")
    cos = cosines(total)
    for i, j in sorted(pairs, key=lambda p: -cos[p[0]][p[1]]):
        lines.append(f"  {names[i]:>14} vs {names[j]:<14} cos {cos[i][j]:8.4f}   angle {angle_deg(cos[i][j]):7.2f}")
    lines.append("")
    for t in sorted(by_type):
        matrix(f"cosine, {t}", by_type[t])
    return "\n".join(lines)


def sft_dirs(arch):
    dirs = {}
    for task, pattern in SFT_TASKS.items():
        found = sorted(SFT_ROOT.glob(f"{arch}_{pattern}"))
        if len(found) != 1:
            raise SystemExit(f"{arch}/{task}: expected one folder {SFT_ROOT}/{arch}_{pattern}, found {found}")
        dirs[task] = found[0] / "checkpoint_final" / "model4inference"
    return dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_arch", choices=sorted(DEFAULT_BASE_PATH), help="base model from DEFAULT_BASE_PATH")
    ap.add_argument("--base", help="base model directory or HF id (instead of --model_arch)")
    ap.add_argument("--model_dirs", nargs="+", type=Path, help="fine-tuned checkpoint directories")
    ap.add_argument("--sft_matrix", action="store_true",
                    help="use the six single-task SFT models of output/new_sft for --model_arch")
    ap.add_argument("--output_dir", type=Path, default=None, help="write <arch>.txt and <arch>.json here")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--key_limit", type=int, default=None, help="only the first N tensors (for a quick test)")
    args = ap.parse_args()

    base = args.base or (DEFAULT_BASE_PATH[args.model_arch] if args.model_arch else None)
    if base is None:
        ap.error("give --model_arch or --base")
    if args.sft_matrix:
        if not args.model_arch:
            ap.error("--sft_matrix needs --model_arch")
        named = sft_dirs(args.model_arch)
    elif args.model_dirs and len(args.model_dirs) >= 2:
        named = {str(d): d for d in args.model_dirs}
    else:
        ap.error("give --sft_matrix or at least two --model_dirs")
    for d in named.values():
        if not d.is_dir():
            raise SystemExit(f"not a directory: {d}")

    base_dir = resolve_model_dir(base)
    print(f"base {base_dir}\n" + "\n".join(f"  {k}: {v}" for k, v in named.items()), flush=True)
    total, by_type = task_vector_gram(base_dir, list(named.values()), args.device, args.key_limit)
    names = list(named)
    text = report(names, total, by_type, f"base: {base_dir}\n" + "\n".join(f"{k}: {v}" for k, v in named.items()))
    print("\n" + text)

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.model_arch or "models"
        (args.output_dir / f"{stem}.txt").write_text(text + "\n")
        (args.output_dir / f"{stem}.json").write_text(json.dumps({
            "base": str(base_dir), "models": {k: str(v) for k, v in named.items()},
            "gram_all": total, "cos_all": cosines(total),
            "gram_by_type": by_type, "cos_by_type": {t: cosines(g) for t, g in by_type.items()},
        }, indent=1))
        print(f"\nwritten {args.output_dir / (stem + '.txt')} and .json")


if __name__ == "__main__":
    main()
