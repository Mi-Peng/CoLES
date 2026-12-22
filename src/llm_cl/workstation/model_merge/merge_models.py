"""Merge N fine-tuned checkpoints of one base model with uniform model soup and task arithmetic.

    soup: theta = (1/N) * sum_i theta_i
    ta:   theta = theta_base + lam * sum_i (theta_i - theta_base)      (task vector tau_i = theta_i - theta_base)

Both are computed in one pass, tensor by tensor (fp32 accumulation, saved in the checkpoints' dtype).
Rows that exist only in the fine-tuned checkpoints (Llama: embeddings resized 128256 -> 128264 for the pad
token) have no base value; there TA falls back to the soup mean.

Output, per method: <out_root>/<name>_<method>/checkpoint_final/model4inference (+ merge_info.json), the layout
scripts/eval/sbatch_eval_*.sh expect. Tokenizer and config are copied from the first checkpoint.

Usage:
  python -m llm_cl.workstation.model_merge.merge_models --base meta-llama/Llama-3.2-3B \
      --models <dir1> ... <dirN> --out_root <dir> --name llama3b --ta_lambdas 0.5
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WEIGHT_INDEX = "model.safetensors.index.json"


def resolve_dir(path_or_id: str) -> Path:
    p = Path(path_or_id)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=path_or_id, allow_patterns=["*.json", "*.safetensors"],
                                  local_files_only=True))


class Checkpoint:
    """Lazy tensor access to a (possibly sharded) safetensors checkpoint."""

    def __init__(self, path):
        self.path = Path(path)
        idx = self.path / WEIGHT_INDEX
        if idx.is_file():
            weight_map = json.loads(idx.read_text())["weight_map"]
        else:
            single = self.path / "model.safetensors"
            if not single.is_file():
                raise SystemExit(f"{self.path}: no model.safetensors[.index.json]")
            with safe_open(str(single), "pt") as f:
                weight_map = {k: "model.safetensors" for k in f.keys()}
        self.weight_map = weight_map
        self._handles = {}

    def keys(self):
        return set(self.weight_map)

    def get(self, key):
        fname = self.weight_map[key]
        if fname not in self._handles:
            self._handles[fname] = safe_open(str(self.path / fname), "pt", device="cpu")
        return self._handles[fname].get_tensor(key)


def copy_meta(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != WEIGHT_INDEX:
            shutil.copy2(f, dst / f.name)


def is_droppable_linear(key: str, tensor: torch.Tensor) -> bool:
    """DARE drops/rescales 2D+ linear weights only; 1D norms and embeddings/lm_head stay dense."""
    kl = key.lower()
    return tensor.ndim >= 2 and ("embed" not in kl) and ("lm_head" not in kl)


@torch.no_grad()
def merge(base_dir, model_dirs, ta_lambdas, dare_ps=(), dare_lambdas=(), dare_soup=False, dare_seed=42):
    base = Checkpoint(base_dir)
    models = [Checkpoint(p) for p in model_dirs]
    keys = models[0].keys()
    for m in models[1:]:
        if m.keys() != keys:
            raise SystemExit(f"{m.path}: key set differs from {models[0].path}")
    missing_in_base = sorted(keys - base.keys())
    n = len(models)
    out = {
        "soup": {},
        **{f"ta{lam:g}": {} for lam in ta_lambdas},
        **({f"dare{p:g}_soup": {} for p in dare_ps} if dare_soup else {}),
        **{f"dare{p:g}_ta{lam:g}": {} for p in dare_ps for lam in dare_lambdas},
    }
    stats = {"padded_rows": {}, "missing_in_base": missing_in_base, "tau_norm": [0.0] * n}
    gen = torch.Generator(device="cpu").manual_seed(dare_seed)

    for k in sorted(keys):
        ts = [m.get(k) for m in models]
        shape, dtype = ts[0].shape, ts[0].dtype
        for i, t in enumerate(ts):
            if t.shape != shape:
                raise SystemExit(f"{model_dirs[i]}: shape mismatch at {k}: {tuple(t.shape)} vs {tuple(shape)}")
        acc = torch.zeros(shape, dtype=torch.float32)
        for t in ts:
            acc.add_(t.float())
        soup = acc / n
        out["soup"][k] = soup.to(dtype)

        if k in base.keys():
            b = base.get(k).float()
            rows = b.shape[0]
            if b.shape[1:] != shape[1:] or rows > shape[0]:
                raise SystemExit(f"base shape {tuple(b.shape)} incompatible with {tuple(shape)} at {k}")
            if rows < shape[0]:
                stats["padded_rows"][k] = [rows, shape[0]]
            taus = [t[:rows].float() - b for t in ts]
            for i, tau in enumerate(taus):
                stats["tau_norm"][i] += float(tau.pow(2).sum())
            tau_sum = acc[:rows] - n * b
            for lam in ta_lambdas:
                ta = soup.clone()
                ta[:rows] = b + lam * tau_sum
                out[f"ta{lam:g}"][k] = ta.to(dtype)

            if dare_ps and (dare_soup or dare_lambdas):
                can_drop = is_droppable_linear(k, b)
                for p in dare_ps:
                    if not (0.0 <= p < 1.0):
                        raise SystemExit(f"DARE drop rate p must be in [0, 1), got {p}")
                    if can_drop and p > 0.0:
                        keep = 1.0 - p
                        dare_sum = torch.zeros_like(b)
                        for tau in taus:
                            mask = torch.bernoulli(torch.full_like(tau, keep), generator=gen)
                            dare_sum.add_(tau * mask / keep)
                    else:
                        dare_sum = tau_sum
                    if dare_soup:
                        ds = soup.clone()
                        ds[:rows] = b + dare_sum / n
                        out[f"dare{p:g}_soup"][k] = ds.to(dtype)
                    for lam in dare_lambdas:
                        dm = soup.clone()
                        dm[:rows] = b + lam * dare_sum
                        out[f"dare{p:g}_ta{lam:g}"][k] = dm.to(dtype)
            del taus
        else:
            for lam in ta_lambdas:
                out[f"ta{lam:g}"][k] = out["soup"][k]
            for p in dare_ps:
                if dare_soup:
                    out[f"dare{p:g}_soup"][k] = out["soup"][k]
                for lam in dare_lambdas:
                    out[f"dare{p:g}_ta{lam:g}"][k] = out["soup"][k]
        del ts, acc
    stats["tau_norm"] = [v ** 0.5 for v in stats["tau_norm"]]
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model dir or HF id (from the local cache)")
    ap.add_argument("--models", nargs="+", required=True, type=Path, help="model4inference dirs to merge")
    ap.add_argument("--out_root", required=True, type=Path)
    ap.add_argument("--name", required=True, help="prefix of the output folders, e.g. llama3b")
    ap.add_argument("--ta_lambdas", nargs="*", type=float, default=[0.5])
    ap.add_argument("--no_soup", action="store_true", help="only write the TA/DARE models (soup is still used for padded rows)")
    ap.add_argument("--no_ta", action="store_true", help="skip writing plain TA models (useful when running DARE only)")
    ap.add_argument("--dare_ps", nargs="*", type=float, default=[], help="DARE drop rates in [0, 1), e.g. 0.5 0.9")
    ap.add_argument("--dare_soup", action="store_true", help="write DARE + uniform soup (tau = 1/N): <name>_dare<p>_soup")
    ap.add_argument("--dare_lambdas", nargs="*", type=float, default=None,
                    help="scaling coefficients for DARE-TA (defaults to [] when --dare_soup is set, else --ta_lambdas)")
    ap.add_argument("--dare_seed", type=int, default=42, help="RNG seed for DARE Bernoulli masks")
    args = ap.parse_args()
    if len(args.models) < 2:
        raise SystemExit("need at least 2 checkpoints")
    if args.dare_lambdas is not None:
        dare_lambdas = args.dare_lambdas
    elif args.dare_soup:
        dare_lambdas = []
    else:
        dare_lambdas = args.ta_lambdas
    ta_lambdas = [] if args.no_ta else args.ta_lambdas

    # Claim this merge with an atomic mkdir so several jobs can work through the same list without
    # writing the same outputs; a leftover lock (failed run) must be removed by hand to redo the merge.
    args.out_root.mkdir(parents=True, exist_ok=True)
    lock = args.out_root / f".lock_{args.name}"
    try:
        lock.mkdir()
    except FileExistsError:
        print(f"skip: {lock} exists (merged or being merged by another job)", flush=True)
        return
    (lock / "owner").write_text(f"{os.environ.get('SLURM_JOB_ID', 'local')} {time.strftime('%F %T')}\n")

    t0 = time.time()
    base_dir = resolve_dir(args.base)
    merged, stats = merge(
        base_dir, args.models, ta_lambdas,
        dare_ps=args.dare_ps, dare_lambdas=dare_lambdas, dare_soup=args.dare_soup, dare_seed=args.dare_seed,
    )
    for method, state in merged.items():
        if method == "soup" and args.no_soup:
            continue
        dst = args.out_root / f"{args.name}_{method}" / "checkpoint_final" / "model4inference"
        copy_meta(args.models[0], dst)
        tmp = dst / "model.safetensors.tmp"
        save_file({k: v.contiguous() for k, v in state.items()}, str(tmp), metadata={"format": "pt"})
        tmp.replace(dst / "model.safetensors")
        if method == "soup":
            formula = "mean(theta_i)"
        elif method.startswith("dare") and method.endswith("_soup"):
            dp_s = method[len("dare"):-len("_soup")]
            formula = f"theta_base + (1/{len(args.models)}) * sum_i DARE(theta_i - theta_base, p={dp_s}, seed={args.dare_seed})"
        elif method.startswith("dare"):
            dp_s, tl_s = method[len("dare"):].split("_ta")
            formula = f"theta_base + {tl_s} * sum_i DARE(theta_i - theta_base, p={dp_s}, seed={args.dare_seed})"
        else:
            formula = f"theta_base + {method[2:]} * sum_i(theta_i - theta_base)"
        info = {
            "method": method,
            "formula": formula,
            "base": str(base_dir),
            "models": [str(p) for p in args.models],
            "tau_l2_norm": dict(zip([str(p) for p in args.models], stats["tau_norm"])),
            "padded_rows_use_soup": stats["padded_rows"],
            "keys_missing_in_base_use_soup": stats["missing_in_base"],
        }
        (dst.parent.parent / "merge_info.json").write_text(json.dumps(info, indent=2))
        print(f"written {dst} ({len(state)} tensors)", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
