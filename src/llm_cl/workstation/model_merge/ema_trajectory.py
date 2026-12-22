"""Streaming post-hoc Trajectory EMA over sequential continual learning checkpoints.

Given a sequential CL run directory containing ordered stage folders
(01_safety .. 06_code) with intermediate `checkpoint_step*` and `checkpoint_final`
snapshots (each containing `training_state.json`), computes exact bias-corrected
step-interval EMA models for multiple per-100-step decay rates `beta` in a single
streaming pass over disk:

    gamma = beta ** (1 / 100)                              (per-step decay)
    tilde_w_k = (1 - gamma ** ds_k) * gamma ** (S - s_k)   (ds_k = s_k - s_{k-1})
    w_k = tilde_w_k / (1 - gamma ** S)                     (sum_k w_k = 1)
    (when beta == 1.0, w_k = ds_k / S, exact step-weighted trajectory SWA)

Supports two trajectory modes:
  - full: each checkpoint has `model4inference/` (full weights).
  - lora: each checkpoint has `adapter/adapter_model.safetensors` (+ `adapter_config.json`),
          accumulated directly in full weight space via exact
          Delta_W_k = (lora_alpha / r) * (B_k @ A_k), then added to base weights once.
          Non-LoRA weights saved in adapters (e.g., Llama resized embeddings) are
          EMA-averaged directly; frozen weights are copied from the reference model.

Output layout (compatible with scripts/eval/sbatch_eval_*.sh):
    <out_root>/<name>_ema_b<beta>/checkpoint_final/model4inference/model.safetensors
    <out_root>/<name>_ema_b<beta>/merge_info.json
"""
import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WEIGHT_INDEX = "model.safetensors.index.json"
DEFAULT_STAGES = [
    "01_safety",
    "02_math",
    "03_function_call",
    "04_translation",
    "05_planning",
    "06_code",
]


def resolve_dir(path_or_id: str) -> Path:
    p = Path(path_or_id)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(
        snapshot_download(
            repo_id=path_or_id,
            allow_patterns=["*.json", "*.safetensors"],
            local_files_only=True,
        )
    )


class Checkpoint:
    """Lazy tensor reader for a (possibly sharded) safetensors checkpoint."""

    def __init__(self, path: Path):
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

    def keys(self) -> List[str]:
        return sorted(self.weight_map.keys())

    def iter_tensors(self):
        """Yield (key, tensor) grouped by shard file for sequential disk I/O."""
        by_file: Dict[str, List[str]] = {}
        for k, fname in self.weight_map.items():
            by_file.setdefault(fname, []).append(k)
        for fname in sorted(by_file):
            with safe_open(str(self.path / fname), "pt", device="cpu") as f:
                for k in sorted(by_file[fname]):
                    yield k, f.get_tensor(k)


def copy_meta(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != WEIGHT_INDEX:
            shutil.copy2(f, dst / f.name)


def discover_trajectory(run_dir: Path, stages: List[str], mode: str) -> List[Dict]:
    """Discover ordered checkpoints and cumulative training steps across all stages."""
    entries = []
    cum_steps = 0
    for st in stages:
        st_dir = run_dir / st
        if not st_dir.is_dir():
            raise SystemExit(f"Missing stage dir: {st_dir}")
        step_ckpts = sorted(
            [c for c in st_dir.iterdir() if c.is_dir() and c.name.startswith("checkpoint_step")],
            key=lambda p: int(p.name.replace("checkpoint_step", "")),
        )
        final_ckpt = st_dir / "checkpoint_final"
        if not final_ckpt.is_dir():
            raise SystemExit(f"Missing checkpoint_final in {st_dir}")
        ordered = step_ckpts + [final_ckpt]

        stage_end_step = 0
        prev_local = 0
        for c in ordered:
            ts_path = c / "training_state.json"
            if not ts_path.is_file():
                raise SystemExit(f"Missing training_state.json: {ts_path}")
            gs = int(json.loads(ts_path.read_text())["global_step"])
            if gs <= prev_local:
                raise SystemExit(f"Non-increasing global_step in {c}: {gs} <= {prev_local}")
            prev_local = gs
            stage_end_step = gs
            global_cum = cum_steps + gs

            if mode == "full":
                payload = c / "model4inference"
                if not ((payload / "model.safetensors").is_file() or (payload / WEIGHT_INDEX).is_file()):
                    raise SystemExit(f"Missing safetensors in {payload}")
            elif mode == "lora":
                payload = c / "adapter"
                if not (payload / "adapter_model.safetensors").is_file():
                    raise SystemExit(f"Missing adapter_model.safetensors in {payload}")
            else:
                raise SystemExit(f"Unknown mode: {mode}")

            entries.append(
                {
                    "stage": st,
                    "ckpt": c.name,
                    "local_step": gs,
                    "cum_step": global_cum,
                    "path": payload,
                }
            )
        cum_steps += stage_end_step
    return entries


def compute_ema_weights(entries: List[Dict], beta_100: float) -> Tuple[List[float], Dict[str, float]]:
    """Compute exact bias-corrected step-interval EMA weights for per-100-step decay beta_100."""
    if not (0.0 < beta_100 <= 1.0):
        raise SystemExit(f"beta_100 must be in (0, 1], got {beta_100}")
    steps = [e["cum_step"] for e in entries]
    total_s = steps[-1]
    prev_s = 0
    ds_list = []
    for s in steps:
        ds = s - prev_s
        if ds <= 0:
            raise SystemExit(f"Non-positive step delta at step {s}")
        ds_list.append(ds)
        prev_s = s

    if beta_100 == 1.0:
        weights = [ds / total_s for ds in ds_list]
    else:
        gamma = beta_100 ** (1.0 / 100.0)
        denom = 1.0 - (gamma ** total_s)
        raw = [(1.0 - (gamma ** ds)) * (gamma ** (total_s - s)) for s, ds in zip(steps, ds_list)]
        weights = [r / denom for r in raw]
        # Renormalize to eliminate tiny fp64 rounding drift
        wsum = sum(weights)
        weights = [w / wsum for w in weights]

    stage_weights: Dict[str, float] = {}
    for e, w in zip(entries, weights):
        stage_weights[e["stage"]] = stage_weights.get(e["stage"], 0.0) + w
    return weights, stage_weights


def beta_tag(beta: float) -> str:
    return f"ema_b{beta:g}"


@torch.no_grad()
def run_full_ema(
    entries: List[Dict],
    betas: List[float],
    weights_by_beta: Dict[float, List[float]],
    out_root: Path,
    name: str,
    stage_weights_by_beta: Dict[float, Dict[str, float]],
):
    ref_dir = entries[-1]["path"]
    ref_ckpt = Checkpoint(ref_dir)
    keys = ref_ckpt.keys()

    dtypes: Dict[str, torch.dtype] = {}
    accum: Dict[float, Dict[str, torch.Tensor]] = {b: {} for b in betas}

    for idx, entry in enumerate(entries):
        t_ckpt = time.time()
        ck = Checkpoint(entry["path"])
        if ck.keys() != keys:
            raise SystemExit(f"Key mismatch in {entry['path']}")
        for k, tensor in ck.iter_tensors():
            if idx == 0:
                dtypes[k] = tensor.dtype
            tf = tensor.float()
            for b in betas:
                w = weights_by_beta[b][idx]
                if idx == 0:
                    accum[b][k] = tf * w
                else:
                    accum[b][k].add_(tf, alpha=w)
            del tf, tensor
        if (idx + 1) % 7 == 0 or idx == len(entries) - 1:
            print(
                f"  [full] scanned {idx + 1}/{len(entries)} "
                f"({entry['stage']}/{entry['ckpt']}, cum_step={entry['cum_step']}, "
                f"{time.time() - t_ckpt:.1f}s)",
                flush=True,
            )

    for b in betas:
        tag = beta_tag(b)
        dst = out_root / f"{name}_{tag}" / "checkpoint_final" / "model4inference"
        copy_meta(ref_dir, dst)
        state = {}
        for k in keys:
            t = accum[b].pop(k)
            state[k] = t.to(dtypes[k]).contiguous()
            del t
        tmp = dst / "model.safetensors.tmp"
        save_file(state, str(tmp), metadata={"format": "pt"})
        tmp.replace(dst / "model.safetensors")
        del state
        gc.collect()
        write_merge_info(
            dst.parent.parent / "merge_info.json",
            mode="full",
            beta=b,
            base=None,
            entries=entries,
            weights=weights_by_beta[b],
            stage_weights=stage_weights_by_beta[b],
        )
        print(f"written {dst} ({len(keys)} tensors)", flush=True)


@torch.no_grad()
def run_lora_ema(
    base_dir: Path,
    entries: List[Dict],
    betas: List[float],
    weights_by_beta: Dict[float, List[float]],
    out_root: Path,
    name: str,
    stage_weights_by_beta: Dict[float, Dict[str, float]],
    verify_final: bool = True,
):
    ref_m4i = entries[-1]["path"].parent / "model4inference"
    if not ref_m4i.is_dir():
        raise SystemExit(f"Missing reference model4inference: {ref_m4i}")
    ref_ckpt = Checkpoint(ref_m4i)
    target_keys = ref_ckpt.keys()
    target_key_set = set(target_keys)

    base_ckpt = Checkpoint(base_dir)
    if set(base_ckpt.keys()) != target_key_set:
        raise SystemExit(f"Base keys differ from ref model4inference keys: {base_dir}")

    # Inspect first adapter config & keys
    cfg = json.loads((entries[0]["path"] / "adapter_config.json").read_text())
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = (alpha / (r ** 0.5)) if cfg.get("use_rslora", False) else (alpha / r)
    print(f"  [lora] r={r}, lora_alpha={alpha}, scaling={scaling:.4f}", flush=True)

    # Accumulators:
    #   delta_accum[b][k] stores weighted sum of Delta_W_t for LoRA target weights
    #   direct_accum[b][k] stores weighted sum of full tensors saved directly in adapter (e.g. resized embed_tokens)
    delta_accum: Dict[float, Dict[str, torch.Tensor]] = {b: {} for b in betas}
    direct_accum: Dict[float, Dict[str, torch.Tensor]] = {b: {} for b in betas}
    lora_target_keys: set = set()
    direct_target_keys: set = set()

    for idx, entry in enumerate(entries):
        t_ckpt = time.time()
        adp_file = entry["path"] / "adapter_model.safetensors"
        with safe_open(str(adp_file), "pt", device="cpu") as f:
            akeys = list(f.keys())
            # Pair lora_A / lora_B and identify non-LoRA tensors
            lora_stems = set()
            non_lora = []
            for ak in akeys:
                if ak.endswith(".lora_A.weight"):
                    lora_stems.add(ak[: -len(".lora_A.weight")])
                elif ak.endswith(".lora_B.weight"):
                    continue
                else:
                    non_lora.append(ak)

            for stem in sorted(lora_stems):
                # Strip PEFT prefix "base_model.model."
                if not stem.startswith("base_model.model."):
                    raise SystemExit(f"Unexpected LoRA key prefix: {stem}")
                tk = stem[len("base_model.model."):] + ".weight"
                if tk not in target_key_set:
                    raise SystemExit(f"LoRA target key {tk} not found in reference model4inference")
                lora_target_keys.add(tk)
                A = f.get_tensor(stem + ".lora_A.weight").float()
                B = f.get_tensor(stem + ".lora_B.weight").float()
                delta = (B @ A) * scaling
                for b in betas:
                    w = weights_by_beta[b][idx]
                    if tk not in delta_accum[b]:
                        delta_accum[b][tk] = delta * w
                    else:
                        delta_accum[b][tk].add_(delta, alpha=w)
                del A, B, delta

            for ak in sorted(non_lora):
                if not ak.startswith("base_model.model."):
                    raise SystemExit(f"Unexpected non-LoRA adapter key: {ak}")
                tk = ak[len("base_model.model."):]
                if tk not in target_key_set:
                    # e.g. lm_head.weight when tie_word_embeddings=True and model4inference only keeps embed_tokens
                    continue
                direct_target_keys.add(tk)
                T = f.get_tensor(ak).float()
                for b in betas:
                    w = weights_by_beta[b][idx]
                    if tk not in direct_accum[b]:
                        direct_accum[b][tk] = T * w
                    else:
                        direct_accum[b][tk].add_(T, alpha=w)
                del T

        if (idx + 1) % 7 == 0 or idx == len(entries) - 1:
            print(
                f"  [lora] scanned {idx + 1}/{len(entries)} "
                f"({entry['stage']}/{entry['ckpt']}, cum_step={entry['cum_step']}, "
                f"{time.time() - t_ckpt:.1f}s)",
                flush=True,
            )

    print(
        f"  [lora] target_keys={len(target_keys)}: "
        f"lora={len(lora_target_keys)}, direct_adapter={len(direct_target_keys)}, "
        f"frozen={len(target_keys) - len(lora_target_keys) - len(direct_target_keys)}",
        flush=True,
    )

    # Load base/ref tensors once and build + save each beta model sequentially
    # Keep frozen tensors from ref_m4i (preserves dtype & any tied/resized shapes identically)
    base_for_lora: Dict[str, Tuple[torch.Tensor, torch.dtype]] = {}
    for k, tensor in base_ckpt.iter_tensors():
        if k in lora_target_keys:
            base_for_lora[k] = (tensor.float(), tensor.dtype)
        del tensor

    ref_frozen: Dict[str, torch.Tensor] = {}
    direct_dtypes: Dict[str, torch.dtype] = {}
    for k, tensor in ref_ckpt.iter_tensors():
        if k in direct_target_keys:
            direct_dtypes[k] = tensor.dtype
        elif k not in lora_target_keys:
            ref_frozen[k] = tensor
        del tensor

    # Optional sanity check on final adapter vs ref_m4i for 1 linear weight
    if verify_final and lora_target_keys:
        sample_k = sorted(lora_target_keys)[0]
        stem = "base_model.model." + sample_k[: -len(".weight")]
        with safe_open(str(entries[-1]["path"] / "adapter_model.safetensors"), "pt", device="cpu") as f:
            A = f.get_tensor(stem + ".lora_A.weight").float()
            B = f.get_tensor(stem + ".lora_B.weight").float()
        recon = (base_for_lora[sample_k][0] + (B @ A) * scaling).to(base_for_lora[sample_k][1])
        ref_t = None
        for k, t in ref_ckpt.iter_tensors():
            if k == sample_k:
                ref_t = t
                break
        max_diff = float((recon.float() - ref_t.float()).abs().max())
        print(f"  [lora verify] {sample_k} max_abs_diff vs final model4inference = {max_diff:.6e}", flush=True)
        if max_diff > 5e-2:
            raise SystemExit(f"LoRA reconstruction mismatch on {sample_k}: max_abs_diff={max_diff}")

    for b in betas:
        tag = beta_tag(b)
        dst = out_root / f"{name}_{tag}" / "checkpoint_final" / "model4inference"
        copy_meta(ref_m4i, dst)
        state: Dict[str, torch.Tensor] = {}
        for k in target_keys:
            if k in lora_target_keys:
                base_f, dtype = base_for_lora[k]
                delta = delta_accum[b].pop(k)
                state[k] = (base_f + delta).to(dtype).contiguous()
                del delta
            elif k in direct_target_keys:
                t = direct_accum[b].pop(k)
                state[k] = t.to(direct_dtypes[k]).contiguous()
                del t
            else:
                state[k] = ref_frozen[k].contiguous()
        tmp = dst / "model.safetensors.tmp"
        save_file(state, str(tmp), metadata={"format": "pt"})
        tmp.replace(dst / "model.safetensors")
        del state
        gc.collect()
        write_merge_info(
            dst.parent.parent / "merge_info.json",
            mode="lora",
            beta=b,
            base=str(base_dir),
            entries=entries,
            weights=weights_by_beta[b],
            stage_weights=stage_weights_by_beta[b],
            extra={"lora_r": r, "lora_alpha": alpha, "lora_scaling": scaling,
                   "n_lora_keys": len(lora_target_keys), "n_direct_keys": len(direct_target_keys)},
        )
        print(f"written {dst} ({len(target_keys)} tensors)", flush=True)


def write_merge_info(
    path: Path,
    mode: str,
    beta: float,
    base,
    entries: List[Dict],
    weights: List[float],
    stage_weights: Dict[str, float],
    extra: Dict = None,
):
    gamma = 1.0 if beta == 1.0 else beta ** (1.0 / 100.0)
    half_life = None if beta == 1.0 else float(-torch.log(torch.tensor(2.0)).item() / torch.log(torch.tensor(gamma)).item())
    info = {
        "method": beta_tag(beta),
        "mode": mode,
        "beta_100": beta,
        "gamma_per_step": gamma,
        "half_life_steps": half_life,
        "total_steps": entries[-1]["cum_step"],
        "num_checkpoints": len(entries),
        "base": base,
        "stage_weights": stage_weights,
        "checkpoints": [
            {
                "stage": e["stage"],
                "ckpt": e["ckpt"],
                "cum_step": e["cum_step"],
                "weight": w,
                "path": str(e["path"]),
            }
            for e, w in zip(entries, weights)
        ],
    }
    if extra:
        info.update(extra)
    path.write_text(json.dumps(info, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "lora"], required=True)
    ap.add_argument("--run_dir", type=Path, required=True, help="CL run root containing 01_safety .. 06_code")
    ap.add_argument("--base", default=None, help="Base model dir or HF id (required for --mode lora)")
    ap.add_argument("--out_root", type=Path, required=True)
    ap.add_argument("--name", required=True, help="Output prefix, e.g. llama3b")
    ap.add_argument("--betas", nargs="+", type=float, default=[0.9, 0.95, 0.99],
                    help="Per-100-step EMA decay rates in (0, 1]")
    ap.add_argument("--stages", nargs="+", default=DEFAULT_STAGES)
    ap.add_argument("--dry_run", action="store_true", help="Print discovered trajectory and weights without merging")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output models")
    args = ap.parse_args()

    if args.mode == "lora" and not args.base:
        raise SystemExit("--base is required for --mode lora")

    entries = discover_trajectory(args.run_dir, args.stages, args.mode)
    weights_by_beta: Dict[float, List[float]] = {}
    stage_weights_by_beta: Dict[float, Dict[str, float]] = {}
    for b in args.betas:
        w, sw = compute_ema_weights(entries, b)
        weights_by_beta[b] = w
        stage_weights_by_beta[b] = sw

    print(f"=== Trajectory EMA [{args.mode}] {args.name}: {len(entries)} ckpts, total_steps={entries[-1]['cum_step']} ===", flush=True)
    for b in args.betas:
        sw_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in stage_weights_by_beta[b].items())
        gamma = 1.0 if b == 1.0 else b ** (1.0 / 100.0)
        print(f"  beta_100={b:g} (gamma={gamma:.6f}) -> {sw_str}", flush=True)

    if args.dry_run:
        return

    # Filter out already-finished betas unless --force
    pending_betas = []
    for b in args.betas:
        out_file = args.out_root / f"{args.name}_{beta_tag(b)}" / "checkpoint_final" / "model4inference" / "model.safetensors"
        if out_file.is_file() and not args.force:
            print(f"skip existing: {out_file}", flush=True)
        else:
            pending_betas.append(b)
    if not pending_betas:
        print("all requested betas already exist; nothing to do.", flush=True)
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    lock = args.out_root / f".lock_ema_{args.name}"
    try:
        lock.mkdir()
    except FileExistsError:
        print(f"skip: {lock} exists (running or failed earlier; remove manually to retry)", flush=True)
        return
    (lock / "owner").write_text(f"{os.environ.get('SLURM_JOB_ID', 'local')} {time.strftime('%F %T')}\n")

    t0 = time.time()
    try:
        if args.mode == "full":
            run_full_ema(entries, pending_betas, weights_by_beta, args.out_root, args.name, stage_weights_by_beta)
        else:
            base_dir = resolve_dir(args.base)
            run_lora_ema(base_dir, entries, pending_betas, weights_by_beta, args.out_root, args.name, stage_weights_by_beta)
    except Exception:
        shutil.rmtree(lock, ignore_errors=True)
        raise
    else:
        # Remove lock on clean success so adding new betas later works seamlessly
        shutil.rmtree(lock, ignore_errors=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
