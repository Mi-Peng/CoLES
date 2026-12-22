"""Representation Effective Rank and Dormant Neuron probe on answer tokens.

Single forward pass (torch.no_grad(), float32 weights/activations, float64 streaming accumulators)
over each task's test set (exact same datasets, templates, and answer-token masks as
length-normalized-plasticity.py).

For every layer l = 0..L-1 and the final post-RMSNorm representation (right before lm_head),
evaluated strictly at the causal positions predicting answer tokens (labels[:, 1:] != -100):
  1. Dormant neuron scores (Sokar et al., ICML 2023) on SwiGLU MLP intermediate activations
     a = input to layer.mlp.down_proj:
         mean_abs[l, i] = E_t[ |a_{l,i}(t)| ]
         s[l, i]        = mean_abs[l, i] / mean_j(mean_abs[l, j])
     Full s[l, i] and mean_abs[l, i] arrays are saved in <out_dir>/rep_plasticity_<task>.npz
     so arbitrary threshold sweeps can be plotted offline.
  2. Representation Effective Rank (Roy & Vetterli 2007; Kumar et al. 2021) via streaming Gram
     matrices G_l = (1/M) H_l^T H_l and mean-centered covariance Sigma_l = G_l - mu_l mu_l^T:
       - erank        : exp( -sum_i p_i log p_i ),  p_i = sigma_i / sum_j sigma_j
       - erank_sq     : exp( -sum_i q_i log q_i ),  q_i = sigma_i^2 / sum_j sigma_j^2
       - stable_rank  : sum_i sigma_i^2 / sigma_1^2
       - srank_99     : smallest k capturing >= 99% of total variance (sum sigma_i^2)

Usage:
    python -m llm_cl.workstation.gradient_probe.erank_dormant_plasticity \
        MODEL OUT_DIR --tasks safety math function_call translation planning code --batch_size 16
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_cl.data.preprocess import encode, load_prompt_config
# The LNP module name contains hyphens, so load it through importlib.
from importlib import import_module

_lnp = import_module("llm_cl.workstation.gradient_probe.length-normalized-plasticity")
LOADERS = _lnp.LOADERS
MAX_SEQ_LENGTH = _lnp.MAX_SEQ_LENGTH
TASKS = _lnp.TASKS

TAUS = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2)


def spectrum_metrics(gram_mean: torch.Tensor, mean_vec: torch.Tensor = None):
    """Compute singular values (descending) and rank metrics from (1/M) H^T H."""
    mat = gram_mean.to(dtype=torch.float64)
    if mean_vec is not None:
        mu = mean_vec.to(dtype=torch.float64)
        mat = mat - torch.outer(mu, mu)
    mat = 0.5 * (mat + mat.T)
    eigvals = torch.linalg.eigvalsh(mat).clamp_(min=0.0)
    lam = torch.flip(eigvals, dims=[0]).cpu().numpy()  # descending sigma_i^2
    sig = np.sqrt(lam)

    sig_sum = float(sig.sum())
    if sig_sum > 0.0:
        p = sig[sig > 0.0] / sig_sum
        erank = float(math.exp(-float(np.sum(p * np.log(p)))))
    else:
        erank = 0.0

    lam_sum = float(lam.sum())
    if lam_sum > 0.0 and lam[0] > 0.0:
        q = lam[lam > 0.0] / lam_sum
        erank_sq = float(math.exp(-float(np.sum(q * np.log(q)))))
        stable_rank = float(lam_sum / lam[0])
        cum = np.cumsum(lam) / lam_sum
        srank_99 = int(np.searchsorted(cum, 0.99) + 1)
    else:
        erank_sq, stable_rank, srank_99 = 0.0, 0.0, 0

    return sig.astype(np.float32), {
        "erank": erank,
        "erank_sq": erank_sq,
        "stable_rank": stable_rank,
        "srank_99": srank_99,
    }


def dormant_summary(s_matrix: np.ndarray):
    """s_matrix: [L, H_mlp] normalized per-layer neuron scores."""
    overall = {}
    per_layer = {}
    for tau in TAUS:
        key = f"tau_{tau:g}"
        mask = s_matrix <= tau
        overall[key] = float(mask.mean())
        per_layer[key] = [float(x) for x in mask.mean(axis=1)]
    return overall, per_layer


def encode_task(task: str, tokenizer, template):
    rows = LOADERS[task]()
    encoded = []
    dropped = 0
    for row in rows:
        enc = encode(dict(row), tokenizer, MAX_SEQ_LENGTH, prompt_template=template)
        if enc["was_truncated"]:
            dropped += 1
            continue
        ans_cnt = sum(1 for t in enc["labels"] if t != -100)
        if ans_cnt == 0:
            continue
        encoded.append((enc["input_ids"], enc["labels"]))
    # Sort by sequence length to minimize padding overhead
    encoded.sort(key=lambda x: len(x[0]))
    return encoded, dropped


@torch.no_grad()
def run_task(model, tokenizer, task: str, template, batch_size: int, out_dir: Path, overwrite: bool):
    summary_path = out_dir / f"rep_plasticity_{task}.summary.json"
    npz_path = out_dir / f"rep_plasticity_{task}.npz"
    if not overwrite and summary_path.exists() and npz_path.exists():
        print(f"[SKIP] {task}: {summary_path} and {npz_path} already exist.", flush=True)
        return

    t0 = time.time()
    encoded, dropped = encode_task(task, tokenizer, template)
    print(f"[{task}] {len(encoded)} examples (dropped={dropped}), batch_size={batch_size}", flush=True)

    layers = model.model.layers
    num_layers = len(layers)
    hidden_dim = model.config.hidden_size
    mlp_dim = model.config.intermediate_size
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Streaming accumulators on GPU (float64)
    mlp_abs_sum = torch.zeros((num_layers, mlp_dim), dtype=torch.float64, device=device)
    layer_gram = torch.zeros((num_layers, hidden_dim, hidden_dim), dtype=torch.float64, device=device)
    layer_sum = torch.zeros((num_layers, hidden_dim), dtype=torch.float64, device=device)
    final_gram = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float64, device=device)
    final_sum = torch.zeros((hidden_dim,), dtype=torch.float64, device=device)

    state = {"ans_mask": None}
    hooks = []

    def make_mlp_hook(layer_idx: int):
        def _pre_hook(_mod, inputs):
            a = inputs[0]  # [B, S, H_mlp]
            mask = state["ans_mask"]  # [B, S-1]
            a_ans = a[:, :-1, :][mask]
            if a_ans.numel() > 0:
                mlp_abs_sum[layer_idx].add_(a_ans.abs().sum(dim=0, dtype=torch.float64))
        return _pre_hook

    def make_layer_hook(layer_idx: int):
        def _fwd_hook(_mod, _inputs, outputs):
            h = outputs[0] if isinstance(outputs, tuple) else outputs  # [B, S, D]
            mask = state["ans_mask"]
            h_ans = h[:, :-1, :][mask]
            if h_ans.numel() > 0:
                h64 = h_ans.to(dtype=torch.float64)
                layer_gram[layer_idx].addmm_(h64.T, h64)
                layer_sum[layer_idx].add_(h64.sum(dim=0))
        return _fwd_hook

    def _final_norm_hook(_mod, _inputs, outputs):
        z = outputs[0] if isinstance(outputs, tuple) else outputs
        mask = state["ans_mask"]
        z_ans = z[:, :-1, :][mask]
        if z_ans.numel() > 0:
            z64 = z_ans.to(dtype=torch.float64)
            final_gram.addmm_(z64.T, z64)
            final_sum.add_(z64.sum(dim=0))

    for l_idx, layer in enumerate(layers):
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_mlp_hook(l_idx)))
        hooks.append(layer.register_forward_hook(make_layer_hook(l_idx)))
    hooks.append(model.model.norm.register_forward_hook(_final_norm_hook))

    total_ans_tokens = 0
    try:
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            max_len = max(len(ids) for ids, _ in batch)
            bsz = len(batch)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
            for bi, (ids, labs) in enumerate(batch):
                L = len(ids)
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                attention_mask[bi, :L] = 1
                labels[bi, :L] = torch.tensor(labs, dtype=torch.long, device=device)

            ans_mask = labels[:, 1:] != -100
            state["ans_mask"] = ans_mask
            total_ans_tokens += int(ans_mask.sum().item())

            model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

            if (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(encoded):
                print(
                    f"  [{task}] {min(start + batch_size, len(encoded))}/{len(encoded)} "
                    f"({total_ans_tokens:,} ans tokens, {time.time() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        for h in hooks:
            h.remove()

    # Finalize dormant neuron scores s[l, i]
    mean_abs = (mlp_abs_sum / total_ans_tokens).cpu().numpy()  # [L, H_mlp]
    layer_means = mean_abs.mean(axis=1, keepdims=True)
    s_matrix = np.divide(mean_abs, layer_means, out=np.zeros_like(mean_abs), where=layer_means > 0)
    dorm_overall, dorm_per_layer = dormant_summary(s_matrix)

    # Finalize Effective Rank metrics across layers and final_norm
    final_g_mean = final_gram / total_ans_tokens
    final_mu = final_sum / total_ans_tokens
    sig_final, m_final = spectrum_metrics(final_g_mean, None)
    sig_final_c, m_final_c = spectrum_metrics(final_g_mean, final_mu)

    sig_layers = np.zeros((num_layers, hidden_dim), dtype=np.float32)
    sig_layers_c = np.zeros((num_layers, hidden_dim), dtype=np.float32)
    layer_metrics = []
    layer_metrics_c = []
    for l_idx in range(num_layers):
        g_m = layer_gram[l_idx] / total_ans_tokens
        mu_l = layer_sum[l_idx] / total_ans_tokens
        s_l, ml = spectrum_metrics(g_m, None)
        s_lc, mlc = spectrum_metrics(g_m, mu_l)
        sig_layers[l_idx] = s_l
        sig_layers_c[l_idx] = s_lc
        layer_metrics.append(ml)
        layer_metrics_c.append(mlc)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        s_i=s_matrix.astype(np.float32),
        mean_abs=mean_abs.astype(np.float32),
        singular_values_final=sig_final,
        singular_values_final_centered=sig_final_c,
        singular_values_layers=sig_layers,
        singular_values_layers_centered=sig_layers_c,
    )

    summary = {
        "model": str(model.name_or_path),
        "task": task,
        "dtype": "float32",
        "token_scope": "answer_tokens_shifted",
        "max_seq_length": MAX_SEQ_LENGTH,
        "num_samples": len(encoded),
        "dropped_too_long": dropped,
        "total_answer_tokens": total_ans_tokens,
        "num_layers": num_layers,
        "hidden_size": hidden_dim,
        "intermediate_size": mlp_dim,
        "final_norm_raw": m_final,
        "final_norm_centered": m_final_c,
        "mean_layer_raw": {
            k: float(np.mean([m[k] for m in layer_metrics])) for k in ("erank", "erank_sq", "stable_rank", "srank_99")
        },
        "mean_layer_centered": {
            k: float(np.mean([m[k] for m in layer_metrics_c])) for k in ("erank", "erank_sq", "stable_rank", "srank_99")
        },
        "per_layer_raw": layer_metrics,
        "per_layer_centered": layer_metrics_c,
        "dormant_overall": dorm_overall,
        "dormant_per_layer": dorm_per_layer,
        "npz_file": npz_path.name,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[DONE] {task}: final_erank={m_final['erank']:.2f} (centered={m_final_c['erank']:.2f}), "
        f"dormant(tau=0.025)={dorm_overall['tau_0.025']*100:.2f}%, "
        f"dormant(tau=0.1)={dorm_overall['tau_0.1']*100:.2f}% ({summary['elapsed_sec']}s)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="Checkpoint path or HF model id")
    ap.add_argument("out_dir", help="Output directory (e.g. .../ablation)")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    prompt_cfg = load_prompt_config()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    model.name_or_path = args.model

    out_dir = Path(args.out_dir)
    for task in args.tasks:
        template = prompt_cfg[f"hfpengmi0041/cl-{task}"]
        run_task(model, tokenizer, task, template, args.batch_size, out_dir, args.overwrite)


if __name__ == "__main__":
    main()
