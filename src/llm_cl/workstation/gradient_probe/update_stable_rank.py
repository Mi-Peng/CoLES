"""How concentrated is one CL stage's weight update?  dW = W(end of stage) - W(end of previous stage).

Per hidden-layer weight matrix (every 2D weight in model.layers.*, i.e. the ones Muon updates):
    sigma1        largest singular value of dW (block subspace iteration)
    fro2          ||dW||_F^2, minus the expected bf16 rounding noise of the saved checkpoint (ulp^2 / 12 per entry;
                  the stage starts exactly at the saved previous weights, so only the end point is rounded)
    stable_rank   fro2 / sigma1^2   ("effective number of directions")
    cap           lr * 0.2 * sqrt(max(m, n)) * sum_t schedule(t): how far Muon can move along one direction if every
                  step pushes the same way with unit singular value (only meaningful for the Muon runs)
100k seq-full runs, stages 2-6.

    python update_stable_rank.py <model> <out.json>
"""
import json
import math
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

OUT = Path("/scratch/pawsey1015/pmi/llm_cl/output")
RUNS = {"AdamW": OUT / "cl_cosine", "Muon": OUT / "ablation/cl_muon_cosine",
        "Muon_plan2e-5": OUT / "ablation/cl_muon_plan2e-5_cosine"}
STEPS = {"02_math": 782, "03_function_call": 782, "04_translation": 782, "05_planning": 157, "06_code": 781}


def weights(stage):
    where = {}
    for f in sorted((stage / "checkpoint_final/model4inference").glob("*.safetensors")):
        h = safe_open(str(f), "pt")
        where.update({k: h for k in h.keys()})
    return where


def sigma1(d, k=16, iters=15):
    q = torch.linalg.qr(torch.randn(d.shape[1], k, generator=torch.Generator().manual_seed(0)))[0]
    for _ in range(iters):
        q = torch.linalg.qr(d.T @ (d @ q))[0]
    return torch.linalg.svdvals(d @ q)[0].item()


def main(model, out):
    rows = []
    for name, root in RUNS.items():
        run = next(p for p in sorted(root.glob(f"{model}_*")))
        stages = sorted(s for s in run.glob("0*") if re.fullmatch(r"0[1-6]_[a-z_]+", s.name))
        for prev, cur in zip(stages, stages[1:]):
            if name == "Muon_plan2e-5" and cur.name != "05_planning":
                continue
            a, b = weights(prev), weights(cur)
            checked = False
            for key in sorted(b):
                if not re.match(r"model\.layers\.\d+\..*(proj)\.weight$", key):
                    continue
                w = b[key].get_tensor(key).float()
                d = w - a[key].get_tensor(key).float()
                ulp = torch.exp2(torch.floor(torch.log2(w.abs().clamp_min(1e-30))) - 7)
                raw = d.pow(2).sum(dtype=torch.float64).item()
                noise = ulp.pow(2).sum(dtype=torch.float64).item() / 12
                s1 = sigma1(d)
                if not checked:
                    print(f"check {key}: subspace {s1:.6f} full svd {torch.linalg.svdvals(d)[0].item():.6f}", flush=True)
                    checked = True
                lr = 2e-5 if name == "Muon_plan2e-5" else 1e-5
                cap = lr * 0.2 * math.sqrt(max(d.shape)) * STEPS[cur.name] * 0.55
                rows.append({"opt": name, "stage": cur.name, "key": key, "shape": list(d.shape), "raw_fro2": raw,
                             "noise2": noise, "sigma1": s1, "cap": cap})
            r = [x for x in rows if x["opt"] == name and x["stage"] == cur.name]
            t = torch.tensor([[max(x["raw_fro2"] - x["noise2"], 0) / x["sigma1"] ** 2, x["raw_fro2"] / x["sigma1"] ** 2,
                               x["sigma1"], x["sigma1"] / x["cap"], x["noise2"] / x["raw_fro2"]] for x in r])
            med, mean = t.median(0).values.tolist(), t.mean(0).tolist()
            print(f"{model:9s}{name:14s}{cur.name:17s} n={len(r)} stable_rank median {med[0]:.1f} mean {mean[0]:.1f} (raw median {med[1]:.1f}) "
                  f"sigma1 median {med[2]:.4f} sigma1/cap {med[3]:.2f} noise share {med[4]:.2f}", flush=True)
    Path(out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
