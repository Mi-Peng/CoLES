from collections import defaultdict
import math
import torch
from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam

from llm_cl.solver.optimizer import OPTIMIZER_REGISTRY

def zeropower_via_newtonschulz5(G, steps: int):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2 # batched Muon implementation by @scottjmaddox, and put into practice in the record by @YouJiacheng
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A # quintic computation strategy adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


@OPTIMIZER_REGISTRY.register("muon")
class Muon(MuonWithAuxAdam):
    @staticmethod
    def default_param_groups(model, cfg):
        # hyper-parameter setting
        base_lr = cfg.optimizer.kwargs.lr
        muon_lr = cfg.optimizer.kwargs.get("muon_lr", base_lr)
        adam_lr = cfg.optimizer.kwargs.get("adam_lr", base_lr)
        wd = cfg.optimizer.kwargs.weight_decay
        muon_wd = cfg.optimizer.kwargs.get("muon_weight_decay", wd)
        betas = tuple(cfg.optimizer.kwargs.betas)
        momentum = cfg.optimizer.kwargs.get("muon_momentum", 0.95)
        ns_method = cfg.optimizer.kwargs.get("ns_method", "gram")

        no_decay = ("norm", "bias")
        muon_by_cols, adam_decay_params, adam_no_decay_params = defaultdict(list), [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                p.use_muon = True          # key attribute
                muon_by_cols[p.shape[1]].append(p)
            else:
                p.use_muon = False
                if any(nd in name for nd in no_decay):
                    adam_no_decay_params.append(p)
                else:
                    adam_decay_params.append(p)

        param_groups = [
            {
                "params": adam_decay_params,
                "use_muon": False,
                "lr": adam_lr,
                "betas": betas,
                "weight_decay": wd,
            },
            {
                "params": adam_no_decay_params,
                "use_muon": False,
                "lr": adam_lr,
                "betas": betas,
                "weight_decay": 0.0,
            }
        ]
        for n_cols, plist in sorted(muon_by_cols.items()):
            r"""
            DeepSpeed uses the original Muon scaling, \sqrt{\max(1, m/n)}, where m and n
            are the numbers of rows and columns. The Moonlight variant scales by
            0.2 * \sqrt{\max(m, n)}:
            - if m >= n: original is \sqrt{m/n}, Moonlight is 0.2 * \sqrt{m}
            - if m <  n: original is 1,          Moonlight is 0.2 * \sqrt{n}
            In both cases, the Moonlight scale equals the original scale multiplied by
            0.2 * \sqrt{n}, which depends only on the column dimension n.
            """
            factor = 0.2 * math.sqrt(n_cols)
            param_groups.append({
                "params": plist,
                "use_muon": True,
                "lr": muon_lr * factor,
                "momentum": momentum,
                "weight_decay": muon_wd / factor,
                "ns_method": ns_method,
            })
            
        return [g for g in param_groups if g["params"]]

    def __init__(self, param_groups, **kwargs):
        super().__init__(param_groups, adam_optimizer=None, adam_w_mode=True)

