import torch

from llm_cl.solver.optimizer import OPTIMIZER_REGISTRY

@OPTIMIZER_REGISTRY.register("adamw")
class AdamW(torch.optim.AdamW):
    @staticmethod
    def default_param_groups(model, cfg):
        no_decay = ["norm", "bias"]
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

        param_groups = [
            {
                "params": [p for n, p in params if not any(nd in n for nd in no_decay)],
                "weight_decay": cfg.optimizer.kwargs.weight_decay,
            },
            {
                "params": [p for n, p in params if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        return [g for g in param_groups if g["params"]]