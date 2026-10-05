import torch

from llm_cl.solver.optimizer import OPTIMIZER_REGISTRY

@OPTIMIZER_REGISTRY.register("adamw")
class AdamW(torch.optim.AdamW):
    @staticmethod
    def default_param_groups(model, cfg):
        no_decay = ["norm", "bias"]

        param_groups = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": cfg.optimizer.kwargs.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            }
        ]
        return param_groups