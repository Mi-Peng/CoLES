import logging
from llm_cl.utils import Registry

logger = logging.getLogger(__name__)

OPTIMIZER_REGISTRY = Registry("Optimizer")

def get_optimizer(model, cfg):
    opt_cls = OPTIMIZER_REGISTRY.get(cfg.optimizer.name)
    opt_kwargs = cfg.optimizer.kwargs

    # Get `param_groups`: 
    if not hasattr(opt_cls, "default_param_groups"):
        logger.warning(
            f"Optimizer {name} doesn't have `default_param_groups` method."
            f"The model parameters will be passed as a single flat group."
        )
        param_groups = model.parameters()
    else:
        param_groups = opt_cls.default_param_groups(model, cfg)

    return opt_cls(param_groups, **opt_kwargs)