import math
from torch.optim.lr_scheduler import LambdaLR

from llm_cl.utils import Registry
LR_SCHEDULER_REGISTRY = Registry("lr_scheduler")



@LR_SCHEDULER_REGISTRY.register("linear")
def linear_lr_scheduler(optimizer, total_steps, warmup_steps, min_factor=0):

    def _linear_lambda(current_step, warmup_steps, total_steps, min_factor):
        if current_step > total_steps:
            return min_factor
        # Warmup Phase(Linear)
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        # Linear Decay Phase
        else:
            decay_steps = total_steps - warmup_steps
            current_decay_step = current_step - warmup_steps
            decay_factor = float(current_decay_step) / float(max(1, decay_steps))
            return 1.0 - (1.0 - min_factor) * decay_factor

    lr_scheduler = LambdaLR(
        optimizer,
        lambda step: _linear_lambda(step, warmup_steps, total_steps, min_factor)
    )
    return lr_scheduler



@LR_SCHEDULER_REGISTRY.register("cosine")
def cosine_lr_scheduler(optimizer, total_steps, warmup_steps, min_factor=0):

    def _cosine_lambda(current_step, warmup_steps, total_steps, min_factor):
        if current_step > total_steps:
            return min_factor
        # Warmup Phase(Linear)
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine Decay Phase
        else:
            decay_steps = total_steps - warmup_steps
            current_decay_step = current_step - warmup_steps
            cosine_decay = 0.5 * (1 + math.cos(math.pi * current_decay_step / decay_steps))
            decayed = (1 - min_factor) * cosine_decay + min_factor
            return decayed

    lr_scheduler = LambdaLR(
        optimizer,
        lambda step: _cosine_lambda(step, warmup_steps, total_steps, min_factor)
    )
    return lr_scheduler


@LR_SCHEDULER_REGISTRY.register("constant")
def constant_lr_scheduler(optimizer, total_steps, warmup_steps, min_factor=0):
    def _constant_lambda(current_step, warmup_steps, total_steps, min_factor):
        if current_step > total_steps:
            return min_factor
        # Warmup Phase(Linear)
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        # Constant Phase
        else:
            return 1.0

    lr_scheduler = LambdaLR(
        optimizer,
        lambda step: _constant_lambda(step, warmup_steps, total_steps, min_factor)
    )
    return lr_scheduler


def get_scheduler(optimizer, total_steps, warmup_steps, cfg):
    name = cfg.scheduler.name
    min_factor = cfg.scheduler.get("min_factor", 0)
    return LR_SCHEDULER_REGISTRY.get(name)(optimizer, total_steps, warmup_steps, min_factor)