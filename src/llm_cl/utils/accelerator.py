import glob
import json
import logging
import os
from datetime import timedelta

import torch
import accelerate

logger = logging.getLogger(__name__)

class AcceleratorSession:
    def __init__(
        self,
        gradient_accumulation_steps: int,
    ):
        # initalize the hyper-parameters
        self.gradient_accumulation_steps = gradient_accumulation_steps

        # instantiation accelerator
        self.accelerator = None

    def __enter__(self):
        timeout_kwargs = accelerate.utils.InitProcessGroupKwargs(
            timeout=timedelta(seconds=1800)
        )
        accelerator_dataloader_config = accelerate.DataLoaderConfiguration(
            use_seedable_sampler=True,
        )

        # instantiation accelerator
        self.accelerator = accelerate.Accelerator(
            dataloader_config=accelerator_dataloader_config,
            kwargs_handlers=[timeout_kwargs],
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision="bf16",
        )
        return self.accelerator
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            return False
        # destroy the process group
        if torch.distributed.is_initialized():
            self.accelerator.wait_for_everyone() 
            torch.distributed.destroy_process_group()



def save_accelerate_config(cfg, accelerator):
    """Record the active Accelerate / DeepSpeed config into `output_dir/accelerate_config.json`."""
    if not accelerator.is_main_process:
        return
    state = accelerator.state
    ds_plugin = getattr(state, "deepspeed_plugin", None)
    ds_config_file = os.environ.get("ACCELERATE_DEEPSPEED_CONFIG_FILE")
    acc_config_file = os.environ.get("ACCELERATE_CONFIG_FILE")
    if not acc_config_file and ds_config_file:
        acc_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "accelerate")
        matches = []
        for path in sorted(glob.glob(os.path.join(acc_dir, "*.yaml"))):
            try:
                with open(path, "r") as f:
                    if ds_config_file in f.read():
                        matches.append(path)
            except OSError:
                pass
        if len(matches) == 1:
            acc_config_file = matches[0]
    info = {
        "accelerate_config_file": acc_config_file,
        "accelerate_config_name": os.path.splitext(os.path.basename(acc_config_file))[0] if acc_config_file else None,
        "deepspeed_config_file": ds_config_file,
        "distributed_type": str(state.distributed_type),
        "num_processes": state.num_processes,
        "mixed_precision": str(state.mixed_precision),
        "deepspeed_config": getattr(ds_plugin, "deepspeed_config", None) if ds_plugin is not None else None,
    }
    out_path = os.path.join(cfg.output_dir, "accelerate_config.json")
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2, default=str)
    logger.info(
        f"Saved accelerate config to {out_path} "
        f"(accelerate_config={info['accelerate_config_name']}, deepspeed_config_file={ds_config_file})."
    )
