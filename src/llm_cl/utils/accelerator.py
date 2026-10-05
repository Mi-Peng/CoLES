from datetime import timedelta

import torch
import accelerate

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
        # destroy the process group
        if torch.distributed.is_initialized():
            self.accelerator.wait_for_everyone() 
            torch.distributed.destroy_process_group()