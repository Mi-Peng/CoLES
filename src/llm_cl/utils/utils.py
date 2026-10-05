import os
import json
import logging
from omegaconf import OmegaConf

import accelerate

logger = logging.getLogger(__name__)


def setup_output(cfg, accelerator):
    process_outputdir = [cfg.output_dir]
    accelerate.utils.broadcast_object_list(process_outputdir, from_process=0)
    cfg.output_dir = process_outputdir[0]
    if accelerator.is_main_process:
        os.makedirs(cfg.output_dir, exist_ok=False)
        OmegaConf.save(config=cfg, f=os.path.join(cfg.output_dir, f"config_{cfg.run_id}.yaml"))
    accelerator.wait_for_everyone()


def save_checkpoint(
    accelerator, model, tokenizer, save_dir, training_state = {}, 
    save_accelerator_state: bool = False,
):
    accelerator.wait_for_everyone()
    # accelerator state information
    if save_accelerator_state:
        accelerator_state_path = os.path.join(save_dir, "accelerator_state")
        accelerator.save_state(accelerator_state_path)
        logger.info(f"Accelerator state saved into {accelerator_state_path}")
    
    # save model and training state
    if accelerator.is_main_process:
        # model and tokenizer for further inference
        model4inference_path = os.path.join(save_dir, "model4inference")
        tokenizer.save_pretrained(model4inference_path)

        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(
            model4inference_path,
            safe_serialization=True
        )
        logger.info(f"Model(including tokenizer) for inference saved into {model4inference_path}")

        # training state information
        training_state_path = os.path.join(save_dir, "training_state.json")
        with open(training_state_path, "w", encoding="utf-8") as f:
            json.dump(training_state, f, indent=4)
        logger.info(f"Training State information saved into {training_state_path}")
    accelerator.wait_for_everyone()