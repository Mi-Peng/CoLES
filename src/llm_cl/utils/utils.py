import os
import json
import logging
from omegaconf import OmegaConf

import accelerate

logger = logging.getLogger(__name__)

def log_precision(accelerator, model, optimizer):
    """Dtypes of a trainable parameter, of DeepSpeed's master copy and of the Adam moments."""
    param = next(p for p in accelerator.unwrap_model(model).parameters() if p.requires_grad)
    info = {"param": str(param.dtype)}
    inner = getattr(optimizer, "optimizer", optimizer)          # DeepSpeed ZeRO optimizer, or the torch AdamW
    master = getattr(inner, "single_partition_of_fp32_groups", None)
    if master:
        info["deepspeed_master_weights"] = str(master[0].dtype)
    base = getattr(inner, "optimizer", inner)                   # the torch AdamW that holds the moments
    for group in base.param_groups:
        for p in group["params"]:
            state = base.state.get(p, {})
            if "exp_avg" in state:
                info["exp_avg"], info["exp_avg_sq"] = str(state["exp_avg"].dtype), str(state["exp_avg_sq"].dtype)
                break
        if "exp_avg" in info:
            break
    logger.info(f"Precision check after the first update: {info}")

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

def save_lora_checkpoint(
    accelerator,
    model,
    tokenizer,
    checkpoint_dir,
    progress,
    save_accelerator_state,
    *,
    save_embedding_layers,
):
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        adapter_dir = os.path.join(checkpoint_dir, "adapter")
        accelerator.unwrap_model(model).save_pretrained(
            adapter_dir,
            save_embedding_layers=save_embedding_layers,
        )
        tokenizer.save_pretrained(adapter_dir)
        with open(
            os.path.join(checkpoint_dir, "training_state.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(progress, f, indent=2)

    accelerator.wait_for_everyone()

    if save_accelerator_state:
        accelerator.save_state(os.path.join(checkpoint_dir, "accelerator_state"))

    accelerator.wait_for_everyone()

def save_training_checkpoint(
    cfg, accelerator, model, tokenizer, save_dir, training_state, *, use_lora, embedding_size, final,
):
    """Save a checkpoint for full fine-tuning or LoRA.

    Full fine-tuning: the whole model (save_checkpoint).
    LoRA: the adapter (save_lora_checkpoint), and for the final checkpoint also the adapter merged
    into the model in <save_dir>/model4inference, where full fine-tuning puts its model.
    """
    if not use_lora:
        save_checkpoint(accelerator, model, tokenizer, save_dir, training_state, cfg.save_accelerator_state)
        return
    save_lora_checkpoint(
        accelerator,
        model,
        tokenizer,
        save_dir,
        training_state,
        cfg.save_accelerator_state,
        save_embedding_layers=len(tokenizer) > embedding_size,
    )
    if final:
        if accelerator.is_main_process:
            export_dir = os.path.join(save_dir, "model4inference")
            merged_model = accelerator.unwrap_model(model).merge_and_unload()
            merged_model.save_pretrained(export_dir)
            tokenizer.save_pretrained(export_dir)
            logger.info(f"Merged model (including tokenizer) for inference saved into {export_dir}")
        accelerator.wait_for_everyone()
