import os
import json
import glob
import math
from omegaconf import OmegaConf

import torch
import accelerate
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
)

from llm_cl.configs import load_config
from llm_cl.data import load_prompt_config, save_prompt_config, preprocess_dataset
from llm_cl.solver import get_optimizer, get_scheduler
from llm_cl.utils import LoggingSession, AcceleratorSession, setup_output, save_training_checkpoint, log_precision, save_accelerate_config

import logging
logger = logging.getLogger(__name__)


def lora_enabled(cfg):
    lora_cfg = cfg.get("lora")
    return lora_cfg is not None and bool(lora_cfg.get("enable", False))


def add_lora(model, cfg, accelerator):
    """Wrap `model` with a LoRA adapter on all linear layers; only the adapter is trained.

    lora.init_adapter unset: a fresh adapter (r, alpha, dropout from cfg.lora).
    lora.init_adapter=<dir>: that saved adapter (e.g. the previous stage's checkpoint_final/adapter),
    trainable, so SeqLoRA keeps training one adapter across stages. `model` must be the same base
    model the adapter was trained on, with the same vocabulary size (pad token added before this).
    """
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    logger.info(f"LoRA config: {OmegaConf.to_container(cfg.lora)}")
    init_adapter = cfg.lora.get("init_adapter")
    use_rslora = bool(cfg.lora.get("use_rslora", False))
    if init_adapter:
        if not os.path.isfile(os.path.join(init_adapter, "adapter_config.json")):
            raise FileNotFoundError(f"lora.init_adapter has no adapter_config.json: {init_adapter}")
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        loaded = model.peft_config["default"]
        wanted = {
            "r": cfg.lora.r,
            "lora_alpha": cfg.lora.alpha,
            "lora_dropout": cfg.lora.dropout,
            "use_rslora": use_rslora,
        }
        mismatch = {k: (getattr(loaded, k), v) for k, v in wanted.items() if getattr(loaded, k) != v}
        if mismatch:   # the saved adapter decides; say so instead of silently ignoring cfg.lora
            logger.warning(f"Loaded adapter differs from cfg.lora (adapter, cfg): {mismatch}")
        logger.info(f"Continue training the LoRA adapter from {init_adapter}.")
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=cfg.lora.r,
                lora_alpha=cfg.lora.alpha,
                lora_dropout=cfg.lora.dropout,
                use_rslora=use_rslora,
                target_modules="all-linear",
                bias="none",
            ),
        )
    if accelerator.is_main_process:
        model.print_trainable_parameters()
    return model



def do_train(cfg, accelerator):
    use_lora = lora_enabled(cfg)
    logger.info(
        f"All information will be saved to {cfg.output_dir}.\n"
        f"Accelerator initialized with {accelerator.num_processes} processes. Rank:{accelerator.process_index}.\n"
        f"Fine-tuning: {'LoRA' if use_lora else 'Full SFT'}.\n"
        f"{'='*20} CONFIG {'='*20}\n"
        f"{OmegaConf.to_yaml(cfg)}\n"
        f"{'='*48}\n"
    )

    if cfg.seed is not None:
        accelerate.utils.set_seed(cfg.seed)
        logger.info(f"Seed set to {cfg.seed}.")

    # ==========================================
    # Tokenizer & Model Config
    # ==========================================
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.tokenizer.name_or_path,
        revision=cfg.tokenizer.revision,
        use_fast=cfg.tokenizer.use_fast,
        local_files_only=cfg.tokenizer.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name_or_path,
        revision=cfg.model.revision,
        attn_implementation=cfg.model.attn_implementation,
        dtype=torch.bfloat16,
        local_files_only=cfg.model.local_files_only,
    )
    if "pad_token" not in tokenizer.special_tokens_map:
        num_added_tokens = tokenizer.add_special_tokens({
            # "bos_token": "<s>",
            # "eos_token": "</s>",
            # "unk_token": "<unk>",
            "pad_token": "<pad>",
        })
        logger.info(f"Add {num_added_tokens} special token(s) to the tokenizer.")
    embeddings = model.get_input_embeddings()
    embedding_size = embeddings.weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
        logger.info(f"Resized token embeddings from {embedding_size} to {len(tokenizer)}.")
    if use_lora:
        model = add_lora(model, cfg, accelerator)
    if cfg.enable_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if use_lora:
            # the frozen embeddings give no gradient; without this the LoRA layers get none either
            model.enable_input_require_grads()
        logger.info("Gradient checkpointing enabled. Consume time for memory")

    # ==========================================
    # Dataset Config
    # ==========================================
    prompt_config = load_prompt_config()
    save_prompt_config(prompt_config, os.path.join(cfg.output_dir, "prompt_config.json"))
    dataloader = preprocess_dataset(
        cfg, tokenizer, accelerator, prompt_config,
    )

    # ==========================================
    # Optimizer Config
    # ==========================================
    optimizer = get_optimizer(model, cfg)
    logger.info(f"Optimizer:{optimizer}.")

    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )
    # ==========================================
    # LR Scheduler Config
    # ==========================================
    num_update_steps_per_epoch = math.ceil(len(dataloader) / cfg.accelerator_session.gradient_accumulation_steps)
    num_total_training_steps_for_scheduler = num_update_steps_per_epoch * cfg.num_train_epochs * accelerator.num_processes # scheduler.step() would be called in each processes in native accelerate
    if isinstance(cfg.scheduler.warmup_step, float):
        num_warmup_steps_for_scheduler = int(cfg.scheduler.warmup_step * num_total_training_steps_for_scheduler)
    elif isinstance(cfg.scheduler.warmup_step, int):
        num_warmup_steps_for_scheduler = cfg.scheduler.warmup_step
    else:
        num_warmup_steps_for_scheduler = 0
        logger.warning(f"Cannot find the `warmup_step` from scheduler config, setting it to 0 by default.")
    lr_scheduler = get_scheduler(
        optimizer,
        num_total_training_steps_for_scheduler,
        num_warmup_steps_for_scheduler,
        cfg,
    )
    logger.info(f"LR scheduler:{lr_scheduler}.")

    # lr_scheduler = accelerator.prepare(lr_scheduler)
    lr_scheduler = accelerator.prepare_scheduler(lr_scheduler)

    # ==========================================
    # Training Procedure
    # ==========================================
    global_step = 0
    total_loss = 0
    for epoch in range(0, cfg.num_train_epochs):
        model.train()
        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(model):
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
                accelerator.backward(loss)

                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()

                # log and save ckpt
                total_loss += loss.detach().float()
                if accelerator.sync_gradients:
                    global_step += 1
                    if global_step == 1:
                        log_precision(accelerator, model, optimizer)
                    avg_loss = accelerator.gather(total_loss).mean().item() / cfg.accelerator_session.gradient_accumulation_steps
                    total_loss = 0
                    logger.info(
                        f"Epoch:[{epoch}/{cfg.num_train_epochs}] "
                        f"Global_Step:[{global_step}/{num_update_steps_per_epoch * cfg.num_train_epochs}] "
                        f"Step:[{step}/{len(dataloader)}] Loss:{avg_loss:.6f} lr:{lr_scheduler.get_last_lr()[0]} "
                    )
                    if cfg.save_steps is not None and global_step % cfg.save_steps == 0:
                        save_training_checkpoint(
                            cfg, accelerator, model, tokenizer,
                            os.path.join(cfg.output_dir, f"checkpoint_step{global_step}"),
                            {
                                "global_step": global_step,
                                "start_epoch": epoch,
                                "resume_step": step + 1,
                            },
                            use_lora=use_lora, embedding_size=embedding_size, final=False,
                        )
    save_training_checkpoint(
        cfg, accelerator, model, tokenizer,
        os.path.join(cfg.output_dir, "checkpoint_final"),
        {
            "global_step": global_step,
            "start_epoch": epoch,
            "resume_step": step + 1,
        },
        use_lora=use_lora, embedding_size=embedding_size, final=True,
    )
    save_accelerate_config(cfg, accelerator)



if __name__ == "__main__":
    cfg = load_config()

    with AcceleratorSession(
        **OmegaConf.to_container(
            cfg.accelerator_session, resolve=True
        )
    ) as accelerator:
        setup_output(cfg, accelerator)
        with LoggingSession(
            add_stream_handler=accelerator.is_main_process,
            add_file_handler=True,
            filename=os.path.join(cfg.output_dir, f"train_log_rank{accelerator.process_index}.log"),
            filemode="a",
        ):
            do_train(cfg, accelerator)
