import os
import json
import glob
import math
from omegaconf import OmegaConf

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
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


def olora_enabled(cfg):
    if not lora_enabled(cfg):
        return False
    olora_cfg = cfg.lora.get("olora")
    return olora_cfg is not None and bool(olora_cfg.get("enable", False))


def _normalize_lora_a_key(name: str) -> str:
    if name.startswith("module."):
        name = name[len("module."):]
    return name.replace(".lora_A.default.weight", ".lora_A.weight")


def _parse_pre_adapters(raw):
    if raw is None:
        return []
    if isinstance(raw, str):
        return [p.strip() for p in raw.split(",") if p.strip()]
    return [str(p).strip() for p in raw if str(p).strip()]


def load_olora_pre_adapters(cfg, model, device):
    """Load and concatenate frozen lora_A matrices from previous stages for O-LoRA.

    Returns a dict mapping normalized lora_A parameter names to pre-transposed
    float32 tensors of shape (d_in, sum_r) on `device`.
    """
    from safetensors import safe_open

    adapter_dirs = _parse_pre_adapters(cfg.lora.olora.get("pre_adapters"))
    if not adapter_dirs:
        logger.info("O-LoRA enabled with no previous adapters (Stage 1); orthogonal loss = 0.")
        return {}

    per_key = {}
    for adir in adapter_dirs:
        st_path = os.path.join(adir, "adapter_model.safetensors")
        bin_path = os.path.join(adir, "adapter_model.bin")
        if os.path.isfile(st_path):
            with safe_open(st_path, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if ".lora_A." in k:
                        nk = _normalize_lora_a_key(k)
                        per_key.setdefault(nk, []).append(f.get_tensor(k).float())
        elif os.path.isfile(bin_path):
            sd = torch.load(bin_path, map_location="cpu", weights_only=True)
            for k, v in sd.items():
                if ".lora_A." in k:
                    nk = _normalize_lora_a_key(k)
                    per_key.setdefault(nk, []).append(v.float())
        else:
            raise FileNotFoundError(f"No adapter weights found in {adir}")

    prev_lora_a_T = {
        k: torch.cat(vs, dim=0).T.contiguous().to(device=device)
        for k, vs in per_key.items()
    }

    # Verify every trainable lora_A parameter in the current model matches
    matched = 0
    for name, p in model.named_parameters():
        if p.requires_grad and ".lora_A." in name:
            nk = _normalize_lora_a_key(name)
            if nk not in prev_lora_a_T:
                raise KeyError(f"O-LoRA key mismatch: {nk} not found in previous adapters.")
            if p.shape[1] != prev_lora_a_T[nk].shape[0]:
                raise ValueError(
                    f"O-LoRA dim mismatch for {nk}: current {tuple(p.shape)} vs prev^T {tuple(prev_lora_a_T[nk].shape)}"
                )
            matched += 1
    if matched == 0:
        raise RuntimeError("O-LoRA enabled but no trainable lora_A parameters found in model.")

    logger.info(
        f"Loaded O-LoRA previous adapters ({len(adapter_dirs)} stages, {matched} lora_A layers): {adapter_dirs}"
    )
    return prev_lora_a_T


def compute_olora_loss(model, prev_lora_a_T, lambda1: float, lambda2: float, device):
    """Compute O-LoRA orthogonal subspace loss (lambda1) and L2 regularization loss (lambda2)."""
    orth_loss = torch.zeros((), device=device, dtype=torch.float32)
    l2_loss = torch.zeros((), device=device, dtype=torch.float32)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if lambda1 > 0.0 and prev_lora_a_T and ".lora_A." in name:
            nk = _normalize_lora_a_key(name)
            orth_loss = orth_loss + torch.abs(torch.mm(p.float(), prev_lora_a_T[nk])).sum()
        if lambda2 > 0.0 and (".lora_A." in name or ".lora_B." in name):
            l2_loss = l2_loss + torch.sum(p.float() ** 2)
    return orth_loss, l2_loss


def format_loss_terms(avg_terms, use_olora, lambda1, lambda2, log_kd, lambda_kd):
    """Log fragment 'CE:.. Orth:..(xL=..) KD:..(xL=..) ': raw term, then its weighted share of Loss."""
    ce, orth, l2, kd = avg_terms
    parts = [f"CE:{ce:.6f}"]
    if use_olora:
        parts.append(f"Orth:{orth:.4e}(x{lambda1:g}={lambda1 * orth:.4e})")
        if lambda2 > 0.0:
            parts.append(f"L2:{l2:.4e}(x{lambda2:g}={lambda2 * l2:.4e})")
    if log_kd:
        parts.append(f"KD:{kd:.6f}(x{lambda_kd:g}={lambda_kd * kd:.6f})")
    return " ".join(parts) + " "


def lwf_enabled(cfg):
    lwf_cfg = cfg.get("lwf")
    return lwf_cfg is not None and bool(lwf_cfg.get("enable_lwf", False))


def load_lwf_teacher(cfg, tokenizer, use_lora: bool, device):
    """Prepare the frozen LwF teacher model (or reuse PEFT disable_adapter when possible)."""
    teacher_path = cfg.lwf.get("teacher_path")
    if not teacher_path or str(teacher_path).strip().lower() in ("", "null", "none"):
        logger.info("LwF enabled with no teacher_path (Stage 1); KD loss = 0.")
        return None, False

    teacher_path = str(teacher_path).strip()
    if (
        use_lora
        and not cfg.lora.get("init_adapter")
        and os.path.exists(teacher_path)
        and os.path.exists(str(cfg.model.name_or_path))
        and os.path.realpath(teacher_path) == os.path.realpath(str(cfg.model.name_or_path))
    ):
        logger.info(
            f"LwF active with fresh LoRA on {teacher_path}: reusing disable_adapter() for zero extra teacher VRAM."
        )
        return None, True

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_path,
        revision=cfg.model.revision,
        attn_implementation=cfg.model.attn_implementation,
        dtype=torch.bfloat16,
        local_files_only=cfg.model.local_files_only,
    )
    t_emb_size = teacher.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > t_emb_size:
        teacher.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
    teacher.eval()
    teacher.requires_grad_(False)
    teacher.to(device)
    logger.info(f"Loaded frozen LwF teacher model from {teacher_path}.")
    return teacher, True


def get_lwf_teacher_logits(model, teacher_model, batch, accelerator):
    """Run teacher forward without passing `labels` (avoids unnecessary fp32 CE loss allocation)."""
    fwd_kwargs = {k: v for k, v in batch.items() if k != "labels"}
    with torch.no_grad():
        if teacher_model is not None:
            return teacher_model(**fwd_kwargs, use_cache=False).logits
        with accelerator.unwrap_model(model).disable_adapter():
            return model(**fwd_kwargs, use_cache=False).logits


def compute_lwf_loss(student_logits, teacher_logits, labels, temperature: float = 1.0, chunk_size: int = 256):
    """Token-level forward KL distillation loss over supervised completion tokens, chunked along N_valid."""
    mask = labels[:, 1:] != -100
    s_valid = student_logits[:, :-1, :][mask]
    t_valid = teacher_logits[:, :-1, :][mask].detach()
    n_valid = s_valid.shape[0]
    if n_valid == 0:
        return student_logits.sum() * 0.0

    def _kl_chunk(s_chunk, t_chunk):
        sl = F.log_softmax(s_chunk.float() / temperature, dim=-1)
        tl = F.softmax(t_chunk.float() / temperature, dim=-1)
        return F.kl_div(sl, tl, reduction="sum")

    kl_sum = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    for i in range(0, n_valid, chunk_size):
        kl_sum = kl_sum + checkpoint(
            _kl_chunk,
            s_valid[i : i + chunk_size],
            t_valid[i : i + chunk_size],
            use_reentrant=False,
        )
    return (temperature * temperature) * (kl_sum / n_valid)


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
    use_olora = olora_enabled(cfg)
    prev_lora_a_T = {}
    olora_lambda1 = float(cfg.lora.olora.get("lambda1", 0.5)) if use_olora else 0.0
    olora_lambda2 = float(cfg.lora.olora.get("lambda2", 0.0)) if use_olora else 0.0
    if use_lora:
        model = add_lora(model, cfg, accelerator)
        if use_olora:
            prev_lora_a_T = load_olora_pre_adapters(cfg, model, accelerator.device)
            logger.info(f"O-LoRA active: lambda1={olora_lambda1}, lambda2={olora_lambda2}.")

    use_lwf = lwf_enabled(cfg)
    teacher_model, has_lwf_teacher = (None, False)
    lwf_lambda = float(cfg.lwf.get("lambda_kd", 1.0)) if use_lwf else 0.0
    lwf_temp = float(cfg.lwf.get("temperature", 1.0)) if use_lwf else 1.0
    lwf_chunk_size = int(cfg.lwf.get("chunk_size", 256)) if use_lwf else 256
    if use_lwf:
        teacher_model, has_lwf_teacher = load_lwf_teacher(cfg, tokenizer, use_lora, accelerator.device)
        logger.info(
            f"LwF active: has_teacher={has_lwf_teacher}, lambda_kd={lwf_lambda}, "
            f"temperature={lwf_temp}, chunk_size={lwf_chunk_size}."
        )
    if cfg.enable_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
    # Per-term sums since the last log: [CE, O-LoRA orth, O-LoRA L2, LwF KD] (unweighted)
    term_totals = torch.zeros(4, device=accelerator.device, dtype=torch.float32)
    log_kd = use_lwf and has_lwf_teacher and lwf_lambda > 0.0
    for epoch in range(0, cfg.num_train_epochs):
        model.train()
        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(model):
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
                term_vals = [loss.detach().float(), None, None, None]
                if use_olora:
                    orth_loss, l2_loss = compute_olora_loss(
                        model, prev_lora_a_T, olora_lambda1, olora_lambda2, loss.device
                    )
                    loss = loss + olora_lambda1 * orth_loss + olora_lambda2 * l2_loss
                    term_vals[1], term_vals[2] = orth_loss.detach().float(), l2_loss.detach().float()
                if log_kd:
                    t_logits = get_lwf_teacher_logits(model, teacher_model, batch, accelerator)
                    lwf_loss = compute_lwf_loss(
                        outputs.logits, t_logits, batch["labels"], lwf_temp, lwf_chunk_size
                    )
                    loss = loss + lwf_lambda * lwf_loss
                    term_vals[3] = lwf_loss.detach().float()
                accelerator.backward(loss)

                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()

                # log and save ckpt
                total_loss += loss.detach().float()
                term_totals += torch.stack([
                    v.to(term_totals.device).reshape(()) if v is not None else term_totals.new_zeros(())
                    for v in term_vals
                ])
                if accelerator.sync_gradients:
                    global_step += 1
                    if global_step == 1:
                        log_precision(accelerator, model, optimizer)
                    avg_loss = accelerator.gather(total_loss).mean().item() / cfg.accelerator_session.gradient_accumulation_steps
                    total_loss = 0
                    avg_terms = (
                        accelerator.gather(term_totals).reshape(-1, 4).mean(dim=0)
                        / cfg.accelerator_session.gradient_accumulation_steps
                    ).tolist()
                    term_totals.zero_()
                    logger.info(
                        f"Epoch:[{epoch}/{cfg.num_train_epochs}] "
                        f"Global_Step:[{global_step}/{num_update_steps_per_epoch * cfg.num_train_epochs}] "
                        f"Step:[{step}/{len(dataloader)}] Loss:{avg_loss:.6f} "
                        f"{format_loss_terms(avg_terms, use_olora, olora_lambda1, olora_lambda2, log_kd, lwf_lambda)}"
                        f"lr:{lr_scheduler.get_last_lr()[0]} "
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
