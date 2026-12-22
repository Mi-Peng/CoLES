import os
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
from llm_cl.utils import (
    LoggingSession,
    AcceleratorSession,
    setup_output,
    save_training_checkpoint,
    log_precision,
    save_accelerate_config,
)

import logging
logger = logging.getLogger(__name__)


def lora_enabled(cfg):
    lora_cfg = cfg.get("lora")
    return lora_cfg is not None and bool(lora_cfg.get("enable", False))


def opd_config(cfg):
    raw = cfg.get("opd") or {}
    teacher_path = raw.get("teacher_path")
    if teacher_path in ("", "null", "None"):
        teacher_path = None
    kl_temperature = float(raw.get("kl_temperature", 1.0))
    if kl_temperature <= 0.0:
        raise ValueError(f"opd.kl_temperature must be > 0, got {kl_temperature}")
    max_new_tokens = int(raw.get("max_new_tokens", 512))
    if max_new_tokens < 1:
        raise ValueError(f"opd.max_new_tokens must be >= 1, got {max_new_tokens}")
    chunk_size = int(raw.get("chunk_size", 2048))
    if chunk_size < 1:
        raise ValueError(f"opd.chunk_size must be >= 1, got {chunk_size}")
    rollout_batch_size = int(raw.get("rollout_batch_size", 16))
    if rollout_batch_size < 1:
        raise ValueError(f"opd.rollout_batch_size must be >= 1, got {rollout_batch_size}")
    # loss = RevKL + sft_weight * CE(reference answer); 0 = pure OPD (the CE pass is then skipped)
    sft_weight = float(raw.get("sft_weight", 0.0))
    if sft_weight < 0.0:
        raise ValueError(f"opd.sft_weight must be >= 0, got {sft_weight}")
    return {
        "teacher_path": teacher_path,
        "kl_temperature": kl_temperature,
        "max_new_tokens": max_new_tokens,
        "chunk_size": chunk_size,
        "rollout_batch_size": rollout_batch_size,
        "sft_weight": sft_weight,
    }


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


# ==========================================
# OPD: Teacher loading, Student Rollout & Memory-Efficient Reverse KL
# ==========================================
def load_teacher_model(teacher_path, cfg, tokenizer, device):
    """Load frozen single-task SFT teacher (`.../model4inference`) on `device` in bf16."""
    if not teacher_path:
        raise ValueError(
            "train_opd.py requires `opd.teacher_path=<single-task SFT model4inference dir>`, "
            "but got opd.teacher_path=null."
        )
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
    logger.info(f"Loaded frozen OPD teacher model from {teacher_path}.")
    return teacher


def unwrap_backbone_and_head(model):
    """Return `(backbone, lm_head)` of a CausalLM (unwrapping DDP/DeepSpeed and optional PeftModel)."""
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(causal_lm, causal_lm.base_model_prefix)
    lm_head = causal_lm.get_output_embeddings()
    return backbone, lm_head


def forward_last_hidden_state(runner_model, backbone, input_ids, attention_mask):
    """Run `runner_model` forward while skipping full `[B, T, V]` logit projection.

    Uses `logits_to_keep=empty(0)` so `lm_head` inside `CausalLM.forward` projects 0 tokens (0 bytes),
    while a lightweight forward hook on `backbone` captures `last_hidden_state` `[B, T, H]` without
    enabling `output_hidden_states=True` (avoiding storing all intermediate transformer layers).
    """
    captured = {}

    def _hook(_module, _inputs, output):
        captured["h"] = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]

    handle = backbone.register_forward_hook(_hook)
    try:
        empty_keep = torch.empty(0, dtype=torch.long, device=input_ids.device)
        _ = runner_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=empty_keep,
        )
    finally:
        handle.remove()
    return captured["h"]


def _extract_prompts_from_batch(batch):
    """Extract pure prompt token 1D tensors per example (`attention_mask == 1` and `labels == -100`).

    Ground-truth completion tokens (`labels != -100`) are completely discarded and never touched.
    """
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    prompts = []
    for b in range(input_ids.shape[0]):
        prompt_mask = (attention_mask[b] == 1) & (labels[b] == -100)
        p_ids = input_ids[b][prompt_mask]
        if p_ids.numel() == 0:
            raise ValueError(f"Empty prompt encountered at batch index {b} during OPD rollout.")
        prompts.append(p_ids)
    return prompts


def _repack_right_padded(prompt_cont_pairs, pad_id: int, device, pad_to_multiple_of: int = 8):
    """Pack `[(prompt_ids, gen_ids), ...]` into clean right-padded `(input_ids, attention_mask, labels, avg_gen_len)`."""
    bsz = len(prompt_cont_pairs)
    seqs_ids = []
    seqs_labels = []
    gen_lens = []
    for p_ids, cont in prompt_cont_pairs:
        gen_lens.append(cont.numel())
        seqs_ids.append(torch.cat([p_ids, cont], dim=0))
        seqs_labels.append(
            torch.cat(
                [torch.full((p_ids.numel(),), -100, dtype=torch.long, device=device), cont],
                dim=0,
            )
        )

    max_len = max(s.numel() for s in seqs_ids)
    if pad_to_multiple_of and max_len % pad_to_multiple_of != 0:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    rollout_input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    rollout_attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    rollout_labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    for b, (s_ids, s_lbl) in enumerate(zip(seqs_ids, seqs_labels)):
        slen = s_ids.numel()
        rollout_input_ids[b, :slen] = s_ids
        rollout_attention_mask[b, :slen] = 1
        rollout_labels[b, :slen] = s_lbl

    return rollout_input_ids, rollout_attention_mask, rollout_labels, (sum(gen_lens) / len(gen_lens))


@torch.no_grad()
def rollout_micro_batches(
    unwrapped_student,
    micro_batches,
    tokenizer,
    max_new_tokens: int,
    max_seq_length: int,
    rollout_batch_size: int = 16,
    pad_to_multiple_of: int = 8,
):
    """Batched pure on-policy rollout across all micro-batches in one gradient-accumulation window.

    Since student weights do not change before `optimizer.step()`, grouping `gas` micro-batches into
    larger `rollout_batch_size` generation calls is mathematically identical to per-micro-batch generation
    while reducing memory-bandwidth-bound decoding walltime by 4x-8x.
    Sampling strictly uses `do_sample=True, temperature=1.0, top_p=1.0, top_k=0`.
    """
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    device = micro_batches[0]["input_ids"].device

    per_mb_counts = []
    flat_prompts = []
    for mb in micro_batches:
        ps = _extract_prompts_from_batch(mb)
        per_mb_counts.append(len(ps))
        flat_prompts.extend(ps)

    flat_pairs = []
    was_training = unwrapped_student.training
    unwrapped_student.eval()
    try:
        for start in range(0, len(flat_prompts), rollout_batch_size):
            sub_prompts = flat_prompts[start : start + rollout_batch_size]
            sub_bsz = len(sub_prompts)
            max_prompt_len = max(p.numel() for p in sub_prompts)
            eff_max_new = min(max_new_tokens, max(1, max_seq_length - max_prompt_len))

            prompt_input_ids = torch.full((sub_bsz, max_prompt_len), pad_id, dtype=torch.long, device=device)
            prompt_attention_mask = torch.zeros((sub_bsz, max_prompt_len), dtype=torch.long, device=device)
            for b, p_ids in enumerate(sub_prompts):
                plen = p_ids.numel()
                prompt_input_ids[b, max_prompt_len - plen :] = p_ids
                prompt_attention_mask[b, max_prompt_len - plen :] = 1

            generated = unwrapped_student.generate(
                input_ids=prompt_input_ids,
                attention_mask=prompt_attention_mask,
                max_new_tokens=eff_max_new,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                use_cache=True,
            )

            for b, p_ids in enumerate(sub_prompts):
                cont = generated[b, max_prompt_len:]
                if eos_id is not None:
                    eos_pos = (cont == eos_id).nonzero(as_tuple=False)
                    if eos_pos.numel() > 0:
                        cont = cont[: int(eos_pos[0].item()) + 1]
                if cont.numel() == 0:
                    cont = generated[b, max_prompt_len : max_prompt_len + 1]
                flat_pairs.append((p_ids, cont))
    finally:
        if was_training:
            unwrapped_student.train()

    results = []
    cursor = 0
    for cnt in per_mb_counts:
        results.append(
            _repack_right_padded(flat_pairs[cursor : cursor + cnt], pad_id, device, pad_to_multiple_of)
        )
        cursor += cnt
    return results


@torch.no_grad()
def rollout_student(
    unwrapped_student,
    batch,
    tokenizer,
    max_new_tokens: int,
    max_seq_length: int,
    pad_to_multiple_of: int = 8,
):
    """Single-batch convenience wrapper around `rollout_micro_batches`."""
    return rollout_micro_batches(
        unwrapped_student,
        [batch],
        tokenizer,
        max_new_tokens=max_new_tokens,
        max_seq_length=max_seq_length,
        rollout_batch_size=batch["input_ids"].shape[0],
        pad_to_multiple_of=pad_to_multiple_of,
    )[0]


@torch.no_grad()
def get_teacher_hidden_and_token_loss(
    teacher_model,
    teacher_backbone,
    teacher_lm_head,
    rollout_input_ids,
    rollout_attention_mask,
    rollout_labels,
    chunk_size: int = 2048,
):
    """Teacher-forced pass on student-generated sequences without materializing `[B, T, V]` logits.

    Returns:
      - `t_valid_h`: `[N_valid, H]` frozen teacher hidden states at generated completion positions
      - `teacher_token_loss`: scalar mean teacher NLL `-log p_T(y_t | y_{<t})` over student-generated tokens
    """
    t_hidden = forward_last_hidden_state(
        teacher_model, teacher_backbone, rollout_input_ids, rollout_attention_mask
    )
    mask = rollout_labels[:, 1:] != -100
    t_valid_h = t_hidden[:, :-1, :][mask].detach()
    target_tokens = rollout_labels[:, 1:][mask]
    n_valid = t_valid_h.shape[0]
    if n_valid == 0:
        return t_valid_h, 0.0

    nll_sum = torch.zeros((), device=t_valid_h.device, dtype=torch.float32)
    for i in range(0, n_valid, chunk_size):
        t_logits_chunk = teacher_lm_head(t_valid_h[i : i + chunk_size]).float()
        nll_sum += F.cross_entropy(t_logits_chunk, target_tokens[i : i + chunk_size], reduction="sum")
        del t_logits_chunk
    return t_valid_h, (nll_sum / n_valid).item()


def compute_reverse_kl_from_hidden(
    student_hidden,
    teacher_valid_hidden,
    student_lm_head,
    teacher_lm_head,
    rollout_labels,
    kl_temperature: float = 1.0,
    chunk_size: int = 2048,
):
    """Chunked, activation-checkpointed token-level Reverse KL `KL(p_S || p_T)` from hidden states.

    Avoids both memory pitfalls:
      1. Never materializes `[B, T, V]` logits; projects only valid generated positions `[chunk, H] -> [chunk, V]`.
      2. Wraps every chunk in `torch.utils.checkpoint(..., use_reentrant=False)` so autograd discards `[chunk, V]`
         fp32 tensors during forward and recomputes one chunk at a time during backward.
    """
    mask = rollout_labels[:, 1:] != -100
    s_valid_h = student_hidden[:, :-1, :][mask]
    n_valid = s_valid_h.shape[0]
    if n_valid == 0:
        return (student_hidden.sum() + student_lm_head.weight.sum()) * 0.0

    s_weight = student_lm_head.weight
    s_bias = student_lm_head.bias

    def _reverse_kl_chunk(s_h_chunk, t_h_chunk, w_s):
        s_logits = F.linear(s_h_chunk, w_s, s_bias).float() / kl_temperature
        log_p_s = F.log_softmax(s_logits, dim=-1)
        with torch.no_grad():
            t_logits = teacher_lm_head(t_h_chunk).float() / kl_temperature
            log_p_t = F.log_softmax(t_logits, dim=-1)
        # PyTorch kl_div(input=log_Q, target=log_P, log_target=True) = sum P * (log P - log Q) = KL(P || Q)
        # Setting P = p_S (student) and Q = p_T (teacher) yields exact Reverse KL: KL(p_S || p_T).
        return F.kl_div(log_p_t, log_p_s, reduction="sum", log_target=True)

    kl_sum = torch.zeros((), device=student_hidden.device, dtype=torch.float32)
    for i in range(0, n_valid, chunk_size):
        kl_sum = kl_sum + checkpoint(
            _reverse_kl_chunk,
            s_valid_h[i : i + chunk_size],
            teacher_valid_hidden[i : i + chunk_size],
            s_weight,
            use_reentrant=False,
        )
    return (kl_temperature * kl_temperature) * (kl_sum / n_valid)


def compute_ce_from_hidden(student_hidden, student_lm_head, labels, chunk_size: int = 2048):
    """Token-mean cross-entropy on the reference answer (the plain SFT loss), chunked and checkpointed
    like `compute_reverse_kl_from_hidden` so `[B, T, V]` logits are never materialized."""
    mask = labels[:, 1:] != -100
    s_valid_h = student_hidden[:, :-1, :][mask]
    targets = labels[:, 1:][mask]
    n_valid = s_valid_h.shape[0]
    if n_valid == 0:
        return (student_hidden.sum() + student_lm_head.weight.sum()) * 0.0

    s_weight = student_lm_head.weight
    s_bias = student_lm_head.bias

    def _ce_chunk(s_h_chunk, t_chunk, w_s):
        return F.cross_entropy(F.linear(s_h_chunk, w_s, s_bias).float(), t_chunk, reduction="sum")

    ce_sum = torch.zeros((), device=student_hidden.device, dtype=torch.float32)
    for i in range(0, n_valid, chunk_size):
        ce_sum = ce_sum + checkpoint(
            _ce_chunk, s_valid_h[i : i + chunk_size], targets[i : i + chunk_size], s_weight, use_reentrant=False
        )
    return ce_sum / n_valid


def do_train(cfg, accelerator):
    use_lora = lora_enabled(cfg)
    opd = opd_config(cfg)
    logger.info(
        f"All information will be saved to {cfg.output_dir}.\n"
        f"Accelerator initialized with {accelerator.num_processes} processes. Rank:{accelerator.process_index}.\n"
        f"Fine-tuning (On-Policy Distillation): {'LoRA' if use_lora else 'Full'}.\n"
        f"OPD config: {opd}\n"
        f"{'='*20} CONFIG {'='*20}\n"
        f"{OmegaConf.to_yaml(cfg)}\n"
        f"{'='*48}\n"
    )

    if cfg.seed is not None:
        accelerate.utils.set_seed(cfg.seed)
        logger.info(f"Seed set to {cfg.seed}.")

    # ==========================================
    # Tokenizer & Student / Teacher Model Config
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
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if use_lora:
            # the frozen embeddings give no gradient; without this the LoRA layers get none either
            model.enable_input_require_grads()
        logger.info("Gradient checkpointing enabled. Consume time for memory")

    teacher_model = load_teacher_model(opd["teacher_path"], cfg, tokenizer, accelerator.device)
    teacher_backbone, teacher_lm_head = unwrap_backbone_and_head(teacher_model)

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
    unwrapped_student = accelerator.unwrap_model(model)
    student_backbone, student_lm_head = unwrap_backbone_and_head(unwrapped_student)

    # ==========================================
    # LR Scheduler Config
    # ==========================================
    gas = cfg.accelerator_session.gradient_accumulation_steps
    num_update_steps_per_epoch = math.ceil(len(dataloader) / gas)
    num_total_training_steps_for_scheduler = num_update_steps_per_epoch * cfg.num_train_epochs * accelerator.num_processes
    if isinstance(cfg.scheduler.warmup_step, float):
        num_warmup_steps_for_scheduler = int(cfg.scheduler.warmup_step * num_total_training_steps_for_scheduler)
    elif isinstance(cfg.scheduler.warmup_step, int):
        num_warmup_steps_for_scheduler = cfg.scheduler.warmup_step
    else:
        num_warmup_steps_for_scheduler = 0
        logger.warning("Cannot find the `warmup_step` from scheduler config, setting it to 0 by default.")
    lr_scheduler = get_scheduler(
        optimizer,
        num_total_training_steps_for_scheduler,
        num_warmup_steps_for_scheduler,
        cfg,
    )
    logger.info(f"LR scheduler:{lr_scheduler}.")
    lr_scheduler = accelerator.prepare_scheduler(lr_scheduler)

    # ==========================================
    # OPD Training Procedure
    # ==========================================
    global_step = 0
    total_kl_loss = torch.zeros((), device=accelerator.device, dtype=torch.float32)
    total_teacher_nll = torch.zeros((), device=accelerator.device, dtype=torch.float32)
    total_gen_len = torch.zeros((), device=accelerator.device, dtype=torch.float32)
    total_sft_ce = torch.zeros((), device=accelerator.device, dtype=torch.float32)
    sft_weight = opd["sft_weight"]

    kl_temp = opd["kl_temperature"]
    max_new_tokens = opd["max_new_tokens"]
    max_seq_length = int(cfg.data.max_seq_length)
    chunk_size = opd["chunk_size"]
    rollout_batch_size = opd["rollout_batch_size"]

    num_batches = len(dataloader)
    last_step = 0
    for epoch in range(0, cfg.num_train_epochs):
        model.train()
        micro_buffer = []

        def _process_micro_buffer(buf):
            nonlocal global_step, last_step
            if not buf:
                return
            # 1. Batched on-policy rollout across the accumulation window (T=1.0, top_p=1.0, top_k=0)
            rollouts = rollout_micro_batches(
                unwrapped_student,
                [b for _, b in buf],
                tokenizer,
                max_new_tokens=max_new_tokens,
                max_seq_length=max_seq_length,
                rollout_batch_size=rollout_batch_size,
            )
            for (m_step, ref_batch), (r_input_ids, r_attention_mask, r_labels, avg_gen_len) in zip(buf, rollouts):
                last_step = m_step
                with accelerator.accumulate(model):
                    # 2. Teacher forward on student rollout -> teacher hidden states & teacher-forced token NLL
                    t_valid_h, t_token_loss = get_teacher_hidden_and_token_loss(
                        teacher_model,
                        teacher_backbone,
                        teacher_lm_head,
                        r_input_ids,
                        r_attention_mask,
                        r_labels,
                        chunk_size=chunk_size,
                    )

                    # 3. Student forward (0-byte full logits) + chunked Reverse KL loss
                    s_hidden = forward_last_hidden_state(
                        model, student_backbone, r_input_ids, r_attention_mask
                    )
                    loss = compute_reverse_kl_from_hidden(
                        s_hidden,
                        t_valid_h,
                        student_lm_head,
                        teacher_lm_head,
                        r_labels,
                        kl_temperature=kl_temp,
                        chunk_size=chunk_size,
                    )
                    kl_loss = loss.detach().float()

                    # 4. Optional SFT term on the reference answer (teacher-forced, ground-truth labels)
                    if sft_weight > 0.0:
                        ref_hidden = forward_last_hidden_state(
                            model, student_backbone, ref_batch["input_ids"], ref_batch["attention_mask"]
                        )
                        sft_ce = compute_ce_from_hidden(
                            ref_hidden, student_lm_head, ref_batch["labels"], chunk_size=chunk_size
                        )
                        loss = loss + sft_weight * sft_ce
                        total_sft_ce.add_(sft_ce.detach().float())

                    accelerator.backward(loss)

                    optimizer.step()
                    optimizer.zero_grad()
                    lr_scheduler.step()

                    total_kl_loss.add_(kl_loss)
                    total_teacher_nll.add_(float(t_token_loss))
                    total_gen_len.add_(float(avg_gen_len))

                    if accelerator.sync_gradients:
                        global_step += 1
                        if global_step == 1:
                            log_precision(accelerator, model, optimizer)
                        avg_kl = accelerator.gather(total_kl_loss).mean().item() / gas
                        avg_t_nll = accelerator.gather(total_teacher_nll).mean().item() / gas
                        avg_glen = accelerator.gather(total_gen_len).mean().item() / gas
                        avg_sft = accelerator.gather(total_sft_ce).mean().item() / gas
                        total_kl_loss.zero_()
                        total_teacher_nll.zero_()
                        total_gen_len.zero_()
                        total_sft_ce.zero_()
                        logger.info(
                            f"Epoch:[{epoch}/{cfg.num_train_epochs}] "
                            f"Global_Step:[{global_step}/{num_update_steps_per_epoch * cfg.num_train_epochs}] "
                            f"Step:[{m_step}/{num_batches}] "
                            f"RevKL:{avg_kl:.6f} TeacherTokenLoss:{avg_t_nll:.6f} AvgGenLen:{avg_glen:.1f} "
                            + (f"SFT_CE:{avg_sft:.6f} (w={sft_weight}) " if sft_weight > 0.0 else "")
                            + f"lr:{lr_scheduler.get_last_lr()[0]} "
                        )
                        if cfg.save_steps is not None and global_step % cfg.save_steps == 0:
                            save_training_checkpoint(
                                cfg, accelerator, model, tokenizer,
                                os.path.join(cfg.output_dir, f"checkpoint_step{global_step}"),
                                {
                                    "global_step": global_step,
                                    "start_epoch": epoch,
                                    "resume_step": m_step + 1,
                                },
                                use_lora=use_lora, embedding_size=embedding_size, final=False,
                            )

        for step, batch in enumerate(dataloader):
            micro_buffer.append((step, batch))
            if len(micro_buffer) >= gas or (step + 1) == num_batches:
                _process_micro_buffer(micro_buffer)
                micro_buffer.clear()
        if micro_buffer:
            _process_micro_buffer(micro_buffer)
            micro_buffer.clear()

    save_training_checkpoint(
        cfg, accelerator, model, tokenizer,
        os.path.join(cfg.output_dir, "checkpoint_final"),
        {
            "global_step": global_step,
            "start_epoch": epoch,
            "resume_step": last_step + 1,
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
