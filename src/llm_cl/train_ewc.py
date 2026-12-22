"""Continual-learning SFT with online EWC (Schwarz et al., 2018), and the per-stage Fisher computation.

Two modes, picked by ewc.fisher_only.

Training (ewc.fisher_only=false, the default)
    Trains on the current task exactly like train.py. With ewc.enable=true and ewc.fisher_path set to the
    cumulative Fisher of the earlier stages, the objective becomes

        L = CE + (lambda_ewc / 2) * sum_k F~_k (theta_k - theta*_k)^2

    where theta* is a snapshot of the weights at the start of this stage (= the end of the previous one).
    The penalty is not added to the loss. Instead every trainable parameter gets a gradient hook that adds
    its analytic gradient  coef * F~ * (theta - theta*)  with coef = lambda_ewc / gradient_accumulation_steps.
    The hook runs before DDP / DeepSpeed take the gradient (they hook AccumulateGrad, which runs after
    tensor hooks), so the penalty goes through all-reduce, clipping and the Adam moments exactly as if it
    were in the loss, but autograd never stores a model-sized (theta - theta*) tensor. accelerate (DDP) and
    DeepSpeed both scale the loss by 1/GAS while the hook fires once per micro-step, hence the 1/GAS in coef.
    The penalty value is computed under no_grad at every logged step and printed next to the CE.

Fisher (ewc.fisher_only=true), run once a stage has finished training
    model.name_or_path = that stage's checkpoint_final/model4inference (full fine-tuning), or the base model
    with lora.init_adapter = that stage's checkpoint_final/adapter (LoRA); the same task config gives the
    data. ewc.num_samples training examples (fixed ewc.seed) are split over the ranks. For every example
    (batch size 1) we back-propagate the summed response NLL  l = -sum_j log p(y_j | x, y_<j)  and add g^2
    to an fp32 accumulator; F_t is the mean over examples (empirical diagonal Fisher at theta*_t).
    F_t is divided by its mean over all entries (so it has mean 1), added to ewc.prev_fisher_path (the
    cumulative Fisher of the earlier stages) and saved as bf16 to <output_dir>/ewc/fisher.safetensors,
    with summary statistics in <output_dir>/ewc/fisher_stats.json.

Run through scripts/sbatch_cl_ewc.sh, which alternates the two modes stage by stage.
"""
import os
import gc
import json
import math
import random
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


EWC_DEFAULTS = {
    "enable": False,
    "lambda_ewc": 1.0,
    "fisher_path": None,        # training: cumulative Fisher of the earlier stages (null at stage 1)
    "fisher_only": False,       # true: compute this stage's Fisher instead of training
    "prev_fisher_path": None,   # Fisher mode: cumulative Fisher to add this stage's Fisher to
    "num_samples": 1000,        # Fisher mode: training examples per stage
    "seed": 0,                  # Fisher mode: which examples
}
FISHER_FILE = os.path.join("ewc", "fisher.safetensors")


def ewc_config(cfg):
    """cfg.ewc merged over EWC_DEFAULTS; '', 'null' and 'none' paths become None."""
    user = OmegaConf.to_container(cfg.ewc, resolve=True) if cfg.get("ewc") is not None else {}
    unknown = set(user) - set(EWC_DEFAULTS)
    if unknown:
        raise KeyError(f"Unknown ewc options: {sorted(unknown)}")
    out = {**EWC_DEFAULTS, **user}
    for key in ("fisher_path", "prev_fisher_path"):
        if out[key] is not None and str(out[key]).strip().lower() in ("", "null", "none"):
            out[key] = None
    return out


def lora_enabled(cfg):
    lora_cfg = cfg.get("lora")
    return lora_cfg is not None and bool(lora_cfg.get("enable", False))


def param_key(name: str) -> str:
    """Parameter name without wrapper prefixes, so training and Fisher models use the same keys."""
    for prefix in ("module.", "_orig_mod."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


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


def build_tokenizer_and_model(cfg, accelerator, use_lora):
    """Tokenizer and bf16 model as train.py builds them: pad token, resized embeddings, LoRA wrapper."""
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
        num_added_tokens = tokenizer.add_special_tokens({"pad_token": "<pad>"})
        logger.info(f"Add {num_added_tokens} special token(s) to the tokenizer.")
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
        logger.info(f"Resized token embeddings from {embedding_size} to {len(tokenizer)}.")
    if use_lora:
        model = add_lora(model, cfg, accelerator)
    return tokenizer, model, embedding_size


# ==========================================
# EWC penalty (training mode)
# ==========================================
def _make_ewc_hook(param, fisher, anchor, coef):
    def hook(grad):
        diff = param.detach() - anchor
        return torch.addcmul(grad, fisher.to(grad.dtype), diff.to(grad.dtype), value=coef)
    return hook


def setup_ewc(model, fisher_path, coef, device):
    """Snapshot theta*, load the cumulative Fisher and hook every trainable parameter.

    Returns [(param, fisher, anchor)] for the penalty log. Every trainable parameter must have a Fisher
    entry of the same shape, so a wrong or stale fisher_path fails here instead of silently doing nothing.
    """
    from safetensors.torch import load_file

    fisher = load_file(fisher_path, device="cpu")
    terms, handles, missing = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = param_key(name)
        if key not in fisher:
            missing.append(key)
            continue
        f = fisher.pop(key)
        if f.shape != p.shape:
            raise ValueError(f"EWC Fisher shape mismatch for {key}: {tuple(f.shape)} vs param {tuple(p.shape)}")
        f = f.to(device=device, dtype=p.dtype)
        anchor = p.detach().clone()
        handles.append(p.register_hook(_make_ewc_hook(p, f, anchor, coef)))
        terms.append((p, f, anchor))
    if missing:
        raise KeyError(f"EWC Fisher has no entry for {len(missing)} trainable parameters, e.g. {missing[:3]}")
    if fisher:
        logger.warning(f"EWC Fisher has {len(fisher)} entries for non-trainable parameters, ignored: {list(fisher)[:3]}")
    if not terms:
        raise RuntimeError("EWC enabled but the model has no trainable parameters.")
    logger.info(f"EWC: hooked {len(terms)} parameters, Fisher from {fisher_path}, hook coef={coef:g}.")
    return terms, handles


@torch.no_grad()
def ewc_penalty_sum(terms):
    """sum_k F~_k (theta_k - theta*_k)^2 at the current weights (fp32 accumulation)."""
    total = torch.zeros((), dtype=torch.float32, device=terms[0][0].device)
    for p, f, anchor in terms:
        diff = p.detach() - anchor
        total += torch.sum(f * diff * diff, dtype=torch.float32)
    return total.item()


# ==========================================
# Training mode
# ==========================================
def do_train(cfg, accelerator):
    use_lora = lora_enabled(cfg)
    ewc = ewc_config(cfg)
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

    tokenizer, model, embedding_size = build_tokenizer_and_model(cfg, accelerator, use_lora)
    if cfg.enable_gradient_checkpointing:
        # non-reentrant: one backward pass, so each EWC hook fires once per micro-step
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if use_lora:
            # the frozen embeddings give no gradient; without this the LoRA layers get none either
            model.enable_input_require_grads()
        logger.info("Gradient checkpointing enabled. Consume time for memory")

    prompt_config = load_prompt_config()
    save_prompt_config(prompt_config, os.path.join(cfg.output_dir, "prompt_config.json"))
    dataloader = preprocess_dataset(cfg, tokenizer, accelerator, prompt_config)

    optimizer = get_optimizer(model, cfg)
    logger.info(f"Optimizer:{optimizer}.")

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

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
    lr_scheduler = accelerator.prepare_scheduler(lr_scheduler)

    # EWC hooks go on the prepared model's parameters (the tensors DDP / DeepSpeed hand to the optimizer),
    # before the first update, so theta* is the incoming checkpoint.
    gas = cfg.accelerator_session.gradient_accumulation_steps
    lambda_ewc = float(ewc["lambda_ewc"])
    ewc_terms = []
    if ewc["enable"] and ewc["fisher_path"] is not None and lambda_ewc > 0.0:
        ewc_terms, _ = setup_ewc(accelerator.unwrap_model(model), ewc["fisher_path"], lambda_ewc / gas, accelerator.device)
    elif ewc["enable"]:
        logger.info(f"EWC enabled without a Fisher (stage 1) or with lambda_ewc=0; plain SFT this stage.")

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

                total_loss += loss.detach().float()
                if accelerator.sync_gradients:
                    global_step += 1
                    if global_step == 1:
                        log_precision(accelerator, model, optimizer)
                    avg_loss = accelerator.gather(total_loss).mean().item() / gas
                    total_loss = 0
                    ewc_log = ""
                    if ewc_terms:
                        # weights are identical on every rank, so no gather is needed
                        penalty = ewc_penalty_sum(ewc_terms)
                        ewc_log = f"EWC:{penalty:.4e}(x{lambda_ewc / 2:g}={lambda_ewc / 2 * penalty:.4e}) "
                    logger.info(
                        f"Epoch:[{epoch}/{cfg.num_train_epochs}] "
                        f"Global_Step:[{global_step}/{num_update_steps_per_epoch * cfg.num_train_epochs}] "
                        f"Step:[{step}/{len(dataloader)}] CE:{avg_loss:.6f} {ewc_log}"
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


# ==========================================
# Fisher mode
# ==========================================
def sample_indices(num_examples, num_samples, seed):
    """The same num_samples example indices on every rank."""
    return sorted(random.Random(seed).sample(range(num_examples), min(num_samples, num_examples)))


def accumulate_squared_grads(model, dataset, indices, device, log_every=50):
    """Sum over `indices` of g^2 per trainable parameter, g = grad of the summed response NLL (batch size 1).

    Returns {key: fp32 tensor}. HF's loss is the mean NLL over the shifted response tokens, so the summed
    NLL is loss * n_tokens; summing (not averaging) keeps long answers from being down-weighted by 1/T^2.
    """
    params = [(param_key(n), p) for n, p in model.named_parameters() if p.requires_grad]
    sq = {k: torch.zeros(p.shape, dtype=torch.float32, device=device) for k, p in params}
    for i, idx in enumerate(indices):
        example = dataset[idx]
        input_ids = example["input_ids"].unsqueeze(0).to(device)
        labels = example["labels"].unsqueeze(0).to(device)
        attention_mask = example["attention_mask"].unsqueeze(0).to(device)
        n_tokens = int((labels[:, 1:] != -100).sum())
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        (out.loss * n_tokens).backward()
        for k, p in params:
            if p.grad is not None:
                g = p.grad.float()
                sq[k].addcmul_(g, g)
        model.zero_grad(set_to_none=True)
        if (i + 1) % log_every == 0 or i + 1 == len(indices):
            logger.info(f"Fisher: {i + 1}/{len(indices)} examples on this rank.")
    return sq


def module_group(key: str) -> str:
    if "embed_tokens" in key or "lm_head" in key:
        return "embedding"
    if "self_attn" in key:
        return "attention"
    if ".mlp." in key:
        return "mlp"
    if "norm" in key:
        return "norm"
    return "other"


@torch.no_grad()
def fisher_stats(fisher, num_probe=10_000_000, seed=0):
    """Mass per module group and an estimate of the mass held by the top 1% entries (from a random probe)."""
    total_numel = sum(f.numel() for f in fisher.values())
    total_mass = sum(float(f.sum(dtype=torch.float64)) for f in fisher.values())
    groups = {}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    probe = []
    for k, f in fisher.items():
        g = groups.setdefault(module_group(k), {"numel": 0, "mass": 0.0})
        g["numel"] += f.numel()
        g["mass"] += float(f.sum(dtype=torch.float64))
        n = max(1, round(num_probe * f.numel() / total_numel))
        idx = torch.randint(0, f.numel(), (n,), generator=gen).to(f.device)
        probe.append(f.reshape(-1)[idx].float().cpu())
    probe = torch.cat(probe).sort(descending=True).values
    top = probe[: max(1, probe.numel() // 100)]
    for g in groups.values():
        g["mass_share"] = g["mass"] / total_mass if total_mass > 0 else 0.0
        g["numel_share"] = g["numel"] / total_numel
    return {
        "numel": total_numel,
        "mean": total_mass / total_numel,
        "max": max(float(f.max()) for f in fisher.values()),
        "top1pct_mass_share_est": float(top.sum() / probe.sum()) if probe.sum() > 0 else 0.0,
        "groups": groups,
    }


def do_fisher(cfg, accelerator):
    from safetensors.torch import load_file, save_file

    use_lora = lora_enabled(cfg)
    ewc = ewc_config(cfg)
    device = accelerator.device
    logger.info(
        f"EWC Fisher for {cfg.output_dir}\n"
        f"model={cfg.model.name_or_path} lora={use_lora} adapter={cfg.lora.get('init_adapter') if use_lora else None}\n"
        f"num_samples={ewc['num_samples']} seed={ewc['seed']} prev_fisher={ewc['prev_fisher_path']}"
    )
    if use_lora and not cfg.lora.get("init_adapter"):
        raise ValueError("Fisher of a LoRA stage needs lora.init_adapter=<that stage's checkpoint_final/adapter>.")

    tokenizer, model, _ = build_tokenizer_and_model(cfg, accelerator, use_lora)
    # train() so gradient checkpointing is active (HF only checkpoints in training mode), with every
    # dropout disabled so the Fisher is taken at the deterministic model theta*.
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    model.train()
    if cfg.enable_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if use_lora:
            model.enable_input_require_grads()
    model.to(device)

    dataset = preprocess_dataset(cfg, tokenizer, accelerator, load_prompt_config()).dataset
    indices = sample_indices(len(dataset), int(ewc["num_samples"]), int(ewc["seed"]))
    my_indices = indices[accelerator.process_index::accelerator.num_processes]
    logger.info(f"Fisher: {len(indices)} of {len(dataset)} examples, {len(my_indices)} on this rank.")

    fisher = accumulate_squared_grads(model, dataset, my_indices, device)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        for f in fisher.values():
            torch.distributed.all_reduce(f, op=torch.distributed.ReduceOp.SUM)

    # F_t = mean over examples, then normalise to mean 1 over all entries
    numel = sum(f.numel() for f in fisher.values())
    raw_mean = sum(float(f.sum(dtype=torch.float64)) for f in fisher.values()) / len(indices) / numel
    if not raw_mean > 0.0:
        raise RuntimeError(f"Fisher is zero everywhere (mean {raw_mean}); no gradients reached the parameters.")
    scale = 1.0 / (len(indices) * raw_mean)
    for f in fisher.values():
        f.mul_(scale)
    stats = {"stage": fisher_stats(fisher)}

    if ewc["prev_fisher_path"] is not None:
        prev = load_file(ewc["prev_fisher_path"], device="cpu")
        if set(prev) != set(fisher):
            raise KeyError(
                f"prev_fisher_path keys differ from this model's trainable parameters: "
                f"{len(set(prev) - set(fisher))} extra, {len(set(fisher) - set(prev))} missing."
            )
        for k, f in fisher.items():
            if prev[k].shape != f.shape:
                raise ValueError(f"prev Fisher shape mismatch for {k}: {tuple(prev[k].shape)} vs {tuple(f.shape)}")
            f.add_(prev.pop(k).to(device=f.device, dtype=torch.float32))
        stats["cumulative"] = fisher_stats(fisher)
    else:
        stats["cumulative"] = stats["stage"]

    if accelerator.is_main_process:
        out_path = os.path.join(cfg.output_dir, FISHER_FILE)
        tmp_path = out_path + ".tmp"
        save_file(
            {k: f.to(torch.bfloat16).cpu().contiguous() for k, f in fisher.items()},
            tmp_path,
            metadata={"num_samples": str(len(indices)), "raw_mean": repr(raw_mean)},
        )
        os.chmod(tmp_path, 0o644)        # safetensors creates it 0600; make it readable like the checkpoints
        os.replace(tmp_path, out_path)   # a crash mid-write never leaves a file that looks complete
        info = {
            "model": str(cfg.model.name_or_path),
            "adapter": str(cfg.lora.get("init_adapter")) if use_lora else None,
            "num_samples": len(indices),
            "seed": int(ewc["seed"]),
            "raw_mean": raw_mean,
            "prev_fisher_path": ewc["prev_fisher_path"],
            **stats,
        }
        with open(os.path.join(cfg.output_dir, "ewc", "fisher_stats.json"), "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2)
        logger.info(f"Saved cumulative Fisher to {out_path}. Stats: {json.dumps(info)}")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    cfg = load_config()
    fisher_only = bool(ewc_config(cfg)["fisher_only"])

    with AcceleratorSession(
        **OmegaConf.to_container(
            cfg.accelerator_session, resolve=True
        )
    ) as accelerator:
        if fisher_only:
            # the stage directory already exists (training wrote it); write next to it
            if accelerator.is_main_process:
                os.makedirs(os.path.join(cfg.output_dir, "ewc"), exist_ok=True)
            accelerator.wait_for_everyone()
            log_file = os.path.join(cfg.output_dir, "ewc", f"fisher_log_rank{accelerator.process_index}.log")
        else:
            setup_output(cfg, accelerator)
            log_file = os.path.join(cfg.output_dir, f"train_log_rank{accelerator.process_index}.log")
        with LoggingSession(
            add_stream_handler=accelerator.is_main_process,
            add_file_handler=True,
            filename=log_file,
            filemode="a",
        ):
            if fisher_only:
                do_fisher(cfg, accelerator)
            else:
                do_train(cfg, accelerator)
