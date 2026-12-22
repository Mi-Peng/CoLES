import os
import re
import json
from functools import partial
from contextlib import nullcontext

from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from transformers import DataCollatorForSeq2Seq
from datasets import load_dataset, concatenate_datasets

import logging
logger = logging.getLogger(__name__)

def load_prompt_config(prompt_path=None):
    prompt_path = prompt_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_config.json")
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_config = json.load(f)
    return prompt_config

def save_prompt_config(prompt_config, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(prompt_config, f, indent=4)

def encode(example, tokenizer, max_seq_length, prompt_template=None):
    """
    prompt template e.g.:
    {
        "prompt": "Question: {query} Answer:",
        "completion": "{response}"
    }
    """
    if prompt_template is not None:
        example['prompt'] = prompt_template['prompt'].format(**example)
        example['completion'] = prompt_template['completion'].format(**example)
    assert "prompt" in example and "completion" in example, \
        f"Expect columns 'prompt' and 'completion', but got {list(example.keys())}"
    prompt = example["prompt"]
    completion = example["completion"]

    tokenized_prompt = tokenizer(
        tokenizer.bos_token + prompt if tokenizer.bos_token is not None else prompt,
        add_special_tokens=False,
    )["input_ids"]
    tokenized_completion = tokenizer(
        completion + tokenizer.eos_token,
        add_special_tokens=False,
    )["input_ids"]

    input_ids = tokenized_prompt + tokenized_completion
    labels = [-100] * len(tokenized_prompt) + tokenized_completion

    original_length = len(input_ids)
    was_truncated = original_length > max_seq_length

    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "original_length": original_length,
        "was_truncated": was_truncated,
    }


def tokenize_one_dataset(
    raw_dataset, tokenizer, accelerator, prompt_template, 
    *,
    sample_seed: int,
    data_ratio: float,
    max_seq_length: int,
    num_proc: int,
    load_from_cache_file: bool
):
    num_data = int(len(raw_dataset) * data_ratio)
    if sample_seed is not None:
        raw_dataset = raw_dataset.shuffle(sample_seed)
    dataset = raw_dataset.select(range(num_data))
    logger.info(f"Using {num_data} samples for training, which is {data_ratio*100:.2f}% of the whole dataset.")

    main_process_first = (
        accelerator.main_process_first() 
        if accelerator is not None 
        else nullcontext()
    )
    # Main process obeys load_from_cache_file (e.g. False to rebuild fresh cache);
    # non-main ranks run concurrently after main_process_first() and reuse rank 0's
    # freshly written cache instead of racing to overwrite the same arrow files.
    is_main = accelerator is None or accelerator.is_main_process
    rank_load_cache = load_from_cache_file if is_main else True
    with main_process_first:
        lm_dataset = dataset.map(
            partial(
                encode, 
                tokenizer=tokenizer,
                max_seq_length=max_seq_length,
                prompt_template=prompt_template
            ),
            batched=False,
            num_proc=num_proc,
            load_from_cache_file=rank_load_cache,
            remove_columns=dataset.column_names,
            desc="Tokenizing and reformatting the raw dataset",
        )
        
        # check truncated samples number
        lengths = sorted(lm_dataset["original_length"])
        num_truncated = sum(lm_dataset["was_truncated"])
        total = len(lm_dataset)
        logger.info(
            "Rows before map=%d; rows after map=%d; "
            "max length=%d; truncated=%d/%d (%.2f%%)",
            len(dataset),
            len(lm_dataset),
            max(lengths, default=0),
            num_truncated,
            total,
            100 * num_truncated / total if total else 0,
        )
        
        # filter
        num_before_filter = len(lm_dataset)
        lm_dataset = lm_dataset.filter(
            lambda example: (
                not example["was_truncated"] 
                and any(x != -100 for x in example['labels'])
            ),
            load_from_cache_file=rank_load_cache,
            desc="Removing truncated or empty completion samples"
        )
        num_after_filter = len(lm_dataset)
        logger.info(
            "Removed %d truncated or empty completion samples; %d remain.",
            num_before_filter - num_after_filter,
            num_after_filter,
        )
        lm_dataset = lm_dataset.remove_columns(["original_length", "was_truncated"])
        lm_dataset.set_format(type="torch", columns=["input_ids", "labels", "attention_mask"])
    return lm_dataset

def load_training_data(**kwargs):
    try:
        return load_dataset(**kwargs)
    except ConnectionError as error:
        # Slurm jobs may have an empty Datasets cache but a shared Hub cache.
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

        path = kwargs["path"]
        if not isinstance(path, str) or os.path.exists(path):
            raise
        try:
            snapshot = snapshot_download(
                path, repo_type="dataset", revision=kwargs.get("revision"),
                local_files_only=True,
            )
        except (HFValidationError, LocalEntryNotFoundError):
            raise error from None
        return load_dataset(**{**kwargs, "path": snapshot})


def preprocess_dataset(
    cfg, tokenizer, accelerator, prompt_config
):
    lm_datasets = []
    for dataset_cfg in cfg.data.dataset:
        logger.info(f"Process dataset: {dataset_cfg.name}...")
        raw_dataset = load_training_data(
            **OmegaConf.to_container(
                dataset_cfg.hf_dataset_kwargs, resolve=True
            )
        )
        lm_dataset = tokenize_one_dataset(
            raw_dataset, tokenizer, accelerator, 
            prompt_config[dataset_cfg.name],
            sample_seed=dataset_cfg.sample_seed,
            data_ratio=dataset_cfg.data_ratio,
            max_seq_length=cfg.data.max_seq_length,
            num_proc=cfg.data.num_proc,
            load_from_cache_file=cfg.data.load_from_cache_file,
        )
        lm_datasets.append(lm_dataset)
    full_lm_dataset = concatenate_datasets(lm_datasets).shuffle(seed=cfg.seed)
    lm_dataloader = DataLoader(
        full_lm_dataset,
        shuffle=True,
        batch_size=cfg.data.batch_size,
        collate_fn=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding="longest", pad_to_multiple_of=8, return_tensors="pt"
        ), # we do not give the model here since we focus on the CausalLM
    )
    logger.info("Finished preprocessing all datasets, and there are {} samples, {} batches in total.".format(len(full_lm_dataset), len(lm_dataloader)))
    return lm_dataloader