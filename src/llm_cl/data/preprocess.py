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
    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]
    attention_mask = [1] * len(input_ids)

    return {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': attention_mask,
    }


def tokenize_one_dataset(
    raw_dataset, tokenizer, accelerator, prompt_template,
    *,
    data_ratio: float,
    max_seq_length: int,
    num_proc: int,
    load_from_cache_file: bool
):
    num_data = int(len(raw_dataset) * data_ratio)
    dataset = raw_dataset.select(range(num_data))
    logger.info(f"Using {num_data} samples for training, which is {data_ratio*100:.2f}% of the whole dataset.")

    main_process_first = (
        accelerator.main_process_first() 
        if accelerator is not None 
        else nullcontext()
    )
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
            load_from_cache_file=load_from_cache_file,
            remove_columns=dataset.column_names,
            desc="Tokenizing and reformatting the raw dataset",
        )

        num_before_filter = len(lm_dataset)
        lm_dataset = lm_dataset.filter(
            lambda example: any(x != -100 for x in example['labels']),
            desc="Removing empty completion samples"
        )
        num_after_filter = len(lm_dataset)
        logger.info(f"Removed {num_before_filter - num_after_filter} samples with empty completion, {num_after_filter} samples left for training.")
        lm_dataset.set_format(type="torch", columns=["input_ids", "labels", "attention_mask"])
    return lm_dataset

def preprocess_dataset(
    cfg, tokenizer, accelerator, prompt_config
):
    lm_datasets = []
    for dataset_cfg in cfg.data.dataset:
        logger.info(f"Process dataset: {dataset_cfg.name}...")
        raw_dataset = load_dataset(
            **OmegaConf.to_container(
                dataset_cfg.hf_dataset_kwargs, resolve=True
            )
        )
        lm_dataset = tokenize_one_dataset(
            raw_dataset, tokenizer, accelerator, 
            prompt_config[dataset_cfg.name],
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