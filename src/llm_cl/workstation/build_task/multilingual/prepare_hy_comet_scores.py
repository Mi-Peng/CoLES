"""Offline preparation of the score files that TranslationTask reads.

For each news_commentary pair (en-zh, en-fr):
  1. translate the English sources with HY-MT1.5-7B   -> news_commentary_en_{code}_hy.jsonl
  2. score the original and the HY translation with CometKiwi (reference-free QE)
                                                        -> news_commentary_en_{code}_comet.jsonl
Both steps append to their jsonl and resume from where a previous run stopped.
All news_commentary rows are processed (TranslationTask filters them later).
Usage: python prepare_hy_comet_scores.py {zh|fr}
"""

import os
import sys
import json
from pathlib import Path
from itertools import islice

import torch
from tqdm import tqdm
from datasets import load_dataset
from comet import load_from_checkpoint
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM



# ---------------------------------------------------------------- 1. HY-MT translation
def hy_prompt(code, text):
    if code == "zh":
        return (
            "将以下文本翻译为中文，"
            "注意只需要输出翻译后的结果，不要额外解释：\n\n"
            f"{text}"
        )
    if code == "fr":
        return (
            "Translate the following segment into French, "
            "without additional explanation.\n\n"
            f"{text}"
        )
    raise ValueError(f"Unsupported target: {code}")


def load_hy_model(model_id="tencent/HY-MT1.5-7B"):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def hy_translate_batch(tokenizer, model, source_texts, target_codes, batch_size=16):
    if len(source_texts) != len(target_codes):
        raise ValueError("Input lists must have equal lengths")

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    translations = []
    for start in range(0, len(source_texts), batch_size):
        texts = source_texts[start:start + batch_size]
        codes = target_codes[start:start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": hy_prompt(code, text)}],
                tokenize=False,
                add_generation_prompt=False,
            )
            for text, code in zip(texts, codes)
        ]
        inputs = tokenizer(
            prompts,
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(model.device)
        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        translations.extend(
            text.strip()
            for text in tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        )
    return translations


# ---------------------------------------------------------------- 2. CometKiwi scoring
def load_cometkiwi(model_id="Unbabel/wmt23-cometkiwi-da-xl"):
    model_dir = snapshot_download(
        repo_id=model_id,
        token=True,
        allow_patterns=["hparams.yaml", "checkpoints/model.ckpt"],
    )
    model = load_from_checkpoint(str(Path(model_dir) / "checkpoints/model.ckpt"))
    model.eval()
    return model.to("cuda")


def cometkiwi_scores(model, source_texts, translations, batch_size=16, gpus=1):
    if len(source_texts) != len(translations):
        raise ValueError("Input lists must have equal lengths")
    if not source_texts:
        return []
    data = [
        {"src": source, "mt": translation}
        for source, translation in zip(source_texts, translations)
    ]
    prediction = model.predict(data, batch_size=batch_size, gpus=gpus)
    return [float(score) for score in prediction.scores]


# ---------------------------------------------------------------- 3. resumable jsonl steps
def count_completed_lines(path):
    """Number of complete json lines in `path`; a half-written last line is truncated."""
    path = Path(path)
    completed = 0
    if not path.exists():
        return completed
    with path.open("r+b") as f:
        while True:
            position = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if f.read().strip():
                    raise
                f.seek(position)
                f.truncate()
                break
            completed += 1
            if not line.endswith(b"\n"):
                f.seek(0, 2)
                f.write(b"\n")
                break
    return completed


@torch.inference_mode()
def write_hy_translations(output_path, samples, target_code, model_id="tencent/HY-MT1.5-7B", batch_size=16):
    """samples: list of {"source_text", "target_text"}; appends each with its "hy_text"."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = count_completed_lines(output_path)
    print(f"Resuming from: {completed:,}/{len(samples):,}", flush=True)
    if completed == len(samples):
        return output_path

    tokenizer, model = load_hy_model(model_id)
    with output_path.open("a", encoding="utf-8") as f, tqdm(
        total=len(samples),
        initial=completed,
        desc=f"HY translating en->{target_code}",
        unit="sample",
    ) as pbar:
        for start in range(completed, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            translations = hy_translate_batch(
                tokenizer,
                model,
                [s["source_text"] for s in batch],
                [target_code] * len(batch),
                batch_size=batch_size,
            )
            for sample, translation in zip(batch, translations):
                f.write(json.dumps({**sample, "hy_text": translation}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            pbar.update(len(batch))
    return output_path


def write_comet_scores(hy_path, output_path, chunk_size=256, model_id="Unbabel/wmt23-cometkiwi-da-xl",
                       batch_size=16, gpus=1):
    """Adds target_score (original translation) and hy_score (HY translation) to every hy_path line."""
    hy_path, output_path = Path(hy_path), Path(output_path)
    if hy_path.resolve() == output_path.resolve():
        raise ValueError("input json and output json are same.")

    def iter_samples():
        with hy_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    completed = count_completed_lines(output_path)
    samples_iter = iter_samples()
    skipped = sum(1 for _ in islice(samples_iter, completed))
    assert skipped == completed
    print(f"Resuming from: {completed:,}", flush=True)

    model = load_cometkiwi(model_id)
    processed = completed
    with output_path.open("a", encoding="utf-8") as f:
        while True:
            samples = list(islice(samples_iter, chunk_size))
            if not samples:
                break
            sources = [s["source_text"] for s in samples]
            target_scores = cometkiwi_scores(model, sources, [s["target_text"] for s in samples], batch_size, gpus)
            hy_scores = cometkiwi_scores(model, sources, [s["hy_text"] for s in samples], batch_size, gpus)
            assert len(target_scores) == len(hy_scores) == len(samples)
            for sample, t_score, hy_score in zip(samples, target_scores, hy_scores):
                f.write(json.dumps(
                    {**sample, "target_score": t_score, "hy_score": hy_score},
                    ensure_ascii=False,
                ) + "\n")
            f.flush()
            os.fsync(f.fileno())
            processed += len(samples)
            print(f"Scored: {processed:,}", flush=True)
    return output_path


# ---------------------------------------------------------------- 4. main
def news_commentary_pairs(target_code):
    """All news_commentary en-{code} (source, original translation) pairs."""
    raw = load_dataset("Helsinki-NLP/news_commentary", f"en-{target_code}", split="train")
    return [
        {"source_text": translation["en"], "target_text": translation[target_code]}
        for translation in raw["translation"]
    ]


def main(target_code):
    hy_path = f"./news_commentary_en_{target_code}_hy.jsonl"
    comet_path = f"./news_commentary_en_{target_code}_comet.jsonl"
    write_hy_translations(
        hy_path,
        news_commentary_pairs(target_code),
        target_code,
        model_id="tencent/HY-MT1.5-7B",
        batch_size=64,
    )
    write_comet_scores(
        hy_path,
        comet_path,
        chunk_size=256,
        model_id="Unbabel/wmt23-cometkiwi-da-xl",
        batch_size=16,
        gpus=1,
    )


if __name__ == "__main__":
    main(sys.argv[1])
