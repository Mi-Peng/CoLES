from pathlib import Path
import os
import json
from itertools import islice
from tqdm import tqdm
import torch

from llm_cl.workstation.multilingual.translation_task import NewsCommentaryDataset, WikipediaDataset
from llm_cl.workstation.multilingual.comet_score import load_comet_model, score_translation
from llm_cl.workstation.multilingual.hy_translater import load_hy, hy_translate


def compare_translation(
    json_path,
    output_path,
    chunk_size=256,
    model_id="Unbabel/wmt23-cometkiwi-da-xl",
    batch_size=16,
    gpus=1,
):
    comet_model = load_comet_model(model_id)

    json_path = Path(json_path)
    output_path = Path(output_path)
    if json_path.resolve() == output_path.resolve():  
        raise ValueError("input json and output json are same.")
    def iter_samples():
        with json_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    
    # count the completed text & clear the incomplete json in the end
    completed = 0
    if output_path.exists():
        with output_path.open("r+b") as f:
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
    samples_iter = iter_samples()
    skipped = 0
    for _ in islice(samples_iter, completed):
        skipped += 1
    assert skipped == completed
    print(f"Resuming from: {completed:,}", flush=True)

    # continue 
    processed = completed
    with output_path.open("a", encoding="utf-8") as f:
        while True:
            samples = list(islice(samples_iter, chunk_size))
            if not samples:
                break
            
            target_text_scores = score_translation(
                model=comet_model,
                source_texts=[s["source_text"] for s in samples],
                translations=[s["target_text"] for s in samples],
                batch_size=batch_size,
                gpus=gpus,
            )
            hy_text_scores = score_translation(
                model=comet_model,
                source_texts=[s["source_text"] for s in samples],
                translations=[s["hy_text"] for s in samples],
                batch_size=batch_size,
                gpus=gpus,
            )
            assert len(target_text_scores) == len(hy_text_scores) == len(samples)
            for sample, t_score, hy_score in zip(samples, target_text_scores, hy_text_scores):
                scored_sample = {
                    **sample,
                    "target_score": t_score,
                    "hy_score": hy_score,
                }
                f.write(
                    json.dumps(scored_sample, ensure_ascii=False)
                    + "\n"
                )
            f.flush()
            os.fsync(f.fileno())

            processed += len(samples)
            print(f"Scored: {processed:,}", flush=True)
    return output_path


@torch.inference_mode()
def translate_by_hy(
    output_path,
    samples,
    target_code,
    model_id="tencent/HY-MT1.5-7B",
    batch_size=16,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # count the completed text & clear the incomplete json in the end
    completed = 0
    if output_path.exists():
        with output_path.open("r+b") as f:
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

    print(
        f"Resuming from: {completed:,}/{len(samples):,}",
        flush=True,
    )
    if completed == len(samples):
        return output_path

    tokenizer, model = load_hy(model_id)
    with output_path.open("a", encoding="utf-8") as f:
        with tqdm(
            total=len(samples),
            initial=completed,
            desc=f"HY translating en->{target_code}",
            unit="sample",
        ) as pbar:
            for start in range(completed, len(samples), batch_size):
                batch = samples[start:start + batch_size]

                translations = hy_translate(
                    tokenizer=tokenizer,
                    model=model,
                    source_texts=[s["source_text"] for s in batch],
                    target_codes=[target_code] * len(batch),
                    batch_size=batch_size,
                )

                for sample, translation in zip(batch, translations):
                    f.write(json.dumps(
                        {
                            **sample,
                            "hy_text": translation,
                        },
                        ensure_ascii=False,
                    ) + "\n")

                f.flush()
                os.fsync(f.fileno())

                pbar.update(len(batch))

    return output_path


def helper_main():
    for target_code in ["zh", "fr"]:
        output_path = f"./news_commentary_en_{target_code}_hy.jsonl"
        ds = NewsCommentaryDataset(target_code)
        source_texts = [
            {
                "source_text": sample["translation"]["en"],
                "target_text": sample["translation"][target_code]
            }
            for sample in ds.ds
        ]
        translate_by_hy(
            output_path,
            source_texts,
            target_code,
            model_id="tencent/HY-MT1.5-7B",
            batch_size=64,
        )
        json_path = f"./news_commentary_en_{target_code}_hy.jsonl"
        output_path = f"./news_commentary_en_{target_code}_comet.jsonl"
        compare_translation(
            json_path,
            output_path,
            chunk_size=256,
            model_id="Unbabel/wmt23-cometkiwi-da-xl",
            batch_size=16,
            gpus=1,
        )


if __name__ == "__main__":
    helper_main()
