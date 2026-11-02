import json
import os
import random
import unicodedata
from pathlib import Path
from functools import cached_property
from tqdm import tqdm

from datasets import load_dataset, Features, Value

from llm_cl.workstation.utils import DatasetBase, TaskBase
TARGET_LANGUAGES = {
    "zh": "Chinese",
    "fr": "French",
}
def language_char_ratio(text, language):
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0

    def matches(char):
        name = unicodedata.name(char, "")
        if language == "Chinese":
            return name.startswith((
                "CJK UNIFIED IDEOGRAPH",
                "CJK COMPATIBILITY IDEOGRAPH",
            ))
        if language in ("English", "French"):
            return "LATIN" in name
        raise ValueError(f"Unsupported language: {language}")
    return sum(matches(char) for char in letters) / len(letters)

class NewsCommentaryDataset(DatasetBase):
    repo = "Helsinki-NLP/news_commentary"
    collection = "news_commentary"
    features = Features({
        "source_text": Value("string"),
        "target_text": Value("string"),
        "source_language": Value("string"),
        "target_language": Value("string"),
        "translation_score": Value("float32"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_test_overlap_kwargs = {
        "n": 8,
        "lcs_threshold": 0.6
    }
    def __init__(self, target_code, score_path=None, improvement_threshold=0.1):
        self.target_code = target_code
        self.pair = f"en-{target_code}"
        self.hf_datasets_kwargs = {
            "name": self.pair,
            "split": "train",
        }

        #
        self.translations_w_score = {}
        if score_path is not None:
            with open(score_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    sample = json.loads(line)
                    key = (sample["source_text"], sample["target_text"])
                    if (sample["hy_score"] - sample["target_score"]>= improvement_threshold):
                        self.translations_w_score[key] = (
                            sample["hy_text"],
                            sample["hy_score"],
                        )
                    else:
                        self.translations_w_score[key] = (
                            sample["target_text"],
                            sample["target_score"],
                        )
        super().__init__()


    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for raw_index, translation in zip(indices, examples["translation"]):
            source_text = translation["en"]
            original_target = translation[self.target_code]

            target_text, score = self.translations_w_score.get(
                (source_text, original_target),
                (original_target, None),
            )

            row = {
                "source_text": source_text,
                "target_text": target_text,
                "source_language": "English",
                "target_language": TARGET_LANGUAGES[self.target_code],
                "translation_score": score,
                "source": self.collection,
                "raw_index": (
                    f"{self.collection}|{self.pair}|{raw_index}"
                ),
            }
            for key, value in row.items():
                output[key].append(value)
        return output
    def filter_fn(self, sample):
        score = sample["translation_score"]
        if score is not None and score <= 0.5:
            return False

        for text_key, language_key in (
            ("source_text", "source_language"),
            ("target_text", "target_language"),
        ):
            text = sample[text_key]
            if not isinstance(text, str) or not text.strip():
                return False
            if language_char_ratio(text, sample[language_key]) < 0.9:
                return False
        return len(sample["source_text"].split()) >= 8
    def get_text_list(self):
        return [
            sample["source_text"] + "\n\n" + sample["target_text"]
            for sample in self.ds
        ]
    def sample(self, sample_num):
        selected_indices = random.sample(
            range(len(self.ds)),
            k=sample_num,
        )
        print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
        self.ds = self.ds.select(selected_indices)
        return selected_indices
        
class TranslationTask(TaskBase):
    features = Features({
        "source_text": Value("string"),
        "target_text": Value("string"),
        "source_language": Value("string"),
        "target_language": Value("string"),
        "translation_score": Value("float32"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_inner_overlap_kwargs = {
        "n_gram": 8,
        "n_hash": 128,
        "n_bands": 16,
    }
    total_sample_size = 100_000
    def __init__(self):
        self.dataset_list = [
            NewsCommentaryDataset(
                "zh",
                score_path="./news_commentary_en_zh_comet.jsonl",
                improvement_threshold=0.2,
            ),
            NewsCommentaryDataset(
                "fr",
                score_path="./news_commentary_en_fr_comet.jsonl",
                improvement_threshold=0.1,
            ),
        ]
        super().__init__()
    
    @cached_property
    def test_text_list(self):
        texts = []
        target_configs = {
            "zh": {
                "ntrex": "zho_Hans",
                "flores": "cmn_Hans",
            },
            "fr": {
                "ntrex": "fra_Latn",
                "flores": "fra_Latn",
            },
        }
        ntrex_en = load_dataset(
            "davidstap/NTREX",
            "eng_Latn",
            split="test",
        )
        flores_en = load_dataset(
            "openlanguagedata/flores_plus",
            "eng_Latn",
            split="devtest",
        )
        for dataset in self.dataset_list:
            target_code = dataset.target_code
            configs = target_configs[target_code]

            # ---------- NTREX：align by row ----------
            ntrex_target = load_dataset(
                "davidstap/NTREX",
                configs["ntrex"],
                split="test",
            )
            if len(ntrex_en) != len(ntrex_target):
                raise ValueError(f"NTREX en-{target_code}: different lengths")
            texts.extend(
                src["text"] + "\n\n" + tgt["text"]
                for src, tgt in zip(ntrex_en, ntrex_target)
            )

            # ---------- FLORES+：align by id ----------
            flores_target = load_dataset(
                "openlanguagedata/flores_plus",
                configs["flores"],
                split="devtest",
            )
            target_by_id = {
                sample["id"]: sample["text"]
                for sample in flores_target
            }
            if (
                len(target_by_id) != len(flores_target)
                or {sample["id"] for sample in flores_en}
                != set(target_by_id)
            ):
                raise ValueError(f"FLORES+ en-{target_code}: duplicate or mismatched IDs")
            texts.extend(
                sample["text"] + "\n\n" + target_by_id[sample["id"]]
                for sample in flores_en
            )

            print(
                f"[en-{target_code}] "
                f"NTREX: {len(ntrex_target):,}, "
                f"FLORES+: {len(flores_target):,}"
            )
        return tuple(texts)

    def sample(self):
        assert self.total_sample_size % len(self.dataset_list) == 0
        samples_per_pair = self.total_sample_size // len(self.dataset_list)
        for ds in self.dataset_list:
            ds.sample(samples_per_pair)
        print(f"total_num_dataset:{self.total_sample_size}")
        return self



if __name__ == "__main__":
    task = TranslationTask.build(2026)
    task.save_to_disk("dataset")
    task.push_to_hub(
        repo_id="hfpengmi0041/cl-translation",
        private=False,
    )