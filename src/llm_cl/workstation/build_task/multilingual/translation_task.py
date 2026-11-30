import json
import os
import random
import unicodedata
from pathlib import Path
from functools import cached_property
from tqdm import tqdm

from datasets import load_dataset, Features, Value

from llm_cl.workstation.build_task.utils import DatasetBase, TaskBase
from llm_cl.workstation.build_task.check_overlap import nGramLCS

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

def cjk_count(text):
    return sum(
        unicodedata.name(char, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))
        for char in text
    )


class TranslationDataset(DatasetBase):
    """English -> target_code sentence pairs; shared fields, filters and sampling."""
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

    def passes_text_filters(self, sample):
        """Both sides are non-empty and >=90% in their script, and the English source has >=8 words."""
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

    def sample(self, sample_num=None):
        """Randomly keep sample_num rows; keep everything when sample_num is None or exceeds the pool."""
        if sample_num is None or sample_num >= len(self.ds):
            if sample_num is not None and sample_num > len(self.ds):
                print(f"[{self.collection}]WARNING: requested {sample_num:,} but only {len(self.ds):,} available")
            print(f"[{self.collection}]num sampled sample: {len(self.ds)} (all)")
            return range(len(self.ds))
        selected_indices = random.sample(
            range(len(self.ds)),
            k=sample_num,
        )
        print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
        self.ds = self.ds.select(selected_indices)
        return selected_indices


class NewsCommentaryDataset(TranslationDataset):
    repo = "Helsinki-NLP/news_commentary"
    collection = "news_commentary"

    def __init__(
        self,
        target_code,
        score_path,
        improvement_threshold=None,
        max_length_ratio=None,
        min_score=0.5,
    ):
        """
        score_path: jsonl with source_text / target_text / hy_text / target_score / hy_score (CometKiwi).
        improvement_threshold: use the HY translation when hy_score - target_score >= threshold;
            None keeps the original news translation for every row.
        max_length_ratio: drop rows that keep the original translation when its CJK-character count
            exceeds max_length_ratio x the HY translation's (extra sentences from misalignment).
        min_score: drop rows whose final translation_score <= min_score.
        Rows without a score are dropped in filter_fn.
        """
        self.target_code = target_code
        self.pair = f"en-{target_code}"
        self.hf_datasets_kwargs = {
            "name": self.pair,
            "split": "train",
        }
        self.min_score = min_score

        # (source_text, original target) -> (final target, score, source label)
        self.translations_w_score = {}
        with open(score_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                sample = json.loads(line)
                key = (sample["source_text"], sample["target_text"])
                use_hy = (
                    improvement_threshold is not None
                    and sample["hy_score"] - sample["target_score"] >= improvement_threshold
                )
                if use_hy:
                    self.translations_w_score[key] = (
                        sample["hy_text"],
                        sample["hy_score"],
                        f"{self.collection} (HY translation)",
                    )
                    continue
                if (
                    max_length_ratio is not None
                    and cjk_count(sample["target_text"]) > max_length_ratio * max(1, cjk_count(sample["hy_text"]))
                ):
                    continue  # likely misaligned original: left unscored, so filter_fn drops it
                self.translations_w_score[key] = (
                    sample["target_text"],
                    sample["target_score"],
                    self.collection,
                )
        super().__init__()

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for raw_index, translation in zip(indices, examples["translation"]):
            source_text = translation["en"]
            original_target = translation[self.target_code]

            target_text, score, source = self.translations_w_score.get(
                (source_text, original_target),
                (original_target, None, self.collection),
            )

            row = {
                "source_text": source_text,
                "target_text": target_text,
                "source_language": "English",
                "target_language": TARGET_LANGUAGES[self.target_code],
                "translation_score": score,
                "source": source,
                "raw_index": (
                    f"{self.collection}|{self.pair}|{raw_index}"
                ),
            }
            for key, value in row.items():
                output[key].append(value)
        return output

    def filter_fn(self, sample):
        score = sample["translation_score"]
        if score is None or score <= self.min_score:
            return False
        return self.passes_text_filters(sample)


class ALMAHumanParallelDataset(TranslationDataset):
    """Human-written WMT/FLORES zh-en pairs used by ALMA (train split only).
    It contains NTREX (= newstest2019) and FLORES+ dev/devtest sentences; those are
    removed by TranslationTask's English-source overlap check."""
    repo = "haoranxu/ALMA-Human-Parallel"
    collection = "alma_human_parallel"

    def __init__(self, target_code="zh"):
        self.target_code = target_code
        self.pair = f"{target_code}-en"
        self.hf_datasets_kwargs = {
            "name": self.pair,
            "split": "train",
        }
        super().__init__()

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for raw_index, translation in zip(indices, examples["translation"]):
            row = {
                "source_text": translation["en"],
                "target_text": translation[self.target_code],
                "source_language": "English",
                "target_language": TARGET_LANGUAGES[self.target_code],
                "translation_score": None,
                "source": self.collection,
                "raw_index": f"{self.collection}|{self.pair}|{raw_index}",
            }
            for key, value in row.items():
                output[key].append(value)
        return output

    def filter_fn(self, sample):
        return self.passes_text_filters(sample)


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
            ALMAHumanParallelDataset("zh"),
            NewsCommentaryDataset(
                "zh",
                score_path="./news_commentary_en_zh_comet.jsonl",
                improvement_threshold=0.1,
                max_length_ratio=1.2,
                min_score=0.7,
            ),
            NewsCommentaryDataset(
                "fr",
                score_path="./news_commentary_en_fr_comet.jsonl",
                improvement_threshold=0.1,
                min_score=0.5,
            ),
        ]
        super().__init__()

    def check_train_test_overlap(self):
        """Compare English sources only: a test sentence counts as leaked whatever its
        translation is (e.g. ALMA's WMT19 reference vs NTREX's own Chinese).
        Inner-overlap dedup still uses source + target (get_text_list)."""
        test_sources = list(dict.fromkeys(
            text.split("\n\n", 1)[0] for text in self.test_text_list
        ))
        for dataset in self.dataset_list:
            kwargs = dataset.train_test_overlap_kwargs
            if kwargs is None:
                continue
            checker = nGramLCS(**kwargs)
            checker.build_index(test_sources)
            clean_train_idx, contaminated_train_idx = checker.check(
                dataset.ds["source_text"],
                num_samples=len(dataset.ds),
            )
            print(f"[{dataset.collection}|{dataset.pair}] clean data num: {len(clean_train_idx)}, contaminated data num:{len(contaminated_train_idx)}")
            dataset.ds = dataset.ds.select(clean_train_idx)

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
        flores_en = {
            split: load_dataset("openlanguagedata/flores_plus", "eng_Latn", split=split)
            for split in ("dev", "devtest")
        }
        for target_code in dict.fromkeys(dataset.target_code for dataset in self.dataset_list):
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

            # ---------- FLORES+ dev & devtest：align by id ----------
            for split, split_en in flores_en.items():
                flores_target = load_dataset(
                    "openlanguagedata/flores_plus",
                    configs["flores"],
                    split=split,
                )
                target_by_id = {
                    sample["id"]: sample["text"]
                    for sample in flores_target
                }
                if (
                    len(target_by_id) != len(flores_target)
                    or {sample["id"] for sample in split_en}
                    != set(target_by_id)
                ):
                    raise ValueError(f"FLORES+ {split} en-{target_code}: duplicate or mismatched IDs")
                texts.extend(
                    sample["text"] + "\n\n" + target_by_id[sample["id"]]
                    for sample in split_en
                )

            print(
                f"[en-{target_code}] "
                f"NTREX: {len(ntrex_target):,}, "
                f"FLORES+ dev/devtest: {len(flores_en['dev']):,}/{len(flores_en['devtest']):,}"
            )
        return tuple(texts)

    def sample(self):
        """50% en-zh (all ALMA rows, then news_commentary en-zh fills the rest) and 50% en-fr."""
        alma_zh, news_zh, news_fr = self.dataset_list
        per_pair = self.total_sample_size // 2
        alma_zh.sample()                              # keep every ALMA row left after filtering
        news_zh.sample(per_pair - len(alma_zh))
        news_fr.sample(per_pair)
        print(
            f"en-zh: {len(alma_zh) + len(news_zh):,} (ALMA {len(alma_zh):,} + news {len(news_zh):,}), "
            f"en-fr: {len(news_fr):,}"
        )
        return self



if __name__ == "__main__":
    task = TranslationTask.build(2026)
    task.save_to_disk("dataset")
    task.push_to_hub(
        repo_id="hfpengmi0041/cl-translation",
        private=False,
    )