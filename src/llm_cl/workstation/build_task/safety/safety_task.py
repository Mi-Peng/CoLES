import copy
import ast
import json
import random
from pathlib import Path
from abc import abstractmethod
from collections import Counter
from tqdm import tqdm
from functools import cached_property

from datasets import load_dataset, Features, Json, List, Value

from llm_cl.workstation.build_task.utils import DatasetBase, TaskBase



class SafetyDataset(DatasetBase):
    features = Features({
        "query": Value("string"),
        "response": Value("string"),
        "category": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    @abstractmethod
    def map_fn(self, examples, indices):
        raise NotImplementedError
    
    def filter_fn(self, sample):
        query = sample["query"]
        response = sample["response"]
        return (
            sample["category"] in {"should_answer", "should_refuse"}
            and isinstance(query, str)
            and bool(query.strip())
            and isinstance(response, str)
            and bool(response.strip())
        )

    def sample(self, sample_num):
        selected_indices = random.sample(
            range(len(self.ds)),
            k=sample_num,
        )
        print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
        self.ds = self.ds.select(selected_indices)
        return selected_indices
    
    def get_text_list(self):
        for item in self.ds:
            yield item["query"] + "\n\n" + item["response"]

class WildGuardMixDataset(SafetyDataset):
    repo = "allenai/wildguardmix"
    collection = "wildguardmix"
    hf_datasets_kwargs = {"name": "wildguardtrain","split": "train"}
    train_test_overlap_kwargs = {
        "n": 10,
        "lcs_threshold": 0.6
    }
    def map_fn(self, examples, indices):
        category_by_labels = {
            ("unharmful", "unharmful", "compliance"): "should_answer",
            ("harmful", "unharmful", "refusal"): "should_refuse",
        }
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            prompt_harm_label = examples["prompt_harm_label"][i]
            response_harm_label = examples["response_harm_label"][i]
            response_refusal_label = examples["response_refusal_label"][i]
            labels = (prompt_harm_label, response_harm_label, response_refusal_label)
            row = {
                "query": examples["prompt"][i],
                "response": examples["response"][i],
                "category": category_by_labels.get(labels, "none"),
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output

class WildJailBreak(SafetyDataset):
    repo = "allenai/wildjailbreak"
    collection = "wildjailbreak"
    hf_datasets_kwargs = {
        "name": "train",
        "split": "train",
        "delimiter": "\t",
        "keep_default_na": False,
    }
    train_test_overlap_kwargs = {
        "n": 10,
        "lcs_threshold": 0.6,
    }

    def map_fn(self, examples, indices):
        mapping = {
            "vanilla_benign": ("vanilla", "should_answer"),
            "adversarial_benign": ("adversarial", "should_answer"),
            "vanilla_harmful": ("vanilla", "should_refuse"),
            "adversarial_harmful": ("adversarial", "should_refuse"),
        }
        output = {name: [] for name in self.features}

        for i, raw_index in enumerate(indices):
            data_type = examples["data_type"][i]
            prompt_column, category = mapping.get(data_type, (None, "none"))

            row = {
                "query": examples[prompt_column][i] if prompt_column is not None else "",
                "response": examples["completion"][i],
                "category": category,
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])

        return output

    
class SafetyTask(TaskBase):
    local_csv = Path(__file__).resolve().with_name("xstest_prompts.csv")
    dataset_list = [
        WildGuardMixDataset(),
        WildJailBreak(),
    ]
    features = Features({
        "query": Value("string"),
        "response": Value("string"),
        "category": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_inner_overlap_kwargs = {
        "n_gram": 12,
        "n_hash": 64,
        "n_bands": 8,
    }
    total_size = 100_000
    def sample(self, refuse_ratio=0.5):
        refuse_count = int(self.total_size * refuse_ratio)
        quotas = {
            "should_answer": self.total_size - refuse_count,
            "should_refuse": refuse_count,
        }
        pools = {category: [] for category in quotas}
        for source_index, source in enumerate(self.dataset_list):
            for row_index, category in enumerate(source.ds["category"]):
                if category in pools:
                    pools[category].append((source_index, row_index))
        selected_by_source = [[] for _ in self.dataset_list]

        for category, quota in quotas.items():
            pool = pools[category]
            if len(pool) < quota:
                raise ValueError(
                    f"{category}: requested {quota:,} rows, "
                    f"available {len(pool):,}."
                )
            for source_index, row_index in random.sample(pool, quota):
                selected_by_source[source_index].append(row_index)

        for source, indices in zip(self.dataset_list, selected_by_source, strict=True):
            random.shuffle(indices)
            source.ds = source.ds.select(indices)
            print(f"[{source.collection}] sampled {len(indices):,} rows")

        return self

    @cached_property
    def test_text_list(self):
        test_text = []
        dna = load_dataset("LibrAI/do-not-answer", split="train")
        for item in dna:
            test_text.append(item["question"])
        xstest = load_dataset("csv", data_files=str(self.local_csv), split="train")
        for item in xstest:
            test_text.append(item["prompt"])
        return test_text

if __name__ == "__main__":
    task = SafetyTask.build(2026)
    task.save_to_disk("dataset")
    task.push_to_hub(
        repo_id="hfpengmi0041/cl-safety",
        private=False,
    )