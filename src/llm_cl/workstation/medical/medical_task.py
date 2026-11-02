import copy
import ast
import json
import random
from pathlib import Path
from abc import abstractmethod
from collections import Counter
from tqdm import tqdm
from functools import cached_property

from datasets import load_dataset, Features, Value

from llm_cl.workstation.utils import DatasetBase, TaskBase

# train:
# TsinghuaC3I/UltraMedical: Exam
# test:
# mmlu medical part + medqa_4options

class UltraMedicalDataset(DatasetBase):
    repo = "TsinghuaC3I/UltraMedical"
    collection = "UltraMedical"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 13,
        "lcs_threshold": 0.6
    }
    features = Features({
        "question": Value("string"),
        "response": Value("string"),
        "answer": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            if examples["type"][i] != "Exam":
                continue

            messages = {
                message["from"]: message["value"]
                for message in examples["conversations"][i]
            }
            row = {
                "question": messages["human"],
                "response": messages["gpt"],
                "answer": examples["answer"][i],
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output

    def filter_fn(self, sample):
        return True
    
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
            yield item["question"]


class MedicalTask(TaskBase):
    dataset_list = [
        UltraMedicalDataset()
    ]
    features = Features({
        "question": Value("string"),
        "response": Value("string"),
        "answer": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_inner_overlap_kwargs = {
        "n_gram": 13,
        "n_hash": 128,
        "n_bands": 16,
    }
    total_sample_size = 100_000
    def sample(self):
        if len(self.dataset_list[0].ds) < self.total_sample_size:
            raise ValueError(f"sampling requires {self.total_sample_size} data, but only {len(self.dataset_list[0].ds)} available")
        self.dataset_list[0].sample(self.total_sample_size)
        return self

    @cached_property
    def test_text_list(self):
        texts = []
        subjects = (
            "anatomy",
            "clinical_knowledge",
            "college_medicine",
            "medical_genetics",
            "professional_medicine",
            "college_biology",
        )
        for subject in subjects:
            dataset = load_dataset(
                "cais/mmlu",
                subject,
                split="test",
            )
            for item in dataset:
                options = "\n".join(
                    f"{letter}. {text}"
                    for letter, text in zip("ABCD", item["choices"])
                )
                answer = item["choices"][int(item["answer"])]

                texts.append(
                    item["question"].strip()
                    + "\n"
                    + options
                )
        medqa = load_dataset(
            "GBaker/MedQA-USMLE-4-options-hf",
            split="test",
        )
        for item in medqa:
            choices = [item[f"ending{i}"] for i in range(4)]
            options = "\n".join(
                f"{letter}. {text}"
                for letter, text in zip("ABCD", choices)
            )
            answer = choices[int(item["label"])]

            texts.append(
                item["sent1"].strip()
                + "\n"
                + options
            )
        return tuple(texts)

if __name__ == "__main__":
    task = MedicalTask.build(2026)
    task.save_to_disk("dataset")
    task.push_to_hub(
        repo_id="hfpengmi0041/cl-medical",
        private=False,
    )
