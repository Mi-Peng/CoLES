import re
import json
import random
from tqdm import tqdm
from functools import cached_property
from collections import defaultdict, Counter
from abc import abstractmethod

from datasets import load_dataset, Features, Value

from llm_cl.workstation.utils import DatasetBase, TaskBase

LANGUAGE_ALIASES = {
    "py": "python",
    "python3": "python",

    "cs": "csharp",
    "c#": "csharp",

    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",

    "js": "javascript",
    "ts": "typescript",

    "golang": "go",
    "rs": "rust",
    "rb": "ruby",

    "objc": "objective-c",
    "objectivec": "objective-c",

    "yml": "yaml",
    "sh": "shell",
    "shellscript": "shell",

    "ps1": "powershell",
    "pwsh": "powershell",

    "docker": "dockerfile",
    "make": "makefile",
    "text": "plaintext",
    "txt": "plaintext",
}

class CodeDataset(DatasetBase):
    features = Features({
        "problem": Value("string"),
        "solution": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
        "language": Value("string"),
    })
    @abstractmethod
    def map_fn(self, examples, indices):
        raise NotImplementedError
    
    def filter_fn(self, sample):
        # Reject empty problem/solution before overlap string concatenation.
        if not all(
            isinstance(sample[key], str) and sample[key].strip()
            for key in ("problem", "solution")
        ):
            return False
        return sample["language"] == "python"

    def sample(self, sample_num):
        if sample_num < len(self.ds):
            selected_indices = random.sample(
                range(len(self.ds)),
                k=sample_num,
            )
            print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
            self.ds = self.ds.select(selected_indices)
            return selected_indices
        else:
            print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
            return range(len(self.ds))
        
    def get_text_list(self):
        for item in self.ds:
            yield item["problem"] + "\n\n" + item["solution"]



class CodeFeedBackInstruction(CodeDataset):
    repo = "m-a-p/CodeFeedback-Filtered-Instruction"
    collection = "CodeFeedBackInstruction"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 13,
        "lcs_threshold": 0.6
    }


    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "problem": examples["query"][i],
                "solution": examples["answer"][i],
                "source": self.collection,
                "language": examples["lang"][i],
                "raw_index": f"{self.collection}/{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output
    
class KodCodeV1Dataset(CodeDataset):
    repo = "KodCode/KodCode-V1"
    collection = "KodCodeV1"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 13,
        "lcs_threshold": 0.6
    }

    features = Features({
        **CodeDataset.features,
        "subset": Value("string"),
    })
    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "problem": examples["question"][i],
                "solution": examples["solution"][i],
                "source": self.collection,
                "language": "python",
                "raw_index": f"{self.collection}/{raw_index}",
                "subset": examples["subset"][i]
            }
            for key in output:
                output[key].append(row[key])
        return output

    def filter_fn(self, sample):
        return (
            super().filter_fn(sample)
            and sample["subset"] == "Docs"
        )

class OpenCodeInstructDataset(CodeDataset):
    repo = "nvidia/OpenCodeInstruct"
    collection = "OpenCodeInstruct"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 13,
        "lcs_threshold": 0.6
    }

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "problem": examples["input"][i],
                "solution": examples["output"][i],
                "source": self.collection,
                "language": "python",
                "raw_index": f"{self.collection}/{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output

class CodeTask(TaskBase):
    dataset_list = [
        CodeFeedBackInstruction(),
        KodCodeV1Dataset(),
        OpenCodeInstructDataset(),
    ]
    features = Features({
        "problem": Value("string"),
        "solution": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_inner_overlap_kwargs = {
        "n_gram": 16,
        "n_hash": 64,
        "n_bands": 8,
    }
    total_sample_size = 100_000
    def sample(self):
        allocate = 0
        codefeedback, kodcode, opencode = self.dataset_list
        codefeedback.sample(int(self.total_sample_size * 0.3))
        kodcode.sample(int(self.total_sample_size * 0.2))
        allocate += len(codefeedback) + len(kodcode)
        remaining = self.total_sample_size - allocate
        opencode.sample(remaining)
        return self

    @cached_property
    def test_text_list(self):
        _test_text_list = []
        humaneval = load_dataset("openai/openai_humaneval", split="test")
        for item in humaneval:
            _test_text_list.append(item["prompt"]+ "\n\n" + item["canonical_solution"])
        math = load_dataset("google-research-datasets/mbpp", "full", split="test")
        for item in math:
            _test_text_list.append(item["text"] + "\n\n" + item["code"])
        bigcode = load_dataset("bigcode/bigcodebench", split="v0.1.4")
        for item in bigcode:
            _test_text_list.append(item["instruct_prompt"] + "\n\n" + item["complete_prompt"] + "\n\n" + item["canonical_solution"])
        return tuple(_test_text_list)

if __name__ == "__main__":
    task = CodeTask.build(2026)
    task.save_to_disk("dataset")
    task.push_to_hub(
        repo_id="hfpengmi0041/cl-code",
        private=False,
    )