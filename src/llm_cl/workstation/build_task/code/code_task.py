import re
import random
from functools import cached_property
from abc import abstractmethod

from datasets import load_dataset, Features, Value

from llm_cl.workstation.build_task.utils import DatasetBase, TaskBase

PYTHON_BLOCK = re.compile(r"```(?:python|py|python3)?[ \t]*\n(.*?)```", re.S | re.I)


def extract_code(text):
    """Code of the first ```python (or untagged) block; "" if there is none."""
    m = PYTHON_BLOCK.search(text or "")
    return m.group(1).strip("\n") if m else ""


class CodeDataset(DatasetBase):
    features = Features({
        "query": Value("string"),
        "response": Value("string"),
        "code": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    @abstractmethod
    def map_fn(self, examples, indices):
        raise NotImplementedError
    
    def filter_fn(self, sample):
        # Reject empty query/response/code before overlap string concatenation.
        return all(
            isinstance(sample[key], str) and sample[key].strip()
            for key in ("query", "response", "code")
        )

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
            print(f"[{self.collection}]num sampled sample: {len(self.ds)} (all)")
            return range(len(self.ds))
        
    def get_text_list(self):
        for item in self.ds:
            yield item["query"] + "\n\n" + item["response"]



class OpenCoderPackageInstruct(CodeDataset):
    """OpenCoder opc-sft-stage2 / package_instruct: library-usage questions generated from PyDoc
    (no unit tests; responses are a ```python block followed by an explanation)."""
    repo = "OpenCoder-LLM/opc-sft-stage2"
    collection = "OpenCoderPackageInstruct"
    hf_datasets_kwargs = {"name": "package_instruct", "split": "train"}
    train_test_overlap_kwargs = {
        "n": 18,
        "lcs_threshold": 0.6
    }

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "query": examples["instruction"][i],
                "response": examples["output"][i],
                "code": extract_code(examples["output"][i]),
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output

class KodCodeV1Dataset(CodeDataset):
    repo = "KodCode/KodCode-V1"
    collection = "KodCodeV1"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 18,
        "lcs_threshold": 0.6
    }

    features = Features({
        **CodeDataset.features,
        "subset": Value("string"),
    })
    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            code = examples["solution"][i].strip("\n")
            row = {
                "query": examples["question"][i],
                # wrap the bare code in a ```python block, like OpenCodeInstruct's responses
                "response": f"```python\n{code}\n```",
                "code": code,
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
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
        "n": 18,
        "lcs_threshold": 0.6
    }

    def __init__(self):
        super().__init__()
        # keep only responses that pass all of their unit tests
        # (average_test_score = fraction of test cases passed, stored as a string)
        before = len(self.ds)
        self.ds = self.ds.filter(
            lambda score: float(score) == 1.0,
            input_columns="average_test_score",
            desc=f"[{self.collection}]average_test_score == 1",
        )
        print(f"[{self.collection}]average_test_score == 1: {before:,} -> {len(self.ds):,}")

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "query": examples["input"][i],
                "response": examples["output"][i],
                "code": extract_code(examples["output"][i]),
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output

class CodeTask(TaskBase):
    dataset_list = [
        OpenCoderPackageInstruct(),
        KodCodeV1Dataset(),
        OpenCodeInstructDataset(),
    ]
    features = Features({
        "query": Value("string"),
        "response": Value("string"),
        "code": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_inner_overlap_kwargs = {
        "n_gram": 18,
        "n_hash": 64,
        "n_bands": 8,
    }
    total_sample_size = 100_000
    def sample(self):
        # 50% OpenCoder package_instruct, 30% KodCode (Docs), 20% OpenCodeInstruct
        package, kodcode, opencode = self.dataset_list
        package.sample(int(self.total_sample_size * 0.5))
        kodcode.sample(int(self.total_sample_size * 0.3))
        opencode.sample(int(self.total_sample_size * 0.2))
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