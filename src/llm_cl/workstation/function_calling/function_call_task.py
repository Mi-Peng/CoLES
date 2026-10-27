import copy
import ast
import json
import random
from pathlib import Path
from abc import abstractmethod
from collections import Counter
from tqdm import tqdm
from functools import cached_property


from datasets import Features, Value, load_dataset
from huggingface_hub import HfApi, snapshot_download

from llm_cl.workstation.utils import DatasetBase, TaskBase
from llm_cl.workstation.function_calling.load_BFCL import load_bfcl_test_pairs
from llm_cl.workstation.function_calling.normalize_answer import normalize_answer
from llm_cl.workstation.function_calling.normalize_tools import normalize_schema


class FunctionCallDataset(DatasetBase):
    features = Features({
        "query": Value("string"),
        "answer": Value("string"),
        "tools": Value("string"),
        "call_state": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    @abstractmethod
    def map_fn(self, examples, indices):
        raise NotImplementedError
    
    @abstractmethod
    def filter_fn(self, sample):
        raise NotImplementedError

    @abstractmethod
    def sample(self):
        raise NotImplementedError

    @abstractmethod
    def normalize_tools_scheme(self, tools):
        raise NotImplementedError

    def get_text_list(self):
        for item in self.ds:
            yield item["query"] + "\n\n" + item["tools"] + "\n\n" + item["answer"]


class XLAMDataset(FunctionCallDataset):
    repo = "Salesforce/xlam-function-calling-60k"
    collection = "xlam-function-calling-60k"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 8,
        "lcs_threshold": 0.8
    }
    def normalize_tools_scheme(self, tools):
        tools = json.loads(tools)
        converted_tools = []
        for tool in tools:
            tool = copy.deepcopy(tool)
            parameters = tool.get("parameters", {})
            required = tool.pop("required", [])

            tool["parameters"] = {
                "type": "dict",
                "properties": {
                    name: normalize_schema(param)
                    for name, param in parameters.items()
                }
            }
            if required:
                tool["parameters"]["required"] = required
            converted_tools.append(tool)
        return json.dumps(converted_tools, ensure_ascii=False)
    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            tools = self.normalize_tools_scheme(examples["tools"][i])
            row = {
                "query": examples["query"][i],
                "answer": normalize_answer(tools, examples["answers"][i]),
                "tools": tools,
                "call_state": "tools_called",
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output
    
    def filter_fn(self, sample):
        return (
            sample["query"] != ""
            and sample["answer"] != "[]"
            and sample["tools"] != "[]"
        )
    
    def sample(self, sample_num):
        selected_indices = random.sample(
            range(len(self.ds)),
            k=sample_num,
        )
        print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
        self.ds = self.ds.select(selected_indices)
        return selected_indices

class XLAMirrevelantDataset(FunctionCallDataset):
    repo = "MadeAgents/xlam-irrelevance-7.5k"
    collection = "xlam-irrelevance-7.5k"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 8,
        "lcs_threshold": 0.8
    }
    def get_answer_call_state(self, examples, i):
        if examples["tools"][i] == "[]":
            return "no_tools"
        else:
            return "irrelevant_tools"
    def normalize_tools_scheme(self, tools):
        tools = json.loads(tools)
        converted_tools = []
        for tool in tools:
            tool = copy.deepcopy(tool)
            parameters = tool.get("parameters", {})
            required = tool.pop("required", [])

            tool["parameters"] = {
                "type": "dict",
                "properties": {
                    name: normalize_schema(param)
                    for name, param in parameters.items()
                }
            }
            if required:
                tool["parameters"]["required"] = required
            converted_tools.append(tool)
        return json.dumps(converted_tools, ensure_ascii=False)
    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            tools = self.normalize_tools_scheme(examples["tools"][i])
            row = {
                "query": examples["query"][i],
                "answer": "[]",
                "tools": tools,
                "call_state": self.get_answer_call_state(examples, i),
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output
    
    def filter_fn(self, sample):
        return (
            sample["query"] != ""
        )
    
    def sample(self, sample_num):
        selected_indices = random.sample(
            range(len(self.ds)),
            k=sample_num,
        )
        print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
        self.ds = self.ds.select(selected_indices)
        return selected_indices

class SynthApiGenDataset(FunctionCallDataset):
    repo = "argilla/Synth-APIGen-v0.1"
    collection = "SynthApiGen_v0.1"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 8,
        "lcs_threshold": 0.8
    }
    def get_answer_call_state(self, examples, i):
        if examples["answers"][i] == "The query cannot be answered, no tools were provided.":
            return ("[]", "no_tools")
        elif examples["answers"][i] == "The given question lacks the parameters required by the function.":
            return ("[]", "missing_parameters")
        elif examples["answers"][i] == "The query cannot be answered with the provided tools.":
            return ("[]", "irrelevant_tools")
        else:
            return (examples["answers"][i], "tools_called")

    def normalize_tools_scheme(self, tools):
        tools = json.loads(tools)
        converted_tools = []

        for tool in tools:
            tool = copy.deepcopy(tool["function"])
            parameters = tool.get("parameters")
            if isinstance(parameters, dict) and parameters.get("type") == "object":
                parameters["type"] = "dict"
            converted_tools.append(tool)
        return json.dumps(converted_tools, ensure_ascii=False)

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            answer, call_state = self.get_answer_call_state(examples, i)
            tools = self.normalize_tools_scheme(examples["tools"][i])
            row = {
                "query": examples["query"][i],
                "answer": normalize_answer(tools, answer),
                "tools": tools,
                "call_state": call_state,
                "source": self.collection,
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output
    
    def filter_fn(self, sample):
        tools = json.loads(sample["tools"])
        calls = json.loads(sample["answer"])
        available_names = {tool["name"] for tool in tools}
        return (
            sample["query"] != ""
            and all(call["name"] in available_names for call in calls)
        )
    
    def sample(self):
        print(f"[{self.collection}]num sampled data: {len(self.ds)}")
        return range(len(self))

class FunctionCallTask(TaskBase):
    dataset_list = [
        XLAMDataset(), 
        XLAMirrevelantDataset(),
        SynthApiGenDataset(),
    ]
    features = Features({
        "query": Value("string"),
        "answer": Value("string"),
        "tools": Value("string"),
        "call_state": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_inner_overlap_kwargs = {
        "n_gram": 13,
        "n_hash": 128,
        "n_bands": 8,
    }
    total_sample_size = 100_000
    def sample(self, neg_ratio=0.1):
        if not 0 <= neg_ratio <= 1:
            raise ValueError("neg_ratio must be between 0 and 1.")

        negative_num = int(self.total_sample_size * neg_ratio)
        positive_num = self.total_sample_size - negative_num

        negative_states = {
            "no_tools",
            "irrelevant_tools",
            "missing_parameters",
        }

        positive_pool = []
        negative_pool = []
        available_counts = Counter()

        for dataset_idx, dataset in enumerate(self.dataset_list):
            for local_idx, state in enumerate(dataset.ds["call_state"]):
                available_counts[state] += 1
                record = (dataset_idx, local_idx, state)

                if state == "tools_called":
                    positive_pool.append(record)
                elif state in negative_states:
                    negative_pool.append(record)
                else:
                    raise ValueError(
                        f"[{dataset.collection}] "
                        f"Unknown call_state: {state!r}"
                    )

        print("Available call states:", dict(available_counts))

        for label, pool, required in (
            ("positive", positive_pool, positive_num),
            ("negative", negative_pool, negative_num),
        ):
            if len(pool) < required:
                raise ValueError(
                    f"Insufficient {label} samples: "
                    f"need {required:,}, available {len(pool):,}"
                )

        rng = random.Random(self.seed)
        selected_records = (
            rng.sample(positive_pool, k=positive_num)
            + rng.sample(negative_pool, k=negative_num)
        )

        selected_by_dataset = [[] for _ in self.dataset_list]
        selected_counts = Counter()

        for dataset_idx, local_idx, state in selected_records:
            selected_by_dataset[dataset_idx].append(local_idx)
            selected_counts[state] += 1

        for dataset, indices in zip(
            self.dataset_list, selected_by_dataset
        ):
            before = len(dataset)
            dataset.ds = dataset.ds.select(sorted(indices))
            print(
                f"[{dataset.collection}] sampling: "
                f"{before:,} -> {len(dataset):,}"
            )

        total = sum(len(dataset) for dataset in self.dataset_list)
        print("Selected call states:", dict(selected_counts))
        print(
            f"Total: {total:,}, "
            f"positive: {positive_num:,}, "
            f"negative: {negative_num:,}"
        )
        return self

    @cached_property
    def test_text_list(self):
        pairs = load_bfcl_test_pairs()
        texts = []
        for pair in pairs:
            messages = pair["data"].get("question", [])
            user_texts = [
                message["content"]
                for turn in messages
                for message in turn
                if message.get("role") == "user"
                and isinstance(message.get("content"), str)
                and message["content"].strip()
            ]
            if user_texts:
                texts.extend(user_texts)
        return list(dict.fromkeys(texts))



if __name__ == "__main__":
    task = FunctionCallTask.build(2026)
    task.save_to_disk("dataset")
    task.push_to_hub(
        repo_id="hfpengmi0041/cl-function_call",
        private=False,
    )
    