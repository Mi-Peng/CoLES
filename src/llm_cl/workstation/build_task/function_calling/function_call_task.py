import copy
import ast
import json
import random
from pathlib import Path
from abc import abstractmethod
from collections import Counter
from tqdm import tqdm
from functools import cached_property


from datasets import Dataset, Features, Value, concatenate_datasets, load_dataset
from huggingface_hub import HfApi, snapshot_download

from llm_cl.workstation.build_task.utils import DatasetBase, TaskBase
from llm_cl.workstation.build_task.function_calling.utils import load_bfcl_test_pairs
from llm_cl.workstation.build_task.function_calling.normalize_answer import normalize_answer
from llm_cl.workstation.build_task.function_calling.normalize_tools import normalize_schema
from llm_cl.workstation.build_task.function_calling.irrelevant_generator import generate_irrelevant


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
        return sample["query"] != ""
    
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
    def sample(self, neg_ratio=0.2):
        """Sample total_sample_size rows with neg_ratio negatives (answer "[]").
        When the real negatives are not enough, all of them are used and the gap is filled with
        synthetic "irrelevant_tools" negatives made from positives that were not sampled."""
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

        if len(positive_pool) + len(negative_pool) < self.total_sample_size:
            raise ValueError(
                f"Insufficient samples: need {self.total_sample_size:,}, "
                f"available {len(positive_pool) + len(negative_pool):,}"
            )
        if len(positive_pool) < positive_num:
            raise ValueError(
                f"Insufficient positive samples: "
                f"need {positive_num:,}, available {len(positive_pool):,}"
            )

        rng = random.Random(self.seed)
        if len(negative_pool) >= negative_num:
            selected_negatives = rng.sample(negative_pool, k=negative_num)
        else:
            selected_negatives = list(negative_pool)   # use every real negative, generate the rest
        selected_positives = rng.sample(positive_pool, k=positive_num)
        missing_negative_num = negative_num - len(selected_negatives)

        selected_by_dataset = [[] for _ in self.dataset_list]
        selected_counts = Counter()
        for dataset_idx, local_idx, state in selected_positives + selected_negatives:
            selected_by_dataset[dataset_idx].append(local_idx)
            selected_counts[state] += 1

        # synthetic negatives from the positives that were not sampled
        synthetic = []
        if missing_negative_num > 0:
            chosen = set(selected_positives)
            unused_positives = [
                self.dataset_list[dataset_idx].ds[local_idx]
                for dataset_idx, local_idx, state in positive_pool
                if (dataset_idx, local_idx, state) not in chosen
            ]
            synthetic = generate_irrelevant(
                unused_positives, missing_negative_num, seed=self.seed
            )
            print(
                f"Real negatives: {len(selected_negatives):,} < {negative_num:,}; "
                f"generated {len(synthetic):,} synthetic irrelevant_tools negatives "
                f"from {len(unused_positives):,} unused positives"
            )

        dataset_by_collection = {
            dataset.collection: dataset_idx
            for dataset_idx, dataset in enumerate(self.dataset_list)
        }
        synthetic_by_dataset = [[] for _ in self.dataset_list]
        for row in synthetic:
            # raw_index = "<collection>|<index>"
            synthetic_by_dataset[dataset_by_collection[row["raw_index"].split("|", 1)[0]]].append(row)
            selected_counts[f"{row['call_state']} (synthetic)"] += 1

        for dataset, indices, rows in zip(
            self.dataset_list, selected_by_dataset, synthetic_by_dataset
        ):
            before = len(dataset)
            dataset.ds = dataset.ds.select(sorted(indices))
            if rows:
                dataset.ds = concatenate_datasets([
                    dataset.ds,
                    Dataset.from_list(rows, features=dataset.ds.features),
                ])
            print(
                f"[{dataset.collection}] sampling: "
                f"{before:,} -> {len(dataset):,} (synthetic negatives: {len(rows):,})"
            )

        total = sum(len(dataset) for dataset in self.dataset_list)
        print("Selected call states:", dict(selected_counts))
        print(
            f"Total: {total:,}, "
            f"positive: {positive_num:,}, "
            f"negative: {negative_num:,} "
            f"(real {len(selected_negatives):,} + synthetic {len(synthetic):,})"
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