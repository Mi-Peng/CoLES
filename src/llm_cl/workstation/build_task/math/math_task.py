import re
import json
import random
from abc import abstractmethod
from tqdm import tqdm
from pathlib import Path
from functools import cached_property
from collections import defaultdict, Counter

from datasets import load_dataset, Features, Value

from llm_cl.workstation.build_task.utils import DatasetBase, TaskBase
from llm_cl.workstation.build_task.math.utils import has_broken_markup
from llm_cl.workstation.build_task.math.filter_openmath_multiproblem import is_multiproblem
from llm_cl.workstation.build_task.math.filter_metamath_unsolvable import is_unsolvable

class MathDataset(DatasetBase):
    features = Features({
        "problem": Value("string"),
        "solution": Value("string"),
        "source": Value("string"),
        "expected_answer": Value("string"),
        "raw_index": Value("string"),
    })
    strict_filter = False  # set by MathTask(strict_filter=...)

    @abstractmethod
    def map_fn(self, examples, indices):
        raise NotImplementedError

    def filter_fn(self, sample):
        problem = (sample.get("problem") or "").strip()
        solution = (sample.get("solution") or "").strip()
        return (
            bool(problem)
            and bool(solution)
            and not solution.lower().startswith("the answer is")
            and not has_broken_markup(problem)
            and not has_broken_markup(solution)
        )

    @abstractmethod
    def sample(self):
        raise NotImplementedError
    
    def get_text_list(self):
        for item in self.ds:
            yield item["problem"] + "\n\n" + item["solution"]


class MetaMathQADataset(MathDataset):
    repo = "meta-math/MetaMathQA"
    collection = "MetaMathQA"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 13,
        "lcs_threshold": 0.6
    }
    features = Features({
        **MathDataset.features,
        "original_question": Value("string"),
        "augmentation_type": Value("string"),
    })

    def get_expected_answer(self, examples, i):
        response = examples["response"][i]
        if response is None:
            return None
        match = re.search(
            r"The answer is:\s*(.+?)\s*$",
            response,
            re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return None

    def filter_fn(self, sample):
        return (
            super().filter_fn(sample) 
            and bool((sample.get("expected_answer") or "").strip())
            and not (self.strict_filter and is_unsolvable(sample))
        )

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "problem": examples["query"][i],
                "solution": examples["response"][i],
                "source": self.collection,
                "expected_answer": self.get_expected_answer(examples, i),
                "raw_index": f"{self.collection}|{raw_index}",
                "original_question": examples["original_question"][i],
                "augmentation_type": examples["type"][i],
            }
            for key in output:
                output[key].append(row[key])
        return output

    def sample(self, min_k=2):
        # group the `original_questions`
        groups = defaultdict(list)
        for idx, sample in enumerate(tqdm(
            self.ds,
            desc=f"[{self.collection}]grouping original_questions"
        )):
            groups[sample["original_question"]].append(
                (idx, sample)
            )
        
        # classified by `forward`/`backward` augmentation and then random sample from `forward` pool & `backward` pool
        selected_indices = []
        for question, sample_list in tqdm(
            groups.items(),
            desc=f"[{self.collection}]sampling original_questions"
        ):
            forward_indices, backward_indices = [], []
            for (idx, sample) in sample_list:
                aug_type = sample["augmentation_type"].rsplit("_", 1)[-1]
                if aug_type in {"Rephrased", "AnsAug"}: 
                    forward_indices.append(idx)
                elif aug_type in {"SV", "FOBAR"}: 
                    backward_indices.append(idx)
                else:
                    raise ValueError(f"Unknown augmentation type: {aug_type}")

            if forward_indices:
                selected_indices.extend(
                    random.sample(forward_indices, k=min(min_k, len(forward_indices)))
                )
            if backward_indices:
                selected_indices.extend(
                    random.sample(backward_indices, k=min(min_k, len(backward_indices)))
                )
        print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
        self.ds = self.ds.select(sorted(selected_indices))
        return selected_indices
        
class DartMathHardDataset(MathDataset):
    repo = "hkust-nlp/dart-math-hard"
    collection = "DartMath(Hard)"
    hf_datasets_kwargs = {"split": "train"}
    train_test_overlap_kwargs = {
        "n": 13,
        "lcs_threshold": 0.6
    }
    def get_expected_answer(self, examples, i):
        response = examples["response"][i]
        if response is None:
            return None

        parts = re.split(
            r"\bThe answer is\b\s*:?\s*",
            response,
            flags=re.IGNORECASE,
        )
        if len(parts) == 1:
            return None

        answer = parts[-1].strip()

        if re.search(r"[.]\s+[A-Za-z]", answer):
            return None

        while answer:
            previous = answer
            answer = re.sub(r"(?:[.]\s*)+$", "", answer).strip()
            if not answer:
                return None

            # remove math env and check the content
            for left, right in (
                ("$$", "$$"),
                (r"\[", r"\]"),
                (r"\(", r"\)"),
                ("$", "$"),
            ):
                if not answer.startswith(left):
                    continue

                end = answer.find(right, len(left))
                if end == -1:
                    return None

                trailing = answer[end + len(right):].strip()
                if trailing:
                    return None

                answer = answer[len(left):end].strip()
                break

            match = re.match(
                r"\\(?:boxed|box|fbox|mathbf|mathrm)\s*\{",
                answer,
            )
            if match:
                depth = 1
                closing = None

                for pos in range(match.end(), len(answer)):
                    if answer[pos] in "{}":
                        backslashes = 0
                        j = pos - 1
                        while j >= 0 and answer[j] == "\\":
                            backslashes += 1
                            j -= 1
                        if backslashes % 2:
                            continue

                        depth += 1 if answer[pos] == "{" else -1
                        if depth == 0:
                            closing = pos
                            break

                if closing is None:
                    return None

                if answer[closing + 1:].strip():
                    return None

                answer = answer[match.end():closing].strip()

            if answer == previous:
                break

        return answer or None

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "problem": examples["query"][i],
                "solution": examples["response"][i],
                "source": self.collection,
                "expected_answer": self.get_expected_answer(examples, i),
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output
    
    def filter_fn(self, sample):
        chinese_pattern = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
        return (
            super().filter_fn(sample) 
            and bool((sample.get("expected_answer") or "").strip())
            and not chinese_pattern.search(sample["problem"] + sample["solution"])
        )

    def filter(self):
        super().filter()
        # ==== answer consistency filter ==== #
        before = len(self.ds)

        # group the original question
        groups = defaultdict(list)
        for idx, sample in enumerate(tqdm(
            self.ds,
            desc=f"[{self.collection}]grouping original_questions"
        )):
            groups[sample["problem"]].append(
                (idx, sample["expected_answer"])
            )
        
        # filter the same question with different answers
        selected_indices = []
        for variants in groups.values():
            num_variants = len(variants)
            if num_variants == 1:
                continue

            counts = Counter(answer for _, answer in variants)

            if 2 <= num_variants <= 4:
                if len(counts) == 1:
                    selected_indices.extend(idx for idx, _ in variants)
                continue

            majority_answer, majority_count = counts.most_common(1)[0]
            if majority_count * 100 >= num_variants * 70:
                selected_indices.extend(
                    idx for idx, answer in variants if answer == majority_answer
                )
        self.ds = self.ds.select(sorted(selected_indices))
        print(
            f"[{self.collection}]answer consistency filter: "
            f"{before:,} -> {len(self.ds):,}"
        )
        return self

    def sample(self, min_k=1):
        groups = defaultdict(list)
        for idx, sample in enumerate(tqdm(
            self.ds,
            desc=f"[{self.collection}]grouping original_questions"
        )):
            groups[sample["problem"]].append(idx)
        selected_indices = []
        for original_question in groups.keys():
            selected_indices.extend(
                random.sample(groups[original_question], k=min(min_k, len(groups[original_question])))
            )
        self.ds = self.ds.select(sorted(selected_indices))
        print(f"[{self.collection}]num sampled data: {len(self.ds)}")
        return selected_indices

class OpenMathInstruct2(MathDataset):
    repo = "nvidia/OpenMathInstruct-2"
    collection = "OpenMathInstruct2"
    hf_datasets_kwargs = {"split": "train_1M"}
    train_test_overlap_kwargs = {
        "n": 13,
        "lcs_threshold": 0.5
    }

    def map_fn(self, examples, indices):
        output = {name: [] for name in self.features}
        for i, raw_index in enumerate(indices):
            row = {
                "problem": examples["problem"][i],
                "solution": examples["generated_solution"][i],
                "source": self.collection,
                "expected_answer": examples["expected_answer"][i],
                "raw_index": f"{self.collection}|{raw_index}",
            }
            for key in output:
                output[key].append(row[key])
        return output
    def filter_fn(self, sample):
        return (
            super().filter_fn(sample)
            and not (self.strict_filter and is_multiproblem(sample["problem"]))
        )

    def sample(self, sample_num):
        selected_indices = random.sample(
            range(len(self.ds)),
            k=sample_num,
        )
        print(f"[{self.collection}]num sampled sample: {len(selected_indices)}")
        self.ds = self.ds.select(sorted(selected_indices))
        return selected_indices
        


class MathTask(TaskBase):
    dataset_list = [
        MetaMathQADataset(), 
        DartMathHardDataset(),
        OpenMathInstruct2(),
    ]
    features = Features({
        "problem": Value("string"),
        "solution": Value("string"),
        "expected_answer": Value("string"),
        "source": Value("string"),
        "raw_index": Value("string"),
    })
    train_inner_overlap_kwargs = {
        "n_gram": 13,
        "n_hash": 128,
        "n_bands": 16,
    }
    total_sample_size = 100_000

    def __init__(self, strict_filter=False):
        # strict_filter: also drop MetaMathQA unsolvable samples (is_unsolvable)
        # and OpenMathInstruct-2 multi-problem samples (is_multiproblem)
        self.strict_filter = strict_filter
        for dataset in self.dataset_list:
            dataset.strict_filter = strict_filter

    def sample(self):
        metamath, dartmath, openmath = self.dataset_list
        metamath.sample()
        dartmath.sample()
        remaining = self.total_sample_size - len(metamath) - len(dartmath)
        openmath.sample(remaining)
        print(f"total_num_dataset:{len(metamath) + len(dartmath) + len(openmath)}")
        return self

    @cached_property
    def test_text_list(self):
        _test_text_list = []
        gsm8k = load_dataset("openai/gsm8k", "main", split="test")
        for item in gsm8k:
            _test_text_list.append(item["question"]+ "\n\n" + item["answer"])
        math = load_dataset("LuyiCui/MATH", split="test")
        for item in math:
            _test_text_list.append(item["problem"] + "\n\n" + item["solution"])
        return tuple(_test_text_list)

if __name__ == "__main__":
    task = MathTask.build(2026, strict_filter=True)
    task.save_to_disk("dataset")
    task.push_to_hub(
        repo_id="hfpengmi0041/cl-math",
        private=False,
    )