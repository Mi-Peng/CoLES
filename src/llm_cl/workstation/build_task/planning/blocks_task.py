from functools import cached_property
from pathlib import Path

from datasets import Features, Value, load_dataset

from llm_cl.workstation.build_task.utils import DatasetBase, TaskBase

DEFAULT_TRAIN_PATH = Path(__file__).resolve().with_name("data") / "blocksworld_train.jsonl"

BLOCKS_FEATURES = Features({
    "background_prompt": Value("string"),
    "query": Value("string"),
    "response": Value("string"),
    "reference_plan": Value("string"),
    "n_blocks": Value("int64"),
    "plan_length": Value("int64"),
})


class BlocksDataset(DatasetBase):
    """A Blocksworld jsonl file written by blocksworld_generate.py."""
    collection = "blocksworld"
    features = BLOCKS_FEATURES
    train_test_overlap_kwargs = None    # generated problems: no train/test overlap check

    def __init__(self, path=DEFAULT_TRAIN_PATH):
        # DatasetBase.__init__ calls self.load() with no arguments, so keep the path for load().
        self.path = Path(path)
        super().__init__()

    def load(self, path=None):
        """Read a jsonl file (default: the path given to the constructor) as a Dataset."""
        path = Path(path) if path is not None else self.path
        ds = load_dataset(
            "json",
            data_files=str(path),
            split="train",
            features=self.features,
        )
        self.raw_count = len(ds)
        return ds

    @property
    def metadata(self):
        return {"path": str(self.path), "split": str(self.ds.split)}

    def map_fn(self, examples, indices):
        # The jsonl is already in the final format: keep every feature column as it is.
        return {name: examples[name] for name in self.features}

    def filter_fn(self, sample):
        return True

    def get_text_list(self):
        for item in self.ds:
            yield item["query"] + "\n\n" + item["response"]


class BlocksTask(TaskBase):
    """Blocksworld planning: one generated dataset, used as is (no sampling, no overlap checks)."""
    features = BLOCKS_FEATURES
    train_inner_overlap_kwargs = None

    def __init__(self, path=DEFAULT_TRAIN_PATH):
        self.dataset_list = [BlocksDataset(path)]

    @cached_property
    def test_text_list(self):
        return []

    def sample(self):
        return self     # keep every generated example


SUBSETS = {
    "train": "blocksworld_train.jsonl",
    "slotlimit": "blocksworld_slotlimit.jsonl",
    "moreblocks": "blocksworld_moreblocks.jsonl",
}

if __name__ == "__main__":
    data_dir = Path(__file__).resolve().with_name("data")
    for name, filename in SUBSETS.items():
        task = BlocksTask.build(2026, path=data_dir / filename)
        task.save_to_disk(f"dataset/{name}")
        task.push_to_hub(
            repo_id="hfpengmi0041/cl-planning",
            private=False,
            revision="main",
            config_name=name,
        )
