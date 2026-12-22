# utils.py
import json
import random
from tqdm import tqdm
from functools import cached_property
from abc import ABC, abstractmethod

from huggingface_hub import HfApi
from datasets import load_dataset, concatenate_datasets, Features, Value, List
try:
    from datasets import Json
except ImportError:     # datasets < 5 (e.g. the llm_train venv) has no Json feature
    Json = None

from llm_cl.workstation.build_task.check_overlap import nGramLCS, FastminHashLSH


# ==========================================
# Stratified subsampling of a built dataset (e.g. 100k -> sub10k)
# ==========================================
def raw_index_collection(raw_index):
    """`raw_index` is "<collection>|<upstream row index>" (translation: "<collection>|<pair>|<index>")."""
    return raw_index.split("|", 1)[0]


def raw_index_row(raw_index):
    return int(raw_index.rsplit("|", 1)[1])


def upstream_values(ds, upstream_by_collection, column, default=None):
    """Follow each row's `raw_index` back into its upstream dataset and return that row's `column`.

    upstream_by_collection: {collection: upstream datasets.Dataset}, each loaded exactly as at build time
    (same repo, kwargs and revision), so `raw_index` row numbers point at the same rows.
    Rows of collections not in the dict get `default`. Returns a list aligned with `ds`.
    """
    raw_indices = ds["raw_index"]
    values = [default] * len(raw_indices)
    positions = {}
    for pos, raw_index in enumerate(raw_indices):
        collection = raw_index_collection(raw_index)
        if collection in upstream_by_collection:
            positions.setdefault(collection, []).append(pos)
    for collection, pos_list in positions.items():
        upstream = upstream_by_collection[collection]
        rows = [raw_index_row(raw_indices[p]) for p in pos_list]
        fetched = upstream.select(rows)[column]
        for p, v in zip(pos_list, fetched):
            values[p] = v
    return values


def stratum_keys(ds, by):
    """One hashable key per row. `by`: a column name, a list of column names, or a list of keys."""
    if isinstance(by, str):
        return list(ds[by])
    by = list(by)
    if len(by) == len(ds) and not all(isinstance(b, str) and b in ds.column_names for b in by):
        return by
    columns = [ds[c] for c in by]
    return list(zip(*columns))


def allocate_proportional(counts, num_samples, min_per_stratum=1):
    """Split `num_samples` over strata in proportion to `counts` (largest-remainder rounding).

    Every non-empty stratum gets at least min(min_per_stratum, its size) rows, so a stratum that is tiny
    in the full set is not rounded away; the extra rows come out of the strata rounded up the most.
    The total is exactly `num_samples`, and no stratum gets more rows than it has.
    """
    total = sum(counts.values())
    if not 0 < num_samples <= total:
        raise ValueError(f"num_samples must be in (0, {total}], got {num_samples}")
    order = sorted(counts, key=str)     # deterministic tie-breaking
    quota = {k: counts[k] * num_samples / total for k in order}
    alloc = {k: min(counts[k], max(int(quota[k]), min_per_stratum)) for k in order}
    remaining = num_samples - sum(alloc.values())
    if remaining > 0:   # hand out the rest by largest fractional part
        for k in sorted(order, key=lambda k: -(quota[k] - int(quota[k]))):
            if remaining == 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                remaining -= 1
    while remaining < 0:   # minimum floors overshot: take back from the most over-allocated strata
        k = max((k for k in order if alloc[k] > min(min_per_stratum, counts[k])),
                key=lambda k: alloc[k] - quota[k])
        alloc[k] -= 1
        remaining += 1
    return alloc


def stratified_subsample(ds, by, num_samples, seed, min_per_stratum=1):
    """Row-level stratified random subsample that keeps every stratum's share of `ds`.

    by: column name(s) or a precomputed list of keys (see `stratum_keys`).
    Returns (subset, report). The subset keeps `ds`'s row order; report is one dict per stratum with
    its count and share in `ds` and in the subset.
    """
    keys = stratum_keys(ds, by)
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    counts = {k: len(v) for k, v in groups.items()}
    alloc = allocate_proportional(counts, num_samples, min_per_stratum)

    rng = random.Random(seed)
    selected = []
    for k in sorted(groups, key=str):
        selected.extend(rng.sample(groups[k], alloc[k]))
    selected.sort()

    n_full = len(ds)
    report = [
        {
            "stratum": k,
            "full": counts[k],
            "full_pct": 100 * counts[k] / n_full,
            "sub": alloc[k],
            "sub_pct": 100 * alloc[k] / num_samples,
        }
        for k in sorted(counts, key=lambda k: -counts[k])
    ]
    return ds.select(selected), report


def format_strata_report(report, title=""):
    """Text table of a `stratified_subsample` report (full vs sub share per stratum)."""
    lines = [title] if title else []
    lines.append(f"{'full':>8} {'full%':>7} {'sub':>6} {'sub%':>7} {'diff(pp)':>8}  stratum")
    for r in report:
        lines.append(
            f"{r['full']:>8,} {r['full_pct']:>6.2f}% {r['sub']:>6,} {r['sub_pct']:>6.2f}% "
            f"{r['sub_pct'] - r['full_pct']:>+8.3f}  {r['stratum']}"
        )
    n_full = sum(r["full"] for r in report)
    n_sub = sum(r["sub"] for r in report)
    max_diff = max(abs(r["sub_pct"] - r["full_pct"]) for r in report)
    lines.append(f"{n_full:>8,} {'':>7} {n_sub:>6,}   strata={len(report)}  max |diff| = {max_diff:.3f} pp")
    return "\n".join(lines)


def encode_metadata_feature(obj):
    if isinstance(obj, tuple(t for t in (Value, Json, List) if t is not None)):
        return Features({"field": obj}).to_dict()["field"]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

class DatasetBase(ABC):
    repo = None
    collection = None
    hf_datasets_kwargs = {}
    features = None
    train_test_overlap_kwargs = {
        "n": None,
        "lcs_threshold": None
    }
    def __init__(self):
        self.hf_datasets_kwargs = dict(self.hf_datasets_kwargs)
        self.ds = self.load()
    
    def load(self):
        requested_revision = self.hf_datasets_kwargs.get("revision") or "main"
        self.revision = HfApi().dataset_info(
            self.repo,
            revision=requested_revision,
        ).sha
        self.hf_datasets_kwargs["revision"] = self.revision

        ds = load_dataset(self.repo, **self.hf_datasets_kwargs)
        self.raw_count = len(ds)
        return ds

    @abstractmethod
    def map_fn(self, examples, indices):
        raise NotImplementedError
    
    def map(self, **kwargs):
        self.ds = self.ds.map(
            self.map_fn,
            batched=True,
            with_indices=True,
            remove_columns=self.ds.column_names,
            features=self.features,
            desc=f"[{self.collection}]mapping",
            **kwargs
        )
        return self
    
    @abstractmethod
    def filter_fn(self, sample):
        raise NotImplementedError

    def filter(self):
        before = len(self.ds)
        self.ds = self.ds.filter(
            self.filter_fn,
            desc=f"[{self.collection}]filtering",
        )
        after = len(self.ds)
        print(f"[{self.collection}]filter: {before:,} -> {after:,}")
        return self

    @abstractmethod
    def get_text_list(self):
        raise NotImplementedError

    @property
    def metadata(self):
        kwargs = dict(self.hf_datasets_kwargs)
        if isinstance(kwargs.get("features"), Features):
            kwargs["features"] = kwargs["features"].to_dict()
        return {
            "repo": self.repo,
            "name": self.ds.info.config_name,
            "split": str(self.ds.split),
            "hf_datasets_kwargs": self.hf_datasets_kwargs,
        }

    def __len__(self):
        return len(self.ds)

    def __repr__(self):
        current_count = len(self.ds)
        retained_ratio = (
            current_count / self.raw_count
            if self.raw_count else 0
        )
        return (
            f"{type(self).__name__}(\n"
            f"  repo={self.repo!r},\n"
            f"  collection={self.collection}\n"
            f"  hf_datasets_kwargs={self.hf_datasets_kwargs!r},\n"
            f"  raw_count={self.raw_count:,},\n"
            f"  current_count={len(self.ds):,}\n"
            f")"
        )



    

class TaskBase(ABC):
    dataset_list = []
    features = None
    train_inner_overlap_kwargs = {
        "n_gram": None,
        "n_hash": None,
        "n_bands": None,
    }

    @abstractmethod
    @cached_property
    def test_text_list(self):
        raise NotImplementedError

    def check_train_test_overlap(self):
        for dataset in self.dataset_list:
            kwargs = dataset.train_test_overlap_kwargs
            if kwargs is None:
                continue
            checker = nGramLCS(**kwargs)
            checker.build_index(self.test_text_list)
            clean_train_idx, contaminated_train_idx = checker.check(
                dataset.get_text_list(),
                num_samples=len(dataset.ds)
            )
            print(f"[{dataset.collection}] clean data num: {len(clean_train_idx)}, contaminated data num:{len(contaminated_train_idx)}")
            dataset.ds = dataset.ds.select(clean_train_idx)

    def check_train_inner_overlap(self):
        kwargs = self.train_inner_overlap_kwargs
        if kwargs is None:
            print("[minhash lsh overlap checking]skip training inner overlap check.")
            return
        
        def iter_train_texts():
            for dataset in self.dataset_list:
                yield from dataset.get_text_list()
        num_samples = sum(len(dataset.ds) for dataset in self.dataset_list)

        checker = FastminHashLSH(**kwargs)
        kept_indices, removed_indices = checker.check(
            iter_train_texts(),
            num_samples=num_samples,
            seed=self.seed,
        )
        print(f"[minhash lsh overlap checking]kept data num: {len(kept_indices)}, removed data num: {len(removed_indices)}.")
        
        offset = 0
        kept_set = set(kept_indices)
        for dataset in self.dataset_list:
            before = len(dataset.ds)

            local_indices = [
                local_idx 
                for local_idx in range(before)
                if offset + local_idx in kept_set
            ]
            dataset.ds = dataset.ds.select(local_indices)
            print(
                f"[{type(dataset).__name__}] "
                f"inner overlap: {before:,} -> {len(dataset.ds):,}"
            )
            offset += before

    @abstractmethod
    def sample(self):
        raise NotImplementedError

    def main(self, seed=None):
        random.seed(seed)
        self.seed = seed

        for dataset in self.dataset_list:
            dataset.map().filter()
            
        self.check_train_test_overlap()
        self.check_train_inner_overlap()

        self.sample()
        
        self.trim_features()
        self.final_merged_ds = concatenate_datasets([
            dataset.ds
            for dataset in self.dataset_list
        ])

    def trim_features(self):
        keep_columns = set(self.features)
        for dataset in self.dataset_list:
            missing_columns = keep_columns - set(dataset.ds.column_names)
            if missing_columns:
                raise ValueError(
                    f"{type(dataset).__name__} miss the required column:"
                    f"{sorted(missing_columns)}"
                )
        for dataset in self.dataset_list:
            extra_columns = [
                col
                for col in dataset.ds.column_names
                if col not in keep_columns
            ]
            if extra_columns:
                dataset.ds = dataset.ds.remove_columns(extra_columns)


    def push_to_hub(self, repo_id, dataset_name=None, private=True, revision=None, config_name=None):
        """Push final_merged_ds as the train split. With config_name, it becomes that subset of the
        repo and its metadata goes to <config_name>/metadata.json, so subsets do not overwrite each other."""
        ds = self.final_merged_ds

        metadata = {
            "name": dataset_name or repo_id.rsplit("/", 1)[-1],
            "repo_id": repo_id,
            "revision": revision or "main",
            "task": type(self).__name__,
            "config_name": config_name or "default",
            "split": "train",
            "seed": self.seed,
            "features": ds.features.to_dict(),
            "num_samples": len(ds),
            "datasets": [
                {
                    **dataset.metadata,
                    "raw_count": dataset.raw_count,
                    "num_samples": len(dataset.ds),
                    "train_test_overlap_kwargs": dataset.train_test_overlap_kwargs,
                }
                for dataset in self.dataset_list
            ],
            "train_inner_overlap_kwargs": self.train_inner_overlap_kwargs
        }

        metadata_bytes = json.dumps(
            metadata,
            ensure_ascii=False,
            indent=4,
            default=encode_metadata_feature,
        ).encode("utf-8")

        ds.push_to_hub(
            repo_id=repo_id,
            config_name=config_name or "default",
            split="train",
            private=private,
            revision=revision,
        )

        result = HfApi().upload_file(
            path_or_fileobj=metadata_bytes,
            path_in_repo=f"{config_name}/metadata.json" if config_name else "metadata.json",
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            commit_message="Add dataset provenance and processing metadata",
        )

        print(
            f"Uploaded dataset and metadata: https://huggingface.co/datasets/{repo_id}"
            f"/tree/{revision or 'main'}"
        )
        return result

    def save_to_disk(self, path):
        self.final_merged_ds.save_to_disk(path)
    
    @classmethod
    def build(cls, seed=42, **kwargs):
        task = cls(**kwargs)
        task.main(seed=seed)
        return task
    