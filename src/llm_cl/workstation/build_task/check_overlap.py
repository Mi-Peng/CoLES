import re
import json
import random
import hashlib
from array import array
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict, Counter

from datasets import load_dataset
from datasketch import MinHash
import jieba

def normalize_text(text):
    text = re.sub(r'\s+', ' ', text)

    parts = re.split(r"([\u3400-\u4dbf\u4e00-\u9fff]+)", text)
    tokens = []
    for part in parts:
        if not part:
            continue
        if re.fullmatch(r"[\u3400-\u4dbf\u4e00-\u9fff]+", part):
            tokens.extend(jieba.lcut(part))
        else:
            tokens.extend(part.split())
    return tokens

class nGramLCS:
    def __init__(self, n, lcs_threshold):
        self.n = n
        self.lcs_threshold = lcs_threshold

        self.test_tokens = []
        self.test_token_counts = []
        self.ngram2indices = defaultdict(set)

    @staticmethod
    def lcs_length(seq1, seq2):
        # longest common sequence
        m, n = len(seq1), len(seq2)
        dp_prev_row = [0] * (n + 1)
        for i in range(1, m+1):
            dp_curr_row = [0] * (n + 1)
            for j in range(1, n+1):
                if seq1[i-1] == seq2[j-1]:
                    dp_curr_row[j] = dp_prev_row[j-1] + 1
                else:
                    dp_curr_row[j] = max(dp_prev_row[j], dp_curr_row[j-1])
            dp_prev_row = dp_curr_row
        return dp_prev_row[-1]

    @staticmethod
    def lcs_ratio(seq1, seq2):
        if not seq1 or not seq2:
            return 0.0
        return nGramLCS.lcs_length(seq1, seq2) / min(len(seq1), len(seq2))

    def ngrams(self, tokens):
        return (
            tuple(tokens[i:i + self.n])
            for i in range(len(tokens) - self.n + 1)
        )

    def build_index(self, test_text_list):
        self.test_tokens.clear()
        self.test_token_counts.clear()
        self.ngram2indices.clear()
        for idx, text in enumerate(tqdm(
            test_text_list,
            desc=f"[n-gram lcs overlap checking]Building test n-gram index(n={self.n})",
        )):
            tokens = normalize_text(text)
            self.test_tokens.append(tokens)
            self.test_token_counts.append(Counter(tokens))
            for gram in self.ngrams(tokens):
                self.ngram2indices[gram].add(idx)
        return self

    def is_contaminated(self, text):
        tokens = normalize_text(text)
        candidates = set()

        for gram in self.ngrams(tokens):
            candidates.update(self.ngram2indices.get(gram, ()))
        if not tokens:
            return False  # lcs_ratio would be 0.0 for every candidate

        token_counts = Counter(tokens)
        for idx in candidates:
            test_tokens = self.test_tokens[idx]
            if not test_tokens:
                continue  # lcs_ratio == 0.0
            # LCS length <= size of the multiset intersection, so if even that bound is
            # <= threshold the ratio cannot exceed it: skip the O(m*n) LCS (same result).
            upper = sum((token_counts & self.test_token_counts[idx]).values())
            if upper / min(len(tokens), len(test_tokens)) <= self.lcs_threshold:
                continue
            if self.lcs_ratio(tokens, test_tokens) > self.lcs_threshold:
                return True
        return False
    
    def check(self, train_text_list, num_samples):
        if len(self.test_tokens) == 0:
            raise ValueError(f"nGramLCS didn't build the test tokens index, run `build_index(test_text_list)` first.")
        clean_indices, contaminated_indices = [], []
        for idx, text in enumerate(tqdm(
            train_text_list,
            total=num_samples,
            desc=f"[n-gram lcs overlap checking]Checking the train-test overlap(n={self.n},lcs_ratio_threshold={self.lcs_threshold})",
        )):
            if self.is_contaminated(text):
                contaminated_indices.append(idx)
            else:
                clean_indices.append(idx)
        return clean_indices, contaminated_indices





class FastminHashLSH:
    def __init__(self, n_gram=5, n_hash=112, n_bands=14):
        for name, value in (
            ("n_gram", n_gram),
            ("n_hash", n_hash),
            ("n_bands", n_bands),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if n_hash % n_bands != 0:
            raise ValueError("n_hash must be divisible by n_bands")

        self.n_gram = n_gram
        self.n_hash = n_hash
        self.n_bands = n_bands
        self.band_size = n_hash // n_bands

        self.buckets = [{} for _ in range(n_bands)]

        self.minhash_template = MinHash(
            num_perm=n_hash,
            seed=42,
        )

    def ngram_a_text(self, text):
        tokens = normalize_text(text)

        if len(tokens) < self.n_gram:
            return [" ".join(tokens)]

        return list(dict.fromkeys(
            " ".join(tokens[i:i + self.n_gram])
            for i in range(len(tokens) - self.n_gram + 1)
        ))

    def minhash_signature(self, text):
        tokens = normalize_text(text)
        sketch = self.minhash_template.copy()

        if len(tokens) < self.n_gram:
            sketch.update(" ".join(tokens).encode("utf-8"))
            return sketch.hashvalues

        batch = []
        batch_size = 256

        for i in range(len(tokens) - self.n_gram + 1):
            gram = " ".join(tokens[i:i + self.n_gram])
            batch.append(gram.encode("utf-8"))

            if len(batch) >= batch_size:
                sketch.update_batch(batch)
                batch.clear()

        if batch:
            sketch.update_batch(batch)

        return sketch.hashvalues

    def check(self, train_text_list, num_samples, seed=42):
        self.buckets = [{} for _ in range(self.n_bands)]
        if num_samples >= 2**32:
            raise ValueError("Too many samples for uint32 indices")

        # Compact Union-Find
        parent = array("I", range(num_samples))
        size = array("I", [1]) * num_samples

        def find(idx):
            while parent[idx] != idx:
                parent[idx] = parent[parent[idx]]
                idx = parent[idx]
            return idx

        def union(idx1, idx2):
            root1 = find(idx1)
            root2 = find(idx2)

            if root1 == root2:
                return

            if size[root1] < size[root2]:
                root1, root2 = root2, root1

            parent[root2] = root1
            size[root1] += size[root2]

        for idx, text in enumerate(tqdm(
            train_text_list,
            total=num_samples,
            desc="Building MinHash LSH clusters",
        )):
            signature = self.minhash_signature(text)

            for band_idx, bucket in enumerate(self.buckets):
                start = band_idx * self.band_size
                end = start + self.band_size
                key = signature[start:end].tobytes()

                previous = bucket.get(key)
                if previous is not None:
                    union(idx, previous)
                else:
                    bucket[key] = idx
        self.buckets = [{} for _ in range(self.n_bands)]

        # Select one representative per cluster
        # without building defaultdict(list).
        rng = random.Random(seed)

        representatives = array("i", [-1]) * num_samples
        counts = array("I", [0]) * num_samples

        for idx in range(num_samples):
            root = find(idx)
            counts[root] += 1

            # Reservoir sampling:
            # uniformly choose one sample per cluster.
            if rng.randrange(counts[root]) == 0:
                representatives[root] = idx

        kept_indices = []
        num_duplicate_clusters = 0

        for idx in range(num_samples):
            if parent[idx] == idx:
                kept_indices.append(representatives[idx])

                if counts[idx] > 1:
                    num_duplicate_clusters += 1

        kept_indices.sort()

        # Mark kept indices
        is_kept = bytearray(num_samples)

        for idx in kept_indices:
            is_kept[idx] = 1

        removed_indices = [
            idx for idx in range(num_samples)
            if not is_kept[idx]
        ]

        print(
            f"clusters: {len(kept_indices):,}, "
            f"kept: {len(kept_indices):,}, "
            f"removed: {len(removed_indices):,}, "
            f"num_duplicate_clusters: {num_duplicate_clusters:,}"
        )

        

        return kept_indices, removed_indices