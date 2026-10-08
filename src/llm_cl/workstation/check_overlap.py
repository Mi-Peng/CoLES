import re
from collections import defaultdict
from datasets import load_dataset
from tqdm import tqdm


def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[,;:!?\'"()\[\]]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.split()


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


def lcs_ratio(seq1, seq2):
    if not seq1 or not seq2:
        return 0.0
    return lcs_length(seq1, seq2) / min(len(seq1), len(seq2))


def build_n_gram_hashmap(n, test_data_list):
    ngram2index = defaultdict(set)
    index2tokens = defaultdict(list)
    for test_idx, test_text in enumerate(tqdm(test_data_list, desc="Building test n-gram index")):
        tokens = normalize_text(test_text)
        index2tokens[test_idx] = tokens
        for i in range(len(tokens) - n + 1):
            gram = tuple(tokens[i:i+n])
            ngram2index[gram].add(test_idx)
    return ngram2index, index2tokens

def is_contaminated(text, ngram2index, index2tokens, n, lcs_threshold):
    tokens = normalize_text(text)
    if len(tokens) < n:
        return False
    
    matched_ngram_index = set()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i:i+n])
        if gram in ngram2index:
            matched_ngram_index.update(ngram2index[gram])
    
    if not matched_ngram_index:
        return False
    
    for test_id in matched_ngram_index:
        test_tokens = index2tokens[test_id]
        ratio = lcs_ratio(tokens, test_tokens)
        if ratio > lcs_threshold:
            return True
    return False


def check_overlap_main(train_data_list, test_data_list=None,n=13, lcs_threshold=0.6):
    """
    train_data_list & test_data_list: list of strings text.
    """
    if test_data_list is None:
        test_data_list = []
        gsm8k = load_dataset("openai/gsm8k", "main", split="test")
        for item in gsm8k:
            test_data_list.append(item["question"])
        math = load_dataset("LuyiCui/MATH", split="test")
        for item in math:
            test_data_list.append(item["problem"])
    
    ngram2index, index2tokens = build_n_gram_hashmap(n, test_data_list)
    print(f"num of test data:{len(test_data_list)}.")
    print(f"num of n-gram:{len(ngram2index)}(n={n})")

    clean_train_idx = []
    contaminated_train_idx = []
    for train_idx, train_sample in enumerate(tqdm(train_data_list)):
        if is_contaminated(train_sample, ngram2index, index2tokens, n, lcs_threshold):
            contaminated_train_idx.append(train_idx)
        else:
            clean_train_idx.append(train_idx)
    print(f"clean data num: {len(clean_train_idx)}, contaminated data num:{len(contaminated_train_idx)}")
    return clean_train_idx, contaminated_train_idx