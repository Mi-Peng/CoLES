import re
import json
import random
from datasets import load_dataset
from collections import defaultdict, Counter
from tqdm import tqdm
# import matplotlib.pyplot as plt
import numpy as np

def extract_answer(response):
    # get then answer at the end "The answer is: X"
    match = re.search(r"The answer is:\s*(.+?)\s*$", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def is_null_sample(example):
    return example["query"] == "" or extract_answer(example["response"]) == ""

def has_same_answer(questions: list[dict]):
    ans_set = set()
    for packed_data in questions:
        ans_set.add(packed_data["answer"])
    return len(ans_set) == 1

def clean_metamathQA():
    ds = load_dataset("meta-math/MetaMathQA", split="train")
    oq2data = defaultdict(list)
    oq2forward_data = defaultdict(list)
    oq2backward_data = defaultdict(list)
    null_sample_idx = []
    for n in tqdm(range(len(ds))):
        # 1. exclude all the null query or the null response
        if is_null_sample(ds[n]): 
            null_sample_idx.append(n)
            continue
        
        # 2. pack the data
        packed_data = {
            "idx": n,
            "type": ds[n]["type"],
            "query": ds[n]["query"],
            "original_question": ds[n]["original_question"],
            "response": ds[n]["response"],
            "answer": extract_answer(ds[n]['response']),
        }
        oq2data[ds[n]["original_question"]].append(packed_data)

        if "AnsAug" in ds[n]["type"] or "Rephrased" in ds[n]["type"]: 
            oq2forward_data[ds[n]["original_question"]].append(packed_data)
        elif "SV" in ds[n]["type"] or "FOBAR" in ds[n]["type"]: 
            oq2backward_data[ds[n]["original_question"]].append(packed_data)


    # 3. check all the forward questions from the same original_question have the same answer:
    for oq in tqdm(oq2forward_data):
        assert has_same_answer(oq2forward_data[oq])
    import ipdb; ipdb.set_trace()
    # save the forward question
    with open("forward_data.json", "w") as f:
        json.dump(oq2forward_data, f)
    exit()
    # 4. check all the query of backward question include the answer of its origianl_question:
    cnt = 0
    for oq in tqdm(oq2backward_data):
        if oq in oq2forward_data:
            oq_answer = oq2forward_data[oq][0]["answer"]
        else:
            # ???
            continue
        this_oq = 0
        for packed_data in oq2backward_data[oq]:
            if oq_answer not in packed_data["query"]:
                # import ipdb; ipdb.set_trace()
                print(packed_data["query"], oq_answer)
            else:
                this_oq += 1
        if this_oq == 0:
            cnt += 1
    # 需要检查 oq的forward变体问题的answer是否出现在 backward变体问题的query中

    import ipdb; ipdb.set_trace()
    # random pick
    random.seed(42)
    for oq, items in oq2data.items():
        forward_sample = [it for it in items if "AnsAug" in it["type"] or "Rephrased" in it["type"]]
        backward_sample = [it for it in items if "SV" in it["type"] or "FOBAR" in it["type"]]
        if len(forward_sample) == 0 and len(backward_sample) == 0:
            raise ValueError
        if len(forward_sample) != 0:
            selected_indices.append(random.choice(forward_sample)["idx"])
        if len(backward_sample) != 0:
            selected_indices.append(random.choice(backward_sample)["idx"])
    selected_ds = ds.select(selected_indices)
    selected_ds.to_json("metamathqa_selected.jsonl", orient="records", lines=True)

if __name__ == "__main__":
    clean_metamathQA()