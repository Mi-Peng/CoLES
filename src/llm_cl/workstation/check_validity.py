

def extract_metamathQA_answer(response):
    # get then answer at the end "The answer is: X"
    match = re.search(r"The answer is:\s*(.+?)\s*$", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def is_null_sample(example):
    return example["query"] == "" or extract_metamathQA_answer(example["response"]) == ""

def has_same_answer(questions: list[dict]):
    ans_set = set()
    for packed_data in questions:
        ans_set.add(packed_data["answer"])
    return len(ans_set) == 1

def check_validity_main():
    ds = load_dataset("meta-math/MetaMathQA", split="train")

    oq2data = defaultdict(list)
    oq2forward_data = defaultdict(list)
    oq2backward_data = defaultdict(list)
    ill_sample_idx = []
    for n _ in tqdm(range(len(ds))):
        # 1. exclude all the null query or the null response
        if is_null_sample(ds[n]):
            ill_sample_idx.append(n)
            continue
        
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
    
    # 2. check all the forward questions from the same original_question have the same answer:
    for oq in tqdm(oq2forward_data):
        if not has_same_answer(oq2forward_data[oq]):
            ill_sample_idx.extend([packed_data["idx"] for packed_data in oq2forward_data[oq]])


    # 3. check the backward questions via better math LLM inference
    