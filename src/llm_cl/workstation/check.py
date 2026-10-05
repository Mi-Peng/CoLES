import re
import json
from collections import defaultdict
from tqdm import tqdm
from datasets import load_dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-7B-Instruct")

def extract_metamath_answer(response):
    """从 MetaMathQA 的 response 中提取 'The answer is: X'"""
    match = re.search(r"The answer is:\s*(.+?)\s*$", response, re.DOTALL)
    if match:
        ans = match.group(1).strip()
        return ans if ans else None
    return None
def extract_model_answer(text):
    """从模型输出中提取 \\boxed{...} 中的答案"""
    pattern = r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
    matches = re.findall(pattern, text)
    if matches:
        return matches[-1].strip()
    # 兼容 "The answer is: X" 格式
    match = re.search(r"The answer is:\s*(.+?)\s*$", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None
def normalize_answer(ans):
    """答案归一化：去空格、去美元符号、去逗号、转小写、去尾句号"""
    if ans is None:
        return None
    ans = ans.strip().lower()
    ans = ans.replace(",", "").replace("$", "").replace("\\", "")
    ans = ans.replace("dollars", "").replace("dollar", "").strip()
    ans = ans.rstrip(".")
    try:
        return str(float(ans))
    except ValueError:
        return ans
def build_prompt(problem):
#     return f"""Solve the following math problem. Give your final answer in \\boxed{{}}.

# Problem:
# {problem}"""
    messages = [
        {"role": "system", "content": "You are a math expert. Solve problems step by step. Put your final answer in \\boxed{}."},
        {"role": "user", "content": problem},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

def main():
    model_name = "Qwen/Qwen2.5-Math-7B-Instruct"
    max_token = 1024
    temp = 0
    output_jsonl = "qwen2.5_math_7b_instruct_metamath_verfied.jsonl"

    print("loading...")
    ds = load_dataset("meta-math/MetaMathQA", split="train")
    print("selecting...")
    ds = ds.select([148299, 166742, 237486])



    prompts = []
    indices = []

    for i in tqdm(range(len(ds)), desc="Building prompts"):
        query = ds[i]["query"].strip()
        response = ds[i]["response"]
        # 过滤空 query / 空 answer 的无效样本
        if not query:
            continue
        data_answer = extract_metamath_answer(response)
        if not data_answer:
            continue
        prompts.append(build_prompt(query))
        indices.append(i)

    llm = LLM(
        model = model_name,
        tensor_parallel_size = 1,
        dtype="bfloat16",
        max_model_len=max_token,
        gpu_memory_utilization=0.9,
    )

    sampling_params = SamplingParams(
        temperature=temp,
        max_tokens=max_token,
    )

    outputs = llm.generate(prompts, sampling_params)
    results = []
    for idx, output in zip(indices, tqdm(outputs, desc="Parsing")):
        model_output = output.outputs[0].text
        results.append({
            "index": idx,
            "type": ds[idx]["type"],
            "original_question": ds[idx]["original_question"],
            "query": ds[idx]["query"],
            "data_response": ds[idx]["response"],
            "model_output": model_output,
        })
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import ipdb; ipdb.set_trace()
    print("Done")
if __name__ == "__main__":
    main()