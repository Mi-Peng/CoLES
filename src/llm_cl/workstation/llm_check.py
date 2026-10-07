import re
import json
from collections import defaultdict
from tqdm import tqdm
from datasets import load_dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

def extract_metamathQA_answer(response):
    """ MetaMathQA's response end with 'The answer is: X'"""
    match = re.search(r"The answer is:\s*(.+?)\s*$", response, re.DOTALL)
    if match:
        ans = match.group(1).strip()
        return ans if ans else None
    return None

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-7B-Instruct")
def build_Qwen_prompt(query, data_answer, data_response):
    system_prompt = (
        "You are a math verification expert. Your job is to check whether a given math problem and its reference response are valid."
        "then output in the exact format shown in the examples.\n\n"
        "Example 1:\n"
        "Problem: A number is called a visible factor number if it is divisible by each of its non-zero digits. "
        "For example, 102 is divisible by 1 and 2, so it is a visible factor number." 
        "How many visible factor numbers are there from X through 150, Yes, it is inclusive. What is the value of unknown variable X?\n"
        "Reference answer: 100\n"
        "Reference response: herefore, the value of x is 100.\nThe answer is: 100\n"
        "COMPLETE: NO\n"
        "MISSING: The total number of visible factor numbers is not given.\n"
        "LOGIC_ERROR: NO\n"
        "LOGIC_ERROR_DETAIL: NONE\n"
        "MY_ANSWER: UNKNOWN\n"
        "VERDICT: PROBLEMATIC\n\n"
        "Example 2:\n"
        "Problem: What is 2+3?\n"
        "Reference answer: 5\n"
        "Reference response: 2+3=5.\n"
        "COMPLETE: YES\n"
        "MISSING: NONE\n"
        "MY_ANSWER: 5\n"
        "LOGIC_ERROR: NO\n"
        "LOGIC_ERROR_DETAIL: NONE\n"
        "VERDICT: VALID"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Problem:\n{query}\n\n"
                f"Reference answer: {data_answer}\n\n"
                f"Reference response:\n{data_response}\n\n"
                "Now analyze the above and output in the required format."
            )
        }
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

def llm_inference(train_ds, model_name, max_token, temp):
    # Build prompts for the LLM inference
    prompts = []
    for i in tqdm(range(len(train_ds)), desc="Building prompts"):
        query = train_ds[i]["query"].strip()
        response = train_ds[i]["response"]
        data_answer = extract_metamathQA_answer(response)
        prompts.append(build_Qwen_prompt(query, data_answer, response))

    # inference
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

    # Postprocess of the outputs
    for idx, output in enumerate(tqdm(outputs, desc="Parsing")):
        model_output = output.outputs[0].text

if __name__ == "__main__":
    main()