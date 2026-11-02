import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def prompt_text(code, text):
    if code == "zh":
        prompt = (
            "将以下文本翻译为中文，"
            "注意只需要输出翻译后的结果，不要额外解释：\n\n"
            f"{text}"
        )
    elif code == "fr":
        prompt = (
            "Translate the following segment into French, "
            "without additional explanation.\n\n"
            f"{text}"
        )
    else:
        raise ValueError(f"Unsupported target: {code}")
    return prompt

def load_hy(MODEL_ID = "tencent/HY-MT1.5-7B"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def hy_translate(
    tokenizer,
    model, 
    source_texts, 
    target_codes,
    batch_size=16
):
    if len(source_texts) != len(target_codes):
        raise ValueError("Input lists must have equal lengths")
    
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    translations = []
    for start in range(0, len(source_texts), batch_size):
        texts = source_texts[start:start + batch_size]
        codes = target_codes[start:start + batch_size]

        formatted_prompts = []
        for text, code in zip(texts, codes):
            formatted_prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text(code, text)}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        inputs = tokenizer(
            formatted_prompts,
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(model.device)    

        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        translations.extend(
            text.strip()
            for text in tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
            )
        )
    return translations