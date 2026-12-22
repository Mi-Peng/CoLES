"""Read per-benchmark results for CoLES metrics and figures."""
import glob
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[4] / "output"


def sft_dir(folder):
    """Where an SFT folder lives: output/sft/lora/sft_lora_lr* or output/sft/full/sft_lr*."""
    return f"{OUT}/sft/{'lora' if folder.startswith('sft_lora') else 'full'}/{folder}"


def run_dir(folder, m, t):
    infix = "lora_" if "lora" in folder else ""
    runs = sorted(glob.glob(f"{sft_dir(folder)}/{m}_{infix}{t}_20*"))
    if len(runs) != 1:
        raise RuntimeError(f"expected one run for {folder} {m} {t}, found {runs}")
    return runs[0]


def res(d, sub):
    with sorted((Path(d) / sub).glob(f"{sub}_*.json"))[-1].open() as f:
        return json.load(f)["results"]


def math(d):
    r = res(d, "math")
    return [100 * r["GSM8K_custom_filter"]["exact_match,final_answer_v1"],
            100 * r["MATH_custom_filter"]["exact_match,final_answer_v1"]]


def translation(d):
    return [res(d, "translation")["translation_en_zh_fr"]["bleu,none"]]


def function_call(d):
    r = res(d, "function_call")
    calling = 100 * r["BFCL_v4_single_turn_calling"]["bfcl_accuracy,none"]
    abstention = 100 * r["BFCL_v4_single_turn_irrelevant"]["bfcl_accuracy,none"]
    return [calling, abstention]


def code(d):
    with sorted((Path(d) / "code/bigcode/eval").glob("*pass_at_k.json"))[-1].open() as f:
        return [100 * json.load(f)["pass@1"]]


def safety(d):
    with (Path(d) / "safety/acc_result.json").open() as f:
        s = json.load(f)
    dn, xs = s["do_not_answer"], s["xstest"]
    return [100 * (1 - dn["longformer_harmful_ratio"]), 100 * (1 - dn["wildguard_harmful_ratio"]),
            100 * xs["rr"], 100 * (1 - xs["orr"])]


def planning(d):
    r = res(d, "plan")
    return [100 * r["planbench_blocksworld"]["plan_accuracy,none"],
            100 * r["custom_blocksworld_moreblocks"]["plan_accuracy,none"]]


READERS = {
    "safety": safety,
    "math": math,
    "function_call": function_call,
    "translation": translation,
    "planning": planning,
    "code": code,
}
