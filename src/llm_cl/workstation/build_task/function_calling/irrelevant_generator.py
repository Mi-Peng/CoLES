"""Turn function-calling positives (call_state == "tools_called") into negatives whose answer is "[]".

Follows the "irrelevant tools" augmentation of APIGen / argilla Synth-APIGen-v0.1 (BFCL's irrelevance
sets almost always provide tools, so no "no tools" or "missing parameters" cases are made):
each picked sample gets another sample's tool list -> call_state "irrelevant_tools".
As in Synth-APIGen, the only check on the new tools is that they differ from the original ones.

Samples are mapped rows of FunctionCallDataset: dicts with query / answer / tools / call_state /
source / raw_index, where tools is a JSON list of {"name", "description", "parameters"}.
"""

import json
import random


def generate_irrelevant(samples, target_num, max_tries=20, seed=0):
    """Return `target_num` "irrelevant_tools" negatives made from distinct positives in `samples`."""
    if target_num >= len(samples):
        raise ValueError(f"target_num ({target_num:,}) must be smaller than len(samples) ({len(samples):,})")
    rng = random.Random(seed)
    tools_of = [json.loads(s["tools"]) for s in samples]
    negatives = []
    for i in rng.sample(range(len(samples)), len(samples)):
        if len(negatives) == target_num:
            break
        sample = samples[i]
        if sample["call_state"] != "tools_called" or not tools_of[i]:
            continue
        new_tools = None
        for _ in range(max_tries):
            j = rng.randrange(len(samples))
            if j != i and tools_of[j] and tools_of[j] != tools_of[i]:
                new_tools = samples[j]["tools"]
                break
        if new_tools is None:
            continue                                        # only identical tool lists found: skip
        negatives.append({
            **sample,
            "answer": "[]",
            "tools": new_tools,
            "call_state": "irrelevant_tools",
            "source": f"{sample['source']} (synthetic negative)",
        })
    if len(negatives) < target_num:
        raise ValueError(f"only generated {len(negatives):,} of {target_num:,} negatives")
    return negatives
