"""Turn Blocksworld problems and plans into PlanBench-format text, and write jsonl.

One example:
    background_prompt  domain description (with the slot rules when the problem has slots)
    query              "[STATEMENT] ... [PLAN]"
    response           the plan in natural language, one move per line, ending with "[PLAN END]"
    reference_plan     the plan in PDDL form, e.g. "(unstack red blue)\n(put-down red)\n"
    n_blocks           number of blocks
    plan_length        number of moves in the plan
The model prompt is background_prompt + query + "\n".
"""

import json
from pathlib import Path

# The domain description PlanBench puts before every [STATEMENT].
BACKGROUND = """\
I am playing with a set of blocks where I need to arrange the blocks into stacks. Here are the actions I can do

Pick up a block
Unstack a block from on top of another block
Put down a block
Stack a block on top of another block

I have the following restrictions on my actions:
I can only pick up or unstack one block at a time.
I can only pick up or unstack a block if my hand is empty.
I can only pick up a block if the block is on the table and the block is clear. A block is clear if the block has no other blocks on top of it and if the block is not picked up.
I can only unstack a block from on top of another block if the block I am unstacking was really on top of the other block.
I can only unstack a block from on top of another block if the block I am unstacking is clear.
Once I pick up or unstack a block, I am holding the block.
I can only put down a block that I am holding.
I can only stack a block on top of another block if I am holding the block being stacked.
I can only stack a block on top of another block if the block onto which I am stacking the block is clear.
Once I put down or stack a block, my hand becomes empty.
Once you stack a block on top of a second block, the second block is no longer clear.
"""

SLOT_RULES = """\
The table has only {slots} slots, and each block on the table takes one slot.
I can only put down a block if one of the {slots} slots on the table is free.
"""

MOVE_TEXT = {
    "pick-up": "pick up the {} block",
    "put-down": "put down the {} block",
    "stack": "stack the {} block on top of the {} block",
    "unstack": "unstack the {} block from on top of the {} block",
}


def background_prompt(slots=None):
    slot_rules = SLOT_RULES.format(slots=slots) if slots else ""
    return BACKGROUND + slot_rules + "\n"


def _join_phrases(phrases):
    """['a', 'b', 'c'] -> 'a, b and c'."""
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


def _on_phrases(pairs, blocks):
    """'the x block is on top of the y block' for each (x, y), in block order."""
    ordered = sorted(pairs, key=lambda pair: (blocks.index(pair[0]), blocks.index(pair[1])))
    return [f"the {above} block is on top of the {below} block" for above, below in ordered]


def _init_text(problem):
    """PlanBench order: clear blocks, the hand, on-top-of pairs, blocks on the table."""
    towers = problem.init.towers
    tops = sorted((tower[-1] for tower in towers), key=problem.blocks.index)
    bottoms = sorted((tower[0] for tower in towers), key=problem.blocks.index)
    return _join_phrases(
        [f"the {block} block is clear" for block in tops]
        + ["the hand is empty"]
        + _on_phrases(problem.init.stack_pairs(), problem.blocks)
        + [f"the {block} block is on the table" for block in bottoms]
    )


def _goal_text(problem):
    return _join_phrases(_on_phrases(problem.goal, problem.blocks))


def query_text(problem):
    return (
        "[STATEMENT]\n"
        f"As initial conditions I have that, {_init_text(problem)}.\n"
        f"My goal is to have that {_goal_text(problem)}.\n\n"
        "My plan is as follows:\n\n"
        "[PLAN]"
    )


def response_text(plan):
    lines = [MOVE_TEXT[name].format(*blocks) for name, *blocks in plan]
    return "\n".join(lines) + "\n[PLAN END]"


def reference_plan_text(plan):
    return "".join(f"({' '.join(move)})\n" for move in plan)


def make_example(problem, plan):
    return {
        "background_prompt": background_prompt(problem.slots),
        "query": query_text(problem),
        "response": response_text(plan),
        "reference_plan": reference_plan_text(plan),
        "n_blocks": len(problem.blocks),
        "plan_length": len(plan),
    }


def write_jsonl(path, examples):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
