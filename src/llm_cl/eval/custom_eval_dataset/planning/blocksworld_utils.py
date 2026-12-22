"""Blocksworld plan generation: three tasks, grouped as `blocksworld_all`.

  planbench_blocksworld             the 500 PlanBench blocksworld problems (task_1, one-shot prompt)
  custom_blocksworld_moreblocks     300 generated 7-9 block problems (100 each), plans of at least
                                    8/10/12 actions (size generalisation)
  custom_blocksworld_slotlimit      300 generated 4-6 block problems (100 each) with the extra rule
                                    "the table has only 3 slots"; the rule makes every plan longer
The generated sets are the `moreblocks` and `slotlimit` splits of the planning config in
hfpengmi0041/CoLES, built by workstation/build_task/planning/blocksworld_generate.py and
blocks_task.py, loaded from the Hub. All three use PlanBench's one-shot prompt (domain
description, one solved example, the problem); for the generated sets it is built from
background_prompt (which holds the slot rule for slotlimit), an example's query + response, and
the problem's query. As in PlanBench, each set takes its examples from its own problems.

A generated plan passes when every action is executable from the initial state and the goal
holds after the last action (the check PlanBench runs with VAL); under the slot rule a block can
only be put down while a slot is free. Plans are read the way PlanBench reads them (see
parse_plan): one action per line, found by its verb and its "<colour> block" names, lines that do
not give exactly one well-formed action are skipped; unlike PlanBench, the plan ends at [PLAN END].
"""

import re

from datasets import DatasetDict
from datasets import load_dataset as hf_load_dataset

GENERATED_REPO = "hfpengmi0041/CoLES"


# ---------------------------------------------------------------- dataset
def load_blocksworld(**_kwargs):
    """The 500 `blocksworld` instances of PlanBench task_1_plan_generation."""
    ds = hf_load_dataset("tasksource/planbench", "task_1_plan_generation", split="train")
    ds = ds.filter(lambda doc: doc["domain"] == "blocksworld")
    if len(ds) != 500:
        raise ValueError(f"Expected 500 blocksworld instances, got {len(ds)}.")
    return DatasetDict({"test": ds})


def load_planning_split(split):
    try:
        return hf_load_dataset(GENERATED_REPO, "planning", split=split)
    except ConnectionError:
        from huggingface_hub import snapshot_download
        path = snapshot_download(GENERATED_REPO, repo_type="dataset", local_files_only=True)
        return hf_load_dataset(path, "planning", split=split)


def load_generated(split, expected):
    """Expose one CoLES planning evaluation split as the test split, with
    `prompt`, the PlanBench one-shot layout: domain description, a solved example, then the
    problem to solve. As in PlanBench the example comes from the same set: doc i gets doc i+1
    (the last doc gets the first), so the prompts are fixed and no doc is its own example."""
    ds = load_planning_split(split)
    if len(ds) != expected:
        raise ValueError(f"Expected {expected} {split} instances, got {len(ds)}.")

    def build(doc, i):
        example = ds[(i + 1) % len(ds)]
        prompt = (
            doc["background_prompt"]
            + example["query"] + "\n" + example["response"] + "\n\n"
            + doc["query"]
        )
        return {"prompt": prompt, "example_n_blocks": example["n_blocks"]}
    return DatasetDict({"test": ds.map(build, with_indices=True)})


def load_blocksworld_moreblocks(**_kwargs):
    """300 generated 7-9 block problems."""
    return load_generated("moreblocks", 300)


def load_blocksworld_slotlimit(**_kwargs):
    """300 generated 4-6 block problems under the 3-slot rule (the example obeys it too)."""
    return load_generated("slotlimit", 300)


def doc_to_text(doc):
    """The one-shot prompt, ending with the "[PLAN]" that opens the plan to generate. PlanBench
    ships it as `query`; the custom sets get it as `prompt` (built in load_generated), their own
    `query` being only the problem to solve."""
    return doc.get("prompt", doc["query"]).rstrip() + "\n"


def doc_to_target(doc):
    return doc["ground_truth_plan"] if "ground_truth_plan" in doc else doc["reference_plan"]


# ---------------------------------------------------------------- problem parsing
BLOCK = r"the (\w+) block"
FACT_PATTERNS = (
    (re.compile(rf"^{BLOCK} is on top of {BLOCK}$"), lambda m: ("on", m[1], m[2])),
    (re.compile(rf"^{BLOCK} is on the table$"), lambda m: ("ontable", m[1])),
    (re.compile(rf"^{BLOCK} is clear$"), lambda m: ("clear", m[1])),
    (re.compile(r"^the hand is empty$"), lambda m: ("handempty",)),
)


def parse_facts(text):
    """'the a block is clear, the hand is empty and the a block is on the table' -> set of facts."""
    facts = set()
    for part in re.split(r",\s*|\s+and\s+", text.strip().rstrip(".")):
        part = part.strip()
        if not part:
            continue
        for pattern, build in FACT_PATTERNS:
            match = pattern.match(part)
            if match:
                facts.add(build(match))
                break
        else:
            raise ValueError(f"Unrecognised blocksworld fact: {part!r}")
    return facts


SLOT_RULE = re.compile(r"The table has only (\d+) slots")


def parse_slots(query):
    """Number of table slots stated in the domain description, or None (unlimited table)."""
    match = SLOT_RULE.search(query)
    return int(match[1]) if match else None


def parse_problem(query):
    """Initial state and goal of the instance to solve (the last [STATEMENT] of the prompt)."""
    statement = query.split("[STATEMENT]")[-1]
    match = re.search(
        r"As initial conditions I have that,(.*?)\.\s*My goal is to have that(.*?)\.\s*My plan is as follows",
        statement, re.DOTALL,
    )
    if match is None:
        raise ValueError(f"Could not find initial conditions / goal in: {statement!r}")
    return parse_facts(match[1]), parse_facts(match[2])


# ---------------------------------------------------------------- plan parsing
# PlanBench's text_to_plan_blocksworld (plan-bench/utils/text_to_pddl.py), except that the plan
# ends at [PLAN END] (PlanBench reads on to [COST]) and the blocks of the problem are known
# besides PlanBench's 12 colours (the generated sets use other colours).
ACTIONS = {"pick-up": 1, "put-down": 1, "stack": 2, "unstack": 2}   # PlanBench order, arity
ACTION_TEXT = {"pick up": "pick-up", "put down": "put-down"}
PLANBENCH_COLORS = ("red", "blue", "orange", "yellow", "white", "magenta",
                    "black", "cyan", "green", "violet", "silver", "gold")


def parse_plan(text, blocks=()):
    """Generated text -> list of (action, *blocks), read line by line the way PlanBench does:
    lowercase, "pick up"/"put down" -> "pick-up"/"put-down"; a line's action is the first of
    pick-up, put-down, stack, unstack that is a whole word of it (none: skip the line); its
    blocks are the "<colour> block" names found in it, in the order they appear, each counted
    once; a line whose number of blocks differs from the action's arity is skipped.
    `blocks`: the problem's block colours, matched along with PlanBench's colours."""
    text = text.split("[PLAN END]")[0].lower()
    for words, action in ACTION_TEXT.items():
        text = text.replace(words, action)
    names = [f"{colour} block" for colour in dict.fromkeys((*blocks, *PLANBENCH_COLORS))]
    plan = []
    for line in text.splitlines():
        words = line.split()
        action = next((a for a in ACTIONS if a in words), None)
        if action is None:
            continue
        found = sorted((line.index(name), name) for name in names if name in line)
        if len(found) != ACTIONS[action]:
            continue
        plan.append((action, *(name.removesuffix(" block") for _, name in found)))
    return plan


# ---------------------------------------------------------------- simulation
def apply_action(state, action, slots=None):
    """Next state, or None when the action's preconditions do not hold."""
    name, *args = action
    if name == "pick-up":
        (x,) = args
        pre = {("clear", x), ("ontable", x), ("handempty",)}
        add, delete = {("holding", x)}, pre
    elif name == "put-down":
        (x,) = args
        pre = {("holding", x)}
        add, delete = {("clear", x), ("ontable", x), ("handempty",)}, pre
    elif name == "stack":
        x, y = args
        pre = {("holding", x), ("clear", y)}
        add, delete = {("on", x, y), ("clear", x), ("handempty",)}, pre
    elif name == "unstack":
        x, y = args
        pre = {("on", x, y), ("clear", x), ("handempty",)}
        add, delete = {("holding", x), ("clear", y)}, pre
    else:
        raise ValueError(f"Unknown action {name!r}")
    if not pre <= state:
        return None
    if name == "put-down" and slots is not None and sum(f[0] == "ontable" for f in state) >= slots:
        return None                       # every slot on the table is taken
    return (state - delete) | add


def check_plan(query, plan):
    """(valid, reason): executable from the initial state and reaches the goal."""
    state, goal = parse_problem(query)
    slots = parse_slots(query)
    if not plan:
        return False, "empty_plan"
    for step, action in enumerate(plan):
        state = apply_action(state, action, slots)
        if state is None:
            return False, f"inexecutable_step_{step}"
    if not goal <= state:
        return False, "goal_not_reached"
    return True, "valid"


# ---------------------------------------------------------------- lm-eval hook
def problem_blocks(query):
    """Colours of the blocks in the problem to solve (every block is on another or on the table)."""
    init, _goal = parse_problem(query)
    return sorted({fact[1] for fact in init if fact[0] in ("on", "ontable")})


def process_results(doc, results):
    # The full prompt: for slotlimit the slot rule is in background_prompt, not in the query.
    prompt = doc_to_text(doc)
    valid, _reason = check_plan(prompt, parse_plan(results[0], problem_blocks(prompt)))
    return {"plan_accuracy": int(valid)}
