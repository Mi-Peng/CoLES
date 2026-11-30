"""Generate Blocksworld queries with their shortest plans.

    python blocksworld_generate.py --num_blocks 3 4 5 6 --num_examples 100 400 4500 15000 \
        --output data/blocksworld_train.jsonl
    python blocksworld_generate.py --num_blocks 7 8 9 --num_examples 100 100 100 \
        --min_plan_length 8 10 12 --output data/blocksworld_moreblocks.jsonl
    python blocksworld_generate.py --num_blocks 4 5 6 --num_examples 100 100 100 --num_slots 3 \
        --slots_must_lengthen_plan --output data/blocksworld_slotlimit.jsonl

--num_blocks and --num_examples are paired one-to-one; the examples for each block count are
generated separately and written to one file in that order. --min_plan_length takes one value
for all block counts or one per block count.
"""

import argparse
import random
from dataclasses import replace

from llm_cl.workstation.build_task.planning.blocksworld_utils import Problem
from llm_cl.workstation.build_task.planning.utils import make_example, write_jsonl


def generate(
    num_examples: int,
    num_blocks: int,
    num_slots: int | None = None,
    seed: int = 0,
    min_plan_length: int = 1,
    slots_must_lengthen_plan: bool = False
):
    """
    slots_must_lengthen_plan: keep only problems whose shortest plan is longer with the slot
    rule than without it (none exist with 2 slots)."""
    if num_slots is not None and num_slots <= 2:
        raise ValueError("num_slots must be at least 3")
    if slots_must_lengthen_plan and not (num_slots is not None and 2 < num_slots < num_blocks):
        raise ValueError("slots_must_lengthen_plan requires 2 < num_slots < num_blocks")

    rng = random.Random(seed)
    seen, examples = set(), []
    while len(examples) < num_examples:
        problem = Problem.random_problem(num_blocks, rng, num_slots)
        plan = problem.solve()
        key = (problem.init, problem.goal)
        if not plan or len(plan) < min_plan_length or key in seen:
            continue
        if slots_must_lengthen_plan:
            plan_without_slots = replace(problem, slots=None).solve()
            if len(plan) <= len(plan_without_slots):
                continue
        seen.add(key)
        examples.append(make_example(problem, plan))
    return examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_blocks", type=int, nargs="+", required=True)
    parser.add_argument("--num_examples", type=int, nargs="+", required=True)
    parser.add_argument("--num_slots", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min_plan_length", type=int, nargs="+", default=[1],
                        help="one value for every block count, or one per --num_blocks value")
    parser.add_argument("--slots_must_lengthen_plan", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.num_blocks) != len(args.num_examples):
        parser.error("--num_blocks and --num_examples must have the same number of values")
    if len(args.min_plan_length) == 1:
        args.min_plan_length *= len(args.num_blocks)
    if len(args.min_plan_length) != len(args.num_blocks):
        parser.error("--min_plan_length takes one value, or as many as --num_blocks")

    examples = []
    for num_blocks, num_examples, min_plan_length in zip(
        args.num_blocks, args.num_examples, args.min_plan_length
    ):
        examples += generate(
            num_examples=num_examples,
            num_blocks=num_blocks,
            num_slots=args.num_slots,
            seed=args.seed,
            min_plan_length=min_plan_length,
            slots_must_lengthen_plan=args.slots_must_lengthen_plan,
        )
    write_jsonl(args.output, examples)
