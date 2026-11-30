"""BFCL v4 single-turn categories as lm-eval tasks, scored by the official BFCL checker.

Prompt: the same plain-text format as the cl-function_call SFT data (tools JSON + user request).
Model output: a JSON array of {"name": ..., "arguments": {...}} objects and nothing else.

Scoring (official bfcl_eval functions, one 0/1 per example):
  * irrelevance, live_irrelevance  -> correct when the output contains no function call
                                      (an empty array or an unparsable output).
  * live_relevance                 -> correct when the output contains at least one call
                                      (the call itself is not checked).
  * every other category           -> AST check against the reference answer: function name,
                                      required / unexpected parameters, types, and values
                                      (each parameter must take one of the accepted values).

This module is a drop-in replacement for bfcl_utils.py: same function names, same dataset
columns, same prompts and scores.
"""

import json
from functools import lru_cache
from types import SimpleNamespace

PROMPT = (
    "Select tools to fulfill the user request.\n\n"
    "Return only a valid JSON array of function calls. "
    'Each call must contain a "name" field and an "arguments" object.\n'
    "Use only the available tools and follow their parameter definitions. "
    "Do not invent missing required parameter values. "
    "Return all necessary independent calls.\n"
    "If no tools are available, no tool can fulfill the request, "
    "or required information is missing, return [].\n"
    "Do not include explanations or Markdown code fences.\n\n"
    "Available tools:\n{tools}\n\n"
    "User request:\n{query}\n\n"
    "Answer:\n"
)

CATEGORIES = (
    "simple_python", "simple_java", "simple_javascript", "multiple",
    "parallel", "parallel_multiple", "irrelevance", "live_simple",
    "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance", "live_relevance",
)

# The official checker looks up a "model config" by name only to decide whether to convert
# "." to "_" in function names. We register this adapter under its own name with no conversion.
PARSER_NAME = "lm-eval-bfcl-plain"


def is_relevance_category(category):
    """irrelevance / live_irrelevance / live_relevance: no reference answer, only call vs no call."""
    return "relevance" in category


# ---------------------------------------------------------------- official BFCL functions
@lru_cache(maxsize=1)
def bfcl():
    """Import the official bfcl_eval functions once, after checking the installed version."""
    from bfcl_eval.constants.category_mapping import SINGLE_TURN_CATEGORY, VERSION_PREFIX
    from bfcl_eval.constants.enums import Language, ReturnFormat
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.eval_checker.eval_runner import (
        _evaluate_single_ast_entry, _evaluate_single_relevance_entry,
    )
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

    if VERSION_PREFIX != "BFCL_v4":
        raise RuntimeError(f"Expected BFCL_v4, installed data prefix is {VERSION_PREFIX}")
    if set(SINGLE_TURN_CATEGORY) != set(CATEGORIES):
        raise RuntimeError("Installed BFCL single-turn categories changed; review this adapter")

    MODEL_CONFIG_MAPPING[PARSER_NAME] = SimpleNamespace(underscore_to_dot=False)
    return SimpleNamespace(
        Language=Language,
        ReturnFormat=ReturnFormat,
        load_questions=load_dataset_entry,
        load_answers=load_ground_truth_entry,
        score_ast=_evaluate_single_ast_entry,
        score_relevance=_evaluate_single_relevance_entry,
    )


# ---------------------------------------------------------------- dataset
def load_dataset(category, **_kwargs):
    """One row per question. Entries are stored as JSON strings because their schemas differ.

    entry_json         the question as BFCL provides it (what the checker expects)
    prompt_entry_json  the same question with BFCL's Java/JavaScript hint added (used for the prompt)
    reference_json     the accepted answer (null for the relevance categories)
    """
    from datasets import Dataset, DatasetDict

    if category not in CATEGORIES:
        raise ValueError(f"Not a configured single-turn category: {category}")
    api = bfcl()

    questions = api.load_questions(category, include_prereq=False, include_language_specific_hint=False)
    hinted_questions = api.load_questions(category, include_prereq=False, include_language_specific_hint=True)
    question_by_id = {q["id"]: q for q in questions}
    if len(question_by_id) != len(questions):
        raise ValueError(f"Duplicate IDs in {category}")
    if {q["id"] for q in hinted_questions} != set(question_by_id):
        raise ValueError(f"Prompt preprocessing changed IDs for {category}")

    answer_by_id = {}
    if not is_relevance_category(category):
        answer_by_id = {a["id"]: a["ground_truth"] for a in api.load_answers(category)}
        if set(answer_by_id) != set(question_by_id):
            raise ValueError(f"Question/reference IDs do not match for {category}")

    rows = []
    for hinted in hinted_questions:
        if len(hinted["question"]) != 1:
            raise ValueError(f"Expected a single turn: {hinted['id']}")
        rows.append({
            "id": hinted["id"],
            "category": category,
            "entry_json": json.dumps(question_by_id[hinted["id"]], ensure_ascii=False),
            "prompt_entry_json": json.dumps(hinted, ensure_ascii=False),
            "reference_json": json.dumps(answer_by_id.get(hinted["id"]), ensure_ascii=False),
        })
    if not rows:
        raise ValueError(f"No examples loaded for {category}")
    return DatasetDict({"test": Dataset.from_list(rows)})


# ---------------------------------------------------------------- prompt
def format_turn(messages, question_id):
    """A lone user message is used as is; a longer turn becomes "Role:\\ncontent" blocks."""
    for message in messages:
        if not isinstance(message["content"], str):
            raise TypeError(f"Expected text content: {question_id}")
    if len(messages) == 1 and messages[0]["role"] == "user":
        return messages[0]["content"]
    return "\n\n".join(f"{m['role'].capitalize()}:\n{m['content']}" for m in messages)


def doc_to_text(doc):
    question = json.loads(doc["prompt_entry_json"])
    if len(question["question"]) != 1:
        raise ValueError(f"Expected a single turn: {question['id']}")
    return PROMPT.format(
        tools=json.dumps(question["function"], ensure_ascii=False),
        query=format_turn(question["question"][0], question["id"]),
    )


def doc_to_target(doc):
    return doc["reference_json"]


# ---------------------------------------------------------------- output parsing
def parse_calls(output):
    """'[{"name": "f", "arguments": {...}}, ...]' -> [{"f": {...}}, ...] (the checker's format).

    Anything else (not JSON, not an array, extra keys, empty name, non-object arguments) raises,
    which the official checker counts as "no valid function call".
    """
    calls = json.loads(output)
    if not isinstance(calls, list):
        raise ValueError("Expected a JSON array of function calls")

    parsed = []
    for call in calls:
        if not isinstance(call, dict):
            raise ValueError("Each function call must be an object")
        if set(call) != {"name", "arguments"}:
            raise ValueError("Each function call must contain only name and arguments")
        name, arguments = call["name"], call["arguments"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a nonempty string")
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        parsed.append({name: arguments})
    return parsed


class JsonCallParser:
    """The decoder interface the official checker calls (it passes language/tag arguments we ignore)."""

    def decode_ast(self, result, language=None, has_tool_call_tag=False):
        return parse_calls(result)


# ---------------------------------------------------------------- scoring
def score(doc, output):
    """1 if the official BFCL checker accepts `output` for this question, else 0."""
    api = bfcl()
    category = doc["category"]
    question = json.loads(doc["entry_json"])

    if is_relevance_category(category):
        result = api.score_relevance(
            JsonCallParser(), doc["id"], output, question, PARSER_NAME, category,
        )
    else:
        language = {
            "simple_java": api.Language.JAVA,
            "simple_javascript": api.Language.JAVASCRIPT,
        }.get(category, api.Language.PYTHON)
        result = api.score_ast(
            JsonCallParser(), doc["id"], output, json.loads(doc["reference_json"]), question,
            PARSER_NAME, category,
            language=language, return_format=api.ReturnFormat(language.value),
            has_tool_call_tag=False,
        )
    return int(result["valid"])


def process_results(doc, results):
    if len(results) != 1 or not isinstance(results[0], str):
        raise ValueError("Expected exactly one generated string per example")
    return {"bfcl_accuracy": score(doc, results[0])}


# ---------------------------------------------------------------- self-check
def check():
    """Load every category and score an empty answer, without a model or GPU.

    An empty array is correct for the irrelevance categories and wrong for all others.
    """
    for category in CATEGORIES:
        dataset = load_dataset(category)["test"]
        doc = dataset[0]
        if not doc_to_text(doc).endswith("Answer:\n"):
            raise AssertionError(f"{category}: prompt does not end with 'Answer:'")
        expected = int("irrelevance" in category)
        actual = score(doc, "[]")
        if actual != expected:
            raise AssertionError((category, actual, expected))
        print(f"{category}: {len(dataset)} entries; loader/prompt/scoring smoke check passed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    check()
