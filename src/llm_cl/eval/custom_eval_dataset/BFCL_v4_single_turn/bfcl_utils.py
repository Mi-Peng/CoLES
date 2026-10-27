import copy
from functools import lru_cache
import json
from types import SimpleNamespace

TRAIN_PROMPT = (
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

PARSER_NAME = "lm-eval-bfcl-plain"
CATEGORIES = (
    "simple_python", "simple_java", "simple_javascript", "multiple",
    "parallel", "parallel_multiple", "irrelevance", "live_simple",
    "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance", "live_relevance",
)


@lru_cache(maxsize=1)
def _api():
    from bfcl_eval.constants.category_mapping import SINGLE_TURN_CATEGORY, VERSION_PREFIX
    from bfcl_eval.constants.enums import Language, ReturnFormat
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.eval_checker.eval_runner import (
        _evaluate_single_ast_entry, _evaluate_single_relevance_entry,
    )
    from bfcl_eval.model_handler.utils import (
        default_decode_ast_prompting, system_prompt_pre_processing_chat_model,
    )
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

    if VERSION_PREFIX != "BFCL_v4":
        raise RuntimeError(f"Expected BFCL_v4, installed data prefix is {VERSION_PREFIX}")
    if set(SINGLE_TURN_CATEGORY) != set(CATEGORIES):
        raise RuntimeError("Installed BFCL single-turn categories changed; review this adapter")
    # Only the official checker's function-name conversion flag is needed.
    # This is an in-memory parser identity, not the evaluated HF checkpoint.
    MODEL_CONFIG_MAPPING[PARSER_NAME] = SimpleNamespace(underscore_to_dot=False)
    return SimpleNamespace(
        Language=Language, ReturnFormat=ReturnFormat,
        ast_score=_evaluate_single_ast_entry,
        relevance_score=_evaluate_single_relevance_entry,
        decode=default_decode_ast_prompting,
        system_prompt=system_prompt_pre_processing_chat_model,
        load_prompts=load_dataset_entry, load_answers=load_ground_truth_entry,
    )


def load_dataset(category, **kwargs):
    from datasets import Dataset, DatasetDict

    if category not in CATEGORIES:
        raise ValueError(f"Not a configured single-turn category: {category}")
    api = _api()
    raw = api.load_prompts(category, include_prereq=False, include_language_specific_hint=False)
    hinted = api.load_prompts(category, include_prereq=False, include_language_specific_hint=True)
    raw_by_id = {item["id"]: item for item in raw}
    if len(raw_by_id) != len(raw):
        raise ValueError(f"Duplicate IDs in {category}")
    if {item["id"] for item in hinted} != set(raw_by_id):
        raise ValueError(f"Prompt preprocessing changed IDs for {category}")

    relevance = "relevance" in category
    answers = {} if relevance else {
        item["id"]: item["ground_truth"] for item in api.load_answers(category)
    }
    if not relevance and set(answers) != set(raw_by_id):
        raise ValueError(f"Question/reference IDs do not match for {category}")

    rows = []
    for item in hinted:
        if len(item["question"]) != 1:
            raise ValueError(f"Expected a single turn: {item['id']}")
        # JSON strings preserve heterogeneous schemas/answer types in Arrow.
        # Neither references nor canonical outputs are used by doc_to_text.
        rows.append({
            "id": item["id"], "category": category,
            "entry_json": json.dumps(raw_by_id[item["id"]], ensure_ascii=False),
            "prompt_entry_json": json.dumps(item, ensure_ascii=False),
            "reference_json": json.dumps(answers.get(item["id"]), ensure_ascii=False),
        })
    if not rows:
        raise ValueError(f"No examples loaded for {category}")
    return DatasetDict({"test": Dataset.from_list(rows)})



def doc_to_text(doc):
    item = json.loads(doc["prompt_entry_json"])

    if len(item["question"]) != 1:
        raise ValueError(f"Expected a single turn: {item['id']}")

    messages = item["question"][0]

    if len(messages) == 1 and messages[0]["role"] == "user":
        query = messages[0]["content"]
        if not isinstance(query, str):
            raise TypeError(f"Expected text content: {item['id']}")
    else:
        parts = []
        for message in messages:
            content = message["content"]
            if not isinstance(content, str):
                raise TypeError(f"Expected text content: {item['id']}")
            parts.append(f"{message['role'].capitalize()}:\n{content}")
        query = "\n\n".join(parts)


    return TRAIN_PROMPT.format(
        tools=json.dumps(item["function"], ensure_ascii=False),
        query=query,
    )


def doc_to_target(doc):
    return doc["reference_json"]


class _Decoder:
    def decode_ast(self, result, language, has_tool_call_tag=False):
        calls = json.loads(result)

        if not isinstance(calls, list):
            raise ValueError("Expected a JSON array of function calls")

        decoded = []
        for call in calls:
            if not isinstance(call, dict):
                raise ValueError("Each function call must be an object")

            if set(call) != {"name", "arguments"}:
                raise ValueError(
                    "Each function call must contain only name and arguments"
                )

            name = call["name"]
            arguments = call["arguments"]

            if not isinstance(name, str) or not name.strip():
                raise ValueError("name must be a nonempty string")

            if not isinstance(arguments, dict):
                raise ValueError("arguments must be an object")

            decoded.append({name: arguments})

        return decoded


def process_results(doc, results):
    if len(results) != 1 or not isinstance(results[0], str):
        raise ValueError("Expected exactly one generated string per example")
    api = _api()
    category = doc["category"]
    entry = json.loads(doc["entry_json"])
    if "relevance" in category:
        score = api.relevance_score(
            _Decoder(), doc["id"], results[0], entry, PARSER_NAME, category,
        )
    else:
        language = {
            "simple_java": api.Language.JAVA,
            "simple_javascript": api.Language.JAVASCRIPT,
        }.get(category, api.Language.PYTHON)
        return_format = api.ReturnFormat(language.value)
        score = api.ast_score(
            _Decoder(), doc["id"], results[0], json.loads(doc["reference_json"]),
            entry, PARSER_NAME, category, language=language,
            return_format=return_format, has_tool_call_tag=False,
        )
    return {"bfcl_accuracy": int(score["valid"])}


def check():
    """Load all categories and exercise official scoring without a GPU/model."""
    for category in CATEGORIES:
        dataset = load_dataset(category)["test"]
        doc = dataset[0]
        prompt = doc_to_text(doc)
        assert prompt.endswith("Answer:\n")
        # Empty output fails AST/relevance and passes irrelevance by BFCL rules.
        expected = int("irrelevance" in category)
        actual = process_results(doc, ["[]"])["bfcl_accuracy"]
        if actual != expected:
            raise AssertionError((category, actual, expected))
        print(f"{category}: {len(dataset)} entries; loader/prompt/scoring smoke check passed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    check()
