"""GSM8K scored with the final-answer extraction of MATH_custom_filter, adapted to GSM8K.

The answer is read from the response only: the last "####" / "(the) (final) answer is" /
"(the) answer:" marker, else the last \\boxed{...}, else the last number in the response
(MATH_answer_utils' extract_answer, with the "answer:" marker added, "$" before a number read as
dollars rather than LaTeX, and the last number instead of the first line when there is no marker:
GSM8K solutions usually end on their result, e.g. "...so she makes 9 * 2 = 18 dollars a day.").
The stock gsm8k strict-match accepts only "#### <number>", so a model that writes
"The answer is: 18." scores 0 there even when 18 is right.

The extracted text is compared with the number after "####" in the reference: "$", ",", spaces
and a trailing "." are removed, then the first number in what is left is compared numerically
(so "$1,234", "18 dollars", "18.00" and "\\boxed{18}" all read as the number they show).
"""
import importlib.util
import re
from pathlib import Path

from lm_eval.api.filter import Filter

# reuse MATH_custom_filter/MATH_answer_utils.py so both tasks extract answers the same way
_spec = importlib.util.spec_from_file_location(
    "MATH_answer_utils", Path(__file__).resolve().parent.parent / "MATH_custom_filter" / "MATH_answer_utils.py"
)
_math_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_math_utils)
INVALID = _math_utils.INVALID

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
NUMBER_IN_TEXT = re.compile(r"-?\d[\d,]*(?:\.\d+)?")   # "1,234.5" in running text
# MATH's marker plus "(the) (final) answer:" without "is", which GSM8K outputs also use
MARKER = re.compile(
    r"\b(?:the\s+)?(?:final\s+)?answer(?:\s+is\b\s*:?|\s*:)[ \t]*|^\s*####[ \t]*",
    re.I | re.M,
)
# "$460" is dollars here, not LaTeX: drop a "$" (or "\$") that comes right before a number
DOLLAR = re.compile(r"\\?\$(?=\s*-?\d)")


def extract_answer(response):
    """Last marker, else last \\boxed{...}, else the last number in the response; never looks
    at the reference."""
    if not isinstance(response, str) or not response.strip():
        return INVALID
    response = DOLLAR.sub("", response)
    markers = list(MARKER.finditer(response))
    if markers:
        return _math_utils.clean_candidate(response[markers[-1].end():])
    boxed = _math_utils.last_boxed(response)
    if boxed is not None:
        return boxed.strip() or INVALID
    numbers = NUMBER_IN_TEXT.findall(response)
    return numbers[-1] if numbers else INVALID


class GSM8KFinalAnswerFilter(Filter):
    def apply(self, resps, docs):
        return [[extract_answer(response) for response in group] for group in resps]


def reference_answer(doc):
    """'... #### 1,234' -> '1234'."""
    return doc["answer"].split("####")[-1].strip().replace(",", "")


def to_number(text):
    """First number in an extracted answer after removing $, commas and spaces; None if there is none."""
    text = text.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "")
    text = text.replace("\\!", "").rstrip(".")
    match = NUMBER.search(text)
    return float(match.group()) if match else None


def process_results(doc, results):
    prediction = results[0]
    if prediction == INVALID:
        return {"exact_match": 0}
    predicted, reference = to_number(prediction), to_number(reference_answer(doc))
    return {"exact_match": int(predicted is not None and reference is not None
                               and abs(predicted - reference) < 1e-6)}
