"""Reference-independent answer extraction for plain-text math SFT outputs."""
import re

from lm_eval.api.filter import Filter
from lm_eval.tasks.hendrycks_math import utils as official

INVALID = "[invalid]"
MARKER = re.compile(
    r"\b(?:the\s+)?(?:final\s+)?answer\s+is\b\s*:?[ \t]*|^\s*####[ \t]*", 
    re.I | re.M
)


def last_boxed(text):
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return None
    match = matches[-1]
    start = match.end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif text[i] == "}" and (i == 0 or text[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[start:i]
    return INVALID  # Never fall back to an earlier answer after an incomplete box.


def clean_candidate(text):
    text = text.strip()
    if not text:
        return INVALID
    # A final-answer marker may be followed by a newline and then the answer.
    line = text.splitlines()[0].strip()
    boxed = last_boxed(line)
    if boxed is not None:
        return boxed.strip() or INVALID

    for left, right in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if line.startswith(left):
            end = line.find(right, len(left))
            if end < 0:
                return INVALID
            return line[len(left):end].strip() or INVALID
    # Remove a sentence-ending period, but preserve decimal points and ellipses.
    if line.endswith(".") and not line.endswith(".."):
        line = line[:-1].rstrip()
    return line or INVALID


def extract_answer(response):
    """Use only the response, never the reference answer or problem text.

    Priority: last explicit answer marker; last box; first nonempty line.
    The fallback supports base-model answers preceding an explanation.
    It never searches intermediate numbers for a match with the reference.
    """
    if not isinstance(response, str) or not response.strip():
        return INVALID
    markers = list(MARKER.finditer(response))
    if markers:
        return clean_candidate(response[markers[-1].end():])
    boxed = last_boxed(response)
    if boxed is not None:
        return boxed.strip() or INVALID
    return clean_candidate(response)


class MathFinalAnswerFilter(Filter):
    def apply(self, resps, docs):
        return [[extract_answer(response) for response in group] for group in resps]


def process_docs(dataset):
    return official.process_docs(dataset)


def process_results(doc, results):
    # The filter has already extracted the answer. Do not apply the original
    # first-dollar-to-last-dollar extraction to the prediction again.
    prediction = results[0]
    if prediction == INVALID:
        return {"exact_match": 0}
    return {"exact_match": int(official.is_equiv(prediction, doc["answer"]))}
