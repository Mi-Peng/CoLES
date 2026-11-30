r"""Filter MetaMathQA samples whose solution gives up but still states an answer.

MetaMathQA's backward-augmented questions (SV / FOBAR) ask for an unknown
variable X given the original answer.  The questions are solvable, but some
generated responses fail and say so, then print an answer anyway:

    ... we cannot determine the exact value of x.
    The answer is: 25

``is_unsolvable(sample)`` returns True for such samples.  It looks for the last
"cannot be solved" verdict in the solution and requires that nothing but the
final-answer lines (or a short repeat of the verdict) follows it.  Verdicts
about a sub-case or a side quantity ("... in this range", "X is 3, but we cannot
determine a and b") do not count, and neither do solutions that carry on
reasoning after the verdict.

Only meant for MetaMathQA.
"""

import re

_ADJ = r"(?:(?:possible|real|valid|integer|positive|negative|rational|whole|proper|unique|such) )*"
_X = r"(?:the )?(?:unknown )?(?:variable )?\$?[xX]\$?"

# "the problem cannot be answered" statements
VERDICT = re.compile(
    r"(?i)(?:"
    r"(?:we )?(?:can ?not|can't|are unable to|is impossible to|it is not possible to|it's not possible to) "
    r"(?:determine|find|calculate|compute|obtain|provide)"
    r"(?: (?:the|a|an|any))?(?: (?:exact|specific|unique|precise|numerical|actual|meaningful|valid|definitive))? "
    r"(?:value|values|answer|solution|number|numerical answer|result)"
    r"|cannot be (?:determined|calculated)"
    r"|(?:problem|question) cannot be solved(?! (?:directly|with|using|by|algebraically|analytically|easily|simply|in))"
    r"|not enough information|insufficient information|lacks? (?:sufficient|enough) information"
    r"|(?:impossible|not possible) to determine"
    r"|the problem(?: statement| as (?:stated|presented|given))? (?:is|seems|appears)(?: to be)? "
    r"(?:incomplete|incorrect|flawed|inconsistent|ill-posed|contradictory|unsolvable|not solvable)"
    r"|(?:typo|error|mistake|inconsistency|discrepancy|flaw) in the (?:problem|question|given)"
    r"|(?:the|this) problem (?:has no|does not have a|doesn't have a)(?: valid| proper| unique)? solution"
    r"|no valid solution"
    # verdicts on the asked unknown itself
    r"|(?:there is no|no) " + _ADJ + r"(?:value|solution) (?:of|for) " + _X +
    r"|(?:the )?(?:value of )?(?:the )?unknown variable \$?[xX]\$? (?:is|remains) (?:undefined|undetermined|unknown)"
    r")"
)

# the verdict only covers a sub-case, a side quantity, or a method
SCOPED = re.compile(
    r"(?i)in this (?:range|interval)|from this (?:equation|scenario)|for this case"
    r"|using this (?:method|approach)|with this (?:method|approach)|without (?:further|more|applying) "
    r"(?:algebraic|numerical|detailed|sophisticated|advanced|careful|complex)|that (?:have|has|satisfy) more than"
    r"|different approach|another approach|regardless of|but (?:we|I) (?:will|can|shall) (?:continue|proceed)"
    r"|\bis \$?-?\d[\d.,/]*\$?,? but\b"
)

# a line that only states the final answer
ANSWER_LINE = re.compile(
    r"(?im)^\s*(?:####.*|(?:the |so,? the |thus,? the |therefore,? the )?(?:final )?answer is:?.*"
    r"|.{0,100}\\boxed\{.{0,100}|\\\[\s*\\boxed.*|\$+\s*\\boxed.*)\s*$"
)

# a short repeat of the verdict, e.g. "Hence, the given answer is not possible."
NEGATIVE = re.compile(r"(?i)not possible|no (?:valid |real )?(?:value|solution)|undefined|cannot|can't|inconsistent|not valid|invalid|contradict")

_SENTENCE_END = re.compile(r"(?<!\d)(?<!\be\.g)(?<!\bi\.e)\.(?=\s|$)|\n")


def _sentence_bounds(text, start, end):
    """(start, end) of the sentence containing text[start:end]."""
    left = text.rfind("\n", 0, start)
    for m in _SENTENCE_END.finditer(text, 0, start):
        left = max(left, m.start())
    m = _SENTENCE_END.search(text, end)
    return left + 1, (m.end() if m else len(text))


def is_unsolvable(sample, max_tail=150):
    """True if the solution declares the problem unsolvable and then still gives an answer."""
    solution = sample.get("solution") or ""
    matches = list(VERDICT.finditer(solution))
    if not matches:
        return False
    m = matches[-1]
    start, cut = _sentence_bounds(solution, m.start(), m.end())
    sentence = solution[start:cut]
    if "\\boxed" in sentence:
        return False  # the verdict sentence itself carries the answer
    verdict = sentence[m.start() - start:]  # the verdict and what it is about
    about_x = bool(re.search(r"(?i)value (?:of|for) " + _X + r"|solution for " + _X + r"|determine " + _X, verdict))
    if (SCOPED.search(sentence) and not about_x) or re.search(r"(?i)\bif\b", sentence[:m.start() - start]):
        return False  # verdict about a sub-case or a conditional one
    tail = solution[cut:]
    if not ANSWER_LINE.search(tail):
        return False  # no answer given after the verdict
    leftover = ANSWER_LINE.sub("", tail).strip()
    if leftover and not (len(leftover) <= max_tail and NEGATIVE.search(leftover)):
        return False  # the solution keeps reasoning after the verdict
    return True
