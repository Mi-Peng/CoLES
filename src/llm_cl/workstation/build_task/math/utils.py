#!/usr/bin/env python3
r"""Detect LaTeX and [asy] structure issues in cl-math problem/solution text.

LaTeX (outside [asy] blocks): pairing of \begin{..}/\end{..}, \[ \], \( \)
and \left/\right.  [asy] blocks: brackets, strings, comments, stray prose.
"""

from itertools import chain
import re


ASY_TAG = re.compile(r"\[(/?)asy\]", re.IGNORECASE)
# One alternative per LaTeX construct we pair up.  A double backslash is matched
# first and skipped, so a line break such as \\[3pt] or \\( is not read as \[ or
# \(.  The lookahead keeps \leftarrow, \rightarrow, ... from matching \left/\right.
LATEX_TOKEN = re.compile(
    r"\\(?:\\"
    r"|(?P<command>begin|end)\b"
    r"(?:[ \t]*\{(?P<environment>[A-Za-z][\w*.-]*)\})?"
    r"|(?P<math>[\[\]()])"
    r"|(?P<delimiter>left|right)(?![A-Za-z]))"
)
# kind -> (opener shown in details, unclosed flag, unexpected-closer flag)
LATEX_PAIRS = {
    "environment": (r"\begin", "latex_unclosed_environment", "latex_unexpected_end"),
    "display_math": (r"\[", "latex_unclosed_display_math",
                     "latex_unexpected_display_math_close"),
    "inline_math": (r"\(", "latex_unclosed_inline_math",
                    "latex_unexpected_inline_math_close"),
    "delimiter": (r"\left", "latex_unclosed_left", "latex_unexpected_right"),
}
# character after the backslash -> (kind, is_opener)
MATH_TOKEN = {
    "[": ("display_math", True),
    "]": ("display_math", False),
    "(": ("inline_math", True),
    ")": ("inline_math", False),
}
ASY_TOKEN = re.compile(
    r"(?P<line_comment>//[^\n]*)"
    r"|(?P<block_comment>/\*[\s\S]*?(?:\*/|\Z))"
    r'|(?P<string>"(?:\\.|[^"\\\n])*(?P<string_end>"|(?=\n|\Z)))'
    r"|(?P<prose>\b(?:what\s+is\s+the\s+value\s+of\s+(?:the\s+)?unknown"
    r"\s+variable"
    r"|the\s+(?:answer|value|result)\s+is\s*[:\s]"
    r"|the\s+value\s+of\b|if\s+we\s+know\s+the\s+answer\b))"
    r"|(?P<bracket>[()[\]{}])",
    re.IGNORECASE,
)
CLOSER = {"(": ")", "[": "]", "{": "}"}


BLOCKING_MARKUP_FLAGS = {
    "latex_unclosed_environment",
    "latex_unexpected_end",
    "latex_mismatched_environment",
    "latex_malformed_environment",
    "latex_unclosed_display_math",
    "latex_unexpected_display_math_close",
    "latex_unclosed_inline_math",
    "latex_unexpected_inline_math_close",
    "latex_unclosed_left",
    "latex_unexpected_right",
    "asy_unclosed_block",
    "asy_unexpected_close_tag",
    "asy_nested_open_tag",
    "asy_unclosed_bracket",
    "asy_mismatched_bracket",
    "asy_unclosed_string",
    "asy_unclosed_comment",
}


def latex_issues(text, spans, issues):
    r"""Pair \begin/\end, \[ \], \( \) and \left/\right on a single stack."""
    stack = []  # (kind, name, offset); name is the environment name or the opener
    tokens = chain.from_iterable(LATEX_TOKEN.finditer(text, start, end)
                                 for start, end in spans)
    for match in tokens:
        command = match["command"]
        if command is not None:
            kind, opening, name = "environment", command == "begin", match["environment"]
            if name is None:
                issues.append(("latex_malformed_environment", match.start(), match[0]))
                continue
        elif match["math"] is not None:
            kind, opening = MATH_TOKEN[match["math"]]
            name = LATEX_PAIRS[kind][0]
        elif match["delimiter"] is not None:
            kind, opening = "delimiter", match["delimiter"] == "left"
            name = LATEX_PAIRS[kind][0]
        else:  # LaTeX line break, e.g. \\[3pt].
            continue

        if opening:
            stack.append((kind, name, match.start()))
            continue

        # Closer: pair it with the nearest opener of the same kind.
        index = next((i for i in range(len(stack) - 1, -1, -1)
                      if stack[i][0] == kind), None)
        if index is None:
            detail = name if kind == "environment" else match[0]
            issues.append((LATEX_PAIRS[kind][2], match.start(), detail))
            continue
        # Whatever was opened after that opener was left unclosed inside the pair.
        for inner_kind, inner_name, offset in stack[index + 1:]:
            issues.append((LATEX_PAIRS[inner_kind][1], offset, inner_name))
        opened = stack[index][1]
        del stack[index:]
        if kind == "environment" and opened != name:
            issues.append(("latex_mismatched_environment", match.start(),
                           f"opened {opened}, closed {name}"))
    for kind, name, offset in stack:
        issues.append((LATEX_PAIRS[kind][1], offset, name))


def asy_issues(text, start, end, issues):
    stack = []
    prose_found = False
    mismatched = False
    for match in ASY_TOKEN.finditer(text, start, end):
        if match["string"] is not None and not match["string_end"]:
            issues.append(("asy_unclosed_string", match.start(), '"'))
        elif match["block_comment"] is not None and not match[0].endswith("*/"):
            issues.append(("asy_unclosed_comment", match.start(), "/*"))
        elif match["prose"] is not None and not prose_found:
            issues.append(("asy_prose_in_code_candidate", match.start(), match[0]))
            prose_found = True
        elif match["bracket"] is not None:
            char = match[0]
            if char in CLOSER:
                stack.append((char, match.start()))
            elif stack and CLOSER[stack[-1][0]] == char:
                stack.pop()
            elif not mismatched:
                expected = CLOSER[stack[-1][0]] if stack else "no closing bracket"
                issues.append(("asy_mismatched_bracket", match.start(),
                               f"expected {expected}, got {char}"))
                mismatched = True
    if stack:
        char, offset = stack[-1]
        issues.append(("asy_unclosed_bracket", offset, f"{char} without {CLOSER[char]}"))


def markup_issues(text):
    issues = []
    latex_spans = []
    outside_start = 0
    opened = None
    for tag in ASY_TAG.finditer(text):
        if not tag[1]:
            if opened is None:
                latex_spans.append((outside_start, tag.start()))
            else:
                issues.append(("asy_nested_open_tag", tag.start(), "[asy]"))
                asy_issues(text, opened.end(), tag.start(), issues)
            opened = tag
        elif opened is None:
            issues.append(("asy_unexpected_close_tag", tag.start(), "[/asy]"))
        else:
            asy_issues(text, opened.end(), tag.start(), issues)
            outside_start = tag.end()
            opened = None

    if opened is None:
        latex_spans.append((outside_start, len(text)))
    else:
        issues.append(("asy_unclosed_block", opened.start(), "[asy] without [/asy]"))
        asy_issues(text, opened.end(), len(text), issues)

    latex_issues(text, latex_spans, issues)
    for flag, offset, detail in sorted(issues, key=lambda issue: issue[1]):
        yield {
            "flag": flag,
            "detail": detail,
            "line": text.count("\n", 0, offset) + 1,
            "column": offset - text.rfind("\n", 0, offset),
            "excerpt": text[max(0, offset - 55):offset + 120],
        }


def has_broken_markup(text):
    return any(
        issue["flag"] in BLOCKING_MARKUP_FLAGS
        for issue in markup_issues(text)
    )
