r"""Filter for OpenMathInstruct-2 problems that are not one clean problem.

OpenMathInstruct-2 synthesised its problems with an LLM prompted to "write
another problem inspired by this one".  Sometimes the generator's whole reply
ended up in ``problem``: the seed problem plus the new one, a problem plus its
worked solution, or the same text twice.

``is_multiproblem(problem)`` returns True for such rows.  Checks, in order:

  marker          an explicit "new problem" marker with real content before and
                  after it ("Another problem inspired by this one:", "New Problem:", ...)
  has_solution    a labelled solution / answer ("Solution:", \boxed{...}, "## Step 1")
  has_derivation  an unlabelled worked derivation ("we get ... Therefore, x is 3.")
  repeated_text   the same paragraph appears twice

Generation residue (generator notes such as "This problem requires a different
approach than the original", and chatter such as "Let me know if you want
another problem") is cut out first, so the words "another problem" inside it
are not taken for a second problem.

Only meant for OpenMathInstruct-2.
"""

import re


# --- generation residue: notes and chatter around the generated problem -----

GEN_NOTE = re.compile(
    r"(?i)requires? (?:a |another )?different approach"
    r"|different from the original (?:problem|one)"
    r"|than the original (?:problem|one|question)\b"
    r"|the original (?:problem|question|one)(?:'s)? (?:only )?(?:requires?|required|involved?|involves|asks?|asked|was|focus(?:es)?|is)\b"
    r"|(?:new|this) problem (?:requires|is (?:more|similar|inspired))"
    r"|inspired by the (?:original|given)"
    r"|the new problem (?:asks|retains|shifts|also|requires|involves|focuses|has|is)\b"
    r"|(?:while|in) (?:the|this|our) new problem"
    r"|this problem has a similar structure to the original"
    r"|let'?s (?:consider|create|try to create|generate|come up with) (?:a|another|the following) (?:new |similar |different |related )?problem"
)

CHATTER = re.compile(
    r"(?i)how would you (?:solve|approach) this"
    r"|can I (?:assist|help) you with anything|anything else I can|I can (?:assist|help) you with"
    r"|I hope this (?:new )?(?:problem )?(?:helps|is helpful|meets)|I hope you find this"
    r"|let me know if|feel free to modify|is the new problem reasonable|how to adjust the new problem"
    r"|(?:want|like|need) me to (?:generate|create|come up with|make) (?:another|a different|a new|any)"
    r"|you can ask me to generate|do you want me to|would you like help"
    r"|(?:don't worry|just in case you need help),? I"
    r"|I can'?t create|I cannot create|I (?:do not|don'?t) have the ability|there is no way I can"
    r"|please provide (?:your|the) solution"
    r"|can you (?:help me )?(?:solve|figure out|find|answer) (?:it|this)|can you help me|can you figure out how"
    r"|can you solve this new problem"
    r"|\(solution\)|\[finish\]|solution by user|finish your response|I'm done\."
)

_SENT_START = re.compile(r"(?:^|(?<=[.!?:])\s+|\n)")


def _sentence_start(text, pos):
    """Start of the sentence (or line) containing ``pos``."""
    start = 0
    for m in _SENT_START.finditer(text, 0, pos):
        start = m.end()
    # keep a parenthetical note together: "(Note: ...)"
    paren = text.rfind("(", start, pos)
    if paren != -1 and text.find(")", paren, pos) == -1:
        start = paren
    # take a leading label along: "Note: ...", "(Note: ...", "Reasoning Skill: ..."
    label = _LABEL.search(text, 0, start)
    if label:
        start = label.start()
    return start


_LABEL = re.compile(r"(?im)(?:^|(?<=\n))[ \t]*\(?[ \t]*(?:\*\*)?(?:note|remark|explanation|reasoning[^:\n]{0,40}|comment)(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*(?:\n[ \t]*)?\(?$")


def _paragraph_end(text, pos):
    m = re.compile(r"\n\s*\n").search(text, pos)
    return m.start() if m else len(text)


def _residue_spans(text):
    """Merged (start, end) spans of ``text`` that are generation residue."""
    spans = []
    for pattern in (GEN_NOTE, CHATTER):
        for m in pattern.finditer(text):
            spans.append((_sentence_start(text, m.start()), _paragraph_end(text, m.end())))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _without_spans(text, spans, start=0, end=None):
    """``text[start:end]`` with the given spans cut out."""
    end = len(text) if end is None else end
    out, pos = [], start
    for a, b in spans:
        if b <= pos or a >= end:
            continue
        out.append(text[pos:max(a, pos)])
        pos = max(pos, b)
    out.append(text[pos:end] if pos < end else "")
    return "".join(out)


# --- multi-problem checks -------------------------------------------------

LEAD = re.compile(r"(?i)^\s*(?:#+\s*)?(?:\*\*)?problem\s*\d*\s*(?:\*\*)?\s*:\s*")
MARKER = re.compile(
    r"(?i)(?:^|\n)\s*(?:#+\s*)?(?:\*\*)?(?:new|another|original|modified|inspired|"
    r"similar|different|related|second)?\s*(?:problem|question)\s*\d*\s*(?:\*\*)?\s*:"
    r"|write (?:another|a new|a) (?:math )?(?:problem|question)"
    r"|(?:here(?:'s| is)|let'?s consider|consider) (?:a|another|the) "
    r"(?:new |modified |similar |different )?(?:problem|question)"
    r"|inspired by (?:this|the (?:given|original|above))"
    r"|\bnew problem\b|\banother problem\b|<\|eom_id\|>"
)
SOLUTION = re.compile(
    r"(?im)^\s*(?:#+\s*)?(?:\*\*)?(?:solution|answer)\s*(?:\*\*)?\s*(?::|\.?\s*$)"
    r"|\\boxed\{|(?:^|[.!:]\s+)(?:so,? |therefore,? |thus,? |hence,? )?the final answer is|## Step \d"
)
ASY = re.compile(r"\[asy\][\s\S]*?(?:\[/asy\]|\Z)", re.I)
# A worked derivation pasted into the problem, without a "Solution:" label.
DERIVATION = re.compile(
    r"(?im)\b(?:we get|we have|we obtain|we find|simplifying|substituting|solving for|rearranging|expanding"
    r"|dividing both sides|multiplying both sides|this gives us|which gives us|plugging in"
    r"|to solve this(?: problem)?,? (?:we|one) (?:need|can|will|must)|first,? let'?s|let'?s first|finally,? (?:let'?s|we)"
    r"|we can (?:now )?(?:rewrite|subtract|add|substitute|simplify|plug|combine|cancel)|we are left with)\b"
    r"|^\s*(?:therefore|thus|hence|so),? (?:the|we|there)\b")
CONCLUSION = re.compile(r"(?:^|(?<=[.!?:]\s)|\n)\s*(?:therefore|thus|hence|so),? (?:the|we|there|it|this|[a-z]\s*=|\$)[^.\n]*\b(?:is|are|equals?|=)", re.I)


def _last_sentence(text):
    text = text.strip()
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return parts[-1] if parts else text


def _repeated(text, min_len=60):
    """The same paragraph (>= min_len chars) appears twice."""
    seen = set()
    for b in _blocks(ASY.sub(" ", text)):
        if len(b) >= min_len and len(WORD.findall(b)) >= 8 and not b.lstrip().startswith(("\\[", "$$", "\\begin")):
            if b in seen:
                return True
            seen.add(b)
    return False


SENT_END = re.compile(r"[.?!:]\$?[ \t]+")
WORD = re.compile(r"[A-Za-z]{3,}|\d+")


def _blocks(text):
    return [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]


def _multi_problem_reason(problem, min_prefix=10):
    """Return "<reason>:<matched text>" if ``problem`` is not one clean problem, else None."""
    raw = LEAD.sub("", ASY.sub(lambda m: " " * len(m.group(0)), problem))
    spans = _residue_spans(raw)
    # A marker counts only with real (non-residue) content both before and after
    # it, so "Let me know if you want another problem" or "Note: ... the new
    # problem asks ..." do not count, while "Now, here is a new problem that
    # requires a different approach: <problem 2>" does.
    for m in MARKER.finditer(raw):
        if m.start() <= min_prefix:
            continue
        k = m.start() + len(m.group(0)) - len(m.group(0).lstrip())  # skip the leading newline
        sent = max([raw.rfind("\n", 0, k) + 1] + [e.end() for e in SENT_END.finditer(raw, 0, k)])
        before = _without_spans(raw, spans, 0, sent)
        after = _without_spans(raw, spans, m.end())
        if len(before.strip()) > 20 and len(re.sub(r"\W", "", after)) > 15:
            return "marker:" + m.group(0).strip()[:40]
    body = LEAD.sub("", _without_spans(raw, spans)).strip()
    m = SOLUTION.search(body)
    if m:
        return "has_solution:" + m.group(0).strip()[:30]
    n_steps = len(DERIVATION.findall(body)) + len(CONCLUSION.findall(body))
    if n_steps >= 3 or (n_steps >= 2 and CONCLUSION.search(_last_sentence(body))):
        return "has_derivation"
    if _repeated(body):
        return "repeated_text"
    return None


def is_multiproblem(problem):
    """True if ``problem`` holds more than one problem, a pasted solution, or repeated text."""
    return _multi_problem_reason(problem or "") is not None
