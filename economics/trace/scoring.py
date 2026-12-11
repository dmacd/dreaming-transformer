"""One vote per disjoint prompt group, in native TRACE units scaled to 0–100."""
from difflib import SequenceMatcher
from functools import lru_cache
import re

from .vendor.rouge_score import rouge_l_summary_level
from .vendor.sari_score import SARIsent
from .vendor.tokenizer_13a import Tokenizer13a

tokenize = Tokenizer13a()


def literals(text):
    text = text.replace("<NUM_LIT>", "0").replace("<STR_LIT>", "").replace("<CHAR_LIT>", "")
    return re.sub(r"<(?:STR|NUM|CHAR)_LIT:(.*?)>", lambda m:m.group(1), text, flags=re.S)


def rouge_sentences(text):
    return [" ".join(s.split()) for s in text.split(".") if s]


@lru_cache(maxsize=100_000)
def score(source, prompt, response, answers):
    if source == "20Minuten":
        return 100*SARIsent(tokenize(prompt.lower()), tokenize(response.lower()),
                            [tokenize(r.lower()) for r in answers])
    if not response:
        return 0.
    if source == "MeetingBank":
        hyp, ref = rouge_sentences(answers[0]), rouge_sentences(response)
        return 100*rouge_l_summary_level(hyp,ref)["f"] if hyp and ref else 0.
    if source == "Py150":
        x=literals(response)
        return max(round(100*SequenceMatcher(None,x,literals(y)).ratio()) for y in answers if y)
    if source == "ScienceQA":
        return 100.*any(response[:1] == y[:1] for y in answers if y)
    return 100.*(response in answers)

