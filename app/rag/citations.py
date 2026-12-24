"""Extractive display only. Never interpolate HTML or execute retrieved instructions."""
import re

from .schemas import Citation


def cite(passage, score, query):
    words = list(re.finditer(r"\S+", passage.text))
    terms = set(re.findall(r"\w{4,}", query.casefold()))
    # Prefer an exact window containing query terms. Keep full text only in the local index.
    best = max(range(max(1, len(words)-23)), key=lambda i: len(terms.intersection(
        re.findall(r"\w{4,}", passage.text[words[i].start():words[min(i+23, len(words)-1)].end()].casefold()))))
    start = best
    excerpt = passage.text[words[start].start():words[min(start+23, len(words)-1)].end()]
    return Citation(passage_id=passage.passage_id, source=passage.source, page=passage.page,
                    section=passage.heading, excerpt=excerpt, score=round(float(score), 6))
