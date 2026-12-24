"""Split within a page or section and count the exact prefixed embedding input."""
import re

from .schemas import Passage


def passage_input(p):
    return f"passage: {p.source.title} | {p.heading}\n{p.text}"


def chunks(source, sections, encoder, size=480, overlap=80):
    cap = min(encoder.limit, size)
    if not 0 <= overlap < cap:
        raise ValueError("Invalid chunk overlap")
    for part, section in enumerate(sections, 1):
        header = f"passage: {source.title} | {section.heading}\n"
        margin = cap - encoder.count(header)
        if margin <= overlap:
            raise ValueError("Section heading leaves insufficient space")
        text = section.text
        start = offset = 0
        while start < len(text):
            # Search on character boundaries. This also handles long words and Indic scripts.
            lo, hi = start, min(len(text), start + cap * 24)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if encoder.count(header + text[start:mid].strip()) <= cap:
                    lo = mid
                else:
                    hi = mid - 1
            if lo == start:
                raise ValueError("Unable to split section safely")
            end = lo
            if lo < len(text):
                floor = start + (lo - start) // 2
                for boundary in (r"\n\s*\n", r"[.!?।]\s+", r"\s+"):
                    stops = list(re.finditer(boundary, text[floor:lo]))
                    if stops:
                        end = floor + stops[-1].end()
                        break
            offset += 1
            p = Passage(source=source, heading=section.heading, page=section.page,
                        passage_id=f"{source.document_id}:{part}:{offset}", text=text[start:end].strip())
            if encoder.count(passage_input(p)) > cap:
                raise ValueError("Tokenizer boundary exceeded")
            yield p
            if end == len(text):
                break
            next_start = end
            if overlap:
                left, right = start+1, end
                while left < right:
                    mid = (left + right) // 2
                    if encoder.count(text[mid:end]) > overlap:
                        left = mid + 1
                    else:
                        right = mid
                next_start = left
                space = re.search(r"\s+", text[left:end])
                if space and left + space.end() < end:
                    next_start += space.end()
            start = next_start
            while start < len(text) and text[start].isspace():
                start += 1
