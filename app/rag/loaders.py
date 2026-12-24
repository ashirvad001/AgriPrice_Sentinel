"""Local documents only. No network, script execution, OCR or following embedded links."""
import json
from pathlib import Path
import re
import unicodedata

from .schemas import Section, digest


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def blocks(lines, title):
    heading, paragraphs = title, []
    for label, raw in lines:
        text = clean(raw)
        if not text:
            continue
        if label:
            if paragraphs:
                yield Section(heading=heading, text="\n\n".join(paragraphs))
                paragraphs = []
            heading = text
        else:
            paragraphs.append(text)
    if paragraphs:
        yield Section(heading=heading, text="\n\n".join(paragraphs))


def html_sections(text, title, selector):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(text, "html.parser")
    for node in soup.select("script, style, nav, footer, noscript, iframe, svg, form input, button, template, [hidden]"):
        node.decompose()
    if selector == "enam":
        for panel in soup.select("#accordion .panel"):
            heading = panel.find("h4")
            content = panel.select_one(".panel-body")
            if heading and content:
                yield Section(heading=clean(heading.get_text(" ")), text=clean(content.get_text(" ")))
        return
    if selector in ("pib", "pib-release"):
        root = soup.select_one("#condiv" if selector == "pib" else ".innner-page-main-about-us-content-right-part")
        if not root:
            raise ValueError("Missing official article body")
        paras = root.find_all("p")
        if paras:
            for i, p in enumerate(paras, 1):
                body = clean(p.get_text(" "))
                if body in {"ANNEXURE", "*****"}:
                    break  # exclude signatures and historical price tables
                if body:
                    yield Section(heading=f"Paragraph {i}", text=body)
        else:
            items = list(root.find_all("div", recursive=False))[-1].stripped_strings
            for i, item in enumerate(items, 1):
                if item.startswith("*****"):
                    break
                if clean(item):
                    yield Section(heading=f"Paragraph {i}", text=clean(item))
        return
    root = soup.find("article") or soup.find("main") or soup.body or soup
    tags = root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr"])
    if tags:
        yield from blocks(((n.name.startswith("h"), n.get_text(" ")) for n in tags
                           if not n.find_parent(["li", "tr"])), title)
    else:
        yield from blocks([(False, root.get_text(" "))], title)


def load(path: Path, title: str, selector="generic"):
    if not path.is_file() or path.stat().st_size > 25_000_000:
        raise ValueError("Expected a local file up to 25 MB")
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        if reader.is_encrypted or len(reader.pages) > 1000:
            raise ValueError("Encrypted or oversized PDF")
        sections = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if not text.strip():
                raise ValueError(f"Review or OCR page {i} before ingestion")
            sections.append(Section(heading=title, page=i, text=text))
    elif ext in {".html", ".htm"}:
        sections = list(html_sections(path.read_text(encoding="utf-8-sig"), title, selector))
    elif ext in {".md", ".txt"}:
        lines = []
        for line in re.split(r"\n\s*\n|(?m:^\s*(?=#))", path.read_text(encoding="utf-8-sig")):
            head, _, tail = line.partition("\n")
            if ext == ".md" and re.match(r"^#{1,6} ", head):
                lines.extend([(True, head.lstrip("# ")), (False, tail)])
            else:
                lines.append((False, line))
        sections = list(blocks(lines, title))
    else:
        raise ValueError("Unsupported document type")
    if not sections or any("\ufffd" in s.text for s in sections):
        raise ValueError("Empty or damaged text. Review the source manually.")
    return sections


def fingerprint(sections):
    return digest(json.dumps([s.model_dump() for s in sections], sort_keys=True,
                             ensure_ascii=False, separators=(",", ":")).encode())
