"""Operator-approved local manifest. No fetch, inference service or Copilot dependency."""
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np

from .chunking import chunks, passage_input
from .loaders import load, fingerprint
from .schemas import Closed, Source
from .vector_store import read_index, save_index


class Entry(Closed):
    file: str
    selector: Literal["generic", "enam", "pib", "pib-release"] = "generic"
    source: Source


def reviewed(manifest, directory):
    root = Path(directory).resolve(strict=True)
    found = set()
    for item in json.loads(Path(manifest).read_text(encoding="utf8")):
        entry = Entry.model_validate(item)
        path = (root / entry.file).resolve(strict=True)
        if not path.is_relative_to(root) or Path(entry.file).name != entry.file:
            raise ValueError("Source file must be inside the import directory")
        source = entry.source
        if source.document_id in found:
            raise ValueError("Repeated document ID")
        found.add(source.document_id)
        sections = load(path, source.title, entry.selector)
        if fingerprint(sections) != source.fingerprint:
            raise ValueError(f"Source changed. Review {source.document_id} before updating its fingerprint.")
        yield source, sections


def ingest(manifest, directory, path, encoder, size=480, overlap=80, rebuild=False):
    config = dict(model=encoder.model_id, dimension=encoder.dim, size=size, overlap=overlap)
    previous = read_index(path) if Path(path).exists() else None
    if previous and not rebuild and previous.config != config:
        raise ValueError("Model or chunk policy changed. Use a full reviewed manifest and rebuild.")
    originals = {}
    if previous and not rebuild:
        for passage, vector in zip(previous.passages, previous.vectors):
            originals.setdefault(passage.source.document_id, []).append((passage, vector))
    documents = list(reviewed(manifest, directory))
    if not documents:
        raise ValueError("Empty manifest")
    seen = {rows[0][0].source.fingerprint: doc for doc, rows in originals.items()}
    additions, skipped = [], 0
    for source, sections in documents:
        doc = source.document_id
        if source.fingerprint in seen and seen[source.fingerprint] != doc:
            raise ValueError("Duplicate document content under another ID")
        if doc in originals:
            old = originals[doc][0][0].source
            if old == source:
                skipped += 1
                continue
            if old.version == source.version and old.fingerprint != source.fingerprint:
                raise ValueError("Changed content requires a new document version")
            del originals[doc]
            seen.pop(old.fingerprint)
        seen[source.fingerprint] = doc
        additions.extend(chunks(source, sections, encoder, size, overlap))
    if additions:
        started = perf_counter()
        encoded = encoder.encode([passage_input(p) for p in additions])
        elapsed = perf_counter() - started
        retained = [pair for rows in originals.values() for pair in rows]
        passages = [p for p, _ in retained] + additions
        vectors = np.vstack([v for _, v in retained] + [encoded])
        save_index(path, config, passages, vectors, previous.version if previous else None)
        index = read_index(path)
    else:
        index, elapsed = previous, 0
    return dict(index_version=index.version, chunks=len(index.passages), embedded=len(additions),
                unchanged_documents=skipped, embedding_seconds=round(elapsed, 4),
                size_bytes=Path(path).stat().st_size)
