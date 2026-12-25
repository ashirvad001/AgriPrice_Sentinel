"""Exact cosine similarity over a small local matrix plus a lexical baseline."""
from functools import lru_cache
from pathlib import Path
import re
from threading import Lock
import unicodedata

import numpy as np

from .citations import cite
from .schemas import Results
from .vector_store import read_index

_load_lock = Lock()

# Concept vocabulary, independent of document IDs. Preserve the unexpanded E5
# vector because adding translations can dilute a short cross-lingual question.
TERMS = (
    (r"व्यापारी|vyapari", "trader"),
    (r"विक्रेता|बेचने वाले", "seller"),
    (r"भुगतान|भुगतान विधि|bhugtan", "pay seller ePayments"),
    (r"डिजिटल|ऑनलाइन", "electronic"),
    (r"न्यूनतम समर्थन मूल्य|एमएसपी|समर्थन मूल्य", "MSP minimum support price"),
    (r"राज्य|क्षेत्रीय|प्रदेश", "state regional"),
    (r"अलग.अलग|अलग से", "separate specific"),
    (r"भंडारण|भण्डारण|गोदाम|bhandaran", "storage godowns"),
    (r"अनाज|खाद्यान्न", "foodgrains"),
    (r"लकड़ी|लकड़ी|क्रेट", "wooden crates dunnage"),
    (r"बाँस|बांस|चटाइ|चटाई", "bamboo mats dunnage"),
    (r"नमी|सीलन", "moisture"),
    (r"गुणवत्ता|परख|जांच|जाँच", "quality assaying"),
    (r"पंजीकरण|पंजीयन|panjikaran", "registration register"),
    (r"किसान|कृषक", "farmer"),
    (r"मंडी|मण्डी", "mandi APMC"),
    (r"ई[- ]?नाम", "eNAM"),
    (r"बोली|नीलामी", "bidding auction"),
    (r"चेहरे|पहचान", "face authentication"),
)


def expanded(query):
    normal = unicodedata.normalize("NFC", query).casefold()
    terms = [value for pattern, value in TERMS if re.search(pattern, normal)]
    return query + " " + " ".join(terms) if terms else query


def tokens(text):
    return re.findall(r"[\w\u0900-\u097f]+", text.casefold().replace("e-nam", "enam"))


def outside_archive(query):
    """A document search cannot establish live quotes or individual account status."""
    text = query.casefold()
    timely = re.search(r"\b(live|current|today|tomorrow|latest|aaj|abhi|kal)\b|आज|कल |वर्तमान|ताज़ा", text)
    quote = re.search(r"\b(price|prices|rates?|forecast|bhav|bhaav|msp)\b|भाव|कीमत|पूर्वानुमान", text)
    personal = re.search(r"\b(my|mera|meri|mere|apna|apni|apne)\b|मेर[ेीा]|अपन[ेीा]", text)
    status = re.search(r"\b(status|track|payment|complaint|application|instalment|installment)\b|स्थिति|किस्त|शिकायत", text)
    return bool((timely and quote) or (personal and status))


def matches(source, request):
    for field in ("language", "document_id", "publisher"):
        value = getattr(request, field)
        if value and getattr(source, field).casefold() != value.casefold():
            return False
    day = request.effective_on
    if day and (not source.effective_from or day < source.effective_from or
                (source.effective_until and day > source.effective_until)):
        return False
    return True


class Retriever:
    def __init__(self, index, encoder=None, *, top_k=5, minimum=.80, lexical_min=.12):
        from sklearn.feature_extraction.text import TfidfVectorizer
        if encoder and (encoder.model_id != index.config["model"] or encoder.dim != index.config["dimension"]):
            raise ValueError("Index requires a different local embedding model")
        self.index, self.encoder = index, encoder
        self.minimum, self.lexical_min, self.top_k = minimum, lexical_min, top_k
        self.lexical = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False,
                                       sublinear_tf=True, ngram_range=(1, 2))
        self.matrix = self.lexical.fit_transform(
            f"{p.source.title} {p.heading} {p.text}" for p in index.passages)

    def search(self, request):
        if outside_archive(request.query):
            return Results(status="insufficient_evidence", index_version=self.index.version, references=[])
        extra = expanded(request.query) if request.method == "hybrid" else request.query
        lex = (self.matrix @ self.lexical.transform([extra]).T).toarray().ravel()
        scores, threshold = lex, self.lexical_min
        if request.method != "lexical":
            if self.encoder is None:
                raise ValueError("Local encoder required")
            query = "query: " + request.query
            if self.encoder.count(query) > self.encoder.limit:
                raise OverflowError("Query exceeds embedding budget")
            variants = [query]
            if extra != request.query and self.encoder.count("query: " + extra) <= self.encoder.limit:
                variants.append("query: " + extra)
            sem = (self.index.vectors @ self.encoder.encode(variants).T).max(axis=1)
            # Lexical support can lift a close semantic match. Scores are rankings, not probabilities.
            weight = 0.65 if extra != request.query else 0.32
            scores = sem if request.method == "semantic" else sem + weight * lex * (1 - sem)
            threshold = self.minimum
        hits, seen = [], []
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] < threshold:
                break
            p = self.index.passages[i]
            if not matches(p.source, request):
                continue
            signature = set(tokens(p.text))
            if any(len(signature & s) / max(1, len(signature | s)) >= .90 for s in seen):
                continue
            seen.append(signature)
            hits.append(cite(p, scores[i], request.query))
            if len(hits) >= (request.top_k or self.top_k):
                break
        return Results(status="evidence" if hits else "insufficient_evidence",
                       references=hits, index_version=self.index.version)


@lru_cache(maxsize=2)
def _cached(path, modified, model_dir, top_k, minimum, lexical_min):
    index = read_index(path)
    encoder = None
    if model_dir:
        from .embeddings import Encoder
        encoder = Encoder(model_dir)
    return Retriever(index, encoder, top_k=top_k, minimum=minimum, lexical_min=lexical_min)


def configured(settings, method):
    path = Path(settings.RAG_INDEX_PATH).resolve()
    # lru_cache alone may initialize several encoders on concurrent cold requests.
    with _load_lock:
        return _cached(path, path.stat().st_mtime_ns, None if method == "lexical" else settings.RAG_MODEL_DIR,
                       settings.RAG_TOP_K, settings.RAG_MIN_SCORE, settings.RAG_LEXICAL_MIN)
