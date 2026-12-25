"""Evaluate only the operator-reviewed snapshot. No provider requests or question logging."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import psutil

from app.config import get_settings
from app.rag.ingestion import reviewed
from app.rag.retriever import configured
from app.rag.schemas import Search

ROOT = Path(__file__).resolve().parents[1]


def evaluate(dataset="original"):
    settings = get_settings()
    filename = {"original": "rag_queries.json", "heldout": "rag_heldout.json"}[dataset]
    questions = json.loads((ROOT/"tests"/filename).read_text(encoding="utf8"))
    verified = {s.document_id: (s, sections) for s, sections in reviewed(
        ROOT/"docs/rag-sources.json", ROOT/"data/rag/sources")}
    result = {}
    started = perf_counter()
    searcher = configured(settings, "hybrid")
    load_seconds = perf_counter() - started
    ids = {p.passage_id for p in searcher.index.passages}
    if not all(set(case["relevant"]) <= ids for case in questions):
        raise ValueError("Missing labeled passage")
    if {p.source.document_id for p in searcher.index.passages} != set(verified):
        raise ValueError("Evaluation requires the reviewed corpus only")
    for p in searcher.index.passages:
        source, sections = verified[p.source.document_id]
        section = sections[int(p.passage_id.split(":")[1])-1]
        if source != p.source or section.heading != p.heading or p.text not in section.text:
            raise ValueError("Passage does not match reviewed document")
    for method in ("lexical", "semantic", "hybrid"):
        records = []
        correct = count = 0
        for i, case in enumerate(questions, 1):
            gold = set(case["relevant"])
            request = Search(query=case["query"], top_k=5, method=method)
            start = perf_counter()
            response = searcher.search(request)
            ms = (perf_counter() - start)*1000
            ranked = [c.passage_id for c in response.references]
            for c in response.references:
                count += 1
                source, sections = verified[c.source.document_id]
                section = sections[int(c.passage_id.split(":")[1])-1]
                correct += int(c.source == source and c.page == section.page and
                               c.section == section.heading and c.excerpt in section.text)
            row = dict(case=i, language=case["language"], supported=bool(gold),
                       ms=round(ms, 3), retrieved=ranked,
                       scores=[c.score for c in response.references])
            if gold:
                row.update(r3=len(gold.intersection(ranked[:3]))/len(gold),
                           r5=len(gold.intersection(ranked))/len(gold),
                           rr=next((1/j for j, key in enumerate(ranked, 1) if key in gold), 0))
            records.append(row)
        labeled = [r for r in records if r["supported"]]
        negative = [r for r in records if not r["supported"]]
        result[method] = dict(recall_at_3=mean(r["r3"] for r in labeled),
                              recall_at_5=mean(r["r5"] for r in labeled),
                              mrr_at_5=mean(r["rr"] for r in labeled),
                              top1=mean(r["rr"] == 1 for r in labeled),
                              by_language_r5={lang:mean(r["r5"] for r in labeled if r["language"] == lang)
                                              for lang in ("en", "hi", "hinglish")},
                              median_ms=median(r["ms"] for r in records),
                              mean_ms=mean(r["ms"] for r in records),
                              source_verified=correct, citations=count,
                              rejected=sum(not r["retrieved"] for r in negative),
                              unsupported=len(negative), records=records)
    mem = psutil.Process().memory_info()
    return dict(dataset=dataset, index_version=searcher.index.version, index_bytes=Path(settings.RAG_INDEX_PATH).stat().st_size,
                model=searcher.index.config["model"], load_seconds=load_seconds,
                rss_bytes=mem.rss, peak_bytes=getattr(mem, "peak_wset", None),
                threshold=searcher.minimum, lexical_min=searcher.lexical_min, methods=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", choices=("original", "heldout"), default="original")
    opts = parser.parse_args()
    report = evaluate(opts.dataset)
    if opts.output:
        opts.output.write_text(json.dumps(report, indent=2), encoding="utf8")
    for metrics in report["methods"].values():
        del metrics["records"]
    print(json.dumps(report, indent=2))
