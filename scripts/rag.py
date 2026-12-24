"""Local document maintenance. Run from the repository root with python -m scripts.rag."""
import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.rag.ingestion import ingest
from app.rag.loaders import load, fingerprint
from app.rag.retriever import configured
from app.rag.schemas import Search
from app.rag.vector_store import read_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    review = commands.add_parser("review")
    review.add_argument("file", type=Path)
    review.add_argument("--title", required=True)
    review.add_argument("--selector", choices=["enam", "pib", "pib-release", "generic"], default="generic")
    build = commands.add_parser("ingest")
    build.add_argument("--manifest", type=Path, default=Path("docs/rag-sources.json"))
    build.add_argument("--directory", type=Path, default=Path("data/rag/sources"))
    build.add_argument("--rebuild", action="store_true")
    commands.add_parser("verify")
    query = commands.add_parser("search")
    query.add_argument("query")
    query.add_argument("--method", choices=["semantic", "lexical", "hybrid"], default="hybrid")
    query.add_argument("--top-k", type=int)
    query.add_argument("--document-id")
    args = parser.parse_args()
    if args.command == "review":
        sections = load(args.file, args.title, args.selector)
        print(json.dumps(dict(fingerprint=fingerprint(sections), sections=len(sections))))
        return
    config = get_settings()
    if args.command == "ingest":
        from app.rag.embeddings import Encoder
        result = ingest(args.manifest, args.directory, config.RAG_INDEX_PATH, Encoder(config.RAG_MODEL_DIR),
                        config.RAG_CHUNK_TOKENS, config.RAG_OVERLAP, args.rebuild)
    elif args.command == "verify":
        index = read_index(config.RAG_INDEX_PATH)
        result = dict(version=index.version, config=index.config, chunks=len(index.passages),
                      documents=len({p.source.document_id for p in index.passages}))
    else:
        request = Search(query=args.query, method=args.method, top_k=args.top_k, document_id=args.document_id)
        result = configured(config, args.method).search(request).model_dump(mode="json")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
