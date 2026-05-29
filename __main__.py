#!/usr/bin/env python3
"""
GRAG CLI
========
Chạy hệ thống GRAG từ command line.

Examples:
  # Index file PDF
  python -m grag index paper.pdf

  # Index nhiều file
  python -m grag index *.pdf

  # Raw retrieval
  python -m grag query "What is attention mechanism?" --mode raw_rag

  # Full RAG với LLM
  python -m grag query "Derive Laplace transform" --mode rag_llm

  # Xem thống kê
  python -m grag stats

  # In tool schema
  python -m grag schema
"""
from __future__ import annotations

import sys
import json
import argparse
import logging
from pathlib import Path


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_index(args):
    from .pipeline import GRAG
    g = GRAG()
    for path_str in args.files:
        for path in Path().glob(path_str) if "*" in path_str else [Path(path_str)]:
            if not path.exists():
                print(f"[SKIP] {path} không tồn tại")
                continue
            print(f"[INDEX] {path.name}...")
            result = g.run(
                mode="indexing",
                pdf_path=path,
                force_reindex=args.force,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_query(args):
    from .pipeline import GRAG
    g = GRAG()
    result = g.run(
        mode=args.mode,
        query=args.query,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_stats(args):
    from .pipeline import GRAG
    g = GRAG()
    print(json.dumps(g.stats(), indent=2, ensure_ascii=False))


def cmd_schema(args):
    from .pipeline import GRAG
    schema = GRAG.get_tool_schema()
    print(json.dumps(schema, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        prog="grag",
        description="GRAG — Grounded Retrieval-Augmented Generation"
    )
    parser.add_argument("--log", default="INFO", help="Log level (DEBUG/INFO/WARNING)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # index
    p_index = sub.add_parser("index", help="Index PDF files")
    p_index.add_argument("files", nargs="+", help="PDF file paths")
    p_index.add_argument("--force", action="store_true", help="Force reindex")
    p_index.set_defaults(func=cmd_index)

    # query
    p_query = sub.add_parser("query", help="Query indexed documents")
    p_query.add_argument("query", help="Search query")
    p_query.add_argument(
        "--mode",
        choices=["raw_rag", "rag_llm"],
        default="rag_llm",
        help="Retrieval mode",
    )
    p_query.set_defaults(func=cmd_query)

    # stats
    p_stats = sub.add_parser("stats", help="Show system statistics")
    p_stats.set_defaults(func=cmd_stats)

    # schema
    p_schema = sub.add_parser("schema", help="Print tool calling JSON schema")
    p_schema.set_defaults(func=cmd_schema)

    args = parser.parse_args()
    setup_logging(args.log)
    args.func(args)


if __name__ == "__main__":
    main()
