"""Inspect the benchmark catalog and export selected questions as JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .loader import get_question, list_benchmarks, load_questions


def _root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, help="directory containing catalog.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Examples: python -m benchmarks list; python -m benchmarks select gpqa --subject Physics --limit 3",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="list available datasets and splits")
    listing.add_argument("--json", action="store_true", help="print complete catalog entries as JSON")
    _root_argument(listing)

    showing = commands.add_parser("show", help="print one question as JSON")
    showing.add_argument("dataset")
    showing.add_argument("--id", required=True, help="normalized ID, original source ID, or row number")
    showing.add_argument("--split", help="split name; defaults to the catalog default")
    _root_argument(showing)

    selecting = commands.add_parser("select", help="print a filtered question array as JSON")
    selecting.add_argument("dataset")
    selecting.add_argument("--split", help="split name; defaults to the catalog default")
    selecting.add_argument("--id", "--ids", dest="ids", nargs="+", help="question IDs, in requested order")
    for name in ("subject", "difficulty", "task_type", "platform", "test_type"):
        selecting.add_argument("--" + name.replace("_", "-"), help="case-insensitive exact match")
    documents = selecting.add_mutually_exclusive_group()
    documents.add_argument(
        "--with-documents", dest="with_documents", action="store_true", default=None,
        help="select only questions with at least one provided document",
    )
    documents.add_argument(
        "--without-documents", dest="with_documents", action="store_false",
        help="select only questions with an empty document list",
    )
    selecting.add_argument("--limit", type=int, help="maximum number of questions; must be nonnegative")
    _root_argument(selecting)

    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            result = list_benchmarks(root=args.root)
            if not args.json:
                print("DATASET\tTASK\tDEFAULT SPLIT\tSPLITS (COUNT)")
                for entry in result:
                    splits = ", ".join(f"{name} ({meta['count']})" for name, meta in entry["splits"].items())
                    print(f"{entry['id']}\t{entry['task_type']}\t{entry['default_split']}\t{splits}")
                return 0
        elif args.command == "show":
            result = get_question(args.dataset, args.id, split=args.split, root=args.root)
        else:
            arguments = vars(args).copy()
            arguments.pop("command")
            result = load_questions(**arguments)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
