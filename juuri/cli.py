"""Command line review of a saved store: quarantine and ontology suggestions.

    juuri suggest graph.json [--min-support 3] [--min-sources 1]
    juuri accept-relation graph.json NAME --domain CLASS --range CLASS
    juuri accept-class graph.json NAME [--parent CLASS]
    juuri dismiss graph.json {relation,class} NAME
    juuri quarantine graph.json [--kind KIND]
    juuri release graph.json ID [--subject-type CLASS] [--object-type CLASS]
    juuri discard graph.json ID

Commands that change the store save it back to the same file, atomically.
Also runs as `python -m juuri`.
"""

import argparse
import sys
from typing import List, Optional

from .persist import PersistenceError
from .quarantine import KINDS
from .schema import KEEP, SchemaError
from .store import TripleStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="juuri", description="Review a saved juuri store.")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("file", help="store file written by TripleStore.save()")
        return p

    p = command("suggest", "list ontology suggestions")
    p.add_argument("--min-support", type=int, default=3)
    p.add_argument("--min-sources", type=int, default=1)
    p = command("accept-relation", "add a relation and release triples that now fit")
    p.add_argument("name")
    p.add_argument("--domain", required=True)
    p.add_argument("--range", required=True)
    p.add_argument("--version")
    p = command("accept-class", "add a class and release triples that now fit")
    p.add_argument("name")
    p.add_argument("--parent")
    p.add_argument("--version")
    p = command("dismiss", "discard the quarantined triples behind a suggestion")
    p.add_argument("kind", choices=["relation", "class"])
    p.add_argument("name")
    p = command("quarantine", "list quarantined triples")
    p.add_argument("--kind", choices=list(KINDS))
    p = command("release", "move a quarantined triple into the graph")
    p.add_argument("id", type=int)
    p.add_argument("--subject-type")
    p.add_argument("--object-type")
    p = command("discard", "delete a quarantined triple")
    p.add_argument("id", type=int)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        store = TripleStore.load(args.file)
        changed = _run(store, args)
        if changed:
            store.save(args.file)
    except (FileNotFoundError, PersistenceError, SchemaError, ValueError, KeyError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"juuri: {message}", file=sys.stderr)
        return 1
    return 0


def _run(store: TripleStore, args) -> bool:
    """Run one command. Returns True if the store changed."""
    if args.command == "suggest":
        found = store.suggest_ontology(args.min_support, args.min_sources)
        print("\n\n".join(s.to_context() for s in found) if found else "No suggestions.")
        return False
    if args.command == "quarantine":
        items = store.quarantined(kind=args.kind)
        print("\n\n".join(q.to_context() for q in items) if items else "Quarantine is empty.")
        return False
    if args.command == "accept-relation":
        released = store.accept_relation(args.name, args.domain, args.range, args.version or KEEP)
        print(f"Added relation {args.name}: {args.domain} -> {args.range}. Released {len(released)} quarantined triple(s).")
        return True
    if args.command == "accept-class":
        released = store.accept_class(args.name, args.parent, args.version or KEEP)
        print(f"Added class {args.name}. Released {len(released)} quarantined triple(s).")
        return True
    if args.command == "dismiss":
        removed = store.dismiss_suggestion(args.kind, args.name)
        print(f"Discarded {removed} quarantined triple(s).")
        return removed > 0
    if args.command == "release":
        kwargs = {}
        if args.subject_type is not None:
            kwargs["subject_type"] = args.subject_type
        if args.object_type is not None:
            kwargs["object_type"] = args.object_type
        tid = store.release(args.id, **kwargs)
        print(f"Released #{args.id}: {' '.join(store.get(tid))}")
        return True
    if args.command == "discard":
        store.discard(args.id)
        print(f"Discarded #{args.id}.")
        return True
    raise ValueError(f"unknown command {args.command!r}")
