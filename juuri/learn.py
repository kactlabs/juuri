"""Ontology learning: suggest new relations and classes from quarantined triples.

Candidates come from quarantine entries of kind "undeclared_relation" and
"undeclared_class", which ingest(learn=True) produces when the LLM uses a
name the schema does not have. Nothing is added to the schema until a
person accepts it. Suggestions are worked out from the quarantine each time,
so there is no separate state to save.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .schema import Schema, SchemaError

CANDIDATE_KINDS = ("undeclared_relation", "undeclared_class")


@dataclass(frozen=True)
class Suggestion:
    """A relation or class the extracted text keeps using but the schema lacks.

    kind: "relation" or "class". name: as the LLM wrote it.
    support: distinct chunks it appears in. sources: the sources of those chunks.
    For a relation: domain and range are the proposal, the closest declared
        class shared by every observed subject (object) type, or None if
        there is none. pairs counts each (subject_type, object_type) seen.
    For a class: parent is the proposal, the closest declared class shared by
        the classes the relations expected where it was used, or None.
        slots counts each expected class (None: the relation was undeclared too).
    needs: undeclared classes the proposal depends on. Accept those first.
    entries: the quarantine IDs behind it.
    """

    kind: str
    name: str
    support: int
    sources: Tuple[str, ...]
    domain: Optional[str] = None
    range: Optional[str] = None
    parent: Optional[str] = None
    pairs: Tuple[Tuple[Tuple[Optional[str], Optional[str]], int], ...] = ()
    slots: Tuple[Tuple[Optional[str], int], ...] = ()
    needs: Tuple[str, ...] = ()
    entries: Tuple[int, ...] = ()

    @property
    def ready(self) -> bool:
        """True if accept() can use the proposal as it is."""
        if self.kind == "relation":
            return self.domain is not None and self.range is not None and not self.needs
        expected = any(c is not None for c, _ in self.slots)
        return self.parent is not None or not expected

    def to_context(self) -> str:
        head = f"{self.kind.upper()} {self.name}: seen in {self.support} chunk(s) from {len(self.sources)} source(s)"
        if self.kind == "relation":
            proposal = f"proposed: {self.domain or '?'} -> {self.range or '?'}"
            seen = ", ".join(f"{s or '?'} -> {o or '?'} x{n}" for (s, o), n in self.pairs)
        else:
            proposal = f"proposed parent: {self.parent or '(none)'}"
            seen = ", ".join(f"{c or '(undeclared relation)'} x{n}" for c, n in self.slots)
        lines = [head, f"  {proposal}", f"  seen as: {seen}"]
        if self.needs:
            lines.append(f"  needs classes first: {', '.join(self.needs)}")
        lines.append(f"  quarantine entries: {', '.join(map(str, self.entries))}")
        return "\n".join(lines)


def common_class(schema: Schema, classes: Iterable[Optional[str]]) -> Optional[str]:
    """The closest declared class every declared class in `classes` is a kind of, or None."""
    declared = sorted({c for c in classes if c is not None and c in schema.classes})
    if not declared:
        return None
    candidate: Optional[str] = declared[0]
    while candidate is not None:
        if all(schema.is_a(c, candidate) for c in declared):
            return candidate
        candidate = schema.subclasses.get(candidate)
    return None


def suggest(store, min_support: int = 3, min_sources: int = 1) -> List["Suggestion"]:
    """Suggestions with enough support, most supported first. See TripleStore.suggest_ontology()."""
    for label, value in (("min_support", min_support), ("min_sources", min_sources)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a whole number >= 1")
    schema: Optional[Schema] = store.schema
    if schema is None:
        raise SchemaError("suggest_ontology requires a schema")

    def bucket() -> Dict:
        return {"chunks": set(), "sources": set(), "seen": Counter(), "ids": set()}

    relations: Dict[str, Dict] = {}
    classes: Dict[str, Dict] = {}
    for item in store.quarantined():
        if item.kind not in CANDIDATE_KINDS:
            continue
        chunks = {r.chunk_id if r.chunk_id else ("record", item.id, i) for i, r in enumerate(item.provenance)}
        sources = {r.source for r in item.provenance if r.source}
        count = len(item.provenance)
        s, p, o = item.triple
        if p not in schema.relations:
            b = relations.setdefault(p, bucket())
            b["chunks"] |= chunks
            b["sources"] |= sources
            b["seen"][(item.subject_type, item.object_type)] += count
            b["ids"].add(item.id)
        for slot, cls in ((0, item.subject_type), (1, item.object_type)):
            if cls is None or cls in schema.classes:
                continue
            b = classes.setdefault(cls, bucket())
            b["chunks"] |= chunks
            b["sources"] |= sources
            b["seen"][schema.relations[p][slot] if p in schema.relations else None] += count
            b["ids"].add(item.id)

    found: List[Suggestion] = []
    for name, b in relations.items():
        subjects = [s for s, _ in b["seen"]]
        objects = [o for _, o in b["seen"]]
        needs = sorted({c for c in subjects + objects if c is not None and c not in schema.classes})
        found.append(Suggestion(
            "relation", name, len(b["chunks"]), tuple(sorted(b["sources"])),
            domain=common_class(schema, subjects), range=common_class(schema, objects),
            pairs=tuple(sorted(b["seen"].items(), key=lambda kv: (-kv[1], str(kv[0])))),
            needs=tuple(needs), entries=tuple(sorted(b["ids"])),
        ))
    for name, b in classes.items():
        expected = [c for c in b["seen"] if c is not None]
        found.append(Suggestion(
            "class", name, len(b["chunks"]), tuple(sorted(b["sources"])),
            parent=common_class(schema, expected),
            slots=tuple(sorted(b["seen"].items(), key=lambda kv: (-kv[1], str(kv[0])))),
            entries=tuple(sorted(b["ids"])),
        ))
    found = [s for s in found if s.support >= min_support and len(s.sources) >= min_sources]
    found.sort(key=lambda s: (-s.support, s.kind, s.name))
    return found
