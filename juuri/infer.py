"""Rule inference: materialise the schema's rules as inferred triples.

Rules (from Schema.rules):
  transitive         P(a, b) and P(b, c) give P(a, c)
  symmetric          P(a, b) gives P(b, a)
  inverse:Q          P(a, b) gives Q(b, a), and Q(b, a) gives P(a, b)
  implies:Q          P(a, b) gives Q(a, b)

Inferred triples live in the same store but only have records with
Provenance.inferred=True, so they can be dropped and rebuilt at any time and
are never saved. A triple that is also stated keeps its stated records only.

Validity: an inferred triple holds while its parents hold. A one-parent rule
copies the parent's periods. A transitive step keeps the overlap of both
parents' periods, and is not inferred when they never overlap. A parent with
no dates counts as always valid. Self-loops from a transitive cycle
(P(a, a)) and triples that break the schema's domain or range are skipped.

Inference is forward chaining from a queue of changed triples, so adding a
fact only fires the rules it touches.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from .provenance import Provenance
from .schema import SchemaError

Triple = Tuple[str, str, str]
Period = Tuple[Optional[str], Optional[str]]

MODES = ("off", "auto", "manual")
MAX_DERIVATIONS = 3
_OPEN_END = "9999-12-31"
_ALWAYS: FrozenSet[Period] = frozenset({(None, None)})


@dataclass(frozen=True)
class Derivation:
    """One way a triple was inferred.

    rule: "transitive", "symmetric", "inverse" or "implies".
    relation: the relation whose schema rule fired.
    parents: the triples it was inferred from, in rule order.
    """

    rule: str
    relation: str
    parents: Tuple[Triple, ...]


@dataclass(frozen=True)
class InferenceStats:
    """triples: inferred triples in the store (not also stated). skipped: inferences dropped by the schema check."""

    triples: int
    skipped: int


def periods_of(records: Iterable[Provenance]) -> FrozenSet[Period]:
    """The periods a set of records says a triple holds. Empty if there are no records."""
    records = list(records)
    dated = frozenset((r.valid_from, r.valid_to) for r in records if r.valid_from or r.valid_to)
    if dated:
        return dated
    return _ALWAYS if records else frozenset()


def intersect(a: FrozenSet[Period], b: FrozenSet[Period]) -> FrozenSet[Period]:
    """Every non-empty overlap of a period in `a` with a period in `b`."""
    out = set()
    for a_from, a_to in a:
        for b_from, b_to in b:
            start = max(a_from or "", b_from or "")
            end = min(a_to or _OPEN_END, b_to or _OPEN_END)
            if start <= end:
                out.add((start or None, None if end == _OPEN_END else end))
    return normalise(out)


def normalise(periods: Iterable[Period]) -> FrozenSet[Period]:
    periods = frozenset(periods)
    return _ALWAYS if (None, None) in periods else periods


class Reasoner:
    """Runs the rules over one store. Created per run, so it always sees the current schema."""

    def __init__(self, store) -> None:
        self.store = store
        schema = store.schema
        self.schema = schema
        self.transitive, self.symmetric = set(), set()
        self.implies: Dict[str, str] = {}
        self.inverse: Dict[str, List[str]] = {}
        for rel, rule in (schema.rules.items() if schema is not None else ()):
            kind, _, arg = rule.partition(":")
            if kind == "transitive":
                self.transitive.add(rel)
            elif kind == "symmetric":
                self.symmetric.add(rel)
            elif kind == "implies":
                self.implies[rel] = arg
            elif kind == "inverse":
                self.inverse.setdefault(rel, []).append(arg)
                self.inverse.setdefault(arg, []).append(rel)
        self.skipped = 0

    @property
    def active(self) -> bool:
        return bool(self.transitive or self.symmetric or self.implies or self.inverse)

    def periods(self, tid: int) -> FrozenSet[Period]:
        """Stated periods if the triple is stated, else its inferred periods."""
        records = self.store._prov.get(tid, [])
        stated = [r for r in records if not r.inferred]
        return periods_of(stated if stated or not records else records)

    def _matching(self, term_index: Dict[int, object], name: str, predicate: str) -> List[int]:
        """Triple IDs whose subject (or object, per index) is `name` and predicate is `predicate`."""
        store = self.store
        term, pred = store._terms.lookup(name), store._terms.lookup(predicate)
        if term is None or pred is None:
            return []
        return [t for t in term_index.get(term, ()) if store._p[t] == pred]

    def run(self, queue: List[int]) -> None:
        if not self.active:
            return
        store = self.store
        while queue:
            tid = queue.pop()
            s, p, o = store.get(tid)
            have = self.periods(tid)
            if not have:
                continue
            out: List[Tuple[Triple, FrozenSet[Period], Derivation]] = []
            if p in self.symmetric:
                out.append(((o, p, s), have, Derivation("symmetric", p, ((s, p, o),))))
            for q in self.inverse.get(p, ()):
                out.append(((o, q, s), have, Derivation("inverse", p, ((s, p, o),))))
            if p in self.implies:
                out.append(((s, self.implies[p], o), have, Derivation("implies", p, ((s, p, o),))))
            if p in self.transitive:
                for nxt in self._matching(store._by_s, o, p):
                    both = intersect(have, self.periods(nxt))
                    if both:
                        end = store.get(nxt)[2]
                        out.append(((s, p, end), both, Derivation("transitive", p, ((s, p, o), store.get(nxt)))))
                for prev in self._matching(store._by_o, s, p):
                    both = intersect(self.periods(prev), have)
                    if both:
                        start = store.get(prev)[0]
                        out.append(((start, p, o), both, Derivation("transitive", p, (store.get(prev), (s, p, o)))))
            for triple, periods, derivation in out:
                changed = self.emit(triple, periods, derivation)
                if changed is not None:
                    queue.append(changed)

    def emit(self, triple: Triple, periods: FrozenSet[Period], derivation: Derivation) -> Optional[int]:
        """Record an inference. Returns the triple ID if its periods grew (so it must be processed again)."""
        store = self.store
        s, p, o = triple
        if s == o and derivation.rule == "transitive":
            return None
        try:
            self.schema.check(store._types.get(s), p, store._types.get(o))
        except SchemaError:
            self.skipped += 1
            return None
        ids = [store._terms.lookup(x) for x in triple]
        tid = None
        if None not in ids and tuple(ids) in store._seen:
            tid = store._find_id(*ids)
        if tid is None:
            tid = store._insert(s, p, o)
            store._prov[tid] = []
        found = store._derivations.setdefault(tid, [])
        if derivation not in found and len(found) < MAX_DERIVATIONS:
            found.append(derivation)
        records = store._prov[tid]
        if any(not r.inferred for r in records):
            return None  # stated: its own records decide when it holds
        current = periods_of(records)
        grown = normalise(current | periods)
        if grown == current:
            return None
        stamp = datetime.now(timezone.utc).isoformat()
        version = self.schema.version
        store._prov[tid] = [
            Provenance(None, None, None, stamp, start, end, version, None, True)
            for start, end in sorted(grown, key=lambda q: (q[0] or "", q[1] or _OPEN_END))
        ]
        return tid
