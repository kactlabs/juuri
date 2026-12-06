"""Explanations: why a triple is in the graph, down to the stated facts and their sources."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .provenance import Provenance
from .retrieve import Hit, _refs, _validity_note
from .temporal import covers

Triple = Tuple[str, str, str]


@dataclass(frozen=True)
class Explanation:
    """A triple and why it holds.

    stated: True for a fact the store was given. It is a leaf, and
        provenance holds its evidence (source, chunk, dates).
    rule / relation: for an inferred step, the rule that fired
        ("transitive", "symmetric", "inverse" or "implies") and the relation
        that carries it. parents are the explanations of the triples it used.
    """

    triple: Triple
    stated: bool
    provenance: Tuple[Provenance, ...] = ()
    rule: Optional[str] = None
    relation: Optional[str] = None
    parents: Tuple["Explanation", ...] = ()

    @property
    def depth(self) -> int:
        """0 for a stated fact, otherwise 1 + the deepest parent."""
        return 0 if self.stated else 1 + max((p.depth for p in self.parents), default=0)

    def facts(self) -> List[Triple]:
        """The stated facts the explanation rests on, each once, in reading order."""
        out: List[Triple] = []
        for node in self._walk():
            if node.stated and node.triple not in out:
                out.append(node.triple)
        return out

    def evidence(self) -> Tuple[Provenance, ...]:
        """The provenance records of those stated facts, each once."""
        out: List[Provenance] = []
        for node in self._walk():
            if node.stated:
                out.extend(r for r in node.provenance if r not in out)
        return tuple(out)

    def _walk(self):
        yield self
        for parent in self.parents:
            yield from parent._walk()

    def reason(self) -> str:
        """The rule as a short phrase, e.g. "PART_OF is transitive". Empty for a stated fact."""
        if self.stated:
            return ""
        if self.rule == "transitive":
            return f"{self.relation} is transitive"
        if self.rule == "symmetric":
            return f"{self.relation} is symmetric"
        if self.rule == "inverse":
            return f"{self.triple[1]} is the inverse of {self.relation}"
        if self.rule == "implies":
            return f"{self.relation} implies {self.triple[1]}"
        return str(self.rule)

    def to_context(self, indent: int = 0) -> str:
        """The chain as cited lines. Stated facts cite their chunks or sources."""
        pad = "  " * indent
        s, p, o = self.triple
        if self.stated:
            refs = ", ".join(_refs(Hit(self.triple, 0, 0.0, self.provenance)))
            line = f"{pad}- {s} {p} {o}{_validity_note(self.provenance)} [{refs}]"
        else:
            line = f"{pad}- {s} {p} {o} [inferred: {self.reason()}]"
        return "\n".join([line] + [parent.to_context(indent + 1) for parent in self.parents])


def explain(store, triple: Triple, day: Optional[str] = None, max_depth: int = 50) -> Explanation:
    """Build the explanation of a triple in `store`. See TripleStore.explain()."""
    ids = list(store._candidates(*triple))
    if not ids:
        raise KeyError(f"{triple} is not in the store")
    if day is not None and not covers(store._prov.get(ids[0], ()), day):
        raise ValueError(f"{triple} does not hold on {day}")

    def tid_of(t: Triple) -> Optional[int]:
        found = list(store._candidates(*t))
        return found[0] if found else None

    def build(tid: int, path: Set[Triple], depth: int) -> Optional[Explanation]:
        t = store.get(tid)
        if store._stated(tid):
            return Explanation(t, True, tuple(r for r in store._prov.get(tid, ()) if not r.inferred))
        if depth >= max_depth:
            return None
        for derivation in store._derivations.get(tid, ()):
            if any(parent in path or parent == t for parent in derivation.parents):
                continue
            parent_ids = [tid_of(parent) for parent in derivation.parents]
            if None in parent_ids:
                continue
            if day is not None and not all(covers(store._prov.get(pid, ()), day) for pid in parent_ids):
                continue
            parents = []
            for pid in parent_ids:
                node = build(pid, path | {t}, depth + 1)
                if node is None:
                    break
                parents.append(node)
            else:
                return Explanation(t, False, (), derivation.rule, derivation.relation, tuple(parents))
        return None

    result = build(ids[0], set(), 0)
    if result is None:
        when = f" on {day}" if day else ""
        raise ValueError(f"no recorded derivation of {triple} reaches stated facts{when} within {max_depth} steps")
    return result
