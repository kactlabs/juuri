"""Cardinality validation: entities with too few or too many objects for a relation.

This is a separate pass, not an insert-time check. A "min" cannot be judged
while facts are still arriving, and whether a "max" is broken depends on the
facts' validity dates: captaining one team until 2015 and another from 2016
is one team at a time.

The check is closed-world: a missing fact counts as absent. OWL itself is
open-world and never flags a missing fact, so this is closer to SHACL.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .conflicts import Period
from .retrieve import Fact, Hit, _refs, estimate_tokens
from .schema import Schema, SchemaError
from .temporal import DateLike, covers, parse_as_of

_OPEN_END = "9999-12-31"


@dataclass(frozen=True)
class Violation:
    """An entity whose number of objects for a relation is outside its min/max.

    kind: "min" or "max".
    entity, relation: the subject and the constrained relation.
    limit: the bound that is broken. count: the number of objects found.
    facts: the facts counted. Empty for a "min" with no facts at all.
    at: for "max", the first day on which `count` objects hold at once,
        None if that is from the start or the facts are undated.
    undated: for "max", at least one counted fact has no dated evidence, so
        the facts may not hold at the same time. A possible violation, not a proven one.
    """

    kind: str
    entity: str
    relation: str
    limit: int
    count: int
    facts: Tuple[Fact, ...]
    reason: str
    at: Optional[str] = None
    undated: bool = False

    def to_context(self) -> str:
        lines = [f"CARDINALITY ({self.kind}): {self.reason}"]
        for fact in self.facts:
            refs = ", ".join(_refs(Hit(fact.triple, 0, 0.0, fact.provenance)))
            lines.append(f"- {fact.triple[0]} {fact.triple[1]} {fact.triple[2]} [{refs}]")
        if self.undated:
            lines.append("(dates unknown: these may not hold at the same time)")
        return "\n".join(lines)


@dataclass
class ValidationReport:
    """Violations found, proven ones first.

    truncated: more violations exist than `limit`, so the list is incomplete.
    """

    violations: List[Violation] = field(default_factory=list)
    truncated: bool = False

    def __iter__(self):
        return iter(self.violations)

    def __len__(self) -> int:
        return len(self.violations)

    @property
    def ok(self) -> bool:
        """True if nothing was found and the search was not cut short."""
        return not self.violations and not self.truncated

    def to_context(self, tokens: int = 2000, count_tokens: Optional[Callable[[str], int]] = None) -> str:
        """Violations as text for a prompt, within a token budget. Empty if there are none."""
        if tokens < 1:
            raise ValueError("tokens must be positive")
        count = count_tokens or estimate_tokens
        used, parts = 0, []
        for violation in self.violations:
            text = violation.to_context()
            if used + count(text) <= tokens:
                used += count(text)
                parts.append(text)
        return "\n\n".join(parts)


def _peak(facts: Sequence[Fact], periods: Callable[[Fact], List[Period]]) -> Tuple[List[Fact], Optional[str]]:
    """The largest set of facts that hold on one day, and the first such day.

    An undated fact counts as holding on every day.
    """
    points = sorted({p[0] or "" for f in facts for p in periods(f)}) or [""]
    best: List[Fact] = []
    best_at = ""
    for point in points:
        active = [
            f for f in facts
            if not periods(f) or any((p[0] or "") <= point <= (p[1] or _OPEN_END) for p in periods(f))
        ]
        if len(active) > len(best):
            best, best_at = active, point
    return best, best_at or None


def validate(
    store,
    as_of: DateLike = None,
    include_undated: bool = True,
    relations: Optional[Sequence[str]] = None,
    limit: int = 1000,
    inferred: bool = True,
) -> ValidationReport:
    """Check the schema's min/max constraints. See TripleStore.validate()."""
    schema: Optional[Schema] = store.schema
    if schema is None:
        raise SchemaError("validate requires a schema")
    if limit < 1:
        raise ValueError("limit must be >= 1")
    day = None if as_of is None else parse_as_of(as_of)
    wanted = set(schema.relations) if relations is None else set(relations)
    unknown = wanted - set(schema.relations)
    if unknown:
        raise ValueError(f"undeclared relations: {sorted(unknown)}")
    bounded = {r: schema.cardinality(r) for r in sorted(wanted) if schema.cardinality(r) != (None, None)}

    by_subject: Dict[Tuple[str, str], List[Fact]] = {}
    for relation in bounded:
        for fact in store.history(predicate=relation, inferred=inferred):
            if not fact.periods:
                if not include_undated:
                    continue
            elif day is not None and not covers(fact.provenance, day):
                continue
            by_subject.setdefault((fact.triple[0], relation), []).append(fact)

    def periods(fact: Fact) -> List[Period]:
        if day is None:
            return list(fact.periods)
        return [p for p in fact.periods if (p[0] is None or p[0] <= day) and (p[1] is None or day <= p[1])]

    found: List[Violation] = []
    for relation, (low, high) in bounded.items():
        domain = schema.relations[relation][0]
        if low:
            for entity in sorted(store.entities()):
                cls = store.type_of(entity)
                if cls is None or not schema.is_a(cls, domain):
                    continue
                facts = tuple(by_subject.get((entity, relation), ()))
                if len(facts) < low:
                    found.append(Violation(
                        "min", entity, relation, low, len(facts), facts,
                        f"{relation} needs at least {low} object(s) per {domain}, but '{entity}' has {len(facts)}",
                    ))
        if high is not None:
            for (entity, rel), facts in sorted(by_subject.items()):
                if rel != relation or len(facts) <= high:
                    continue
                active, at = _peak(facts, periods)
                if len(active) <= high:
                    continue
                undated = any(not periods(f) for f in active)
                when = f" on {at}" if at and not undated else ""
                found.append(Violation(
                    "max", entity, relation, high, len(active), tuple(active),
                    f"{relation} allows at most {high} object(s) per {domain}, but '{entity}' has {len(active)}{when}",
                    at=None if undated else at, undated=undated,
                ))

    found.sort(key=lambda v: (v.undated, v.kind, v.relation, v.entity))
    report = ValidationReport(found[:limit], truncated=len(found) > limit)
    return report
