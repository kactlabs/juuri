"""Quarantine: triples that break the ontology, kept apart from the graph for review.

A quarantined triple is never used by find, retrieve, paths, verify, query
or the exports. TripleStore.quarantined() lists them, and release(), discard(),
retry_quarantine() and enforce_cardinality() move them in and out.
"""

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple, Union

from .provenance import Provenance

Triple = Tuple[str, str, str]

KINDS = (
    "undeclared_relation",  # the predicate is not in the schema
    "undeclared_class",     # a type is not in the schema
    "missing_type",         # an entity has no type, given or known
    "domain",               # the subject's type does not fit the relation
    "range",                # the object's type does not fit the relation
    "type_conflict",        # an entity is already typed differently
    "disjoint",             # ... and the two types are disjoint classes
    "cardinality",          # moved here by enforce_cardinality()
)
INGEST_KINDS = KINDS[:-1]

ACTIONS = ("quarantine", "reject", "swap", "keep_type")
_REPAIRS = {"domain": "swap", "range": "swap", "type_conflict": "keep_type", "disjoint": "keep_type"}

# How a stored fact got past a violation, recorded on its Provenance.
REPAIRS = ("swap", "keep_type", "review", "retry", "ended")  # "ended": end_fact() closed an open period


@dataclass(frozen=True)
class Quarantined:
    """A triple held back because it breaks the ontology.

    id: stable within the store, also across save() and load().
    triple, subject_type, object_type: as extracted, with merged names resolved.
    kind: one of KINDS. reason: a one-sentence explanation.
    provenance: one record per time the triple was extracted (or the fact's
        records, for "cardinality").
    """

    id: int
    triple: Triple
    subject_type: Optional[str]
    object_type: Optional[str]
    kind: str
    reason: str
    provenance: Tuple[Provenance, ...]

    @property
    def sources(self) -> Tuple[str, ...]:
        return tuple(sorted({p.source for p in self.provenance if p.source}))

    def to_context(self) -> str:
        s, p, o = self.triple
        refs = ", ".join(sorted({r.chunk_id or r.source for r in self.provenance if r.chunk_id or r.source})) or "no source"
        return (f"QUARANTINED #{self.id} ({self.kind}): {s} [{self.subject_type}] {p} {o} [{self.object_type}]"
                f" [{refs}]\n{self.reason}")


def parse_policy(policy: Union[str, Mapping[str, str], None]) -> Dict[str, str]:
    """Check an on_violation setting and fill in the defaults.

    A string applies to every kind ("quarantine" or "reject"). A mapping
    sets single kinds. Every kind not set is quarantined. "swap" (try the
    triple the other way round) is allowed for domain and range, and
    "keep_type" (use the entity's known type) for type_conflict and disjoint.
    """
    result = {kind: "quarantine" for kind in INGEST_KINDS}
    if policy is None:
        return result
    if isinstance(policy, str):
        if policy not in ("quarantine", "reject"):
            raise ValueError(f"on_violation as a string must be 'quarantine' or 'reject', got {policy!r}")
        return {kind: policy for kind in INGEST_KINDS}
    if not isinstance(policy, Mapping):
        raise ValueError("on_violation must be a string or a mapping of kind to action")
    for kind, action in policy.items():
        if kind == "cardinality":
            raise ValueError("cardinality is not checked during ingest: call enforce_cardinality() afterwards")
        if kind not in INGEST_KINDS:
            raise ValueError(f"unknown violation kind {kind!r}: use one of {list(INGEST_KINDS)}")
        allowed = ["quarantine", "reject"] + ([_REPAIRS[kind]] if kind in _REPAIRS else [])
        if action not in allowed:
            raise ValueError(f"action for {kind!r} must be one of {allowed}, got {action!r}")
        result[kind] = action
    return result
