"""Provenance records: where a fact came from and how sure we are."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Provenance:
    """One piece of evidence for a triple.

    source: document name or path, or None if not given.
    chunk_id: ID of the source chunk, e.g. "app.log#3", or None if not from a chunk.
    confidence: extraction confidence between 0 and 1, or None if not scored.
    timestamp: UTC ISO 8601 time the fact was recorded.
    valid_from / valid_to: the period this evidence says the fact held, as
        "YYYY-MM-DD" with both ends inclusive. None means open on that side.
        Both None means the evidence gives no dates.
    schema_version: the schema's `version` when this evidence was added, or
        None if the store had no schema or the schema had no version. It says
        which ontology the fact was extracted and checked under. migrate()
        rechecks facts but does not change it.
    repair: None if the evidence fit the ontology as extracted. Otherwise how
        it got into the graph: "swap" (subject and object were reversed),
        "keep_type" (the entity's known type replaced the extracted one),
        "review" (released from quarantine by hand), "retry" (released by
        retry_quarantine() after the schema changed) or "ended" (end_fact()
        set the end of a period the evidence left open).
    inferred: True for a record made by rule inference (TripleStore.infer()).
        Such a record has no source, is never saved, and disappears when the
        inferred triples are rebuilt. See TripleStore.derivations().
    """

    source: Optional[str]
    chunk_id: Optional[str]
    confidence: Optional[float]
    timestamp: str
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    schema_version: Optional[str] = None
    repair: Optional[str] = None
    inferred: bool = False

    @property
    def key(self) -> Tuple:
        """Identity used to avoid storing the same evidence twice (ignores timestamp, schema_version and repair)."""
        return (self.source, self.chunk_id, self.confidence, self.valid_from, self.valid_to)
