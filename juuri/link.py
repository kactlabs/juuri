"""Entity linking: map an extracted mention to an entity already in the graph.

A candidate's score combines three signals:

  label     name similarity with the entity's name (resolve.name_score)
  synonym   the same, with any of the entity's synonyms (merged aliases and add_synonym())
  embedding cosine similarity of the mention's vector and the entity's stored vector

lexical = the best label or synonym score (0 if none looks alike).
score   = lexical, or the average of lexical and embedding when that is higher.
So an embedding can raise a lexical match but never links on its own: an
embedding-only candidate scores at most 0.5, enough to be shown for review.
With the default min_score of 0.92, a name whose words are all in another
("Dhoni" in "MS Dhoni", lexical 0.9) links only with embedding support
(similarity 0.94 or more). Without an embedder it goes to review.

A mention is linked only if the best candidate scores at least min_score
and beats the next one by at least min_margin. Otherwise the candidates are
kept for review and nothing is merged.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .resolve import name_score
from .retrieve import cosine


@dataclass(frozen=True)
class LinkCandidate:
    """An entity a mention may refer to.

    score: 0 to 1, see the module docs. label: the name or synonym that
    matched best (None for an embedding-only match). lexical, embedding: the
    two signals, embedding None if either side has no vector.
    """

    entity: str
    score: float
    label: Optional[str]
    lexical: float
    embedding: Optional[float]
    reason: str


@dataclass(frozen=True)
class LinkReview:
    """A mention that ingest could not link with confidence.

    The mention was stored as its own entity (if its triple fit). Review it
    with TripleStore.review_link(): merge it into a candidate, or keep it.
    """

    mention: str
    mention_type: Optional[str]
    candidates: Tuple[LinkCandidate, ...]
    chunks: Tuple[str, ...]
    sources: Tuple[str, ...]

    def to_context(self) -> str:
        lines = [f"LINK? '{self.mention}' [{self.mention_type or 'untyped'}] in {', '.join(self.chunks) or 'no chunk'}"]
        for c in self.candidates:
            emb = "" if c.embedding is None else f", embedding {c.embedding:.2f}"
            via = f" via '{c.label}'" if c.label and c.label != c.entity else ""
            lines.append(f"  {c.score:.2f} {c.entity}{via} ({c.reason}{emb})")
        return "\n".join(lines)


class Linker:
    """Settings for linking mentions to entities. Pass to ingest(link=...) or TripleStore.link().

    min_score: the best candidate must score at least this to be linked (default 0.92).
    min_margin: ... and beat the second best by at least this (default 0.1).
    min_candidate: candidates scoring below this are not shown (default 0.4).
    threshold: spelling similarity needed for a lexical match (default 0.85,
        as in suggest_merges()).
    limit: candidates kept per mention (default 5).
    """

    def __init__(self, min_score: float = 0.92, min_margin: float = 0.1, min_candidate: float = 0.4,
                 threshold: float = 0.85, limit: int = 5) -> None:
        for label, value in (("min_score", min_score), ("min_margin", min_margin),
                             ("min_candidate", min_candidate), ("threshold", threshold)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{label} must be a number from 0 to 1")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a whole number >= 1")
        self.min_score, self.min_margin = float(min_score), float(min_margin)
        self.min_candidate, self.threshold, self.limit = float(min_candidate), float(threshold), limit

    def candidates(self, store, mention: str, mention_type: Optional[str] = None,
                   vector: Optional[Sequence[float]] = None) -> List[LinkCandidate]:
        """Scored candidates for a mention, best first. Entities of another type are left out."""
        synonyms: Dict[str, List[str]] = {}
        for alias, canonical in store._aliases.values():
            synonyms.setdefault(canonical, []).append(alias)
        found: List[LinkCandidate] = []
        for entity in store.entities():
            known = store.type_of(entity)
            if mention_type is not None and known is not None and known != mention_type:
                continue
            lexical, label, reason = 0.0, None, ""
            for name in [entity] + sorted(synonyms.get(entity, ())):
                result = name_score(mention, name, self.threshold)
                if result is not None and result[0] > lexical:
                    lexical, label = result[0], name
                    reason = result[1] if name == entity else f"synonym: {result[1]}"
            emb = None
            if vector is not None and entity in store._emb:
                emb = cosine(vector, store._emb[entity])
            score = lexical if emb is None else max(lexical, (lexical + emb) / 2)
            if score < self.min_candidate:
                continue
            if not reason:
                reason = "similar embedding only"
            found.append(LinkCandidate(entity, round(score, 4), label, round(lexical, 4),
                                       None if emb is None else round(emb, 4), reason))
        found.sort(key=lambda c: (-c.score, c.entity))
        return found[: self.limit]

    def decide(self, candidates: Sequence[LinkCandidate]) -> Optional[str]:
        """The entity to link to, or None if no candidate is clearly best."""
        if not candidates or candidates[0].score < self.min_score:
            return None
        if len(candidates) > 1 and candidates[0].score - candidates[1].score < self.min_margin:
            return None
        return candidates[0].entity
