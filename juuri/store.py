"""Compact triple store: interned strings, columnar triples, S/P/O indexes."""

import hashlib
from array import array
from collections import deque
from dataclasses import dataclass
from dataclasses import replace as _with
from datetime import date, datetime, timezone
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .community import Community, Summary, louvain, parse_summary, split_components
from .community import build_prompt as community_prompt
from .conflicts import ConflictReport, find_conflicts
from .evaluate import Evaluation, evaluate_retrieval, tune_retrieval
from .explain import Explanation
from .explain import explain as explain_triple
from .export import to_networkx as export_networkx
from .export import to_turtle as export_turtle
from .paths import Chain
from .persist import dump, read, restore, write
from .provenance import Provenance
from .infer import MODES as INFERENCE_MODES
from .infer import Derivation, InferenceStats, Reasoner
from .learn import CANDIDATE_KINDS, Suggestion
from .link import LinkCandidate, Linker, LinkReview
from .membership import Membership
from .learn import suggest as suggest_ontology
from .quarantine import INGEST_KINDS, KINDS, REPAIRS, Quarantined, parse_policy
from .query import QueryResult, parse_query, run_query
from .query import build_prompt as build_query_prompt
from .resolve import MergeCandidate, name_score
from .retrieve import Fact, Hit, Hits, cosine, estimate_tokens, top_seeds
from .retrieve import _refs, _validity_note
from .sparql import run_sparql
from .schema import (KEEP, DisjointClassError, Module, Schema, SchemaError, SchemaViolation,
                     TypeConflictError)
from .temporal import DateLike, covers, parse_as_of, parse_date
from .validate import ValidationReport
from .validate import validate as validate_cardinality
from .verify import Verification
from .verify import verify as verify_answer

Triple = Tuple[str, str, str]


class Interner:
    """Maps strings to dense integer IDs and back."""

    def __init__(self) -> None:
        self._to_id: Dict[str, int] = {}
        self._to_str: list = []

    def intern(self, value: str) -> int:
        idx = self._to_id.get(value)
        if idx is None:
            idx = len(self._to_str)
            self._to_id[value] = idx
            self._to_str.append(value)
        return idx

    def lookup(self, value: str) -> Optional[int]:
        """Return the ID for value, or None if it was never interned."""
        return self._to_id.get(value)

    def string(self, idx: int) -> str:
        return self._to_str[idx]

    def __len__(self) -> int:
        return len(self._to_str)


def _check_walk(direction: str, max_hops: int) -> None:
    if direction not in ("out", "in", "both"):
        raise ValueError("direction must be 'out', 'in' or 'both'")
    if max_hops < 1:
        raise ValueError("max_hops must be >= 1")


@dataclass(frozen=True)
class ModuleUnload:
    """What TripleStore.unload_module() changed.

    removed: facts deleted because they needed the module (only with drop_facts=True).
    retyped: {entity: (old class, new class)} for entities still in the graph.
    """

    module: str
    removed: Tuple[Triple, ...]
    retyped: Dict[str, Tuple[str, Optional[str]]]


class TripleStore:
    """Stores (subject, predicate, object) triples.

    Triples are three parallel integer columns. Each of the subject,
    predicate and object columns has an index from term ID to the IDs of
    the triples that use it, so lookups are fast in any direction.
    """

    def __init__(self, schema: Optional[Schema] = None, inference: str = "off") -> None:
        if inference not in INFERENCE_MODES:
            raise ValueError(f"inference must be one of {list(INFERENCE_MODES)}")
        self.schema = schema
        self._types: Dict[str, str] = {}
        self._terms = Interner()
        self._s = array("I")
        self._p = array("I")
        self._o = array("I")
        self._seen: set = set()
        self._by_s: Dict[int, array] = {}
        self._by_p: Dict[int, array] = {}
        self._by_o: Dict[int, array] = {}
        self._prov: Dict[int, List[Provenance]] = {}
        self._chunks: Dict[str, str] = {}
        self._chunk_source: Dict[str, str] = {}
        self._emb: Dict[str, List[float]] = {}
        self._summaries: Dict[str, str] = {}
        self._summary_emb: Dict[str, List[float]] = {}
        # normalised alias -> (alias as given, canonical name)
        self._aliases: Dict[str, Tuple[str, str]] = {}
        self._quarantine: Dict[int, Quarantined] = {}
        self._quarantine_next = 1
        # normalised mention -> mentions ingest could not link with confidence
        self._link_reviews: Dict[str, LinkReview] = {}
        self._memberships: Dict[str, List[Membership]] = {}
        self._inference = inference
        self._derivations: Dict[int, List[Derivation]] = {}
        self._inference_stale = False
        self._inference_skipped = 0

    def __len__(self) -> int:
        return len(self._s)

    def add(
        self,
        subject: str,
        predicate: str,
        obj: str,
        subject_type: Optional[str] = None,
        object_type: Optional[str] = None,
        source: Optional[str] = None,
        chunk_id: Optional[str] = None,
        confidence: Optional[float] = None,
        timestamp: Optional[str] = None,
        valid_from: DateLike = None,
        valid_to: DateLike = None,
        repair: Optional[str] = None,
    ) -> int:
        """Add a triple and return its ID. Duplicates return the existing ID.

        With a schema, the relation and entity types are checked first.
        An entity's type is remembered after its first use.
        Every call records a Provenance entry for the triple (timestamp
        defaults to now, UTC). Repeating a fact from a new source adds
        another entry. An identical entry is not stored twice.

        valid_from / valid_to say when this evidence says the fact held.
        Accepts "YYYY", "YYYY-MM", "YYYY-MM-DD", an int year, or a date.
        A partial valid_from means the start of the period and a partial
        valid_to means its end. Both ends are inclusive and None is open.
        Different periods for the same triple are kept as separate records.
        Each record stores the schema's version (Provenance.schema_version).
        Adding the same evidence under a new version replaces the old record.
        repair: how the fact got past a violation (see Provenance.repair).
        ingest() and the quarantine methods set it. Leave it None otherwise.
        """
        if repair is not None and repair not in REPAIRS:
            raise ValueError(f"repair must be None or one of {list(REPAIRS)}")
        if confidence is not None and not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        valid_from = parse_date(valid_from)
        valid_to = parse_date(valid_to, end=True)
        if valid_from and valid_to and valid_from > valid_to:
            raise ValueError(f"valid_from {valid_from} is after valid_to {valid_to}")
        for name, value in (("subject", subject), ("predicate", predicate), ("object", obj)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        subject, obj = self.canonical(subject), self.canonical(obj)
        if self.schema is not None:
            st = self._resolve_type(subject, subject_type)
            ot = self._resolve_type(obj, object_type)
            if subject == obj and st is not None and ot is not None and st != ot:
                raise TypeConflictError(f"'{subject}' cannot be both '{st}' and '{ot}'",
                                        "the subject and object are the same entity, so they need the same type",
                                        entity=subject, known=st, given=ot)
            self.schema.check(st, predicate, ot, subject, obj)
            self._types[subject] = st
            self._types[obj] = ot
        tid = self._insert(subject, predicate, obj)
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        version = self.schema.version if self.schema is not None else None
        record = Provenance(source, chunk_id, confidence, ts, valid_from, valid_to, version, repair)
        records = self._prov.setdefault(tid, [])
        promoted = bool(records) and all(r.inferred for r in records)
        if promoted:
            records.clear()  # an inferred triple is now stated: its own evidence decides when it holds
        for i, existing in enumerate(records):
            if existing.key == record.key:
                if (existing.schema_version, existing.repair) != (version, repair):
                    records[i] = record  # the same evidence, added again under another schema version or repair
                break
        else:
            records.append(record)
        if self._inference == "auto":
            if promoted:
                self._reinfer()  # its periods may have shrunk, so recompute everything
            else:
                self._run_rules([tid])
        elif self._inference == "manual":
            self._inference_stale = True
        return tid

    def _steps(self, entity: str, predicates, direction: str, as_of: Optional[str] = None, include_undated: bool = True) -> List[Tuple[int, str]]:
        """Edges leaving `entity` as (triple id, entity reached), in insertion order."""
        out: List[Tuple[int, str]] = []
        for tid in self._touching(entity, "out" if direction == "both" else direction, as_of, include_undated):
            if not self._stated(tid):
                continue  # traversals follow stated facts: inferred edges are shortcuts of the same chains
            if predicates is None or self._terms.string(self._p[tid]) in predicates:
                end = self._o[tid] if direction in ("out", "both") else self._s[tid]
                out.append((tid, self._terms.string(end)))
        if direction == "both":
            for tid in self._touching(entity, "in", as_of, include_undated):
                if not self._stated(tid):
                    continue
                if predicates is None or self._terms.string(self._p[tid]) in predicates:
                    out.append((tid, self._terms.string(self._s[tid])))
        return out

    def _chain(self, start: str, end: str, tids: List[int], cyclic: bool = False, truncated: bool = False) -> Chain:
        return Chain(
            start=start,
            end=end,
            triples=tuple(self.get(t) for t in tids),
            provenance=tuple(tuple(self._prov.get(t, ())) for t in tids),
            cyclic=cyclic,
            truncated=truncated,
        )

    def paths(
        self,
        source: str,
        target: str,
        max_hops: int = 4,
        predicates: Optional[Sequence[str]] = None,
        direction: str = "out",
        limit: int = 10,
        as_of: DateLike = None,
        include_undated: bool = True,
    ) -> List[Chain]:
        """Find simple paths (no repeated entity) from source to target, shortest first.

        predicates: only follow these relation names (default: all).
        direction: "out" follows subject -> object, "in" the reverse, "both" either way.
        as_of: only follow facts valid on this day (see find()).
        Returns at most `limit` chains. Empty if there is no path.
        """
        _check_walk(direction, max_hops)
        day = None if as_of is None else parse_as_of(as_of)
        if limit < 1:
            raise ValueError("limit must be >= 1")
        source, target = self.canonical(source), self.canonical(target)
        if source == target:
            raise ValueError("source and target must differ")
        allowed = None if predicates is None else set(predicates)
        results: List[Chain] = []
        queue = deque([(source, [], {source})])
        while queue:
            node, tids, visited = queue.popleft()
            if len(tids) >= max_hops:
                continue
            for tid, other in self._steps(node, allowed, direction, day, include_undated):
                if other in visited:
                    continue
                if other == target:
                    results.append(self._chain(source, target, tids + [tid]))
                    if len(results) >= limit:
                        return results
                else:
                    queue.append((other, tids + [tid], visited | {other}))
        return results

    def chains(
        self,
        entity: str,
        relation: str,
        direction: str = "out",
        max_hops: int = 10,
        as_of: DateLike = None,
        include_undated: bool = True,
    ) -> List[Chain]:
        """Follow `relation` from `entity` until each branch ends.

        Returns one Chain per branch. A branch ends when no edge continues
        (the end entity), when it would revisit an entity (cyclic=True) or
        when max_hops is reached (truncated=True). A known entity with no
        matching edge gives one empty chain. An unknown entity gives [].
        With as_of, only facts valid on that day are followed.
        """
        _check_walk(direction, max_hops)
        day = None if as_of is None else parse_as_of(as_of)
        entity = self.canonical(entity)
        term = self._terms.lookup(entity)
        if term is None or (term not in self._by_s and term not in self._by_o):
            return []
        results: List[Chain] = []
        stack = [(entity, [], {entity})]
        while stack:
            node, tids, visited = stack.pop()
            nxt = self._steps(node, {relation}, direction, day, include_undated)
            if not nxt:
                results.append(self._chain(entity, node, tids))
            elif len(tids) >= max_hops:
                results.append(self._chain(entity, node, tids, truncated=True))
            else:
                fresh = []
                for tid, other in nxt:
                    if other in visited:
                        results.append(self._chain(entity, other, tids + [tid], cyclic=True))
                    else:
                        fresh.append((other, tids + [tid], visited | {other}))
                stack.extend(reversed(fresh))
        return results

    def root_cause(self, entity: str, relation: str = "CAUSED_BY", max_hops: int = 10, as_of: DateLike = None, include_undated: bool = True) -> List[Chain]:
        """Follow `relation` (subject -> object) from `entity` to the end of each branch.

        With CAUSED_BY, "A CAUSED_BY B" means B is a cause of A, so each
        chain ends at a root cause. With as_of, only facts valid on that day count.
        """
        return self.chains(entity, relation, "out", max_hops, as_of, include_undated)

    def blast_radius(self, entity: str, relation: str = "CAUSED_BY", max_hops: int = 10, as_of: DateLike = None, include_undated: bool = True) -> List[Chain]:
        """Follow `relation` backwards from `entity`: what it led to, branch by branch."""
        return self.chains(entity, relation, "in", max_hops, as_of, include_undated)

    def verify(self, answer: str, hits: Hits, llm) -> Verification:
        """Check an LLM answer against retrieved hits. Requires a schema.

        The LLM lists the answer's claims. Each claim is supported if a hit
        backs it (directly or by a symmetric, inverse or implies rule),
        unsupported if it uses a declared relation but nothing backs it,
        and unchecked if it uses an undeclared relation.
        Each supported claim carries an Explanation: the rule that matched
        it, and for an inferred hit the chain down to stated facts, on the
        hits' as_of day. Claim.provenance then holds those stated facts'
        evidence. A hit that is no longer in the store gets no explanation.
        """
        if self.schema is None:
            raise SchemaError("verify requires a schema")

        def explain_hit(triple: Triple) -> Optional[Explanation]:
            ids = list(self._candidates(*triple))
            if not ids or (hits.as_of is not None and not covers(self._prov.get(ids[0], ()), hits.as_of)):
                return None  # the store changed since retrieve()
            return self.explain(*triple, as_of=hits.as_of)

        return verify_answer(answer, hits, llm, self.schema, canon=self.canonical, explain=explain_hit)

    def explain(self, subject: str, predicate: str, obj: str, as_of: DateLike = None, max_depth: int = 50) -> Explanation:
        """Why a triple is in the graph: a tree from the triple down to stated facts.

        A stated triple is its own explanation, with its provenance. An
        inferred one names the rule that produced it and explains each parent
        the same way. With as_of, only derivations whose parents all hold on
        that day are used. Raises KeyError if the triple is not in the store,
        and ValueError if it does not hold on as_of.
        """
        day = None if as_of is None else parse_as_of(as_of)
        return explain_triple(self, (self.canonical(subject), predicate, self.canonical(obj)), day, max_depth)

    def _insert(self, subject: str, predicate: str, obj: str) -> int:
        """Add the triple's columns and index entries, or return the existing ID."""
        s = self._terms.intern(subject)
        p = self._terms.intern(predicate)
        o = self._terms.intern(obj)
        if (s, p, o) in self._seen:
            return self._find_id(s, p, o)
        tid = len(self._s)
        self._seen.add((s, p, o))
        self._s.append(s)
        self._p.append(p)
        self._o.append(o)
        for index, term in ((self._by_s, s), (self._by_p, p), (self._by_o, o)):
            index.setdefault(term, array("I")).append(tid)
        return tid

    def canonical(self, name: str) -> str:
        """Return the entity name that `name` was merged into, or `name` itself.

        Alias lookup ignores case and extra spacing.
        """
        record = self._aliases.get(" ".join(name.split()).casefold())
        return record[1] if record else name

    def aliases(self, entity: str) -> List[str]:
        """Names that were merged into `entity`."""
        entity = self.canonical(entity)
        return sorted(a for a, target in self._aliases.values() if target == entity)

    def merge(self, alias: str, canonical: str) -> int:
        """Merge entity `alias` into `canonical` (a sameAs link). Returns triples that collapsed.

        Triples about `alias` are rewritten to use `canonical`. Duplicates
        merge and keep every provenance record. Later adds, lookups and
        traversals using the alias name resolve to `canonical`. Raises
        SchemaError if the two entities have different types.
        """
        for label, value in (("alias", alias), ("canonical", canonical)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a non-empty string")
        old = self.canonical(alias)
        new = self.canonical(canonical)
        if old == new:
            return 0
        t_old, t_new = self._types.get(old), self._types.get(new)
        if t_old and t_new and t_old != t_new:
            raise SchemaError(f"cannot merge '{old}' ({t_old}) into '{new}' ({t_new})")
        for key, (orig, target) in list(self._aliases.items()):
            if target == old:
                self._aliases[key] = (orig, new)
        for name in {alias, old}:
            self._aliases[" ".join(name.split()).casefold()] = (name, new)
        if t_old and not t_new:
            self._types[new] = t_old
        self._types.pop(old, None)
        self._emb.pop(old, None)
        moved = self._memberships.pop(old, [])
        if moved:
            target = self._memberships.setdefault(new, [])
            target.extend(m for m in moved if m not in target)
        before = len(self)
        self._rebuild({old: new})
        return before - len(self)

    def _rebuild(self, mapping: Dict[str, str], drop_source: Optional[str] = None, drop_ids: Optional[set] = None,
                 reinfer: bool = True) -> None:
        """Re-insert every triple with entity names replaced per `mapping`.

        If drop_source is set, that source's provenance is removed and triples
        left with no provenance are dropped. Triples whose ID is in drop_ids
        are dropped. Inferred triples are always dropped, and recomputed
        afterwards in "auto" mode unless reinfer=False.
        """
        old = []
        for t in range(len(self._s)):
            if drop_ids and t in drop_ids:
                continue
            records = self._prov.get(t, [])
            if records and all(r.inferred for r in records):
                continue
            records = [r for r in records if not r.inferred]
            if drop_source is not None:
                remaining = [r for r in records if r.source != drop_source]
                if records and not remaining:
                    continue
                records = remaining
            old.append((self.get(t), records))
        self._terms = Interner()
        self._s, self._p, self._o = array("I"), array("I"), array("I")
        self._seen = set()
        self._by_s, self._by_p, self._by_o = {}, {}, {}
        self._prov = {}
        for (s, p, o), records in old:
            tid = self._insert(mapping.get(s, s), p, mapping.get(o, o))
            kept = self._prov.setdefault(tid, [])
            for r in records:
                if not any(k.key == r.key for k in kept):
                    kept.append(r)
        self._derivations = {}
        if reinfer:
            self._data_changed()

    def suggest_merges(self, threshold: float = 0.85, min_embedding: Optional[float] = None) -> List[MergeCandidate]:
        """Suggest entity pairs that may be the same thing. Nothing is merged.

        Only entities of the same type are compared. Pairs are suggested if
        their names match after normalising, one name's words are all in the
        other (e.g. "Dhoni" and "MS Dhoni"), or their spelling similarity is
        at least `threshold`. If `min_embedding` is set, pairs whose stored
        vectors have cosine similarity at or above it are suggested too.
        Embedding-only matches are unreliable for short names, so review them.
        Compares every pair within a type, so it is slow on very large graphs.
        Best matches come first.
        """
        by_type: Dict[Optional[str], List[str]] = {}
        for name in self.entities():
            by_type.setdefault(self._types.get(name), []).append(name)
        found: List[MergeCandidate] = []
        for names in by_type.values():
            for i, a in enumerate(names):
                for b in names[i + 1 :]:
                    result = name_score(a, b, threshold)
                    if min_embedding is not None and a in self._emb and b in self._emb:
                        sim = cosine(self._emb[a], self._emb[b])
                        if sim >= min_embedding and (result is None or sim > result[0]):
                            result = (sim, "similar embedding")
                    if result is None:
                        continue
                    keep, other = self._pick_keep(a, b)
                    found.append(MergeCandidate(keep, other, result[0], result[1]))
        found.sort(key=lambda c: (-c.score, c.keep, c.merge))
        return found

    def _pick_keep(self, a: str, b: str) -> Tuple[str, str]:
        def rank(name: str):
            return (-len(self._touching(name, "both")), -len(name), name)

        keep, other = sorted((a, b), key=rank)
        return keep, other

    def resolve_entities(self, min_score: float = 1.0, **suggest_args) -> List[MergeCandidate]:
        """Merge every suggested pair scoring at least `min_score`. Returns the merges made.

        The default of 1.0 only merges names that are identical after
        normalising case, spacing and punctuation. Lower it with care:
        "Dhoni" and "MS Dhoni" score 0.9, but short names can match several
        different entities. Use suggest_merges() to review first.
        Pairs that would merge entities of different types are skipped.
        """
        done: List[MergeCandidate] = []
        for cand in self.suggest_merges(**suggest_args):
            if cand.score < min_score:
                break
            try:
                if self.canonical(cand.merge) != self.canonical(cand.keep):
                    self.merge(cand.merge, cand.keep)
                    done.append(cand)
            except SchemaError:
                continue
        return done

    def communities(
        self,
        min_size: int = 2,
        resolution: float = 1.0,
        as_of: DateLike = None,
        include_undated: bool = True,
    ) -> List[Community]:
        """Group entities that are densely linked (Louvain, plus a connectivity split).

        Direction and relation names are ignored. Several facts between the
        same two entities add weight. Groups smaller than min_size are left
        out. resolution above 1 gives more, smaller groups. With as_of, only
        facts valid on that day are used. Largest groups come first. This is
        one flat level, not a hierarchy.
        """
        if min_size < 1:
            raise ValueError("min_size must be >= 1")
        day = None if as_of is None else parse_as_of(as_of)
        adj: Dict[str, Dict[str, float]] = {}
        kept: List[Triple] = []
        for tid in range(len(self._s)):
            if not self._stated(tid):
                continue
            if day is not None and not covers(self._prov.get(tid, ()), day, include_undated):
                continue
            s, p, o = self.get(tid)
            kept.append((s, p, o))
            adj.setdefault(s, {})
            adj.setdefault(o, {})
            if s != o:
                adj[s][o] = adj[s].get(o, 0.0) + 1.0
                adj[o][s] = adj[o].get(s, 0.0) + 1.0
        groups = split_components(louvain(adj, resolution), adj)
        groups = [g for g in groups if len(g) >= min_size]
        groups.sort(key=lambda g: (-len(g), min(g)))
        out: List[Community] = []
        for i, group in enumerate(groups):
            facts = tuple(sorted(t for t in kept if t[0] in group and t[2] in group))
            out.append(Community(f"c{i}", frozenset(group), facts))
        return out

    def summarize_communities(
        self,
        llm,
        communities: Optional[Sequence[Community]] = None,
        max_facts: int = 60,
        **community_args,
    ) -> List[Summary]:
        """Ask the LLM for a short cited summary of each community.

        Summaries are cached by the exact facts (and their sources and dates)
        they cover, so an unchanged community is not sent to the LLM again.
        Each prompt holds at most `max_facts` facts, so a bigger community is
        summarised from its first facts only. See Summary.facts_used.
        Invalid LLM output raises ExtractionError.
        """
        if max_facts < 1:
            raise ValueError("max_facts must be >= 1")
        if communities is None:
            communities = self.communities(**community_args)
        out: List[Summary] = []
        for comm in communities:
            lines = []
            for s, p, o in comm.triples[:max_facts]:
                prov = tuple(self._prov.get(next(self._candidates(s, p, o)), ()))
                lines.append(f"- {s} {p} {o}{_validity_note(prov)} [{', '.join(_refs(Hit((s, p, o), 0, 0.0, prov)))}]")
            signature = hashlib.sha1("\n".join(lines).encode("utf-8")).hexdigest()
            text = self._summaries.get(signature)
            if text is None:
                text = parse_summary(llm.complete(community_prompt(lines)))
                self._summaries[signature] = text
            out.append(Summary(comm, text, len(lines), len(comm.triples), signature))
        return out

    def global_context(
        self,
        query: str,
        embedder,
        llm,
        k: int = 3,
        tokens: int = 2000,
        count_tokens=None,
        **community_args,
    ) -> str:
        """Context for broad questions: the k community summaries closest to the query.

        Summarises communities (cached), embeds the summaries, and packs the
        best matches within the token budget. Returns "" if there are no
        communities. community_args go to communities() (min_size, resolution, as_of).
        """
        if k < 1 or tokens < 1:
            raise ValueError("k and tokens must be >= 1")
        summaries = self.summarize_communities(llm, **community_args)
        if not summaries:
            return ""
        todo = [s for s in summaries if s.signature not in self._summary_emb]
        if todo:
            for s, vec in zip(todo, embedder.embed([s.text for s in todo])):
                self._summary_emb[s.signature] = list(vec)
        qvec = embedder.embed([query])[0]
        ranked = sorted(summaries, key=lambda s: (-cosine(qvec, self._summary_emb[s.signature]), s.community.id))
        count = count_tokens or estimate_tokens
        header = "COMMUNITY SUMMARIES:"
        used = count(header)
        lines: List[str] = []
        for s in ranked[:k]:
            note = "" if s.facts_used == s.facts_total else f" (covers {s.facts_used} of {s.facts_total} facts)"
            entry = f"[{s.community.id}] {s.text}{note}"
            if used + count(entry) > tokens:
                continue
            used += count(entry)
            lines.append(entry)
        return "\n".join([header, *lines]) if lines else ""

    def save(self, path, include_embeddings: bool = True) -> None:
        """Save the whole store to one file, so it can be loaded later with TripleStore.load().

        Saves the schema, facts, provenance and dates, entity types, merged
        aliases, chunk text, community summaries and, unless
        include_embeddings is False, the entity vectors. A name ending in
        ".gz" is gzipped. The write is atomic: if saving fails, an existing
        file is left as it was. A new file is readable by its owner only.
        Vectors are the bulk of a large file. Without them, call embed()
        again after loading.
        """
        write(path, dump(self, include_embeddings))

    @classmethod
    def load(cls, path) -> "TripleStore":
        """Load a store saved with save(). The schema comes from the file.

        Raises FileNotFoundError if the file is missing, and
        PersistenceError if it is damaged, not a juuri file, or written by a
        newer juuri. Nothing is guessed or repaired.
        """
        return restore(cls, read(path))

    def to_turtle(
        self,
        path: Optional[str] = None,
        base: str = "http://example.org/juuri/",
        include_provenance: bool = True,
        as_of: DateLike = None,
        include_undated: bool = True,
        include_inferred: bool = False,
    ) -> str:
        """Export the graph as Turtle (OWL 2 vocabulary). Returns the text, and writes it to `path` if given.

        Contains the schema as an ontology (classes, subclasses, relations
        with domain and range, transitive / symmetric / inverse / implies
        rules, functional constraints), the entities with their types and
        labels, merged aliases as owl:sameAs, and the facts. With
        include_provenance, each evidence record becomes an rdf:Statement
        with its source, chunk, confidence, valid_from / valid_to and
        recording time. as_of exports only facts valid on that day.
        `base` is the namespace for all IRIs: an http(s) URL ending in "/".
        The output is deterministic, so it diffs cleanly between runs.
        Inferred triples are left out unless include_inferred=True (they
        then have no rdf:Statement, since they have no evidence).
        """
        return export_turtle(self, path, base, include_provenance, as_of, include_undated, include_inferred)

    def to_networkx(self, as_of: DateLike = None, include_undated: bool = True, include_inferred: bool = False):
        """Export the graph as a networkx.MultiDiGraph (one-way: nothing is read back).

        Needs networkx (pip install networkx). Each entity is a node with
        `type` (None without a schema) and `aliases`. Each fact is an edge
        from subject to object, with the predicate as the edge key and these
        attributes: predicate, sources, chunks, confidence (the highest
        recorded, or None), periods (distinct (valid_from, valid_to) pairs)
        and provenance (the full Provenance records).
        as_of keeps only facts valid on that day, as in find().
        The graph is a copy. Changing it does not change the store.
        Inferred triples are left out unless include_inferred=True, and
        then have an `inferred` attribute set to True.
        """
        return export_networkx(self, as_of, include_undated, include_inferred)

    def conflicts(
        self,
        as_of: DateLike = None,
        include_undated: bool = True,
        relations: Optional[Sequence[str]] = None,
        cross_source_only: bool = False,
        limit: int = 1000,
    ) -> ConflictReport:
        """Find facts that contradict each other under the schema's `constraints`.

        Two facts conflict if a constraint forbids them together and their
        validity periods overlap. If either fact has no dated evidence the
        overlap cannot be ruled out, so it is reported with undated=True.
        as_of: only facts valid on that day. include_undated=False ignores
        undated facts. relations: only conflicts involving these relations.
        cross_source_only: only conflicts where the two sides share no source.
        Proven conflicts come first. Requires a schema.
        """
        return find_conflicts(self, as_of, include_undated, relations, cross_source_only, limit)

    def validate(
        self,
        as_of: DateLike = None,
        include_undated: bool = True,
        relations: Optional[Sequence[str]] = None,
        limit: int = 1000,
        inferred: bool = True,
    ) -> ValidationReport:
        """Find entities that break the schema's "min:N" / "max:N" constraints.

        min: an entity of the relation's domain class (or a subclass) has
        fewer than N distinct objects. max: more than N objects hold on the
        same day. A fact with no dated evidence counts as holding every day,
        and a violation that relies on one is reported with undated=True.
        as_of: only facts valid on that day. include_undated=False ignores
        undated facts. relations: only these relations. inferred=False
        ignores inferred triples. Requires a schema.
        """
        return validate_cardinality(self, as_of, include_undated, relations, limit, inferred)

    def evaluate(self, embedder, cases, tokens: int = 2000, count_tokens=None, **retrieve_args) -> Evaluation:
        """Score retrieval against gold cases. See juuri.evaluate for the case format.

        retrieve_args (seeds, hops, expand, direction, min_score) are passed to retrieve().
        Call embed() first.
        """
        return evaluate_retrieval(self, embedder, cases, tokens, count_tokens, **retrieve_args)

    def tune(self, embedder, cases, grid, tokens: int = 2000, count_tokens=None) -> List[Evaluation]:
        """Try every combination of retrieval settings in `grid`. Returns evaluations, best first."""
        return tune_retrieval(self, embedder, cases, grid, tokens, count_tokens)

    def sparql(self, text: str, base: str = "http://example.org/juuri/", as_of: DateLike = None) -> QueryResult:
        """Run a SELECT query in a small SPARQL subset, using the Turtle export's IRIs under `base`.

        Rows bind variables to entity names, with the facts and provenance
        behind each row, as in query(). See juuri.sparql for what is
        supported. Anything else raises SparqlError.
        """
        return run_sparql(self, text, base, as_of)

    def query(self, spec) -> QueryResult:
        """Run a structured query (a dict or JSON string). See juuri.query for the format.

        Entity names are linked to graph entities. An unknown or ambiguous
        name raises QueryError, as does a malformed query or an undeclared relation.
        """
        return run_query(self, spec)

    def ask(self, question: str, llm, today: Optional[str] = None) -> QueryResult:
        """Turn a question into a structured query with the LLM and run it. Requires a schema.

        `today` ("YYYY-MM-DD") lets the LLM resolve relative dates and
        defaults to the current date. The query that ran is in result.query.
        Raises QueryError if the LLM output is not a valid query.
        """
        if self.schema is None:
            raise SchemaError("ask requires a schema")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        day = parse_as_of(today) if today else date.today().isoformat()
        raw = llm.complete(build_query_prompt(question.strip(), self.schema, day))
        return run_query(self, parse_query(raw))

    def entities(self) -> List[str]:
        """All entity names (every term used as a subject or object)."""
        ids = set(self._by_s) | set(self._by_o)
        return sorted(self._terms.string(i) for i in ids)

    def embed(self, embedder, batch_size: int = 64) -> int:
        """Embed every entity that has no vector yet. Returns the number embedded."""
        todo = [e for e in self.entities() if e not in self._emb]
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            for name, vec in zip(batch, embedder.embed(batch)):
                self._emb[name] = list(vec)
        return len(todo)

    def retrieve(
        self,
        query: str,
        embedder,
        seeds: int = 3,
        hops: int = 1,
        expand: Optional[Sequence[str]] = None,
        direction: str = "both",
        min_score: float = 0.0,
        as_of: DateLike = None,
        include_undated: bool = True,
        classes: Optional[Sequence[str]] = None,
        subclasses: bool = True,
        weights: Optional[Mapping[str, float]] = None,
        class_weights: Optional[Mapping[str, float]] = None,
    ) -> Hits:
        """Find seed entities by vector similarity, then expand `hops` steps.

        expand: only follow these relation names (default: all). With a
            schema, a relation that implies a listed one is followed too
            ("implies:LED" on CAPTAINED means expand=["LED"] follows CAPTAINED).
        direction: "out" follows subject -> object, "in" the reverse, "both" either way.
        as_of: only use facts valid on this day (see find()).
        classes: only seed from entities of these classes. Their subclasses
            count too unless subclasses=False, which also stops the expand
            widening above. Needs a schema.
        weights / class_weights: priorities for to_context(). A hit's priority
            is its predicate's weight times the highest class weight of its
            subject or object (a class without a weight uses its nearest
            ancestor's, else 1). Hits are ordered by priority, then hop, then
            seed score, so higher-priority facts get the token budget first.
            A weight of 0 drops the hit. No weights keeps the plain order.
        Seeds scoring below min_score are ignored. Call embed() first.
        Without weights, triples are ordered by hop, then by seed score.
        """
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in' or 'both'")
        day = None if as_of is None else parse_as_of(as_of)
        if hops < 0 or seeds < 1:
            raise ValueError("hops must be >= 0 and seeds >= 1")
        if not self._emb:
            raise ValueError("no embeddings: call embed() first")
        for label, table in (("weights", weights), ("class_weights", class_weights)):
            for key, value in (table or {}).items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    raise ValueError(f"{label}[{key!r}] must be a number >= 0")
        if self.schema is None and (classes is not None or class_weights):
            raise SchemaError("classes and class_weights need a schema")
        if self.schema is not None:
            for name in list(classes or ()) + list(class_weights or {}):
                if name not in self.schema.classes:
                    raise SchemaError(f"undeclared class '{name}'")
            for name in list(weights or {}) + list(expand or ()):
                if name not in self.schema.relations:
                    raise SchemaError(f"undeclared relation '{name}'")
        pool = self._emb
        if classes is not None:
            wanted = set(classes)
            if subclasses:
                wanted = set().union(*(self.schema.descendants(c) for c in classes))
            pool = {e: v for e, v in self._emb.items() if self._member_of(e, wanted, day)}
        qvec = embedder.embed([query])[0]
        seed_list = [s for s in top_seeds(qvec, pool, seeds) if s[1] >= min_score] if pool else []
        allowed = None if expand is None else set(expand)
        if allowed is not None and self.schema is not None and subclasses:
            allowed = set().union(*(self.schema.sub_relations(r) for r in allowed)) if allowed else allowed

        best: Dict[int, Tuple[int, float]] = {}  # triple id -> (hop, seed score)
        for seed, score in seed_list:
            frontier = {seed}
            visited = {seed}
            for hop in range(hops + 1):
                nxt = set()
                for ent in frontier:
                    for tid in self._touching(ent, direction, day, include_undated):
                        if allowed is not None and self._terms.string(self._p[tid]) not in allowed:
                            continue
                        prev = best.get(tid)
                        if prev is None or (hop, -score) < (prev[0], -prev[1]):
                            best[tid] = (hop, score)
                        for term in (self._s[tid], self._o[tid]):
                            name = self._terms.string(term)
                            if name not in visited:
                                visited.add(name)
                                nxt.add(name)
                frontier = nxt
                if not frontier:
                    break
        ordered = sorted(best.items(), key=lambda kv: (kv[1][0], -kv[1][1], kv[0]))
        hits = [
            Hit(self.get(tid), hop, score, tuple(self._prov.get(tid, [])), self._priority(tid, weights, class_weights))
            for tid, (hop, score) in ordered
        ]
        if weights or class_weights:
            hits = [h for h in hits if h.priority > 0]
            hits.sort(key=lambda h: -h.priority)  # stable: equal priorities keep hop / score order
        chunks = {
            p.chunk_id: self._chunks[p.chunk_id]
            for h in hits
            for p in h.provenance
            if p.chunk_id in self._chunks
        }
        return Hits(query=query, seeds=seed_list, hits=hits, chunks=chunks, as_of=day)

    def _priority(self, tid: int, weights: Optional[Mapping[str, float]], class_weights: Optional[Mapping[str, float]]) -> float:
        """A hit's priority: predicate weight times the best class weight of its two ends."""
        if not weights and not class_weights:
            return 1.0
        s, p, o = self.get(tid)
        weight = float((weights or {}).get(p, 1.0))
        if class_weights:
            best = None
            for entity in (s, o):
                cls = self._types.get(entity)
                while cls is not None and cls not in class_weights:
                    cls = self.schema.subclasses.get(cls)
                if cls is not None:
                    best = class_weights[cls] if best is None else max(best, class_weights[cls])
            weight *= 1.0 if best is None else float(best)
        return weight

    def instances(self, cls: str, subclasses: bool = True, as_of: DateLike = None) -> List[str]:
        """Entities of class `cls`, and of its subclasses unless subclasses=False. Sorted by name.

        An entity counts if its type fits, or a membership (add_membership)
        fits on `as_of`. Without as_of, a membership at any time counts.
        """
        schema = self._schema_for("instances")
        wanted = schema.descendants(cls) if subclasses else ({cls} if cls in schema.classes else None)
        if wanted is None:
            raise SchemaError(f"undeclared class '{cls}'")
        day = None if as_of is None else parse_as_of(as_of)
        present = set(self.entities())
        return sorted(e for e in self._types if e in present and self._member_of(e, wanted, day))

    # -- temporal class membership -------------------------------------------

    def _member_of(self, entity: str, wanted: set, day: Optional[str]) -> bool:
        if self._types.get(entity) in wanted:
            return True
        return any(m.cls in wanted and m.holds(day) for m in self._memberships.get(entity, ()))

    def add_membership(self, entity: str, cls: str, valid_from: DateLike = None, valid_to: DateLike = None,
                       source: Optional[str] = None) -> Membership:
        """Record that `entity` belonged to `cls` for a period, e.g. a Player who was a Captain.

        cls must be a subclass of the entity's type, which does not change:
        the schema still checks facts against the type. Dates work as in
        add(). An identical membership is not stored twice.
        """
        schema = self._schema_for("add_membership")
        name = self.canonical(entity)
        base = self._types.get(name)
        if base is None:
            raise ValueError(f"'{entity}' is in no fact")
        if cls not in schema.classes:
            raise SchemaError(f"undeclared class '{cls}'")
        if cls == base or not schema.is_a(cls, base):
            raise SchemaError(f"'{cls}' must be a subclass of '{name}''s type '{base}'")
        start, end = parse_date(valid_from), parse_date(valid_to, end=True)
        if start and end and start > end:
            raise ValueError(f"valid_from {start} is after valid_to {end}")
        if source is not None and (not isinstance(source, str) or not source):
            raise ValueError("source must be a non-empty string or None")
        item = Membership(cls, start, end, source)
        items = self._memberships.setdefault(name, [])
        if item not in items:
            items.append(item)
        return item

    def memberships(self, entity: str) -> List[Membership]:
        """The entity's memberships, oldest first."""
        items = self._memberships.get(self.canonical(entity), [])
        return sorted(items, key=lambda m: (m.valid_from or "", m.valid_to or "9999-12-31", m.cls))

    def remove_membership(self, entity: str, membership: Membership) -> None:
        """Delete one membership. Raises KeyError if the entity does not have it."""
        items = self._memberships.get(self.canonical(entity), [])
        if membership not in items:
            raise KeyError(f"'{entity}' has no membership {membership}")
        items.remove(membership)

    def classes_of(self, entity: str, as_of: DateLike = None) -> List[str]:
        """Every class the entity belongs to: its type, its memberships on `as_of`, and their ancestors.

        Without as_of, memberships at any time count.
        """
        schema = self._schema_for("classes_of")
        name = self.canonical(entity)
        day = None if as_of is None else parse_as_of(as_of)
        start = [self._types[name]] if name in self._types else []
        start += [m.cls for m in self._memberships.get(name, ()) if m.holds(day)]
        found = set()
        for cls in start:
            while cls is not None and cls not in found:
                found.add(cls)
                cls = schema.subclasses.get(cls)
        return sorted(found)

    def is_member(self, entity: str, cls: str, as_of: DateLike = None) -> bool:
        """True if the entity belongs to `cls` (or a subclass of it) on `as_of`, by type or membership."""
        schema = self._schema_for("is_member")
        day = None if as_of is None else parse_as_of(as_of)
        return self._member_of(self.canonical(entity), schema.descendants(cls), day)

    def _prune_memberships(self) -> None:
        """Drop memberships of entities that no longer have a type."""
        for name in [n for n in self._memberships if n not in self._types or not self._memberships[n]]:
            del self._memberships[name]

    def end_fact(self, subject: str, predicate: str, obj: str, valid_to: DateLike, source: Optional[str] = None) -> int:
        """Set the end of a fact's open periods, e.g. a conflict's suggested_end. Returns the records changed.

        Every record of the triple with no valid_to (and a valid_from on or
        before the new end) gets valid_to and repair="ended". source: only
        that source's records. Raises ValueError if no record is open.
        """
        end = parse_date(valid_to, end=True)
        if end is None:
            raise ValueError("valid_to is required")
        ids = list(self._candidates(subject, predicate, obj))
        if not ids or not self._stated(ids[0]):
            raise KeyError(f"{(subject, predicate, obj)} is not a stated fact")
        records = self._prov[ids[0]]
        changed = 0
        for i, r in enumerate(records):
            if r.inferred or r.valid_to is not None or (source is not None and r.source != source):
                continue
            if r.valid_from is not None and r.valid_from > end:
                continue
            records[i] = _with(r, valid_to=end, repair="ended")
            changed += 1
        if not changed:
            raise ValueError(f"{(subject, predicate, obj)} has no open period that starts on or before {end}")
        self._data_changed()
        return changed

    def _touching(self, entity: str, direction: str, as_of: Optional[str] = None, include_undated: bool = True) -> List[int]:
        term = self._terms.lookup(entity)
        if term is None:
            return []
        out: List[int] = []
        if direction in ("out", "both"):
            out.extend(self._by_s.get(term, ()))
        if direction in ("in", "both"):
            out.extend(self._by_o.get(term, ()))
        if as_of is not None:
            out = [t for t in out if covers(self._prov.get(t, ()), as_of, include_undated)]
        return out

    def history(self, subject: Optional[str] = None, predicate: Optional[str] = None, obj: Optional[str] = None,
                inferred: bool = True) -> List[Fact]:
        """Every matching triple with its validity periods, oldest first.

        Each Fact lists the distinct (valid_from, valid_to) periods from its
        provenance, with None for open ends. Undated evidence adds no period.
        Facts with no dated period sort last. inferred=False leaves out
        inferred triples.
        """
        facts: List[Fact] = []
        for tid in self._candidates(subject, predicate, obj):
            if not inferred and not self._stated(tid):
                continue
            periods = sorted(
                {(r.valid_from, r.valid_to) for r in self._prov.get(tid, ()) if r.valid_from or r.valid_to},
                key=lambda p: (p[0] or "", p[1] or "9999-12-31"),
            )
            facts.append(Fact(self.get(tid), tuple(periods), tuple(self._prov.get(tid, ()))))
        facts.sort(key=lambda f: (not f.periods, f.periods[0][0] or "" if f.periods else "", f.triple))
        return facts

    def provenance(self, subject: str, predicate: str, obj: str) -> List[Provenance]:
        """Return all provenance records for a triple. Empty if the triple is unknown."""
        ids = list(self._candidates(subject, predicate, obj))
        return list(self._prov.get(ids[0], [])) if ids else []

    def chunk_text(self, chunk_id: str) -> Optional[str]:
        """Return the text of an ingested chunk, or None if unknown."""
        return self._chunks.get(chunk_id)

    def ingest(
        self,
        docs,
        llm,
        max_chars: int = 2000,
        min_confidence: float = 0.0,
        source: Optional[str] = None,
        replace: bool = True,
        embedder=None,
        relations_per_chunk: Optional[int] = None,
        constrained: bool = True,
        on_violation=None,
        learn: bool = False,
        link=False,
    ) -> int:
        """Extract triples from text with an LLM and store them. Returns how many distinct triples were stored.

        relations_per_chunk: offer each chunk only the N relations most
        similar to it (by `embedder`), plus the classes they need, to save
        prompt tokens. Default None offers the whole schema. Slicing can miss
        a fact whose relation was not offered.
        constrained: if the LLM has complete_json(), limit its output to the
        schema's relation and class names with a JSON Schema. Every triple is
        still checked against the schema.

        docs is a string, a list of strings, or a dict {source_name: text}.
        For a string or list, `source` names the document (None if not given).
        Each fact records its source, chunk ID ("<source>#<n>"), confidence
        and timestamp. Requires a schema. Triples below min_confidence and
        malformed ones are skipped.

        on_violation: what to do with a triple that breaks the schema, per
        kind (see jr.quarantine.KINDS). The default quarantines every kind,
        so nothing is lost: see quarantined(). "reject" drops it, as juuri
        did before. "swap" (domain, range) stores it the other way round if
        that fits, and "keep_type" (type_conflict, disjoint) uses the
        entity's known type if that fits. A repair that does not fit
        quarantines the triple. A string sets every kind at once.

        learn=True lets the LLM propose new relation and class names when a
        stated fact fits none of the listed ones. Those triples are
        quarantined as undeclared_relation / undeclared_class, and
        suggest_ontology() turns them into suggestions. It needs those two
        kinds to be quarantined, not rejected.

        link: True or a Linker links each new mention to an existing entity
        when one candidate is clearly best (names, synonyms and, with
        `embedder`, stored entity vectors). The mention becomes a synonym of
        that entity. Ambiguous mentions are stored as their own entities and
        listed by link_reviews(), never merged silently. Default False.

        With replace=True (default), re-ingesting a named source first removes
        that source's earlier facts, so edited documents do not leave stale
        facts behind. Facts from other sources, and facts shared with them,
        stay. All documents are extracted before anything is replaced, so a
        failed LLM call changes nothing.
        """
        from .extract import RelationSlicer, extract_triples

        if self.schema is None:
            raise SchemaError("ingest requires a schema")
        policy = parse_policy(on_violation)
        if learn and any(policy[k] != "quarantine" for k in ("undeclared_relation", "undeclared_class")):
            raise ValueError("learn=True needs undeclared_relation and undeclared_class to be quarantined")
        linker = Linker() if link is True else link if isinstance(link, Linker) else None
        if link is not False and link is not None and linker is None:
            raise ValueError("link must be True, False or a Linker")
        slicer = None
        if relations_per_chunk is not None:
            slicer = RelationSlicer(self.schema, embedder, relations_per_chunk)
        elif embedder is not None and linker is None:
            raise ValueError("embedder is only used with relations_per_chunk or link")
        if isinstance(docs, str):
            docs = [(source, docs)]
        elif isinstance(docs, dict):
            docs = list(docs.items())
        else:
            docs = [(source, d) for d in docs]
        extracted = [
            (name, [t for t in extract_triples(doc, self.schema, llm, max_chars, slicer, constrained, check=False, learn=learn)
                    if t["confidence"] >= min_confidence])
            for name, doc in docs
        ]
        vectors: Dict[str, List[float]] = {}
        if linker is not None and embedder is not None:
            # embed every new mention before anything is replaced, so a failed call changes nothing
            mentions = sorted({t[k] for _, ts in extracted for t in ts for k in ("subject", "object")
                               if not self._is_entity(self.canonical(t[k]))})
            if mentions:
                got = embedder.embed(mentions)
                if not isinstance(got, list) or len(got) != len(mentions):
                    raise ValueError(f"embedder returned {len(got) if isinstance(got, list) else 'no'} vectors for {len(mentions)} mentions")
                vectors = dict(zip(mentions, got))
        stored = set()
        for name, triples in extracted:
            if replace and name:
                self.remove_source(name)
            for t in triples:
                chunk_id = f"{name}#{t['chunk_index']}" if name else f"#{t['chunk_index']}"
                if linker is not None:
                    for key in ("subject", "object"):
                        t[key] = self._link_mention(t[key], t[f"{key}_type"], vectors.get(t[key]), linker, name, chunk_id)
                outcome, tid = self._ingest_one(t, name, chunk_id, policy)
                if outcome == "rejected":
                    continue
                if tid is not None:
                    stored.add(tid)
                self._chunks.setdefault(chunk_id, t["chunk"])
                if name:
                    self._chunk_source[chunk_id] = name
        return len(stored)

    # -- linking -----------------------------------------------------------

    def _is_entity(self, name: str) -> bool:
        idx = self._terms.lookup(name)
        return idx is not None and (idx in self._by_s or idx in self._by_o)

    def add_synonym(self, entity: str, *labels: str) -> None:
        """Record other names for an entity (like skos:altLabel). They then work everywhere the name does.

        A synonym is a merged alias that never had facts of its own. Raises
        ValueError if the entity is unknown, a label is already another
        entity (use merge() for that), or a label is a synonym of another entity.
        """
        target = self.canonical(entity)
        if not self._is_entity(target):
            raise ValueError(f"'{entity}' is in no fact")
        for label in labels:
            if not isinstance(label, str) or not label.strip():
                raise ValueError("synonyms must be non-empty strings")
            current = self.canonical(label)
            if current == target:
                continue
            if self._is_entity(current) and current == label:
                raise ValueError(f"'{label}' is an entity with its own facts: use merge('{label}', '{target}')")
            if current != label:
                raise ValueError(f"'{label}' is already a synonym of '{current}'")
            self._aliases[" ".join(label.split()).casefold()] = (label, target)

    def synonyms(self, entity: str) -> List[str]:
        """Other names of an entity: its merged aliases and synonyms. Same as aliases()."""
        return self.aliases(entity)

    def link(self, mention: str, entity_type: Optional[str] = None, embedder=None,
             linker: Optional[Linker] = None) -> List[LinkCandidate]:
        """Score the entities `mention` may refer to, best first. Nothing is changed.

        An exact name or synonym scores 1.0 and is the only candidate.
        entity_type: leave out entities typed differently. embedder: also
        compare with stored entity vectors (call embed() first).
        """
        if not isinstance(mention, str) or not mention.strip():
            raise ValueError("mention must be a non-empty string")
        canon = self.canonical(mention)
        if self._is_entity(canon):
            how = "exact name" if canon == mention else "synonym"
            return [LinkCandidate(canon, 1.0, mention, 1.0, None, how)]
        vector = None
        if embedder is not None:
            got = embedder.embed([mention])
            if not isinstance(got, list) or len(got) != 1:
                raise ValueError("embedder must return one vector for one text")
            vector = got[0]
        return (linker or Linker()).candidates(self, mention, entity_type, vector)

    def _link_mention(self, mention: str, mention_type: Optional[str], vector, linker: Linker,
                      source: Optional[str], chunk_id: str) -> str:
        canon = self.canonical(mention)
        if canon != mention or self._is_entity(canon):
            return canon
        candidates = linker.candidates(self, mention, mention_type, vector)
        chosen = linker.decide(candidates)
        if chosen is not None:
            self._aliases[" ".join(mention.split()).casefold()] = (mention, chosen)
            return chosen
        if candidates:
            key = " ".join(mention.split()).casefold()
            old = self._link_reviews.get(key)
            chunks = set(old.chunks if old else ()) | {chunk_id}
            sources = set(old.sources if old else ()) | ({source} if source else set())
            self._link_reviews[key] = LinkReview(mention, mention_type, tuple(candidates),
                                                 tuple(sorted(chunks)), tuple(sorted(sources)))
        return mention

    def link_reviews(self) -> List[LinkReview]:
        """Mentions ingest could not link with confidence, with their scored candidates.

        A mention already merged or linked since is not listed.
        """
        return [r for _, r in sorted(self._link_reviews.items()) if self.canonical(r.mention) == r.mention]

    def review_link(self, mention: str, entity: Optional[str] = None) -> int:
        """Settle a link review. entity: merge the mention into it. None: keep the mention separate.

        Returns the number of triples that collapsed in the merge (0 when kept).
        Raises KeyError if the mention has no review.
        """
        key = " ".join(mention.split()).casefold()
        if key not in self._link_reviews:
            raise KeyError(f"no link review for '{mention}'")
        collapsed = 0
        if entity is not None:
            if not self._is_entity(self.canonical(entity)):
                raise ValueError(f"'{entity}' is in no fact")
            collapsed = self.merge(self._link_reviews[key].mention, entity)
        del self._link_reviews[key]
        return collapsed

    def sources(self) -> List[str]:
        """Names of all sources that have facts in the store."""
        return sorted({r.source for records in self._prov.values() for r in records if r.source})

    def stale_sources(self) -> List[str]:
        """Sources with evidence added under a schema version other than the current one.

        Re-ingest these to extract them with the current ontology. Facts with
        no source are not listed. A store without a schema, or whose schema
        has no version, compares against None.
        """
        current = self.schema.version if self.schema is not None else None
        return sorted({
            r.source for records in self._prov.values() for r in records
            if r.source and r.schema_version != current
        })

    def migrate(
        self,
        schema: Schema,
        classes: Optional[Mapping[str, str]] = None,
        entities: Optional[Mapping[str, str]] = None,
    ) -> int:
        """Switch to a new schema, retyping entities. Returns how many entities changed type.

        classes: {old class: new class} retypes every entity of an old class.
        entities: {entity: new class} retypes single entities, and wins over `classes`.
        Every fact is checked against the new schema first. If any fails,
        SchemaError lists them and nothing changes. Provenance keeps the
        schema_version each fact was added under, so stale_sources() shows
        what was extracted with an older ontology.
        """
        if not isinstance(schema, Schema):
            raise ValueError("schema must be a Schema")
        classes = dict(classes or {})
        if self.schema is not None:
            unknown = sorted(c for c in classes if c not in self.schema.classes)
            if unknown:
                raise ValueError(f"classes names classes not in the current schema: {unknown}")
        present = set(self.entities())
        targets: Dict[str, str] = {}
        for name, cls in (entities or {}).items():
            entity = self.canonical(name)
            if entity not in present:
                raise ValueError(f"entities names '{name}', which is in no fact")
            targets[entity] = cls
        types: Dict[str, str] = {}
        for entity in sorted(present):
            old = self._types.get(entity)
            new = targets.get(entity, classes.get(old, old) if old is not None else None)
            if new is not None:
                types[entity] = new
        bad = sorted({t for t in types.values() if t not in schema.classes})
        if bad:
            raise SchemaError(f"classes not in the new schema: {bad}")
        memberships: Dict[str, List[Membership]] = {}
        broken_members = []
        for entity, items in self._memberships.items():
            for m in items:
                moved = _with(m, cls=classes.get(m.cls, m.cls))
                base = types.get(entity)
                if base is None or moved.cls not in schema.classes or moved.cls == base or not schema.is_a(moved.cls, base):
                    broken_members.append(f"'{entity}' as {moved.cls} (type {base})")
                memberships.setdefault(entity, []).append(moved)
        if broken_members:
            raise SchemaError("memberships no longer fit, nothing changed: " + ", ".join(broken_members[:10])
                              + ". Remove them with remove_membership() first.")
        failures = []
        for tid in range(len(self)):
            s, p, o = self.get(tid)
            try:
                schema.check(types.get(s), p, types.get(o))
            except SchemaError as exc:
                failures.append(f"{(s, p, o)}: {exc}")
        if failures:
            shown = "\n- ".join(failures[:10])
            more = f"\n... and {len(failures) - 10} more" if len(failures) > 10 else ""
            raise SchemaError(f"{len(failures)} fact(s) break the new schema, nothing changed:\n- {shown}{more}")
        changed = sum(1 for e in present if self._types.get(e) != types.get(e))
        self.schema = schema
        self._types = types
        self._memberships = memberships
        self._data_changed()
        return changed

    def load_module(self, module: Module, version=KEEP) -> None:
        """Add an ontology module to the schema. Stored facts and entity types stay as they are.

        A store without a schema gets one made of just this module, which
        works only while the store has no untyped facts.
        version: the new schema version (default: keep the current one).
        """
        if self.schema is None:
            schema = Schema([], {}, version=None if version is KEEP else version, modules=[module])
        else:
            schema = self.schema.with_module(module, version)
        self.migrate(schema)

    def unload_module(self, name: str, drop_facts: bool = False, version=KEEP) -> ModuleUnload:
        """Remove an ontology module from the schema without re-ingesting anything.

        An entity whose class leaves the schema is retyped to its nearest
        parent class that remains. Facts that then break the schema (they use
        the module's relations, or an entity with no class left) make the call
        fail with SchemaError, and nothing changes, unless drop_facts=True
        removes them. Raises SchemaError if another module requires this one.
        Facts and types are not kept aside: loading the module again does not
        bring removed facts back.
        """
        schema = self._schema_for("unload_module")
        new = schema.without_module(name, version)
        types: Dict[str, str] = {}
        retyped: Dict[str, Tuple[str, Optional[str]]] = {}
        for entity, cls in self._types.items():
            target: Optional[str] = cls
            while target is not None and target not in new.classes:
                target = schema.subclasses.get(target)
            if target != cls:
                retyped[entity] = (cls, target)
            if target is not None:
                types[entity] = target
        broken: List[Tuple[int, Triple, str]] = []
        for tid in range(len(self)):
            s, p, o = self.get(tid)
            try:
                new.check(types.get(s), p, types.get(o))
            except SchemaError as exc:
                broken.append((tid, (s, p, o), str(exc)))
        if broken and not drop_facts:
            shown = "\n- ".join(f"{t}: {why}" for _, t, why in broken[:10])
            more = f"\n... and {len(broken) - 10} more" if len(broken) > 10 else ""
            raise SchemaError(
                f"{len(broken)} fact(s) need module '{name}', nothing changed "
                f"(pass drop_facts=True to remove them):\n- {shown}{more}"
            )
        if broken:
            self._rebuild({}, drop_ids={tid for tid, _, _ in broken}, reinfer=False)
        present = set(self.entities())
        self._types = {e: t for e, t in types.items() if e in present}
        for entity in [e for e in self._emb if e not in present]:
            del self._emb[entity]
        for entity, items in self._memberships.items():
            kept = []
            for m in items:
                cls: Optional[str] = m.cls
                while cls is not None and cls not in new.classes:
                    cls = schema.subclasses.get(cls)  # like entity types, move up to a class that stays
                base = self._types.get(entity)
                if cls is not None and base is not None and cls != base and new.is_a(cls, base):
                    candidate = _with(m, cls=cls)
                    if candidate not in kept:
                        kept.append(candidate)
            items[:] = kept
        self._prune_memberships()
        self.schema = new
        self._data_changed()
        return ModuleUnload(
            name,
            tuple(t for _, t, _ in broken),
            {e: change for e, change in sorted(retyped.items()) if e in present},
        )

    # -- inference ---------------------------------------------------------

    @property
    def inference(self) -> str:
        """The inference mode: "off", "auto" or "manual". See set_inference()."""
        return self._inference

    @property
    def inference_stale(self) -> bool:
        """True in "manual" mode when facts or the schema changed since the last infer()."""
        return self._inference_stale

    def set_inference(self, mode: str) -> InferenceStats:
        """Choose when the schema's rules are applied.

        "off" (default): nothing is inferred, and inferred triples are dropped.
        "auto": inferred triples are computed now and kept up to date. Adding
            a fact only fires the rules it touches. Removing, merging or
            retyping recomputes them all.
        "manual": computed now and on each infer() call only. Changes in
            between set inference_stale.
        """
        if mode not in INFERENCE_MODES:
            raise ValueError(f"mode must be one of {list(INFERENCE_MODES)}")
        self._inference = mode
        if mode == "off":
            self._clear_inferred()
            self._inference_stale = False
            return InferenceStats(0, 0)
        return self._reinfer()

    def infer(self) -> InferenceStats:
        """Drop and recompute every inferred triple. Raises ValueError when inference is off."""
        if self._inference == "off":
            raise ValueError("inference is off: call set_inference('manual') or set_inference('auto') first")
        return self._reinfer()

    def drop_inferred(self) -> None:
        """Remove every inferred triple. In "auto" mode they come back with the next change."""
        self._clear_inferred()

    def is_inferred(self, subject: str, predicate: str, obj: str) -> bool:
        """True if the triple is in the store only because a rule inferred it."""
        ids = list(self._candidates(subject, predicate, obj))
        return bool(ids) and not self._stated(ids[0])

    def derivations(self, subject: str, predicate: str, obj: str) -> List[Derivation]:
        """How the triple was inferred: up to 3 (rule, relation, parents), first found first.

        A stated triple can also have derivations, when the rules arrive at it too.
        """
        ids = list(self._candidates(subject, predicate, obj))
        return list(self._derivations.get(ids[0], ())) if ids else []

    def _stated(self, tid: int) -> bool:
        records = self._prov.get(tid)
        return not records or any(not r.inferred for r in records)

    def _clear_inferred(self) -> None:
        if any(r.inferred for records in self._prov.values() for r in records):
            self._rebuild({}, reinfer=False)
        self._derivations = {}

    def _run_rules(self, queue: List[int]) -> None:
        if self.schema is None:
            return
        reasoner = Reasoner(self)
        reasoner.run(list(queue))
        self._inference_skipped += reasoner.skipped

    def _reinfer(self) -> InferenceStats:
        self._clear_inferred()
        self._inference_skipped = 0
        self._run_rules(list(range(len(self))))
        self._inference_stale = False
        return InferenceStats(sum(1 for t in range(len(self)) if not self._stated(t)), self._inference_skipped)

    def _data_changed(self) -> None:
        """Keep inferred triples in step after facts were removed or rewritten, or the schema changed."""
        if self._inference == "auto":
            self._reinfer()
        elif self._inference == "manual":
            self._clear_inferred()
            self._inference_stale = True

    def _schema_for(self, action: str) -> Schema:
        if self.schema is None:
            raise SchemaError(f"{action} requires a schema")
        return self.schema

    def rename_class(self, old: str, new: str, version=KEEP) -> int:
        """Rename a class in the schema and on every entity. Returns how many entities changed type.

        version: the new schema version (default: keep the current one).
        """
        schema = self._schema_for("rename_class").rename_class(old, new, version)
        return self.migrate(schema, classes={old: new})

    def merge_classes(self, classes: Sequence[str], into: str, version=KEEP) -> int:
        """Merge classes into one, in the schema and on every entity. See Schema.merge_classes()."""
        schema = self._schema_for("merge_classes").merge_classes(classes, into, version)
        return self.migrate(schema, classes={c: into for c in classes})

    def split_class(self, old: str, assign: Mapping[str, str], version=KEEP) -> int:
        """Split a class into new subclasses and retype entities. Returns how many entities changed type.

        assign: {entity: new class}. Every entity must currently have type
        `old`. The new classes are the values of `assign` and must not exist
        yet. `old` stays as their parent, and entities not in `assign` keep it.
        """
        current = self._schema_for("split_class")
        if not assign:
            raise ValueError("assign must map at least one entity to a new class")
        for name in assign:
            entity = self.canonical(name)
            if self._types.get(entity) != old:
                raise ValueError(f"'{name}' has type {self._types.get(entity)!r}, not '{old}'")
        schema = current.split_class(old, sorted(set(assign.values())), version)
        return self.migrate(schema, entities=assign)

    def remove_source(self, source: str) -> int:
        """Remove everything that came from `source`. Returns the number of triples deleted.

        A triple is deleted only if no other source also backs it. If other
        sources do, the triple stays and only this source's provenance is
        dropped. Entities left without any triple lose their type and
        vector. Aliases from merge() are kept. Facts added without a source
        are never removed.
        """
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        before = len(self)
        self._rebuild({}, drop_source=source)
        for chunk_id in [c for c, s in self._chunk_source.items() if s == source]:
            self._chunks.pop(chunk_id, None)
            del self._chunk_source[chunk_id]
        present = set(self.entities())
        for name in [n for n in self._types if n not in present]:
            del self._types[name]
        for name in [n for n in self._emb if n not in present]:
            del self._emb[name]
        for name, items in self._memberships.items():
            items[:] = [m for m in items if m.source != source]
        self._prune_memberships()
        for key, review in list(self._link_reviews.items()):
            if source in review.sources:
                rest = tuple(c for c in review.chunks if not c.startswith(f"{source}#"))
                if rest:
                    self._link_reviews[key] = _with(review, chunks=rest,
                                                    sources=tuple(s for s in review.sources if s != source))
                else:
                    del self._link_reviews[key]
        for qid, item in list(self._quarantine.items()):
            kept = tuple(r for r in item.provenance if r.source != source)
            if not kept:
                del self._quarantine[qid]
            elif len(kept) != len(item.provenance):
                self._quarantine[qid] = _with(item, provenance=kept)
        return before - len(self)

    # -- quarantine --------------------------------------------------------

    def _diagnose(self, subject: str, predicate: str, obj: str,
                  subject_type: Optional[str], object_type: Optional[str]) -> Optional[Tuple[str, str]]:
        """None if add() would accept the triple, else (kind, reason). Same checks as add()."""
        schema = self._schema_for("quarantine")
        if predicate not in schema.relations:
            return schema.diagnose(subject_type, predicate, object_type)
        subject, obj = self.canonical(subject), self.canonical(obj)
        for entity, given in ((subject, subject_type), (obj, object_type)):
            known = self._types.get(entity)
            if given is not None and known is not None and given != known:
                if given in schema.classes and schema.are_disjoint(known, given):
                    return "disjoint", f"'{entity}' is typed '{known}', which is disjoint with '{given}'"
                return "type_conflict", f"'{entity}' is already typed '{known}', got '{given}'"
        st = subject_type if subject_type is not None else self._types.get(subject)
        ot = object_type if object_type is not None else self._types.get(obj)
        if subject == obj and st is not None and ot is not None and st != ot:
            return "type_conflict", f"'{subject}' cannot be both '{st}' and '{ot}'"
        return schema.diagnose(st, predicate, ot)

    def _hold(self, triple: Triple, subject_type, object_type, kind: str, reason: str,
              records: Sequence[Provenance]) -> Quarantined:
        """Add records to the quarantine entry for this triple, types and kind, creating it if needed."""
        for qid, item in self._quarantine.items():
            if (item.triple, item.subject_type, item.object_type, item.kind) == (triple, subject_type, object_type, kind):
                merged = list(item.provenance)
                merged.extend(r for r in records if not any(m.key == r.key for m in merged))
                self._quarantine[qid] = _with(item, reason=reason, provenance=tuple(merged))
                return self._quarantine[qid]
        item = Quarantined(self._quarantine_next, triple, subject_type, object_type, kind, reason, tuple(records))
        self._quarantine[item.id] = item
        self._quarantine_next += 1
        return item

    def _ingest_one(self, t: Dict, source: Optional[str], chunk_id: str, policy: Dict[str, str]) -> Tuple[str, Optional[int]]:
        """Store, repair, quarantine or reject one extracted triple. Returns (what happened, triple ID or None)."""
        s, p, o = t["subject"], t["predicate"], t["object"]
        st, ot = t["subject_type"], t["object_type"]
        extra = dict(source=source, chunk_id=chunk_id, confidence=t["confidence"],
                     valid_from=t.get("valid_from"), valid_to=t.get("valid_to"))
        found = self._diagnose(s, p, o, st, ot)
        if found is None:
            return "stored", self.add(s, p, o, st, ot, **extra)
        kind, reason = found
        action = policy[kind]
        if action == "swap" and self._diagnose(o, p, s, ot, st) is None:
            return "stored", self.add(o, p, s, ot, st, repair="swap", **extra)
        if action == "keep_type":
            known_st = None if self._types.get(self.canonical(s)) else st
            known_ot = None if self._types.get(self.canonical(o)) else ot
            if self._diagnose(s, p, o, known_st, known_ot) is None:
                return "stored", self.add(s, p, o, known_st, known_ot, repair="keep_type", **extra)
        if action == "reject":
            return "rejected", None
        version = self.schema.version if self.schema is not None else None
        record = Provenance(source, chunk_id, t["confidence"], datetime.now(timezone.utc).isoformat(),
                            t.get("valid_from"), t.get("valid_to"), version)
        self._hold((self.canonical(s), p, self.canonical(o)), st, ot, kind, reason, [record])
        return "quarantined", None

    def quarantined(
        self,
        kind: Optional[str] = None,
        source: Optional[str] = None,
        predicate: Optional[str] = None,
        entity: Optional[str] = None,
    ) -> List[Quarantined]:
        """Quarantined triples, oldest first. Each filter is optional.

        kind: one of jr.quarantine.KINDS. source: any of its records has this
        source. entity: the subject or object (merged names are resolved).
        """
        if kind is not None and kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}: use one of {list(KINDS)}")
        name = None if entity is None else self.canonical(entity)
        return [
            item for _, item in sorted(self._quarantine.items())
            if (kind is None or item.kind == kind)
            and (source is None or source in item.sources)
            and (predicate is None or item.triple[1] == predicate)
            and (name is None or name in (item.triple[0], item.triple[2]))
        ]

    def _take(self, qid: int) -> Quarantined:
        if qid not in self._quarantine:
            raise KeyError(f"no quarantined triple with id {qid}")
        return self._quarantine[qid]

    def release(self, qid: int, subject=KEEP, predicate=KEEP, obj=KEEP, subject_type=KEEP, object_type=KEEP) -> int:
        """Move a quarantined triple into the graph, optionally corrected. Returns its triple ID.

        Any argument you pass replaces the extracted value. Pass
        subject_type=None to use the entity's known type. Every record keeps its
        source, chunk, confidence and dates, with repair="review". If the
        triple still breaks the schema, SchemaError is raised and it stays in
        quarantine. Cardinality is not checked here: a released "cardinality"
        triple can break the same max again.
        """
        item = self._take(qid)
        pick = lambda new, old: old if new is KEEP else new
        s, p, o = (pick(subject, item.triple[0]), pick(predicate, item.triple[1]), pick(obj, item.triple[2]))
        st, ot = pick(subject_type, item.subject_type), pick(object_type, item.object_type)
        return self._release(item, s, p, o, st, ot, "review")

    def _release(self, item: Quarantined, s, p, o, st, ot, repair: str) -> int:
        found = self._diagnose(s, p, o, st, ot)
        if found is not None:
            raise self._violation_for(found, s, p, o, st, ot, f"quarantined triple #{item.id} still breaks the schema: ")
        tid = -1
        for r in item.provenance:
            tid = self.add(s, p, o, st, ot, source=r.source, chunk_id=r.chunk_id, confidence=r.confidence,
                           timestamp=r.timestamp, valid_from=r.valid_from, valid_to=r.valid_to, repair=repair)
        del self._quarantine[item.id]
        return tid

    def discard(self, qid: int) -> None:
        """Delete a quarantined triple for good."""
        del self._quarantine[self._take(qid).id]

    def retry_quarantine(self, kinds: Optional[Sequence[str]] = None) -> List[int]:
        """Release every quarantined triple that now fits the schema, e.g. after load_module().

        kinds: only these kinds (default: every kind except "cardinality",
        which would break the same max again). Released records get
        repair="retry". Returns the IDs of the released entries.
        """
        wanted = set(INGEST_KINDS if kinds is None else kinds)
        unknown = wanted - set(KINDS)
        if unknown:
            raise ValueError(f"unknown kinds: {sorted(unknown)}")
        released = []
        for _, item in sorted(self._quarantine.items()):
            if item.kind not in wanted:
                continue
            found = self._diagnose(*item.triple, item.subject_type, item.object_type)
            if found is None:
                self._release(item, *item.triple, item.subject_type, item.object_type, "retry")
                released.append(item.id)
            elif found != (item.kind, item.reason):
                # still broken, for a different reason now (e.g. the relation exists but a class does not)
                self._quarantine[item.id] = _with(item, kind=found[0], reason=found[1])
        return released

    # -- ontology learning -------------------------------------------------

    def suggest_ontology(self, min_support: int = 3, min_sources: int = 1) -> List[Suggestion]:
        """Relations and classes the extracted text keeps using but the schema lacks.

        Built from quarantined undeclared_relation / undeclared_class entries,
        for example from ingest(learn=True). A candidate is suggested once it
        appears in at least min_support distinct chunks from at least
        min_sources sources. Most supported first. Nothing is changed.
        """
        return suggest_ontology(self, min_support, min_sources)

    def accept_relation(self, name: str, domain: str, range: str, version=KEEP) -> List[int]:
        """Add a relation to the schema and release the quarantined triples that now fit.

        Returns the released quarantine IDs. See Schema.extend() for where it goes.
        """
        schema = self._schema_for("accept_relation").extend(relations={name: (domain, range)}, version=version)
        return self._accept(schema)

    def accept_class(self, name: str, parent: Optional[str] = None, version=KEEP) -> List[int]:
        """Add a class (optionally under `parent`) and release the quarantined triples that now fit."""
        schema = self._schema_for("accept_class").extend(
            classes=[name], subclasses={name: parent} if parent is not None else None, version=version)
        return self._accept(schema)

    def accept(self, suggestion: Suggestion, version=KEEP) -> List[int]:
        """Accept a suggestion with its own proposal. Raises ValueError if it is not ready.

        A suggestion is not ready when juuri could not propose a domain,
        range or parent, or it uses classes that are not declared yet. Use
        accept_relation() / accept_class() with your own values then.
        """
        if not suggestion.ready:
            raise ValueError(f"suggestion {suggestion.kind} '{suggestion.name}' has no complete proposal: "
                             "accept the classes it needs first, or use accept_relation() / accept_class()")
        if suggestion.kind == "relation":
            return self.accept_relation(suggestion.name, suggestion.domain, suggestion.range, version)
        return self.accept_class(suggestion.name, suggestion.parent, version)

    def _accept(self, schema: Schema) -> List[int]:
        self.migrate(schema)
        return self.retry_quarantine(kinds=list(CANDIDATE_KINDS) + ["domain", "range", "missing_type"])

    def dismiss_suggestion(self, kind: str, name: str) -> int:
        """Discard the quarantined triples behind a suggestion. Returns how many entries were removed.

        Nothing remembers the dismissal: new text that uses the name again
        will build a new suggestion.
        """
        if kind not in ("relation", "class"):
            raise ValueError("kind must be 'relation' or 'class'")
        schema = self._schema_for("dismiss_suggestion")
        removed = 0
        for qid, item in list(self._quarantine.items()):
            if item.kind not in CANDIDATE_KINDS:
                continue
            if kind == "relation":
                hit = item.triple[1] == name and name not in schema.relations
            else:
                hit = name not in schema.classes and name in (item.subject_type, item.object_type)
            if hit:
                del self._quarantine[qid]
                removed += 1
        return removed

    def enforce_cardinality(
        self,
        keep: str = "confidence",
        relations: Optional[Sequence[str]] = None,
        as_of: DateLike = None,
        include_undated: bool = False,
    ) -> List[Quarantined]:
        """Move facts that break a "max:N" constraint into quarantine. Returns the new entries.

        For each violation found by validate(), the N best facts stay and the
        rest move to quarantine with kind "cardinality", keeping all their
        provenance. keep: "confidence" (highest confidence, then most
        recently recorded), "newest" (most recently recorded) or "oldest".
        include_undated=False (default) only acts on proven violations, so
        facts with no dates are never moved. "min" violations are not
        repaired: a missing fact cannot be made up.
        """
        if keep not in ("confidence", "newest", "oldest"):
            raise ValueError("keep must be 'confidence', 'newest' or 'oldest'")

        def rank(fact: Fact) -> tuple:
            """Sort key. Best first with reverse=True, or for "oldest" with reverse=False."""
            stamps = sorted(r.timestamp for r in fact.provenance) or [""]
            scores = [r.confidence for r in fact.provenance if r.confidence is not None]
            if keep == "confidence":
                return (max(scores) if scores else -1.0, stamps[-1], fact.triple)
            if keep == "newest":
                return (stamps[-1], fact.triple)
            return (stamps[0], fact.triple)

        moved: List[Quarantined] = []
        while True:
            report = validate_cardinality(self, as_of, include_undated, relations, limit=10 ** 9, inferred=False)
            drop: Dict[Triple, str] = {}
            for v in report:
                if v.kind != "max" or (v.undated and not include_undated):
                    continue
                for fact in sorted(v.facts, key=rank, reverse=keep != "oldest")[v.limit:]:
                    drop.setdefault(fact.triple, v.reason)
            if not drop:
                return moved
            ids = set()
            for tid in range(len(self)):
                triple = self.get(tid)
                if triple in drop:
                    ids.add(tid)
                    moved.append(self._hold(triple, self._types.get(triple[0]), self._types.get(triple[2]),
                                            "cardinality", drop[triple], self._prov.get(tid, [])))
            self._rebuild({}, drop_ids=ids)
            present = set(self.entities())
            self._types = {e: t for e, t in self._types.items() if e in present}
            self._prune_memberships()
            for entity in [e for e in self._emb if e not in present]:
                del self._emb[entity]

    def _resolve_type(self, entity: str, given: Optional[str]) -> Optional[str]:
        known = self._types.get(entity)
        if given is not None and known is not None and given != known:
            raise self._type_error(entity, known, given)
        return given if given is not None else known

    def _type_error(self, entity: str, known: str, given: str) -> TypeConflictError:
        """The typed error for an entity given a type other than the one it has, with a hint."""
        schema = self.schema
        if schema is not None and given in schema.classes and schema.are_disjoint(known, given):
            return DisjointClassError(
                f"'{entity}' is typed '{known}', which is disjoint with '{given}'",
                "this is probably a different entity with the same name: give it another name, or merge() the right one",
                entity=entity, known=known, given=given)
        if schema is not None and given in schema.classes and schema.is_a(given, known):
            hint = f"'{given}' is a subclass of '{known}': use add_membership('{entity}', '{given}', ...) or split_class()"
        else:
            hint = "leave the type out to reuse the known one, or change it with migrate() / split_class()"
        return TypeConflictError(f"'{entity}' is already typed '{known}', got '{given}'", hint,
                                 entity=entity, known=known, given=given)

    def _violation_for(self, found: Tuple[str, str], s: str, p: str, o: str,
                       st: Optional[str], ot: Optional[str], prefix: str = "") -> SchemaViolation:
        """The typed error for a _diagnose() result."""
        kind, reason = found
        s, o = self.canonical(s), self.canonical(o)
        if kind in ("type_conflict", "disjoint"):
            for entity, given in ((s, st), (o, ot)):
                known = self._types.get(entity)
                if given is not None and known is not None and given != known:
                    error = self._type_error(entity, known, given)
                    return type(error)(prefix + error.reason, error.hint, **error.details)
            return TypeConflictError(prefix + reason, "an entity has one type", entity=s)
        rs = st if st is not None else self._types.get(s)
        ro = ot if ot is not None else self._types.get(o)
        error = self._schema_for("check").violation(kind, reason, rs, p, ro, s, o)
        return type(error)(prefix + error.reason, error.hint, **error.details)

    def type_of(self, entity: str) -> Optional[str]:
        return self._types.get(entity)

    def _find_id(self, s: int, p: int, o: int) -> int:
        for tid in self._by_s[s]:
            if self._p[tid] == p and self._o[tid] == o:
                return tid
        raise KeyError((s, p, o))

    def get(self, tid: int) -> Triple:
        t = self._terms.string
        return t(self._s[tid]), t(self._p[tid]), t(self._o[tid])

    def find(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        obj: Optional[str] = None,
        as_of: DateLike = None,
        include_undated: bool = True,
        inferred: bool = True,
    ) -> Iterator[Triple]:
        """Yield triples matching the given terms. None acts as a wildcard.

        as_of: a full date ("YYYY-MM-DD" or a date) keeps only facts valid on
        that day. A fact with dated evidence is valid if one of its periods
        contains the day. A fact with no dated evidence is kept only if
        include_undated is True (the default).
        """
        day = None if as_of is None else parse_as_of(as_of)
        for tid in self._candidates(subject, predicate, obj):
            if not inferred and not self._stated(tid):
                continue
            if day is None or covers(self._prov.get(tid, ()), day, include_undated):
                yield self.get(tid)

    def _candidates(self, subject, predicate, obj) -> Iterator[int]:
        subject = None if subject is None else self.canonical(subject)
        obj = None if obj is None else self.canonical(obj)
        constraints = []
        for value, index, column in (
            (subject, self._by_s, self._s),
            (predicate, self._by_p, self._p),
            (obj, self._by_o, self._o),
        ):
            if value is None:
                continue
            term = self._terms.lookup(value)
            if term is None or term not in index:
                return
            constraints.append((index[term], column, term))
        if not constraints:
            yield from range(len(self._s))
            return
        # Scan the shortest index and check the remaining constraints.
        constraints.sort(key=lambda c: len(c[0]))
        smallest, rest = constraints[0][0], constraints[1:]
        for tid in smallest:
            if all(column[tid] == term for _, column, term in rest):
                yield tid
