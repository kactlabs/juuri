"""Compact triple store: interned strings, columnar triples, S/P/O indexes."""

import hashlib
from array import array
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .community import Community, Summary, louvain, parse_summary, split_components
from .community import build_prompt as community_prompt
from .conflicts import ConflictReport, find_conflicts
from .evaluate import Evaluation, evaluate_retrieval, tune_retrieval
from .export import to_networkx as export_networkx
from .export import to_turtle as export_turtle
from .paths import Chain
from .persist import dump, read, restore, write
from .provenance import Provenance
from .query import QueryResult, parse_query, run_query
from .query import build_prompt as build_query_prompt
from .resolve import MergeCandidate, name_score
from .retrieve import Fact, Hit, Hits, cosine, estimate_tokens, top_seeds
from .retrieve import _refs, _validity_note
from .schema import KEEP, Module, Schema, SchemaError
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

    def __init__(self, schema: Optional[Schema] = None) -> None:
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
        """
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
            self.schema.check(st, predicate, ot)
            self._types[subject] = st
            self._types[obj] = ot
        tid = self._insert(subject, predicate, obj)
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        version = self.schema.version if self.schema is not None else None
        record = Provenance(source, chunk_id, confidence, ts, valid_from, valid_to, version)
        records = self._prov.setdefault(tid, [])
        for i, existing in enumerate(records):
            if existing.key == record.key:
                if existing.schema_version != version:
                    records[i] = record  # the same evidence, added again under another schema version
                break
        else:
            records.append(record)
        return tid

    def _steps(self, entity: str, predicates, direction: str, as_of: Optional[str] = None, include_undated: bool = True) -> List[Tuple[int, str]]:
        """Edges leaving `entity` as (triple id, entity reached), in insertion order."""
        out: List[Tuple[int, str]] = []
        for tid in self._touching(entity, "out" if direction == "both" else direction, as_of, include_undated):
            if predicates is None or self._terms.string(self._p[tid]) in predicates:
                end = self._o[tid] if direction in ("out", "both") else self._s[tid]
                out.append((tid, self._terms.string(end)))
        if direction == "both":
            for tid in self._touching(entity, "in", as_of, include_undated):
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
        """
        if self.schema is None:
            raise SchemaError("verify requires a schema")
        return verify_answer(answer, hits, llm, self.schema, canon=self.canonical)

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
        before = len(self)
        self._rebuild({old: new})
        return before - len(self)

    def _rebuild(self, mapping: Dict[str, str], drop_source: Optional[str] = None, drop_ids: Optional[set] = None) -> None:
        """Re-insert every triple with entity names replaced per `mapping`.

        If drop_source is set, that source's provenance is removed and triples
        left with no provenance are dropped. Triples whose ID is in drop_ids
        are dropped.
        """
        old = []
        for t in range(len(self._s)):
            if drop_ids and t in drop_ids:
                continue
            records = self._prov.get(t, [])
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
        """
        return export_turtle(self, path, base, include_provenance, as_of, include_undated)

    def to_networkx(self, as_of: DateLike = None, include_undated: bool = True):
        """Export the graph as a networkx.MultiDiGraph (one-way: nothing is read back).

        Needs networkx (pip install networkx). Each entity is a node with
        `type` (None without a schema) and `aliases`. Each fact is an edge
        from subject to object, with the predicate as the edge key and these
        attributes: predicate, sources, chunks, confidence (the highest
        recorded, or None), periods (distinct (valid_from, valid_to) pairs)
        and provenance (the full Provenance records).
        as_of keeps only facts valid on that day, as in find().
        The graph is a copy. Changing it does not change the store.
        """
        return export_networkx(self, as_of, include_undated)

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
    ) -> ValidationReport:
        """Find entities that break the schema's "min:N" / "max:N" constraints.

        min: an entity of the relation's domain class (or a subclass) has
        fewer than N distinct objects. max: more than N objects hold on the
        same day. A fact with no dated evidence counts as holding every day,
        and a violation that relies on one is reported with undated=True.
        as_of: only facts valid on that day. include_undated=False ignores
        undated facts. relations: only these relations. Requires a schema.
        """
        return validate_cardinality(self, as_of, include_undated, relations, limit)

    def evaluate(self, embedder, cases, tokens: int = 2000, count_tokens=None, **retrieve_args) -> Evaluation:
        """Score retrieval against gold cases. See juuri.evaluate for the case format.

        retrieve_args (seeds, hops, expand, direction, min_score) are passed to retrieve().
        Call embed() first.
        """
        return evaluate_retrieval(self, embedder, cases, tokens, count_tokens, **retrieve_args)

    def tune(self, embedder, cases, grid, tokens: int = 2000, count_tokens=None) -> List[Evaluation]:
        """Try every combination of retrieval settings in `grid`. Returns evaluations, best first."""
        return tune_retrieval(self, embedder, cases, grid, tokens, count_tokens)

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
    ) -> Hits:
        """Find seed entities by vector similarity, then expand `hops` steps.

        expand: only follow these relation names (default: all).
        direction: "out" follows subject -> object, "in" the reverse, "both" either way.
        as_of: only use facts valid on this day (see find()).
        Seeds scoring below min_score are ignored. Call embed() first.
        Triples are ordered by hop, then by seed score.
        """
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in' or 'both'")
        day = None if as_of is None else parse_as_of(as_of)
        if hops < 0 or seeds < 1:
            raise ValueError("hops must be >= 0 and seeds >= 1")
        if not self._emb:
            raise ValueError("no embeddings: call embed() first")
        qvec = embedder.embed([query])[0]
        seed_list = [s for s in top_seeds(qvec, self._emb, seeds) if s[1] >= min_score]
        allowed = None if expand is None else set(expand)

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
            Hit(self.get(tid), hop, score, tuple(self._prov.get(tid, [])))
            for tid, (hop, score) in ordered
        ]
        chunks = {
            p.chunk_id: self._chunks[p.chunk_id]
            for h in hits
            for p in h.provenance
            if p.chunk_id in self._chunks
        }
        return Hits(query=query, seeds=seed_list, hits=hits, chunks=chunks)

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

    def history(self, subject: Optional[str] = None, predicate: Optional[str] = None, obj: Optional[str] = None) -> List[Fact]:
        """Every matching triple with its validity periods, oldest first.

        Each Fact lists the distinct (valid_from, valid_to) periods from its
        provenance, with None for open ends. Undated evidence adds no period.
        Facts with no dated period sort last.
        """
        facts: List[Fact] = []
        for tid in self._candidates(subject, predicate, obj):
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
    ) -> int:
        """Extract triples from text with an LLM and store them. Returns how many distinct triples were stored.

        docs is a string, a list of strings, or a dict {source_name: text}.
        For a string or list, `source` names the document (None if not given).
        Each fact records its source, chunk ID ("<source>#<n>"), confidence
        and timestamp. Requires a schema. Triples that fail the schema or
        fall below min_confidence are skipped.

        With replace=True (default), re-ingesting a named source first removes
        that source's earlier facts, so edited documents do not leave stale
        facts behind. Facts from other sources, and facts shared with them,
        stay. All documents are extracted before anything is replaced, so a
        failed LLM call changes nothing.
        """
        from .extract import extract_triples

        if self.schema is None:
            raise SchemaError("ingest requires a schema")
        if isinstance(docs, str):
            docs = [(source, docs)]
        elif isinstance(docs, dict):
            docs = list(docs.items())
        else:
            docs = [(source, d) for d in docs]
        extracted = [
            (name, [t for t in extract_triples(doc, self.schema, llm, max_chars) if t["confidence"] >= min_confidence])
            for name, doc in docs
        ]
        stored = set()
        for name, triples in extracted:
            if replace and name:
                self.remove_source(name)
            for t in triples:
                chunk_id = f"{name}#{t['chunk_index']}" if name else f"#{t['chunk_index']}"
                try:
                    tid = self.add(
                        t["subject"], t["predicate"], t["object"],
                        t["subject_type"], t["object_type"],
                        source=name, chunk_id=chunk_id, confidence=t["confidence"],
                        valid_from=t.get("valid_from"), valid_to=t.get("valid_to"),
                    )
                except SchemaError:
                    continue  # e.g. entity already typed differently
                stored.add(tid)
                self._chunks.setdefault(chunk_id, t["chunk"])
                if name:
                    self._chunk_source[chunk_id] = name
        return len(stored)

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
            self._rebuild({}, drop_ids={tid for tid, _, _ in broken})
        present = set(self.entities())
        self._types = {e: t for e, t in types.items() if e in present}
        for entity in [e for e in self._emb if e not in present]:
            del self._emb[entity]
        self.schema = new
        return ModuleUnload(
            name,
            tuple(t for _, t, _ in broken),
            {e: change for e, change in sorted(retyped.items()) if e in present},
        )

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
        return before - len(self)

    def _resolve_type(self, entity: str, given: Optional[str]) -> Optional[str]:
        known = self._types.get(entity)
        if given is not None and known is not None and given != known:
            raise SchemaError(f"'{entity}' is already typed '{known}', got '{given}'")
        return given if given is not None else known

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
    ) -> Iterator[Triple]:
        """Yield triples matching the given terms. None acts as a wildcard.

        as_of: a full date ("YYYY-MM-DD" or a date) keeps only facts valid on
        that day. A fact with dated evidence is valid if one of its periods
        contains the day. A fact with no dated evidence is kept only if
        include_undated is True (the default).
        """
        day = None if as_of is None else parse_as_of(as_of)
        for tid in self._candidates(subject, predicate, obj):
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
