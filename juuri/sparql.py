"""A small SPARQL subset over the store, using the IRIs of the Turtle export.

Supported:

    PREFIX ex: <http://example.org/juuri/rel/>          (any number)
    SELECT [DISTINCT] ?a ?b | *
    WHERE { pattern . pattern . ... }
    [LIMIT n]

A pattern is three terms: a variable (?x or $x), an IRI (<...>), a prefixed
name, `a`, or a "string" (only as the object of rdfs:label). Built-in
prefixes, for a store exported with the same base:

    rel:     <base>rel/       relations         rel:PLAYED_FOR
    class:   <base>class/     classes           class:Player
    entity:  <base>entity/    entities          entity:MS%20Dhoni (percent-encoded)
    rdf:, rdfs:

Patterns:
    ?s rel:R ?o                 facts (with inference on, inferred ones too)
    ?x a class:C                type, including subclasses and memberships on as_of
    ?x rdfs:label "MS Dhoni"    the entity with that name (or a synonym)
    ?x rdfs:label ?name         binds ?name to the entity's name

Everything else (FILTER, OPTIONAL, UNION, MINUS, BIND, VALUES, GRAPH, ORDER
BY, GROUP BY, aggregates, property paths, blank nodes, ASK, CONSTRUCT,
DESCRIBE, a relation or class as a variable) raises SparqlError. Nothing
is silently ignored.
"""

import re
from typing import Dict, List, Optional, Tuple
from urllib.parse import unquote

from .query import MAX_INTERMEDIATE, MAX_LIMIT, QueryError, QueryResult, Row

Triple = Tuple[str, str, str]

_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_RDFS = "http://www.w3.org/2000/01/rdf-schema#"
_TOKEN = re.compile(r"""
    (?P<ws>\s+|\#[^\n]*)
  | (?P<iri><[^<>"{}|^`\\\s]*>)
  | (?P<var>[?$][A-Za-z_][A-Za-z0-9_]*)
  | (?P<string>"(?:[^"\\\n]|\\.)*")
  | (?P<pname>[A-Za-z][A-Za-z0-9_-]*:(?:[A-Za-z0-9_%.-]*[A-Za-z0-9_%-])?|:[A-Za-z0-9_%.-]*)
  | (?P<number>\d+)
  | (?P<word>[A-Za-z]+)
  | (?P<punct>[{}.*;,()\[\]])
  | (?P<other>.)
""", re.VERBOSE)
_UNSUPPORTED = {"FILTER", "OPTIONAL", "UNION", "MINUS", "BIND", "VALUES", "GRAPH", "SERVICE", "ORDER", "GROUP",
                "HAVING", "OFFSET", "ASK", "CONSTRUCT", "DESCRIBE", "FROM", "COUNT", "REDUCED", "BASE", "NOT", "EXISTS"}


class SparqlError(QueryError):
    """Raised for SPARQL outside the supported subset, or that does not fit the schema."""


def _tokens(text: str) -> List[Tuple[str, str]]:
    out = []
    for match in _TOKEN.finditer(text):
        kind = match.lastgroup
        value = match.group()
        if kind == "ws":
            continue
        if kind == "other":
            raise SparqlError(f"unexpected character {value!r}")
        if kind == "word":
            upper = value.upper()
            if upper in _UNSUPPORTED:
                raise SparqlError(f"{upper} is not supported (juuri supports PREFIX, SELECT, WHERE, LIMIT and DISTINCT)")
            kind, value = ("a", "a") if value == "a" else ("keyword", upper)
        if kind == "punct" and value in "[]":
            raise SparqlError("blank nodes ('[ ... ]') are not supported: use a variable")
        if kind == "punct" and value in "()":
            raise SparqlError("'(' and ')' are not supported: there are no expressions, lists or aggregates")
        if kind == "punct" and value in ";,":
            raise SparqlError(f"'{value}' is not supported: write each pattern in full, separated by '.'")
        out.append((kind, value))
    return out


def _unescape(literal: str) -> str:
    body = literal[1:-1]
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t", "r": "\r"}.get(m.group(1), m.group(1)), body)


class _Parser:
    def __init__(self, text: str, base: str) -> None:
        self.tokens = _tokens(text)
        self.pos = 0
        self.prefixes = {"rel": base + "rel/", "class": base + "class/", "entity": base + "entity/",
                         "rdf": _RDF, "rdfs": _RDFS}
        self.base = base

    def peek(self) -> Tuple[str, str]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ("end", "")

    def take(self, kind: str, value: Optional[str] = None) -> str:
        k, v = self.peek()
        if k != kind or (value is not None and v != value):
            want = value or kind
            raise SparqlError(f"expected {want}, got {v or 'the end of the query'!r}")
        self.pos += 1
        return v

    def iri(self, token: Tuple[str, str]) -> str:
        kind, value = token
        if kind == "iri":
            return value[1:-1]
        prefix, _, local = value.partition(":")
        if prefix not in self.prefixes:
            raise SparqlError(f"unknown prefix '{prefix}:'")
        return self.prefixes[prefix] + local

    def term(self, position: str):
        kind, value = self.peek()
        self.pos += 1
        if kind == "var":
            return ("var", "?" + value[1:])
        if kind == "a":
            if position != "predicate":
                raise SparqlError("'a' can only be a predicate")
            return ("type", None)
        if kind == "string":
            return ("literal", _unescape(value))
        if kind in ("iri", "pname"):
            iri = self.iri((kind, value))
            if iri == _RDF + "type":
                return ("type", None)
            if iri == _RDFS + "label":
                return ("label", None)
            for name, prefix in (("rel", "rel/"), ("class", "class/"), ("entity", "entity/")):
                if iri.startswith(self.base + prefix) and len(iri) > len(self.base + prefix):
                    return (name, unquote(iri[len(self.base + prefix):]))
            raise SparqlError(f"<{iri}> is not a juuri relation, class or entity under base <{self.base}>")
        if kind == "punct" and value == "[":
            raise SparqlError("blank nodes are not supported")
        raise SparqlError(f"expected a term, got {value or 'the end of the query'!r}")

    def parse(self) -> Dict:
        while self.peek() == ("keyword", "PREFIX"):
            self.pos += 1
            name = self.take("pname")
            if not name.endswith(":"):
                raise SparqlError(f"a PREFIX name ends with ':', got '{name}'")
            self.prefixes[name[:-1]] = self.take("iri")[1:-1]
        self.take("keyword", "SELECT")
        distinct = False
        if self.peek() == ("keyword", "DISTINCT"):
            self.pos += 1
            distinct = True
        variables: List[str] = []
        if self.peek() == ("punct", "*"):
            self.pos += 1
        else:
            while self.peek()[0] == "var":
                variables.append("?" + self.take("var")[1:])
            if not variables:
                raise SparqlError("SELECT needs variables or *")
        if self.peek() == ("keyword", "WHERE"):
            self.pos += 1
        self.take("punct", "{")
        patterns = []
        while self.peek() != ("punct", "}"):
            s, p, o = self.term("subject"), self.term("predicate"), self.term("object")
            patterns.append((s, p, o))
            if self.peek() == ("punct", "."):
                self.pos += 1
            elif self.peek() != ("punct", "}"):
                raise SparqlError(f"expected '.' or '}}' after a pattern, got {self.peek()[1]!r}")
        self.take("punct", "}")
        limit = MAX_LIMIT
        if self.peek() == ("keyword", "LIMIT"):
            self.pos += 1
            limit = int(self.take("number"))
            if not 1 <= limit <= MAX_LIMIT:
                raise SparqlError(f"LIMIT must be from 1 to {MAX_LIMIT}")
        if self.peek()[0] != "end":
            raise SparqlError(f"unexpected {self.peek()[1]!r} after the query")
        if not patterns:
            raise SparqlError("WHERE needs at least one pattern")
        return {"variables": variables, "distinct": distinct, "patterns": patterns, "limit": limit}


def run_sparql(store, text: str, base: str = "http://example.org/juuri/", as_of=None) -> QueryResult:
    """Parse and run a SPARQL query. See TripleStore.sparql()."""
    if not isinstance(text, str) or not text.strip():
        raise SparqlError("query must be a non-empty string")
    if not isinstance(base, str) or not base.endswith("/"):
        raise SparqlError("base must be an IRI ending with '/'")
    parsed = _Parser(text, base).parse()
    schema = store.schema
    facts, types, labels = [], [], []
    for s, p, o in parsed["patterns"]:
        for term in (s, o):
            if term[0] in ("rel", "type", "label"):
                raise SparqlError("relations, rdf:type and rdfs:label can only be predicates")
        if p[0] == "var":
            raise SparqlError(f"relation variables are not supported: '{p[1]}'")
        if p[0] == "rel":
            if s[0] not in ("var", "entity") or o[0] not in ("var", "entity"):
                raise SparqlError(f"rel:{p[1]} needs entities or variables on both sides")
            if schema is not None and p[1] not in schema.relations:
                raise SparqlError(f"undeclared relation '{p[1]}'")
            facts.append((s, p[1], o))
        elif p[0] == "type":
            if o[0] != "class":
                raise SparqlError("the object of 'a' must be a class:Name (class variables are not supported)")
            if schema is None or o[1] not in schema.classes:
                raise SparqlError(f"undeclared class '{o[1]}'")
            types.append((s, o[1]))
        elif p[0] == "label":
            if o[0] not in ("literal", "var") or s[0] not in ("var", "entity"):
                raise SparqlError("rdfs:label needs an entity or variable as subject and a string or variable as object")
            labels.append((s, o))
        else:
            raise SparqlError(f"{p[0]}:{p[1]} cannot be a predicate")

    day = None if as_of is None else _day(as_of)
    rows: List[Tuple[Dict[str, str], Tuple[Triple, ...]]] = [({}, ())]
    name_vars = {o[1] for _, o in labels if o[0] == "var"}

    # rdfs:label "name" fixes an entity
    for subject, obj in labels:
        if obj[0] != "literal":
            continue
        entity = store.canonical(obj[1])
        if not store._is_entity(entity):
            rows = []
        elif subject[0] == "entity":
            if store.canonical(subject[1]) != entity:
                rows = []
        else:
            rows = [(b, t) for b, t in rows if b.setdefault(subject[1], entity) == entity]

    # variables used only by type patterns range over the class's instances
    in_facts = {t[1] for s, _, o in facts for t in (s, o) if t[0] == "var"}
    for subject, cls in types:
        if subject[0] == "var" and subject[1] not in in_facts:
            members = store.instances(cls, as_of=day)
            rows = [({**b, subject[1]: m}, t) for b, t in rows if subject[1] not in b for m in members] + \
                   [(b, t) for b, t in rows if subject[1] in b]
            if len(rows) > MAX_INTERMEDIATE:
                raise SparqlError(f"query is too broad: more than {MAX_INTERMEDIATE} intermediate rows")
            in_facts.add(subject[1])

    bound = {v for b, _ in rows for v in b}
    remaining = list(facts)
    while remaining and rows:
        def score(pat) -> int:
            return sum(1 for t in (pat[0], pat[2]) if t[0] != "var" or t[1] in bound)

        pat = max(remaining, key=score)
        remaining.remove(pat)
        (sk, sv), pred, (ok, ov) = pat
        nxt = []
        for bindings, triples in rows:
            s = bindings.get(sv) if sk == "var" else store.canonical(sv)
            o = bindings.get(ov) if ok == "var" else store.canonical(ov)
            for triple in store.find(s, pred, o, as_of=day):
                new = dict(bindings)
                if sk == "var" and new.setdefault(sv, triple[0]) != triple[0]:
                    continue
                if ok == "var" and new.setdefault(ov, triple[2]) != triple[2]:
                    continue
                nxt.append((new, triples + (triple,)))
                if len(nxt) > MAX_INTERMEDIATE:
                    raise SparqlError(f"query is too broad: more than {MAX_INTERMEDIATE} intermediate rows")
        rows = nxt
        bound.update(t[1] for t in (pat[0], pat[2]) if t[0] == "var")

    wanted = {}
    for subject, cls in types:
        wanted.setdefault(subject, set()).update(schema.descendants(cls))
    kept = []
    for bindings, triples in rows:
        ok = True
        for (kind, value), classes in wanted.items():
            entity = bindings.get(value) if kind == "var" else store.canonical(value)
            if entity is None or not store._member_of(entity, classes, day):
                ok = False
                break
        if ok:
            for subject, obj in labels:
                if obj[0] == "var":
                    entity = bindings.get(subject[1]) if subject[0] == "var" else store.canonical(subject[1])
                    if entity is None or bindings.setdefault(obj[1], entity) != entity:
                        ok = False
                        break
        if ok:
            kept.append((bindings, triples))

    every = sorted({v for b, _ in kept for v in b} | {t[1] for pat in parsed["patterns"] for t in (pat[0], pat[2]) if t[0] == "var"})
    variables = parsed["variables"] or every
    unknown = [v for v in variables if v not in every]
    if unknown:
        raise SparqlError(f"SELECT names variables that are not in WHERE: {unknown}")
    out_rows, seen = [], set()
    kept.sort(key=lambda r: (sorted(r[0].items()), r[1]))
    for bindings, triples in kept:
        projected = {v: bindings[v] for v in variables if v in bindings}
        key = tuple(sorted(projected.items()))
        if parsed["distinct"] and key in seen:
            continue
        seen.add(key)
        out_rows.append(Row(projected, triples, tuple(tuple(store.provenance(*t)) for t in triples)))
    query = {"op": "sparql", "text": text, "variables": variables, "as_of": day,
             "name_variables": sorted(name_vars)}
    result = QueryResult(query=query, rows=out_rows[: parsed["limit"]])
    result.truncated = len(out_rows) > parsed["limit"]
    return result


def _day(value) -> str:
    from .temporal import parse_as_of
    try:
        return parse_as_of(value)
    except (ValueError, TypeError) as exc:
        raise SparqlError(f"invalid as_of: {exc}") from exc
