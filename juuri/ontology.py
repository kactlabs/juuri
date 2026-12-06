"""Ontology import: read a Turtle file into a Schema.

Only the ontology is read: classes, subclasses, object properties with their
domain and range, rules, constraints, cardinality restrictions and disjoint
classes. Individuals, facts and juuri's provenance records are counted in
`data_triples` but not loaded.

By default anything juuri cannot represent makes the import fail, with every
unsupported construct listed. strict=False skips those constructs instead and
lists each one in `skipped`. Nothing is guessed or approximated.

Names come from a single rdfs:label, or the IRI's last path or fragment part
when there is no label or there are several. A file written by
TripleStore.to_turtle() reads back to the same schema.
"""

import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
from urllib.parse import unquote

from .schema import Schema, SchemaError

_PROVENANCE_PROPERTIES = ("source", "chunk", "confidence", "validFrom", "validTo", "recordedAt", "schemaVersion")


class OntologyError(SchemaError):
    """Raised when an ontology file is unreadable, invalid, or (with strict=True) uses unsupported constructs."""


@dataclass(frozen=True)
class OntologyImport:
    """The result of import_turtle().

    schema: the imported Schema.
    skipped: one line per construct that was not imported (empty with strict=True).
    data_triples: triples about individuals, facts and provenance, which are not read.
    """

    schema: Schema
    skipped: Tuple[str, ...]
    data_triples: int


def import_turtle(
    path: Union[str, Path, None] = None,
    data: Optional[str] = None,
    strict: bool = True,
) -> OntologyImport:
    """Read an ontology from a Turtle file (`path`) or string (`data`). Pass exactly one.

    strict=True raises OntologyError if the file uses anything juuri cannot
    represent. strict=False skips it and lists it in `skipped`.
    An invalid result (for example a subclass cycle) always raises OntologyError.
    Needs rdflib: pip install juuri[rdf].
    """
    try:
        import rdflib
    except ImportError as exc:
        raise ImportError("import_turtle() needs rdflib: pip install juuri[rdf]") from exc
    if (path is None) == (data is None):
        raise ValueError("pass exactly one of path or data")
    text = Path(path).read_text(encoding="utf-8") if path is not None else data
    if not isinstance(text, str):
        raise ValueError("data must be a string")
    graph = rdflib.Graph()
    try:
        graph.parse(data=text, format="turtle")
    except Exception as exc:  # rdflib raises several unrelated exception types for bad syntax
        raise OntologyError(f"invalid Turtle: {exc}") from exc
    return _Reader(graph).run(strict)


class _Reader:
    def __init__(self, graph) -> None:
        from rdflib import RDF, RDFS, OWL, BNode, Literal, URIRef

        self.g = graph
        self.RDF, self.RDFS, self.OWL = RDF, RDFS, OWL
        self.BNode, self.Literal, self.URIRef = BNode, Literal, URIRef
        self.annotations = {RDFS.comment, RDFS.seeAlso, RDFS.isDefinedBy, OWL.versionInfo}
        self.used: Set[tuple] = set()
        self.skipped: List[str] = []
        self.class_names: Dict[object, str] = {}
        self.prop_names: Dict[object, str] = {}
        self.cardinality_props: Set[object] = set()
        self.version: Optional[str] = None

    # -- helpers -----------------------------------------------------------

    def use(self, *triples) -> None:
        self.used.update(triples)

    def use_tree(self, node) -> None:
        """Mark every triple under a blank node as handled."""
        stack, seen = [node], set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            for t in self.g.triples((current, None, None)):
                self.use(t)
                if isinstance(t[2], self.BNode):
                    stack.append(t[2])

    def show(self, node) -> str:
        if isinstance(node, self.BNode):
            return "[blank node]"
        return node.n3(self.g.namespace_manager)

    def skip(self, message: str) -> None:
        self.skipped.append(message)

    def annotate(self, node) -> None:
        for pred in self.annotations:
            for obj in self.g.objects(node, pred):
                self.use((node, pred, obj))

    def name(self, node) -> str:
        labels = [o for o in self.g.objects(node, self.RDFS.label) if isinstance(o, self.Literal)]
        for label in labels:
            self.use((node, self.RDFS.label, label))
        if len(labels) == 1 and str(labels[0]):
            return str(labels[0])
        local = unquote(re.split(r"[#/]", str(node))[-1])
        if not local:
            raise OntologyError(f"cannot derive a name for {self.show(node)}: add an rdfs:label")
        return local

    def cls(self, node) -> Optional[str]:
        """The class name for a named class node, declaring it if needed. None for owl:Thing or a blank node."""
        if not isinstance(node, self.URIRef) or node in (self.OWL.Thing, self.RDFS.Resource):
            return None
        if node not in self.class_names:
            self.annotate(node)
            self.class_names[node] = self.name(node)
        return self.class_names[node]

    def count(self, literal) -> Optional[int]:
        if not isinstance(literal, self.Literal):
            return None
        value = literal.toPython()
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value

    # -- sections ----------------------------------------------------------

    def headers(self) -> List[str]:
        RDF, OWL = self.RDF, self.OWL
        vocab = []
        heads = set(self.g.subjects(RDF.type, OWL.Ontology))
        versions = [(h, v) for h in heads for v in self.g.objects(h, OWL.versionInfo)]
        if len(versions) == 1 and isinstance(versions[0][1], self.Literal) and str(versions[0][1]).strip():
            self.version = str(versions[0][1])
        elif versions:
            self.skip(f"owl:versionInfo: expected one version on the ontology, found {len(versions)}")
        for head in heads:
            self.use((head, RDF.type, OWL.Ontology))
            self.annotate(head)
            for label in self.g.objects(head, self.RDFS.label):
                self.use((head, self.RDFS.label, label))
            for version in self.g.objects(head, OWL.versionIRI):
                self.use((head, OWL.versionIRI, version))
            if isinstance(head, self.URIRef) and str(head).endswith("/"):
                vocab.append(f"{head}vocab/")
        self.cardinality_props = {self.URIRef(prefix + "cardinality") for prefix in vocab}
        for prop in self.cardinality_props:
            if (prop, RDF.type, OWL.AnnotationProperty) in self.g:
                self.use((prop, RDF.type, OWL.AnnotationProperty))
        return vocab

    def data(self, vocab: List[str], props: Set[object]) -> int:
        """Mark individuals, facts and juuri provenance as data. Returns the triple count."""
        RDF, OWL = self.RDF, self.OWL
        juuri_props = {self.URIRef(prefix + name) for prefix in vocab for name in _PROVENANCE_PROPERTIES}
        for prop in juuri_props:
            if (prop, RDF.type, OWL.DatatypeProperty) in self.g:
                self.use((prop, RDF.type, OWL.DatatypeProperty))
        classes = set(self.class_names) | {OWL.NamedIndividual, RDF.Statement}
        subjects = {
            s for s, o in self.g.subject_objects(RDF.type)
            if o in classes and s not in self.class_names and s not in props
        }
        count = 0
        for subject in subjects:
            for t in self.g.triples((subject, None, None)):
                if t not in self.used:
                    self.use(t)
                    count += 1
        return count

    def classes(self) -> None:
        RDF, RDFS, OWL = self.RDF, self.RDFS, self.OWL
        for kind in (OWL.Class, RDFS.Class):
            for node in sorted(set(self.g.subjects(RDF.type, kind)), key=str):
                if isinstance(node, self.URIRef):
                    self.use((node, RDF.type, kind))
                    self.cls(node)

    def subclasses(self, relations: Dict[str, Tuple[str, str]], constraints: Dict[str, List[str]]) -> Dict[str, str]:
        RDFS = self.RDFS
        parents: Dict[str, str] = {}
        by_child: Dict[object, List[object]] = {}
        for child, parent in self.g.subject_objects(RDFS.subClassOf):
            if isinstance(child, self.URIRef):
                by_child.setdefault(child, []).append(parent)
        for child in sorted(by_child, key=str):
            name = self.cls(child)
            named = []
            for parent in by_child[child]:
                if isinstance(parent, self.BNode):
                    self.use((child, RDFS.subClassOf, parent))
                    self.restriction(name, parent, relations, constraints)
                elif self.cls(parent) is None:
                    self.use((child, RDFS.subClassOf, parent))  # subClassOf owl:Thing says nothing
                else:
                    named.append(parent)
            named.sort(key=lambda p: self.class_names[p])
            for i, parent in enumerate(named):
                self.use((child, RDFS.subClassOf, parent))
                if i == 0:
                    parents[name] = self.class_names[parent]
                else:
                    self.skip(f"class {name}: juuri allows one parent class, kept {parents[name]}, skipped {self.class_names[parent]}")
        return parents

    def restriction(self, cls: str, node, relations, constraints) -> None:
        RDF, OWL = self.RDF, self.OWL
        self.use_tree(node)
        kinds = {OWL.maxCardinality: ("max",), OWL.minCardinality: ("min",), OWL.cardinality: ("min", "max")}
        triples = list(self.g.triples((node, None, None)))
        types = [t[2] for t in triples if t[1] == RDF.type]
        props = [t[2] for t in triples if t[1] == OWL.onProperty]
        counts = [t for t in triples if t[1] in kinds]
        others = [t for t in triples if t[1] not in kinds and t[1] not in (RDF.type, OWL.onProperty)]
        if types != [OWL.Restriction] or len(props) != 1 or len(counts) != 1 or others:
            self.skip(f"class {cls}: only owl:Restriction with owl:onProperty and one of owl:maxCardinality, "
                      f"owl:minCardinality or owl:cardinality is supported")
            return
        rel = self.prop_names.get(props[0])
        value = self.count(counts[0][2])
        if rel is None:
            self.skip(f"class {cls}: restriction on {self.show(props[0])}, which is not an imported relation")
        elif value is None:
            self.skip(f"class {cls}: cardinality of {rel} must be a whole number >= 0")
        elif relations[rel][0] != cls:
            self.skip(f"class {cls}: restriction on {rel} is only supported on its domain class {relations[rel][0]}")
        else:
            for kind in kinds[counts[0][1]]:
                constraints.setdefault(rel, []).append(f"{kind}:{value}")

    def properties(self) -> Tuple[Set[object], Dict[str, Tuple[str, str]]]:
        RDF, RDFS, OWL = self.RDF, self.RDFS, self.OWL
        nodes: Set[object] = set()
        for kind in (OWL.ObjectProperty, RDF.Property):
            for node in self.g.subjects(RDF.type, kind):
                if isinstance(node, self.URIRef):
                    nodes.add(node)
                    self.use((node, RDF.type, kind))
        relations: Dict[str, Tuple[str, str]] = {}
        for node in sorted(nodes, key=str):
            self.annotate(node)
            name = self.name(node)
            domains = list(self.g.objects(node, RDFS.domain))
            ranges = list(self.g.objects(node, RDFS.range))
            for obj in domains:
                self.use((node, RDFS.domain, obj))
            for obj in ranges:
                self.use((node, RDFS.range, obj))
            if len(domains) != 1 or len(ranges) != 1 or self.cls(domains[0]) is None or self.cls(ranges[0]) is None:
                self.skip(f"relation {name}: needs exactly one named rdfs:domain class and one named rdfs:range class")
                continue
            if name in relations:
                raise OntologyError(f"two relations are both named '{name}'")
            relations[name] = (self.cls(domains[0]), self.cls(ranges[0]))
            self.prop_names[node] = name
        return nodes, relations

    def characteristics(self) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
        RDF, RDFS, OWL = self.RDF, self.RDFS, self.OWL
        rules: Dict[str, str] = {}
        constraints: Dict[str, List[str]] = {}
        overflow: List[Tuple[str, str, str]] = []  # (relation, kept rule, rule that did not fit)
        for node, name in sorted(self.prop_names.items(), key=lambda item: item[1]):
            found: List[str] = []
            for kind, rule in ((OWL.TransitiveProperty, "transitive"), (OWL.SymmetricProperty, "symmetric")):
                if (node, RDF.type, kind) in self.g:
                    self.use((node, RDF.type, kind))
                    found.append(rule)
            for pred, rule in ((OWL.inverseOf, "inverse"), (RDFS.subPropertyOf, "implies")):
                for other in sorted(self.g.objects(node, pred), key=str):
                    self.use((node, pred, other))
                    if other == OWL.topObjectProperty:
                        continue  # every relation is a sub-property of owl:topObjectProperty
                    if other in self.prop_names:
                        found.append(f"{rule}:{self.prop_names[other]}")
                    else:
                        self.skip(f"relation {name}: {self.show(pred)} {self.show(other)}, which is not an imported relation")
            if found:
                rules[name] = found[0]
                overflow.extend((name, found[0], extra) for extra in found[1:])
            for prop in self.cardinality_props:
                for value in sorted(self.g.objects(node, prop), key=str):
                    self.use((node, prop, value))
                    kind, _, arg = str(value).partition(":")
                    if isinstance(value, self.Literal) and kind in ("min", "max") and arg.isascii() and arg.isdigit():
                        constraints.setdefault(name, []).append(f"{kind}:{int(arg)}")
                    else:
                        self.skip(f"relation {name}: unreadable juuri:cardinality {self.show(value)}")
            for kind, constraint in ((OWL.FunctionalProperty, "functional"), (OWL.InverseFunctionalProperty, "inverse_functional")):
                if (node, RDF.type, kind) in self.g:
                    self.use((node, RDF.type, kind))
                    constraints.setdefault(name, []).append(constraint)
            for other in sorted(self.g.objects(node, OWL.propertyDisjointWith), key=str):
                self.use((node, OWL.propertyDisjointWith, other))
                if other in self.prop_names and other != node:
                    constraints.setdefault(name, []).append(f"exclusive:{self.prop_names[other]}")
                else:
                    self.skip(f"relation {name}: owl:propertyDisjointWith {self.show(other)}, which is not another imported relation")
        for name, kept, extra in overflow:
            kind, _, target = extra.partition(":")
            if kind == "inverse" and rules.get(target) == f"inverse:{name}":
                continue  # the same axiom, already stored on the other side
            if kind == "inverse" and target not in rules:
                rules[target] = f"inverse:{name}"  # owl:inverseOf holds both ways, so store it on the other relation
                continue
            self.skip(f"relation {name}: juuri allows one rule per relation, kept {kept}, skipped {extra}")
        return rules, constraints

    def disjoint(self) -> List[Tuple[str, str]]:
        RDF, OWL = self.RDF, self.OWL
        pairs: List[Tuple[str, str]] = []
        for a, b in self.g.subject_objects(OWL.disjointWith):
            self.use((a, OWL.disjointWith, b))
            if self.cls(a) is None or self.cls(b) is None:
                self.skip(f"owl:disjointWith between {self.show(a)} and {self.show(b)}: both must be named classes")
            else:
                pairs.append((self.cls(a), self.cls(b)))
        for node in set(self.g.subjects(RDF.type, OWL.AllDisjointClasses)):
            self.use((node, RDF.type, OWL.AllDisjointClasses))
            heads = list(self.g.objects(node, OWL.members))
            members, ok = [], len(heads) == 1
            for head in heads:
                self.use((node, OWL.members, head))
                self.use_tree(head)
                current = head
                while ok and current != RDF.nil:
                    firsts = list(self.g.objects(current, RDF.first))
                    rests = list(self.g.objects(current, RDF.rest))
                    if len(firsts) != 1 or len(rests) != 1 or self.cls(firsts[0]) is None:
                        ok = False
                        break
                    members.append(self.cls(firsts[0]))
                    current = rests[0]
            if ok:
                pairs.extend(combinations(members, 2))
            else:
                self.skip("owl:AllDisjointClasses: owl:members must be one list of named classes")
        return pairs

    def leftovers(self) -> None:
        """Report every triple nothing above understood, one line per top-level construct."""
        referenced = {o for _, _, o in self.g if isinstance(o, self.BNode)}
        lines = []
        for s, p, o in sorted((t for t in self.g if t not in self.used), key=lambda t: tuple(map(str, t))):
            if (s, p, o) in self.used or (isinstance(s, self.BNode) and s in referenced):
                continue
            self.use((s, p, o))
            if isinstance(o, self.BNode):
                self.use_tree(o)
            lines.append(f"unsupported: {self.show(s)} {self.show(p)} {self.show(o)}")
        for s, p, o in sorted((t for t in self.g if t not in self.used), key=lambda t: tuple(map(str, t))):
            lines.append(f"unsupported: {self.show(s)} {self.show(p)} {self.show(o)}")
        self.skipped.extend(lines)

    # -- driver ------------------------------------------------------------

    def run(self, strict: bool) -> OntologyImport:
        vocab = self.headers()
        self.classes()
        prop_nodes, relations = self.properties()
        rules, constraints = self.characteristics()
        subclasses = self.subclasses(relations, constraints)
        disjoint = self.disjoint()
        names = list(self.class_names.values())
        if len(names) != len(set(names)):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise OntologyError(f"several classes have the same name: {dupes}")
        data_triples = self.data(vocab, prop_nodes)
        self.leftovers()
        if strict and self.skipped:
            shown = self.skipped[:20]
            more = f"\n... and {len(self.skipped) - 20} more" if len(self.skipped) > 20 else ""
            raise OntologyError(
                "the ontology uses constructs juuri cannot represent (pass strict=False to skip them):\n- "
                + "\n- ".join(shown) + more
            )
        try:
            schema = Schema(
                sorted(names), relations, rules, subclasses,
                {name: items for name, items in constraints.items()}, disjoint, self.version,
            )
        except SchemaError as exc:
            raise OntologyError(f"the imported ontology is not a valid juuri schema: {exc}") from exc
        return OntologyImport(schema, tuple(self.skipped), data_triples)
