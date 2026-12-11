"""SHACL shapes as another way to write juuri constraints: export and import.

Mapping (one property shape per constraint, on a node shape per class):

    juuri                       SHACL
    min:N / max:N on R          sh:targetClass <domain of R> ; sh:property [ sh:path R ; sh:minCount / sh:maxCount N ]
    functional on R             ... [ sh:path R ; sh:maxCount 1 ; juuri:constraint "functional" ]
    inverse_functional on R     sh:targetClass <range of R> ; sh:property [ sh:path [ sh:inversePath R ] ; sh:maxCount 1 ]
    exclusive:S on R            ... [ sh:path R ; sh:disjoint S ]

Shapes are read back into constraints, so validate() and conflicts() check
them. sh:class is accepted when it names the relation's declared range
(or domain, on an inverse path), since juuri declares those on the relation.
Anything else fails the import, or is skipped and listed with strict=False.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from urllib.parse import quote

from .schema import Schema, SchemaError

_SH = "http://www.w3.org/ns/shacl#"


@dataclass(frozen=True)
class ShaclImport:
    """schema: a copy of the schema with the shapes' constraints added. skipped: what was not imported."""

    schema: Schema
    skipped: Tuple[str, ...]


def to_shacl(schema: Schema, path: Optional[str] = None, base: str = "http://example.org/juuri/") -> str:
    """The schema's constraints as SHACL shapes in Turtle. Writes `path` if given. See Schema.to_shacl()."""
    from .export import _BASE, _literal

    if not isinstance(base, str) or not _BASE.match(base):
        raise ValueError("base must be an http(s) IRI that ends with '/', e.g. http://example.org/juuri/")

    def iri(kind: str, name: str) -> str:
        return f"<{base}{kind}/{quote(name, safe='')}>"

    shapes: Dict[str, List[str]] = {}
    for rel in sorted(schema.constraints):
        domain, rng = schema.relations[rel]
        for item in schema.constraints[rel]:
            kind, _, arg = item.partition(":")
            if kind == "min":
                body, target = f"sh:path {iri('rel', rel)} ; sh:minCount {arg}", domain
            elif kind == "max":
                body, target = f"sh:path {iri('rel', rel)} ; sh:maxCount {arg}", domain
            elif kind == "functional":
                body, target = f'sh:path {iri("rel", rel)} ; sh:maxCount 1 ; juuri:constraint {_literal("functional")}', domain
            elif kind == "inverse_functional":
                body, target = f"sh:path [ sh:inversePath {iri('rel', rel)} ] ; sh:maxCount 1", rng
            else:  # exclusive
                body, target = f"sh:path {iri('rel', rel)} ; sh:disjoint {iri('rel', arg)}", domain
            shapes.setdefault(target, []).append(body)
    blocks = [
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        f"@prefix juuri: <{base}vocab/> .",
    ]
    for cls in sorted(shapes):
        lines = [f"{iri('shape', cls)} a sh:NodeShape", f"    sh:targetClass {iri('class', cls)}"]
        lines += [f"    sh:property [ {body} ]" for body in shapes[cls]]
        blocks.append(" ;\n".join(lines) + " .")
    text = "\n\n".join(blocks) + "\n"
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def import_shacl(schema: Schema, path: Union[str, Path, None] = None, data: Optional[str] = None,
                 strict: bool = True) -> ShaclImport:
    """Read SHACL shapes (Turtle) into constraints on a copy of `schema`. Pass exactly one of path or data.

    Classes and relations are matched by rdfs:label, or by the last part of
    their IRI, so shapes from to_shacl() under any base read back.
    strict=True raises OntologyError for anything juuri cannot represent.
    Needs rdflib: pip install juuri[rdf].
    """
    from .ontology import OntologyError

    try:
        import rdflib
        from rdflib import BNode, Literal, Namespace, URIRef
        from rdflib.namespace import RDF, RDFS
    except ImportError as exc:
        raise ImportError("import_shacl() needs rdflib: pip install juuri[rdf]") from exc
    if not isinstance(schema, Schema):
        raise ValueError("schema must be a Schema")
    if (path is None) == (data is None):
        raise ValueError("pass exactly one of path or data")
    text = Path(path).read_text(encoding="utf-8") if path is not None else data
    graph = rdflib.Graph()
    try:
        graph.parse(data=text, format="turtle")
    except Exception as exc:  # rdflib raises several unrelated exception types for bad syntax
        raise OntologyError(f"invalid Turtle: {exc}") from exc
    SH = Namespace(_SH)
    skipped: List[str] = []
    found: Dict[str, List[str]] = {}

    def name(node) -> Optional[str]:
        if not isinstance(node, URIRef):
            return None
        labels = [o for o in graph.objects(node, RDFS.label) if isinstance(o, Literal)]
        if len(labels) == 1:
            return str(labels[0])
        from urllib.parse import unquote
        import re
        return unquote(re.split(r"[#/]", str(node))[-1]) or None

    def count(node) -> Optional[int]:
        value = node.toPython() if isinstance(node, Literal) else None
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

    known = {SH.path, SH.minCount, SH.maxCount, SH["class"], SH.disjoint, SH.name, SH.description, SH.message,
             RDFS.comment, RDFS.label, URIRef(_SH + "severity")}
    for shape in sorted(set(graph.subjects(RDF.type, SH.NodeShape)) | set(graph.subjects(SH.property, None)), key=str):
        where = f"shape {shape.n3(graph.namespace_manager) if isinstance(shape, URIRef) else '[blank node]'}"
        targets = list(graph.objects(shape, SH.targetClass))
        cls = name(targets[0]) if len(targets) == 1 else None
        extra = {p for p in graph.predicates(shape, None)} - {RDF.type, SH.targetClass, SH.property, RDFS.label,
                                                              RDFS.comment, SH.name, SH.description}
        for p in sorted(extra, key=str):
            skipped.append(f"{where}: {p.n3(graph.namespace_manager)} is not supported")
        if cls is None or cls not in schema.classes:
            skipped.append(f"{where}: needs exactly one sh:targetClass naming a class of the schema")
            continue
        for prop in graph.objects(shape, SH.property):
            paths = list(graph.objects(prop, SH.path))
            inverse, rel = False, None
            if len(paths) == 1 and isinstance(paths[0], BNode):
                inv = list(graph.objects(paths[0], SH.inversePath))
                if len(inv) == 1 and set(graph.predicates(paths[0], None)) == {SH.inversePath}:
                    inverse, rel = True, name(inv[0])
            elif len(paths) == 1:
                rel = name(paths[0])
            if rel is None or rel not in schema.relations:
                skipped.append(f"{where}: sh:path must be one relation of the schema, or [ sh:inversePath R ]")
                continue
            domain, rng = schema.relations[rel]
            here = f"{where}, path {'^' if inverse else ''}{rel}"
            if cls != (rng if inverse else domain):
                skipped.append(f"{here}: juuri constraints apply to the relation's {'range' if inverse else 'domain'} "
                               f"'{rng if inverse else domain}', not '{cls}'")
                continue
            props = set(graph.predicates(prop, None))
            markers = {p for p in props if str(p).endswith("/vocab/constraint")}  # juuri:constraint, under any base
            for p in sorted(props - known - markers, key=str):
                skipped.append(f"{here}: {p.n3(graph.namespace_manager)} is not supported")
            marker = {str(o) for p in markers for o in graph.objects(prop, p)}
            for value in graph.objects(prop, SH["class"]):
                if name(value) != (domain if inverse else rng):
                    skipped.append(f"{here}: sh:class {name(value)} differs from the declared "
                                   f"{'domain' if inverse else 'range'} '{domain if inverse else rng}'")
            items = found.setdefault(rel, [])
            for value in graph.objects(prop, SH.minCount):
                n = count(value)
                if inverse or n is None:
                    skipped.append(f"{here}: sh:minCount must be a whole number on a forward path")
                elif n > 0:
                    items.append(f"min:{n}")
            for value in graph.objects(prop, SH.maxCount):
                n = count(value)
                if n is None:
                    skipped.append(f"{here}: sh:maxCount must be a whole number")
                elif inverse and n == 1:
                    items.append("inverse_functional")
                elif inverse:
                    skipped.append(f"{here}: only sh:maxCount 1 is supported on an inverse path")
                elif n == 1 and "functional" in marker:
                    items.append("functional")
                else:
                    items.append(f"max:{n}")
            for value in graph.objects(prop, SH.disjoint):
                other = name(value)
                if inverse or other not in schema.relations:
                    skipped.append(f"{here}: sh:disjoint must name another relation, on a forward path")
                else:
                    items.append(f"exclusive:{other}")
    if strict and skipped:
        raise OntologyError("the shapes use constructs juuri cannot represent (pass strict=False to skip them):\n- "
                            + "\n- ".join(skipped[:20]) + (f"\n... and {len(skipped) - 20} more" if len(skipped) > 20 else ""))
    try:
        merged = schema.with_constraints({r: v for r, v in found.items() if v})
    except SchemaError as exc:
        raise OntologyError(f"the shapes do not fit the schema: {exc}") from exc
    return ShaclImport(merged, tuple(skipped))
