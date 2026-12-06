"""Chunking and LLM triple extraction."""

import json
from importlib import resources
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .retrieve import cosine
from .schema import Schema
from .temporal import parse_date


class ExtractionError(ValueError):
    """Raised when the LLM output cannot be parsed into triples."""


_REQUIRED = ("subject", "subject_type", "predicate", "object", "object_type")


def load_prompt(name: str) -> str:
    return resources.files("juuri").joinpath("prompts", f"{name}.txt").read_text(encoding="utf-8")


def chunk_text(text: str, max_chars: int = 2000) -> Iterator[str]:
    """Split text on blank lines into chunks of at most max_chars where possible."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    current = ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        while len(para) > max_chars:
            if current:
                yield current
                current = ""
            yield para[:max_chars]
            para = para[max_chars:]
        if current and len(current) + len(para) + 2 > max_chars:
            yield current
            current = ""
        current = f"{current}\n\n{para}" if current else para
    if current:
        yield current


def slice_classes(schema: Schema, relations: Sequence[str]) -> List[str]:
    """The classes a prompt needs for `relations`.

    That is each relation's domain and range, every subclass of those (an
    entity can have a more specific class), and every parent class, so the
    hierarchy shown in the prompt is complete.
    """
    wanted = set()
    for name in relations:
        for end in schema.relations[name]:
            wanted |= {c for c in schema.classes if schema.is_a(c, end)}
    for cls in list(wanted):
        while cls in schema.subclasses:
            cls = schema.subclasses[cls]
            wanted.add(cls)
    return sorted(wanted)


def build_prompt(text: str, schema: Schema, relations: Optional[Sequence[str]] = None, learn: bool = False) -> str:
    """The extraction prompt for one chunk. relations: only offer these (default: all).

    learn=True also allows new relation and class names, for ontology learning.
    """
    names = sorted(schema.relations) if relations is None else sorted(relations)
    unknown = [n for n in names if n not in schema.relations]
    if unknown:
        raise ValueError(f"undeclared relations: {unknown}")
    classes = sorted(schema.classes) if relations is None else slice_classes(schema, names)
    class_lines = "\n".join(
        f"- {c} (a kind of {schema.subclasses[c]})" if c in schema.subclasses else f"- {c}" for c in classes
    )
    relation_lines = "\n".join(f"- {n}: {schema.relations[n][0]} -> {schema.relations[n][1]}" for n in names)
    extra = load_prompt("learn").rstrip("\n") if learn else ""
    return load_prompt("extract").format(classes=class_lines, relations=relation_lines, text=text, extra_rules=extra)


def output_schema(schema: Schema, relations: Optional[Sequence[str]] = None, learn: bool = False) -> Dict[str, Any]:
    """A JSON Schema for the extraction reply, with predicates and types limited to the vocabulary.

    It cannot say which types go with which relation, so parse_triples()
    still checks every triple against the schema. learn=True keeps the
    shape but allows any predicate and type names.
    """
    names = sorted(schema.relations) if relations is None else sorted(relations)
    classes = sorted(schema.classes) if relations is None else slice_classes(schema, names)
    text = {"type": "string"}
    class_field = text if learn else {"type": "string", "enum": classes}
    predicate_field = text if learn else {"type": "string", "enum": names}
    return {
        "type": "object",
        "properties": {
            "triples": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject": text,
                        "subject_type": class_field,
                        "predicate": predicate_field,
                        "object": text,
                        "object_type": class_field,
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "valid_from": text,
                        "valid_to": text,
                    },
                    "required": ["subject", "subject_type", "predicate", "object", "object_type", "confidence"],
                },
            }
        },
        "required": ["triples"],
    }


def relation_text(name: str, domain: str, rng: str) -> str:
    """The text embedded for a relation when slicing, e.g. "Person played for Team"."""
    return f"{domain} {name.replace('_', ' ').lower()} {rng}"


class RelationSlicer:
    """Picks the relations most similar to each chunk, by embedding.

    Relation texts are embedded once, on first use. Ties keep name order.
    """

    def __init__(self, schema: Schema, embedder, per_chunk: int) -> None:
        if isinstance(per_chunk, bool) or not isinstance(per_chunk, int) or per_chunk < 1:
            raise ValueError("relations_per_chunk must be a whole number >= 1")
        if embedder is None:
            raise ValueError("relations_per_chunk needs an embedder")
        self.schema = schema
        self.embedder = embedder
        self.per_chunk = per_chunk
        self.names = sorted(schema.relations)
        self._vectors: Optional[List[List[float]]] = None

    def _embed(self, texts: List[str]) -> List[List[float]]:
        vectors = self.embedder.embed(texts)
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ExtractionError(f"embedder returned {len(vectors) if isinstance(vectors, list) else 'no'} vectors for {len(texts)} texts")
        return vectors

    def pick(self, chunks: List[str]) -> List[List[str]]:
        """The relation names to offer for each chunk."""
        if not chunks:
            return []
        if self.per_chunk >= len(self.names):
            return [list(self.names) for _ in chunks]
        if self._vectors is None:
            self._vectors = self._embed([relation_text(n, *self.schema.relations[n]) for n in self.names])
        picked = []
        for vector in self._embed(chunks):
            ranked = sorted(range(len(self.names)), key=lambda i: (-cosine(vector, self._vectors[i]), self.names[i]))
            picked.append(sorted(self.names[i] for i in ranked[: self.per_chunk]))
        return picked


def parse_triples(raw: str, schema: Schema, check: bool = True) -> List[Dict[str, Any]]:
    """Parse LLM output. Triples that violate the schema are dropped, unless check=False.

    Malformed items (missing fields, bad confidence or dates) are always dropped.

    Raises ExtractionError if the output is not valid JSON of the expected shape.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"LLM output is not valid JSON: {exc}") from exc
    if isinstance(data, dict):
        if all(k in data for k in _REQUIRED):
            data = [data]  # a single bare triple
        else:
            # Wrapped list, e.g. {"triples": [...]}.
            lists = [v for v in data.values() if isinstance(v, list)]
            if len(lists) != 1:
                raise ExtractionError("LLM output is an object without a single list of triples")
            data = lists[0]
    if not isinstance(data, list):
        raise ExtractionError("LLM output is not a list")
    triples = []
    for item in data:
        if not isinstance(item, dict) or any(not isinstance(item.get(k), str) or not item[k].strip() for k in _REQUIRED):
            continue
        triple = {k: item[k].strip() for k in _REQUIRED}
        try:
            conf = float(item.get("confidence", 1.0))
        except (TypeError, ValueError):
            continue
        triple["confidence"] = min(max(conf, 0.0), 1.0)
        try:
            triple["valid_from"] = parse_date(item.get("valid_from"))
            triple["valid_to"] = parse_date(item.get("valid_to"), end=True)
        except ValueError:
            continue  # unreadable date: skip the triple instead of guessing
        if triple["valid_from"] and triple["valid_to"] and triple["valid_from"] > triple["valid_to"]:
            continue
        if check and schema.diagnose(triple["subject_type"], triple["predicate"], triple["object_type"]) is not None:
            continue
        triples.append(triple)
    return triples


def extract_triples(
    text: str,
    schema: Schema,
    llm,
    max_chars: int = 2000,
    slicer: Optional[RelationSlicer] = None,
    constrained: bool = True,
    check: bool = True,
    learn: bool = False,
) -> List[Dict[str, Any]]:
    """Run LLM extraction over every chunk of text and return valid triples.

    check=False also returns triples that break the schema, for quarantine.
    learn=True lets the LLM propose new relation and class names (use with check=False).

    slicer: offer each chunk only the relations it picks (default: all).
    constrained: use llm.complete_json() with output_schema() when the
        backend has it, otherwise llm.complete().
    Each triple gets "relations_offered": the relation names in its prompt.
    """
    chunks = list(chunk_text(text, max_chars))
    slices = slicer.pick(chunks) if slicer is not None else [None] * len(chunks)
    use_json = constrained and callable(getattr(llm, "complete_json", None)) and bool(schema.relations)
    out: List[Dict[str, Any]] = []
    for index, (chunk, offered) in enumerate(zip(chunks, slices)):
        prompt = build_prompt(chunk, schema, offered, learn)
        raw = llm.complete_json(prompt, output_schema(schema, offered, learn)) if use_json else llm.complete(prompt)
        for triple in parse_triples(raw, schema, check):
            triple["relations_offered"] = tuple(offered) if offered is not None else tuple(sorted(schema.relations))
            triple["chunk"] = chunk
            triple["chunk_index"] = index
            out.append(triple)
    return out
