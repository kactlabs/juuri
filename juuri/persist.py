"""Saving and loading a TripleStore as one JSON file (gzipped if the name ends in .gz).

The file holds everything the store needs to carry on where it left off:
the schema, triples, provenance and validity dates, entity types, merged
aliases, chunk text, entity embeddings and cached community summaries.
Indexes are rebuilt on load. JSON is used on purpose: loading a file can
never run code, and the file can be read and diffed by hand.
"""

import base64
import binascii
import gzip
import json
import os
import stat
import sys
import tempfile
import zlib
from array import array
from pathlib import Path
from typing import Any, Dict, List, Union

from .provenance import Provenance
from .infer import MODES as INFERENCE_MODES
from .link import LinkCandidate, LinkReview
from .membership import Membership
from .quarantine import KINDS, REPAIRS, Quarantined
from .schema import Schema, SchemaError
from .temporal import parse_date

FORMAT = "juuri-store"
VERSION = 3  # 2 added schema_version to provenance records, 3 added repair and the quarantine

_REQUIRED = (
    "schema", "terms", "triples", "provenance", "types", "aliases",
    "chunks", "chunk_sources", "embeddings", "summaries", "summary_embeddings",
)

PathLike = Union[str, "os.PathLike[str]"]


class PersistenceError(ValueError):
    """Raised when a file is not a valid juuri store file, or comes from a newer juuri."""


# ---------------------------------------------------------------- writing

def _pack(vector) -> str:
    """A vector as base64 of little-endian float64, so it round-trips exactly."""
    values = array("d", vector)
    if sys.byteorder == "big":
        values.byteswap()
    return base64.b64encode(values.tobytes()).decode("ascii")


def _pack_record(r: Provenance) -> list:
    return [r.source, r.chunk_id, r.confidence, r.timestamp, r.valid_from, r.valid_to, r.schema_version, r.repair]


def dump(store, include_embeddings: bool = True) -> Dict[str, Any]:
    """The store as plain data. Nothing is written."""
    from . import __version__

    # inferred triples and records are never saved: they are rebuilt on load
    keep = [i for i in range(len(store)) if store._stated(i)]
    return {
        "format": FORMAT,
        "version": VERSION,
        "juuri_version": __version__,
        "schema": None if store.schema is None else store.schema.to_dict(),
        "terms": [store._terms.string(i) for i in range(len(store._terms))],
        "triples": [[store._s[i], store._p[i], store._o[i]] for i in keep],
        "provenance": [
            [_pack_record(r) for r in store._prov.get(i, ()) if not r.inferred]
            for i in keep
        ],
        "inference": store._inference,
        "memberships": {
            e: [[m.cls, m.valid_from, m.valid_to, m.source] for m in store.memberships(e)]
            for e in sorted(store._memberships) if store._memberships[e]
        },
        "types": dict(store._types),
        "aliases": [list(pair) for pair in sorted(set(store._aliases.values()))],
        "chunks": dict(store._chunks),
        "chunk_sources": dict(store._chunk_source),
        "embeddings": {k: _pack(v) for k, v in store._emb.items()} if include_embeddings else {},
        "summaries": dict(store._summaries),
        "summary_embeddings": {k: _pack(v) for k, v in store._summary_emb.items()} if include_embeddings else {},
        "quarantine": [
            {"id": q.id, "triple": list(q.triple), "subject_type": q.subject_type, "object_type": q.object_type,
             "kind": q.kind, "reason": q.reason, "provenance": [_pack_record(r) for r in q.provenance]}
            for _, q in sorted(store._quarantine.items())
        ],
        "quarantine_next": store._quarantine_next,
        "link_reviews": [
            {"mention": r.mention, "mention_type": r.mention_type, "chunks": list(r.chunks), "sources": list(r.sources),
             "candidates": [[c.entity, c.score, c.label, c.lexical, c.embedding, c.reason] for c in r.candidates]}
            for _, r in sorted(store._link_reviews.items())
        ],
    }


def write(path: PathLike, data: Dict[str, Any]) -> None:
    """Write `data` to `path` atomically.

    The bytes are fully prepared first, then written to a temporary file in
    the same folder and moved into place, so a failure or crash leaves any
    existing file untouched. A new file is readable by its owner only (0600).
    An existing file keeps its permissions.
    """
    path = Path(path)
    raw = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=6, mtime=0)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------- reading

def read(path: PathLike) -> Dict[str, Any]:
    """Read and parse a store file. Raises PersistenceError if it is not JSON, FileNotFoundError if missing."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":  # gzip magic, so the file name does not matter
        try:
            raw = gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as exc:
            raise PersistenceError(f"{path} is a damaged gzip file: {exc}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PersistenceError(f"{path} is not a juuri store file: {exc}") from exc
    return data


def _fail(message: str) -> "PersistenceError":
    return PersistenceError(message)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _str_map(value: object, label: str) -> Dict[str, str]:
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise _fail(f"'{label}' must map strings to strings")
    return value


def _unpack(text: object, label: str) -> List[float]:
    if not isinstance(text, str):
        raise _fail(f"{label} must be a base64 string")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise _fail(f"{label} is not valid base64: {exc}") from exc
    if len(raw) % 8:
        raise _fail(f"{label} is not a whole number of float64 values")
    values = array("d")
    values.frombytes(raw)
    if sys.byteorder == "big":
        values.byteswap()
    return values.tolist()


def _vectors(value: object, label: str) -> Dict[str, List[float]]:
    if not isinstance(value, dict):
        raise _fail(f"'{label}' must be an object")
    return {k: _unpack(v, f"{label}[{k!r}]") for k, v in value.items()}


def _record(rec: object, where: str, file_version: int) -> Provenance:
    fields = ["source", "chunk_id", "confidence", "timestamp", "valid_from", "valid_to"]
    if file_version >= 2:
        fields.append("schema_version")
    if file_version >= 3:
        fields.append("repair")
    if not isinstance(rec, (list, tuple)) or len(rec) != len(fields):
        raise _fail(f"{where} must be [{', '.join(fields)}]")
    source, chunk, conf, stamp, valid_from, valid_to = rec[:6]
    schema_version = rec[6] if file_version >= 2 else None
    if schema_version is not None and (not isinstance(schema_version, str) or not schema_version.strip()):
        raise _fail(f"{where}: schema_version must be a non-empty string or null")
    repair = rec[7] if file_version >= 3 else None
    if repair is not None and repair not in REPAIRS:
        raise _fail(f"{where}: repair must be null or one of {list(REPAIRS)}, got {repair!r}")
    for label, value in (("source", source), ("chunk_id", chunk)):
        if value is not None and not isinstance(value, str):
            raise _fail(f"{where}: {label} must be a string or null")
    if conf is not None and (isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1):
        raise _fail(f"{where}: confidence must be a number from 0 to 1 or null")
    if not isinstance(stamp, str):
        raise _fail(f"{where}: timestamp must be a string")
    for label, value in (("valid_from", valid_from), ("valid_to", valid_to)):
        if value is None:
            continue
        try:
            ok = isinstance(value, str) and parse_date(value) == value
        except ValueError:
            ok = False
        if not ok:
            raise _fail(f"{where}: {label} must be a YYYY-MM-DD date or null, got {value!r}")
    if valid_from and valid_to and valid_from > valid_to:
        raise _fail(f"{where}: valid_from {valid_from} is after valid_to {valid_to}")
    return Provenance(source, chunk, conf, stamp, valid_from, valid_to, schema_version, repair)


def restore(cls, data: Any):
    """Build a store of class `cls` from parsed file data. Checks everything before trusting it."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise _fail("not a juuri store file (missing format marker)")
    version = data.get("version")
    if not _is_int(version) or version < 1:
        raise _fail(f"invalid format version {version!r}")
    if version > VERSION:
        raise _fail(f"file format version {version} is newer than this juuri supports ({VERSION}): upgrade juuri to read it")
    required = list(_REQUIRED) + (["quarantine", "quarantine_next"] if version >= 3 else [])
    missing = [k for k in required if k not in data]
    if missing:
        raise _fail(f"file is missing sections: {missing}")

    schema = None
    if data["schema"] is not None:
        try:
            schema = Schema.from_dict(data["schema"])
        except SchemaError as exc:
            raise _fail(f"invalid schema: {exc}") from exc

    terms = data["terms"]
    if not isinstance(terms, list) or not all(isinstance(t, str) and t for t in terms):
        raise _fail("'terms' must be a list of non-empty strings")
    triples, provenance = data["triples"], data["provenance"]
    if not isinstance(triples, list) or not isinstance(provenance, list) or len(triples) != len(provenance):
        raise _fail("'triples' and 'provenance' must be lists of the same length")

    types = _str_map(data["types"], "types")
    if schema is None and types:
        raise _fail("file has entity types but no schema")
    if schema is not None:
        unknown = sorted({t for t in types.values() if t not in schema.classes})
        if unknown:
            raise _fail(f"entity types not in the schema: {unknown}")
    aliases = data["aliases"]
    if not isinstance(aliases, list) or not all(
        isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(x, str) and x.strip() for x in p) for p in aliases
    ):
        raise _fail("'aliases' must be a list of [alias, canonical] pairs")

    records: List[List[Provenance]] = []
    for i, recs in enumerate(provenance):
        if not isinstance(recs, list):
            raise _fail(f"provenance[{i}] must be a list")
        records.append([_record(r, f"provenance[{i}][{j}]", version) for j, r in enumerate(recs)])
    chunks = _str_map(data["chunks"], "chunks")
    chunk_sources = _str_map(data["chunk_sources"], "chunk_sources")
    summaries = _str_map(data["summaries"], "summaries")
    embeddings = _vectors(data["embeddings"], "embeddings")
    summary_embeddings = _vectors(data["summary_embeddings"], "summary_embeddings")

    store = cls(schema=schema)
    for i, triple in enumerate(triples):
        if not isinstance(triple, (list, tuple)) or len(triple) != 3 or not all(_is_int(x) and 0 <= x < len(terms) for x in triple):
            raise _fail(f"triples[{i}] must be three term numbers from 0 to {len(terms) - 1}")
        tid = store._insert(terms[triple[0]], terms[triple[1]], terms[triple[2]])
        if tid != i:
            raise _fail(f"triples[{i}] repeats triples[{tid}]")
        store._prov[tid] = records[i]
    entities = set(store.entities())
    for entity in sorted(types):
        if entity not in entities:
            raise _fail(f"'types' names '{entity}', which is in no fact")
    for entity in sorted(embeddings):
        if entity not in entities:
            raise _fail(f"'embeddings' has a vector for '{entity}', which is in no fact")
    if schema is not None:
        for entity in sorted(entities):
            if entity not in types:
                raise _fail(f"entity '{entity}' has no type, but the file has a schema")
        for i in range(len(store)):
            s_, p_, o_ = store.get(i)
            try:
                schema.check(types[s_], p_, types[o_])
            except SchemaError as exc:
                raise _fail(f"fact {(s_, p_, o_)} breaks the schema: {exc}") from exc
    seen_alias: Dict[str, str] = {}
    for alias, canonical in aliases:
        key = " ".join(alias.split()).casefold()
        if key in seen_alias and seen_alias[key] != canonical:
            raise _fail(f"alias '{alias}' maps to both '{seen_alias[key]}' and '{canonical}'")
        seen_alias[key] = canonical
        if canonical not in entities:
            raise _fail(f"alias '{alias}' points at '{canonical}', which is in no fact")
        if alias in entities:
            raise _fail(f"alias '{alias}' is also an entity with its own facts")
    for alias, canonical in aliases:
        if " ".join(canonical.split()).casefold() in seen_alias:
            raise _fail(f"alias '{alias}' points at '{canonical}', which is itself an alias")
    for chunk_id in chunk_sources:
        if chunk_id not in chunks:
            raise _fail(f"'chunk_sources' names chunk '{chunk_id}', which has no text")
    store._types = dict(types)
    # Same key as TripleStore.canonical(): the name with spacing and case ignored.
    store._aliases = {" ".join(a.split()).casefold(): (a, c) for a, c in aliases}
    store._chunks = dict(chunks)
    store._chunk_source = dict(chunk_sources)
    store._emb = embeddings
    store._summaries = dict(summaries)
    store._summary_emb = summary_embeddings
    if version >= 3:
        store._quarantine, store._quarantine_next = _quarantine(data["quarantine"], data["quarantine_next"], schema, version)
        store._link_reviews = _link_reviews(data.get("link_reviews", []))
    store._memberships = _memberships(data.get("memberships", {}), store, schema)
    mode = data.get("inference", "off")
    if mode not in INFERENCE_MODES:
        raise _fail(f"'inference' must be one of {list(INFERENCE_MODES)}, got {mode!r}")
    if mode != "off":
        store.set_inference(mode)
    return store


def _memberships(entries: object, store, schema) -> Dict[str, List[Membership]]:
    if not isinstance(entries, dict):
        raise _fail("'memberships' must map entities to lists")
    if entries and schema is None:
        raise _fail("file has memberships but no schema")
    out: Dict[str, List[Membership]] = {}
    for entity, items in entries.items():
        base = store._types.get(entity)
        if base is None:
            raise _fail(f"memberships name '{entity}', which has no type")
        if not isinstance(items, list):
            raise _fail(f"memberships['{entity}'] must be a list")
        for j, item in enumerate(items):
            where = f"memberships['{entity}'][{j}]"
            if not isinstance(item, list) or len(item) != 4:
                raise _fail(f"{where} must be [class, valid_from, valid_to, source]")
            cls, start, end, source = item
            if not isinstance(cls, str) or cls not in schema.classes or cls == base or not schema.is_a(cls, base):
                raise _fail(f"{where}: {cls!r} is not a subclass of the entity's type '{base}'")
            for label, value in (("valid_from", start), ("valid_to", end)):
                try:
                    ok = value is None or (isinstance(value, str) and parse_date(value) == value)
                except ValueError:
                    ok = False
                if not ok:
                    raise _fail(f"{where}: {label} must be a YYYY-MM-DD date or null")
            if start and end and start > end:
                raise _fail(f"{where}: valid_from is after valid_to")
            if source is not None and (not isinstance(source, str) or not source):
                raise _fail(f"{where}: source must be a non-empty string or null")
            out.setdefault(entity, []).append(Membership(cls, start, end, source))
    return out


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _link_reviews(entries: object) -> Dict[str, LinkReview]:
    if not isinstance(entries, list):
        raise _fail("'link_reviews' must be a list")
    reviews: Dict[str, LinkReview] = {}
    for i, entry in enumerate(entries):
        where = f"link_reviews[{i}]"
        keys = {"mention", "mention_type", "chunks", "sources", "candidates"}
        if not isinstance(entry, dict) or set(entry) != keys:
            raise _fail(f"{where} must have exactly the keys {sorted(keys)}")
        mention = entry["mention"]
        if not isinstance(mention, str) or not mention.strip():
            raise _fail(f"{where}: mention must be a non-empty string")
        if entry["mention_type"] is not None and not isinstance(entry["mention_type"], str):
            raise _fail(f"{where}: mention_type must be a string or null")
        for label in ("chunks", "sources"):
            if not isinstance(entry[label], list) or not all(isinstance(x, str) for x in entry[label]):
                raise _fail(f"{where}: {label} must be a list of strings")
        candidates = []
        for j, c in enumerate(entry["candidates"] if isinstance(entry["candidates"], list) else [None]):
            ok = (isinstance(c, list) and len(c) == 6 and isinstance(c[0], str) and _number(c[1])
                  and (c[2] is None or isinstance(c[2], str)) and _number(c[3])
                  and (c[4] is None or _number(c[4])) and isinstance(c[5], str))
            if not ok:
                raise _fail(f"{where}.candidates[{j}] must be [entity, score, label, lexical, embedding, reason]")
            candidates.append(LinkCandidate(*c))
        key = " ".join(mention.split()).casefold()
        if key in reviews:
            raise _fail(f"{where}: a second review for '{mention}'")
        reviews[key] = LinkReview(mention, entry["mention_type"], tuple(candidates),
                                  tuple(entry["chunks"]), tuple(entry["sources"]))
    return reviews


def _quarantine(entries: object, next_id: object, schema, version: int):
    if schema is None and entries:
        raise _fail("file has quarantined triples but no schema")
    if not isinstance(entries, list):
        raise _fail("'quarantine' must be a list")
    if not _is_int(next_id) or next_id < 1:
        raise _fail("'quarantine_next' must be a whole number >= 1")
    items: Dict[int, Quarantined] = {}
    for i, entry in enumerate(entries):
        where = f"quarantine[{i}]"
        keys = {"id", "triple", "subject_type", "object_type", "kind", "reason", "provenance"}
        if not isinstance(entry, dict) or set(entry) != keys:
            raise _fail(f"{where} must have exactly the keys {sorted(keys)}")
        qid, triple = entry["id"], entry["triple"]
        if not _is_int(qid) or not 1 <= qid < next_id or qid in items:
            raise _fail(f"{where}: id must be a unique number from 1 to {next_id - 1}")
        if not isinstance(triple, list) or len(triple) != 3 or not all(isinstance(x, str) and x for x in triple):
            raise _fail(f"{where}: triple must be three non-empty strings")
        for label in ("subject_type", "object_type"):
            if entry[label] is not None and not isinstance(entry[label], str):
                raise _fail(f"{where}: {label} must be a string or null")
        if entry["kind"] not in KINDS:
            raise _fail(f"{where}: unknown kind {entry['kind']!r}")
        if not isinstance(entry["reason"], str):
            raise _fail(f"{where}: reason must be a string")
        recs = entry["provenance"]
        if not isinstance(recs, list) or not recs:
            raise _fail(f"{where}: provenance must be a non-empty list")
        items[qid] = Quarantined(
            qid, tuple(triple), entry["subject_type"], entry["object_type"], entry["kind"], entry["reason"],
            tuple(_record(r, f"{where}.provenance[{j}]", version) for j, r in enumerate(recs)),
        )
    return items, next_id
