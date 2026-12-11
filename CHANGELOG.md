# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-10

Phase 2: the ontology layer (see `juuri-phase2-ontology.md`).

### Added

- Cardinality constraints `min:N` and `max:N`, checked by `TripleStore.validate()` with validity dates taken into account. Adds `ValidationReport` and `Violation`.
- Disjoint classes: `Schema(disjoint=[...])` and `Schema.are_disjoint()`.
- OWL 2 RL as the target profile. The Turtle export writes `owl:disjointWith`, `owl:maxCardinality` restrictions for `max:0` and `max:1`, and a `juuri:cardinality` annotation for the other bounds.
- Ontology import from Turtle with `import_turtle()`, using rdflib through the new `rdf` extra. It fails on unsupported constructs by default. `strict=False` skips them and lists each one. Adds `OntologyError` and `OntologyImport`.
- Schema versions: `Schema(version=...)`, recorded on every provenance record as `schema_version`, and `TripleStore.stale_sources()`.
- Class migrations: `rename_class()`, `merge_classes()` and `split_class()` on both `Schema` and `TripleStore`, plus `TripleStore.migrate()`. Each checks every fact first and changes nothing on failure.
- Ontology modules: `Module`, `Schema(modules=[...])`, `with_module()`, `without_module()` and `flatten()`. `TripleStore.load_module()` and `unload_module()` work at runtime without re-ingesting. Adds `ModuleUnload`.
- The `CORE` ontology module with `Entity`, `Agent`, `Event` and `Document`.
- Guided extraction:
  - The prompt lists the class hierarchy.
  - Output is constrained to the schema's names when the LLM has `complete_json()`. `OllamaLLM.complete_json()` uses Ollama structured outputs.
  - Opt-in relation slicing per chunk with `ingest(embedder=..., relations_per_chunk=N)`.
- Quarantine for triples that break the schema during `ingest`:
  - `quarantined()`, `release()`, `discard()` and `retry_quarantine()`.
  - Per-kind `on_violation` actions, including the `swap` and `keep_type` repairs.
  - `enforce_cardinality()` for `max:N` violations.
  - Adds `Quarantined` and `Provenance.repair`.
- Ontology learning: `ingest(learn=True)`, `suggest_ontology()`, `accept()`, `accept_relation()`, `accept_class()`, `dismiss_suggestion()` and `Schema.extend()`. Adds `Suggestion`.
- The `juuri` command line (also `python -m juuri`) for reviewing suggestions and the quarantine in a saved store.
- Entity linking:
  - Synonyms with `add_synonym()` and `synonyms()`, exported as `skos:altLabel`.
  - Scored candidates with `link()`.
  - `ingest(link=True)` links only clear matches. Ambiguous ones go to `link_reviews()` and are settled with `review_link()`.
  - Adds `Linker`, `LinkCandidate` and `LinkReview`.
- Rule inference for `transitive`, `symmetric`, `inverse` and `implies`, with dates taken into account:
  - Modes `off`, `auto` (incremental on add) and `manual`, through `TripleStore(inference=...)`, `set_inference()` and `infer()`.
  - Inferred triples are flagged, never saved, and can be dropped with `drop_inferred()`.
  - `is_inferred()` and `derivations()` show how a triple was inferred.
  - Adds `Derivation`, `InferenceStats` and `Provenance.inferred`.
- An `inferred` argument on `find()`, `history()` and `validate()`, and `include_inferred` on both exports.
- Ontology-aware retrieval:
  - `retrieve(classes=[...])` limits seeds to a class and its subclasses.
  - `weights` and `class_weights` order hits by priority for the token budget. Adds `Hit.priority`.
  - `subclasses=False` turns off the widening.
- `TripleStore.instances()`, `Schema.descendants()` and `Schema.sub_relations()`.
- Explanations: `TripleStore.explain()` returns an `Explanation` tree from a triple down to stated facts and their sources, optionally on an `as_of` day.
- `verify` explains every supported claim: `Claim.explanation`, `Claim.to_context()` and `Verification.to_context()` cite the inference chain. `Hits.as_of` records the retrieval day.
- Temporal class membership:
  - `add_membership()`, `memberships()`, `remove_membership()`, `classes_of()` and `is_member()`. Adds `Membership`.
  - `instances()`, query `"types"`, the `instances` op (which now accepts `as_of`) and `retrieve(classes=...)` count memberships on the `as_of` day.
- Succession hints on conflicts: `Conflict.succession`, `ends` and `suggested_end`.
- `TripleStore.end_fact()` closes an open period, recorded as `repair="ended"`.
- Two ways to declare an ontology in Python: `Ontology`, `Class` and `Relation` for class style, and `SchemaBuilder` for a fluent builder. Both build a `Schema` or a `Module`.
- Typed schema errors with fix hints: `SchemaViolation` and its subclasses `UndeclaredRelationError`, `UndeclaredClassError`, `MissingTypeError`, `DomainError`, `RangeError`, `TypeConflictError` and `DisjointClassError`. Each has `kind`, `reason`, `hint` and `details`. Adds `Schema.violation()`.
- SHACL: `Schema.to_shacl()` exports constraints as shapes, and `import_shacl()` reads shapes back as constraints, strict by default. Adds `ShaclImport` and `Schema.with_constraints()`.
- SPARQL subset: `TripleStore.sparql()` runs SELECT queries with basic graph patterns, `a` / `rdf:type`, `rdfs:label`, `DISTINCT` and `LIMIT`, over the Turtle export's IRIs. Adds `SparqlError`.
- `QueryResult.to_context()` lists rows that have bindings but no facts.
- Structured queries: `"types"` and `"subclasses"` on `match`, and a new `instances` op. Both are described in the `ask()` prompt, which now also lists the class hierarchy.

### Changed

- **Breaking:** `ingest` quarantines triples that break the schema instead of dropping them. Pass `on_violation="reject"` for the old behaviour.
- **Breaking:** constrained extraction output is on by default and needs Ollama 0.5 or later with `OllamaLLM`. Pass `constrained=False` on older servers.
- **Breaking:** saved files use format version 3, which adds `schema_version`, `repair`, the quarantine, link reviews and the inference mode. Files from 0.4.0 still load, but 0.4.0 cannot read the new files.
- `rename_class()`, `merge_classes()` and `split_class()` refuse a schema built from modules. Edit the module, or call `flatten()` first.
- `retry_quarantine()` relabels entries that still fail with their current problem.
- Citations show `[inferred]` for inferred facts.
- `add()`, `Schema.check()` and `release()` raise `SchemaViolation` subclasses instead of a plain `SchemaError`. They are still `SchemaError`, but `str()` of the error now ends with `Hint: ...`.
- `Claim.provenance` for a claim backed by an inferred fact holds the evidence of the stated facts behind it, not the inferred records.
- `retrieve(expand=[...])` also follows the relations that imply a listed relation. Pass `subclasses=False` for the old exact behaviour.

### Fixed

- `add()` no longer silently overwrites an entity's type when the subject and object are the same entity with two different types. It now raises `SchemaError`.
- `pyproject.toml` listed the `rdf` extra twice, which is invalid TOML.

## [0.4.0] - 2026-11-19

### Added

- `TripleStore.save()` and `TripleStore.load()`: the whole store as one JSON file, optionally gzipped, written atomically and checked on load.
- The MIT license and project metadata.

## [0.3.0] - 2026-11-19

### Added

- Temporal facts with `valid_from` and `valid_to`, `as_of` queries and `history()`.
- Source tracking with `sources()` and `remove_source()`, and re-ingest that replaces a source's facts.
- Entity resolution: `merge()`, `suggest_merges()` and `resolve_entities()`.
- Grounding checks with `verify()`.
- Traversals: `paths()`, `root_cause()` and `blast_radius()`.
- Louvain communities and cited community summaries.
- Text-to-query with `ask()` and structured queries with `query()`.
- Retrieval evaluation and settings tuning with `evaluate()` and `tune()`.
- Conflict detection from schema constraints, with temporal overlap, through `conflicts()`.
- Turtle/OWL export with provenance, and a `networkx` export.

## [0.1.0] - 2026-11-19

### Added

- `TripleStore` with interned strings, columnar triples and S/P/O indexes.
- `Schema` with classes, relations, subclasses and rules.
- LLM triple extraction through Ollama.
- Vector search for seed entities with k-hop expansion, and token-budgeted cited context.

[Unreleased]: https://github.com/kactlabs/juuri/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/kactlabs/juuri/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/kactlabs/juuri/releases/tag/v0.4.0
