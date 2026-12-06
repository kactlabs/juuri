# Juuri Phase 2 — Ontology Improvements (1FS32)

## 1 — The task

**What should Juuri's phase 2 add so that its ontology layer goes from a schema that checks data to an ontology that drives extraction, validation, reasoning and retrieval?**

---

## 4 — The four main areas

- **A. Modelling:** How expressive should the ontology layer be?
- **B. Ingestion:** How should the ontology shape what gets extracted and stored?
- **C. Reasoning and retrieval:** How should the ontology make RAG answers better?
- **D. API, interop and performance:** How do developers use it, how does it connect to other tools, and how does it scale?

---

## 16 — Requirements (phase 1)

### A. Modelling
1. Which OWL constructs should come next: cardinality, disjoint classes, functional properties, property chains?
2. Should Juuri import ontologies (Turtle/OWL in), not just export them?
3. How does an ontology change without breaking the triples already stored?
4. How are ontologies built in layers, with a small core plus modules that can be plugged in?

### B. Ingestion
5. How does the schema get into the LLM extraction prompt?
6. What happens to a triple that breaks the ontology: reject it, quarantine it, or repair it?
7. Can Juuri suggest new classes or relations from text for a human to approve?
8. How do extracted mentions get linked to the ontology's canonical terms, beyond `sameAs`?

### C. Reasoning and retrieval
9. Should inference be stored up front, computed when a query runs, or chosen by the user?
10. How does the ontology steer retrieval and k-hop expansion?
11. How is an inferred fact explained?
12. How do the existing temporal and provenance metadata work with the ontology rules?

### D. API, interop and performance
13. How do developers declare an ontology in Python?
14. Which standards should Juuri speak: SHACL, a SPARQL subset, OWL round-trip?
15. How do reasoning and the class indexes perform at scale in memory?
16. How is correctness and speed proven?

---

## 32 — Deeper questions (phase 2)

### A1. Expressiveness
1. Should OWL 2 RL be the target profile, since it suits rule-based reasoning in memory?
2. Are cardinality violations caught when a triple is inserted, or in a separate validation pass?

### A2. Import
3. Which formats come first: Turtle, OWL/XML, JSON-LD, or a Juuri-native YAML?
4. When an import uses constructs Juuri doesn't support, does it warn, skip them, or fail?

### A3. Versioning
5. Should every triple record the ontology version it was checked against?
6. Is there a migration helper for renaming, splitting or merging a class?

### A4. Layering
7. Should Juuri ship a minimal core ontology (Entity, Event, Document, Agent)?
8. Can modules be loaded and unloaded at runtime without ingesting the data again?

### B5. Guided extraction
9. Does each chunk get the whole ontology in its prompt, or only the relevant slice to save tokens?
10. Should extraction use schema-constrained JSON output so predicates stay inside the vocabulary?

### B6. Violations
11. Should quarantined triples be a separate store that can be queried and reviewed?
12. Should each violation type (domain, range, disjointness, cardinality) get its own repair strategy?

### B7. Ontology learning
13. How many times must a candidate class or relation appear before Juuri suggests it?
14. Is review done through the API only, or through a CLI as well?

### B8. Linking
15. Should linking combine embeddings, labels and synonyms (`skos:altLabel`)?
16. Are ambiguous matches scored and shown to the user rather than merged silently?

### C9. Inference mode
17. Should inference be incremental, updating only what a new triple affects?
18. Should asserted and inferred triples be stored separately so inference can be rebuilt or dropped?

### C10. Ontology-aware retrieval
19. Should a query for a class expand automatically to all of its subclasses?
20. Can the token budget be weighted by class or predicate priority?

### C11. Explanation
21. Should every inferred triple store the rule and the parent triples that produced it?
22. Can `juuri.verify` cite the inference chain when it grounds an LLM answer?

### C12. Temporal + ontology
23. Can a class membership or relation be valid only for a time window?
24. How are two facts handled when each is valid, but at different times?

### D13. Developer API
25. Should ontologies be declared with a fluent builder, Python classes in the style of dataclasses, or both?
26. Should violations raise typed exceptions that include fix hints?

### D14. Standards
27. Should Juuri support SHACL shapes as an alternative way to write constraints?
28. Should it offer a small SPARQL subset next to the Structured Query Engine?

### D15. Performance
29. Should Juuri add an `rdf:type` class index alongside the S/P/O indexes?
30. What memory and speed targets should Juuri meet at 1M and 10M triples with reasoning switched on?

### D16. Proof
31. Should Juuri ship an OWL 2 RL conformance test suite for the reasoner?
32. Should benchmarks cover both LUBM (for reasoning) and KG-RAG retrieval quality (MRR, hit rate), compared against RDFLib and Owlready2?

---

## Suggested starting point

Start with **B5, B6 and C11**: extraction guided by the ontology, a quarantine store for triples that break it, and explanations for inferred facts. They change answer quality the most, and they build directly on the schema and verify modules Juuri already has.
