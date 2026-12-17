# juuri

**Juuri** (pronounced "JooRi", Finnish for *root*): Knowledge Graphs for RAG. Nothing else.

[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue)](https://deepwiki.com/kactlabs/juuri)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/kactlabs/juuri)

```
pip install juuri
```

## Status

v0.5: the knowledge-graph RAG loop works end to end, with temporal facts, root-cause tracing, grounding checks, entity resolution, community summaries, text-to-query, retrieval evaluation, conflict detection, exports and saving to disk. The ontology layer now drives extraction, validation, reasoning and retrieval: guided extraction, a quarantine for triples that break the schema, ontology learning, entity linking, rule inference with explanations, class modules, Turtle/SHACL interop and a SPARQL subset. The API is early and may change.

| Step | What you get |
|---|---|
| Store | Typed (subject, predicate, object) triples, integer-interned strings, S/P/O indexes |
| Schema | Allowed classes, relations with domain/range, subclasses, rules, constraints, versions |
| Modules | A small core ontology plus modules you can load and unload at runtime |
| Extract | LLM triple extraction through Ollama, including dates when the text gives them |
| Provenance | Source, chunk ID, confidence and timestamp on every fact |
| Temporal | `valid_from` / `valid_to` on facts, "as of" queries, fact history |
| Re-ingest | Re-ingesting a named source replaces only that source's facts |
| Resolve | Merge names for the same entity (`sameAs`), with suggestions |
| Link | Synonyms, and scored linking of new mentions to existing entities, with review |
| Retrieve | Vector search for seed entities, then k-hop expansion |
| Traverse | Paths between entities, root-cause and blast-radius chains |
| Communities | Groups of linked entities with cited LLM summaries, for broad questions |
| Ask | Text-to-query: the LLM writes a structured query, juuri validates and runs it |
| Context | Token-budgeted prompt text with citations |
| Verify | Grounding check of an LLM answer against retrieved facts |
| Evaluate | Hit rate, coverage, precision and MRR against gold answers, plus settings tuning |
| Conflicts | Facts that contradict each other under schema constraints, with dates considered |
| Validate | Min/max cardinality per entity, with dates considered |
| Import | Ontology (schema) from Turtle / OWL |
| Export | Turtle / OWL, and a one-way `networkx` graph |
| Persist | `save()` / `load()` the whole store to one JSON file, checked on load |

## Quick start

Needs a running [Ollama](https://ollama.com) server with a chat model and an embedding model, for example:

```
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

```python
import juuri as jr

schema = jr.Schema(
    classes=["Player", "Team"],
    relations={
        "PLAYED_FOR": ("Player", "Team"),
        "CAPTAINED":  ("Player", "Team"),
    },
)

store = jr.TripleStore(schema=schema)

# text -> triples (each fact keeps its source, chunk, confidence, timestamp)
llm = jr.OllamaLLM("qwen2.5:7b-instruct")
store.ingest({"cricket.txt": "MS Dhoni captained Chennai Super Kings."}, llm=llm)

# embed entities, then retrieve
embedder = jr.OllamaEmbedder("nomic-embed-text")
store.embed(embedder)
hits = store.retrieve("Who led CSK?", embedder, seeds=1, hops=1)

# cited prompt text for your LLM
print(hits.to_context(tokens=2000))
```

```
FACTS:
- MS Dhoni CAPTAINED Chennai Super Kings [cricket.txt#0]

SOURCES:
[cricket.txt#0] MS Dhoni captained Chennai Super Kings.
```

## Using the pieces

**Triples and lookups**

```python
store = jr.TripleStore()
store.add("Dhoni", "PLAYED_FOR", "CSK", source="stats.csv", confidence=0.9)
list(store.find(obj="CSK"))                 # None is a wildcard
store.provenance("Dhoni", "PLAYED_FOR", "CSK")
```

Adding the same fact again from another source keeps one triple and adds a second provenance record.

**Declaring an ontology**

```python
class Cricket(jr.Ontology):                    # hand-written: classes as Python classes
    version = "v1"

    class Person(jr.Class): pass
    class Player(Person): pass                 # the Python base class is the parent
    class Team(jr.Class):
        disjoint_with = ["Person"]

    PLAYED_FOR = jr.Relation(Player, Team, max=3)
    LED = jr.Relation(Person, Team)
    CAPTAINED = jr.Relation(Player, Team, implies=LED, functional=True)

schema = Cricket.schema()
module = Cricket.module("cricket", requires=["core"])

schema = (jr.SchemaBuilder(version="v1")      # generated: a fluent builder
          .cls("Person").cls("Player", parent="Person").cls("Team", disjoint_with=["Person"])
          .relation("PLAYED_FOR", "Player", "Team", max=3)
          .relation("LED", "Person", "Team")
          .relation("CAPTAINED", "Player", "Team", implies="LED", functional=True)
          .build())
```

Both build an ordinary `Schema` (or a `Module`), so the two examples give the same schema as the dict form. `jr.Relation` and `SchemaBuilder.relation` take one rule (`transitive`, `symmetric`, `inverse=`, `implies=`) and any constraints (`functional`, `inverse_functional`, `exclusive=`, `min=`, `max=`). In the class style:

- A relation is named after its attribute, and `implies=`, `inverse=` and `exclusive=` take another `Relation` or a name.
- Classes from another layer are given as names. A class whose parent lives in another layer sets `parent = "Agent"`, and `label` renames a class.
- An `Ontology` subclass extends its base ontology.
- A class with two parents, a name declared twice and two rules on one relation raise `SchemaError`.

**Errors with fix hints**

```python
try:
    store.add("RCB", "PLAYED_FOR", "Kohli", "Team", "Player")
except jr.DomainError as e:
    e.reason    # "subject of 'PLAYED_FOR' must be 'Player', got 'Team'"
    e.hint      # "'PLAYED_FOR' takes Player -> Team. The subject and object look swapped: ..."
    e.details   # {'relation': 'PLAYED_FOR', 'expected': 'Player', 'actual': 'Team', 'subject': 'RCB', ...}
```

A triple that breaks the schema raises a `SchemaViolation` subclass. Each has `kind`, `reason`, `hint` and `details`. All of them are still `SchemaError` and `ValueError`, so existing `except` clauses keep working. `str(e)` is the reason followed by `Hint: ...`.

| Exception | kind | Example hint |
|---|---|---|
| `UndeclaredRelationError` | `undeclared_relation` | did you mean 'PLAYED_FOR'? |
| `UndeclaredClassError` | `undeclared_class` | did you mean 'Player'? |
| `MissingTypeError` | `missing_type` | pass subject_type / object_type the first time an entity appears |
| `DomainError`, `RangeError` | `domain`, `range` | the subject and object look swapped, or the type is more general than needed |
| `TypeConflictError` | `type_conflict` | use add_membership() for a narrower class, or migrate() |
| `DisjointClassError` | `disjoint` | probably a different entity with the same name |

`add()`, `Schema.check()` and `release()` raise them. `ingest` still quarantines instead of raising, with the same kinds.

**Schema guard**

With a schema, `add()` rejects undeclared relations and wrong subject or object types by raising `jr.SchemaError`. Pass types the first time an entity appears: `store.add("Dhoni", "PLAYED_FOR", "CSK", "Player", "Team")`. The type is remembered afterwards. Subclasses count as their parent class (`subclasses={"Batsman": "Player"}`).

Rules (`transitive`, `symmetric`, `implies:REL`, `inverse:REL`) are validated and stored. `verify` uses `symmetric`, `inverse` and `implies`, and all of them are written to the Turtle export. With inference switched on (see Inference), all four are applied to the stored facts.

Constraints (`functional`, `inverse_functional`, `exclusive:REL`, `min:N`, `max:N`) are a separate argument, `constraints=`. `conflicts()` checks the first three and `validate()` checks `min`/`max` (see below). `add()` does not reject facts that break them.

`disjoint=[("Person", "Team")]` declares classes that share no entities. Subclasses count as their parent, and a pair where one class is a subclass of the other raises `SchemaError`. Each entity in juuri has exactly one type, and `merge()` already refuses to merge entities of different types, so stored data cannot break a disjointness. The declaration is exported as `owl:disjointWith`, and `schema.are_disjoint(a, b)` lets your own code check it.

The target profile is OWL 2 RL, the OWL subset suited to rule-based reasoning in memory. Everything juuri exports stays inside it.

**Ingest**

`store.ingest(docs, llm, max_chars=2000, min_confidence=0.0, source=None)` accepts a string, a list of strings, or a dict `{source_name: text}`. Triples that break the schema go to the quarantine (see below), not the graph. If the text says when a fact was true, the LLM adds `valid_from` / `valid_to`. A triple with an unreadable date is skipped, not guessed. Output that is not valid JSON raises `jr.ExtractionError`. A failed Ollama call raises `jr.LLMError`. Any object with `complete(prompt) -> str` works as an LLM backend.

**Guided extraction**

```python
store.ingest(docs, llm)                                   # whole ontology, constrained output
store.ingest(docs, llm, embedder=embedder, relations_per_chunk=5)   # only the 5 closest relations per chunk
store.ingest(docs, llm, constrained=False)                # plain JSON mode
```

The prompt lists the class hierarchy (`Player (a kind of Person)`) and asks for the most specific class that fits each entity.

- **Constrained output (on by default).** If the LLM has `complete_json(prompt, json_schema)`, juuri passes a JSON Schema that limits `predicate` to the offered relation names and the types to the offered class names. `OllamaLLM` sends it as Ollama's `format` (structured outputs, Ollama 0.5 or later). An older Ollama rejects the request with `jr.LLMError`, and then you need `constrained=False`. A backend without `complete_json` uses `complete()`. The JSON Schema cannot say which types go with which relation, so every triple is still checked against the schema.
- **Slicing (off by default).** With `relations_per_chunk=N`, each chunk is embedded and offered only the N relations closest to it. Each relation is embedded once per `ingest` call as text like `Player played for Team`. The prompt then lists only the classes those relations need: their domain and range, the subclasses of those, and their parent classes. This saves tokens on a large ontology, but a fact whose relation was not offered is not extracted. A relation the model returns that was not offered is still kept if it passes the schema. Slicing needs `embedder`. An `embedder` without `relations_per_chunk` raises `ValueError`, as does a bad N, before anything is extracted or replaced.

**Retrieve**

`store.retrieve(query, embedder, seeds=3, hops=1, expand=None, direction="both", min_score=0.0)`

- `expand=["CAUSED_BY"]` follows only those relations.
- `direction` is `"out"`, `"in"` or `"both"`.
- Call `store.embed(embedder)` first, and again after adding facts about new entities.
- Any object with `embed(list_of_texts) -> list_of_vectors` works as an embedder.

**Ontology-aware retrieval**

```python
store.retrieve(q, embedder, classes=["Person"])            # seeds only from Person and its subclasses
store.retrieve(q, embedder, expand=["LED"])                # also follows CAPTAINED if CAPTAINED implies LED
store.retrieve(q, embedder, weights={"CAPTAINED": 2, "BORN_IN": 0},
               class_weights={"Player": 1.5})              # priorities for the token budget
store.instances("Player")                                  # Player entities, subclasses included
```

- A class always includes its subclasses. `classes=["Person"]` seeds from `Player` and `Bowler` entities too. With a schema, `expand` widens the same way to every relation that implies a listed one, directly or through a chain of `implies` rules. `subclasses=False` turns off both kinds of widening.
- `weights` (by predicate) and `class_weights` (by class) set a priority on each hit, shown in `Hit.priority`. The priority is the predicate's weight times the highest class weight of the subject or object. A class without a weight uses its nearest ancestor's, otherwise 1. Hits are sorted by priority, then hop, then seed score, so `to_context()` spends the token budget on high-priority facts first. A weight of 0 drops the fact. Without weights, the order is unchanged.

**Context**

`hits.to_context(tokens=2000, passages=True, count_tokens=None)` adds facts in rank order until the budget is used, then source passages with what is left. The default token count is a rough estimate of 1 token per 4 characters. Pass `count_tokens` with a real tokenizer for exact budgets.

**Re-ingest**

`ingest` with a source name replaces that source's earlier facts (`replace=True` is the default), so an edited document leaves no stale facts. A fact that another source also backs stays. All documents are extracted before anything is replaced, so a failed LLM call changes nothing. `store.sources()` lists sources and `store.remove_source(name)` deletes one. Facts added without a source are never removed, and a document ingested without a source name cannot be replaced.

**Traverse**

```python
store.root_cause("A")            # follow CAUSED_BY to the end of each branch
store.blast_radius("D")          # follow it backwards: what D led to
store.paths("A", "D", max_hops=4, predicates=["CAUSED_BY"])

for chain in store.root_cause("A"):
    print(chain.to_context("ROOT CAUSE CHAIN"))   # numbered, cited lines
```

Direction follows how triples are stored: `A CAUSED_BY B` means B is a cause of A, so `root_cause` walks subject to object. Each `Chain` has `.start`, `.end`, `.triples`, `.provenance`, `.cyclic` and `.truncated`. A cycle stops the walk with `cyclic=True` and means there is no single root cause.

**Verify**

```python
v = store.verify(answer, hits, llm)   # needs a schema
v.grounded                            # True only if every claim is supported
v.score                               # share of supported claims, or None if no claims
v.supported, v.unsupported, v.unchecked
```

```python
print(v.to_context())
# SUPPORTED: Dhoni LED CSK
#   - Dhoni LED CSK [inferred: CAPTAINED implies LED]
#     - Dhoni CAPTAINED CSK (valid 2008-01-01 to 2015-12-31) [ipl.txt#4]
# UNSUPPORTED: Ranchi NEAR Asia
v.claims[0].explanation                 # the chain as an Explanation tree
```

Each supported claim has an `explanation`, the chain from the claim down to stated facts. It includes the rule that matched the claim to a hit (when the match was not exact), then how that hit was inferred (see Inference), on the hits' `as_of` day. `claim.provenance` then holds the evidence of the stated facts at the bottom of the chain, so an inferred hit is cited by real sources. A hit that is no longer in the store (it changed after `retrieve`) gets no explanation, and keeps its own provenance.

The LLM lists the answer's claims and each one is matched against the retrieved facts, using the schema's `symmetric`, `inverse` and `implies` rules. `unchecked` means the claim uses a relation the schema does not declare. Invalid LLM output raises `jr.ExtractionError`. A true claim that retrieval did not return counts as unsupported.

**Entity resolution**

```python
store.suggest_merges()                 # candidates only, nothing is merged
store.merge("Dhoni", "MS Dhoni")       # alias -> canonical
store.resolve_entities()               # merges names identical after normalising
store.aliases("MS Dhoni")
```

After a merge, the alias name works in `add`, `find`, `paths`, `root_cause`, `blast_radius` and `verify`. Merging entities of different types raises `SchemaError`. `resolve_entities()` defaults to `min_score=1.0` on purpose: "Dhoni" and "MS Dhoni" score 0.9, and short names can match several different entities, so review those with `suggest_merges()` first. Pass `min_embedding` to `suggest_merges` to add suggestions from stored vectors.

**Synonyms and linking**

```python
store.add_synonym("Chennai Super Kings", "CSK", "Chennai")      # like skos:altLabel
store.link("Royal Challengers")                                # scored candidates, nothing changes
# [LinkCandidate(entity='Royal Challengers Bangalore', score=0.9, label=..., lexical=0.9, embedding=None, ...)]

store.ingest(docs, llm, link=True)                             # link new mentions to existing entities
store.ingest(docs, llm, link=jr.Linker(min_score=0.95), embedder=embedder)
for r in store.link_reviews():                                 # mentions juuri would not decide
    print(r.to_context())
# LINK? 'Delhi' [Team] in news.txt#0
#   0.90 Delhi Capitals (one name's words are all in the other)
#   0.90 Delhi Daredevils (one name's words are all in the other)
store.review_link("Delhi", "Delhi Capitals")                  # merge it, or review_link("Delhi") to keep it separate
```

A synonym is another name for an entity that works everywhere the name does, the same as an alias left by `merge()`. `add_synonym` refuses a name that is already another entity (use `merge`) or another entity's synonym. `synonyms(entity)` lists them. The Turtle export writes them as `skos:altLabel`.

`link()` and `ingest(link=...)` score each candidate entity on three signals: name similarity with the entity's name, the same with each of its synonyms, and, with an `embedder`, the cosine similarity between the mention and the entity's stored vector (call `embed()` first). The lexical score is the best name or synonym match. The final score is the lexical score, or the average of lexical and embedding when that is higher. An embedding can raise a name match but never links on its own: an embedding-only candidate scores at most 0.5 and only shows up for review. Entities of a different type are never candidates.

With `link=True`, a new mention is linked only if the best candidate scores at least `min_score` (0.92) and beats the next one by at least `min_margin` (0.1). The mention becomes a synonym of that entity. A name whose words are all in another, like "Royal Challengers" for "Royal Challengers Bangalore" (0.9), therefore needs embedding support to link. A close spelling such as "Mumbai Indian" links on its own. Anything less certain is stored as its own entity, never merged silently, and listed by `link_reviews()` with its scored candidates and chunks. `review_link(mention, entity)` merges it, and `review_link(mention)` keeps it separate. Reviews are saved with the store and removed with their source. Linking is off by default, and an exact name or synonym always wins. Linking compares each new mention with every entity, so it is slow on very large graphs.

**Temporal facts**

```python
store.add("Dhoni", "CAPTAINED", "CSK", valid_from="2008", valid_to="2015")
store.add("Dhoni", "CAPTAINED", "RPS", valid_from="2016", valid_to="2017")

list(store.find("Dhoni", "CAPTAINED", as_of="2016-06-01"))   # RPS only
store.history("Dhoni")                                       # each fact with its periods
hits = store.retrieve("Who did Dhoni captain?", embedder, as_of="2016-06-01")
```

- Dates are `"YYYY"`, `"YYYY-MM"`, `"YYYY-MM-DD"`, an int year or a `date`. A partial `valid_from` means the start of the period and a partial `valid_to` means its end, so `valid_to="2015"` is 2015-12-31. Both ends are inclusive and `None` is open.
- The dates live on the provenance record, so each source can give its own period. The same fact from two sources with different periods stays one triple with both periods.
- `as_of` must be a full date. A fact with dated evidence is valid if one of its periods contains the day. A fact with no dated evidence is kept unless you pass `include_undated=False`.
- `as_of` works in `find`, `retrieve`, `paths`, `root_cause`, `blast_radius`, `communities`, `conflicts`, `query` and both exports.
- `to_context()` prints the periods, for example `(valid 2008-01-01 to 2015-12-31)`.
- This stores periods only. A newer fact does not close an earlier period automatically. `conflicts()` points out the likely cases (see Conflicts), and `end_fact()` closes one when you confirm it.

**Class membership over time**

```python
store.add_membership("Kohli", "Captain", valid_from="2013", valid_to="2021")   # Captain is a subclass of Player
store.classes_of("Kohli", as_of="2015-06-01")      # ['Captain', 'Person', 'Player']
store.is_member("Kohli", "Captain", as_of="2022-01-01")                        # False
store.instances("Captain", as_of="2015-06-01")     # ['Kohli']
store.query({"op": "match", "patterns": [{"subject": "?p", "predicate": "PLAYED_FOR", "object": "?t"}],
             "types": {"?p": "Captain"}, "as_of": "2015-06-01"})
```

An entity's type (`type_of`) does not change over time, and it is still what the schema checks facts against. A membership adds a narrower class, a subclass of that type, for a period. Dates work as in `add()`. `classes_of`, `is_member`, `instances`, query `"types"`, the `instances` query op and `retrieve(classes=...)` count a membership when it holds on their `as_of` day. Without `as_of`, a membership at any time counts. `memberships(entity)` lists them, and `remove_membership(entity, m)` deletes one.

- Memberships with a `source` are removed with `remove_source`. `merge` moves them to the kept entity.
- Class migrations rename them. A migration they would no longer fit raises `SchemaError`, and nothing changes.
- `unload_module` moves a membership up to the nearest class that remains, and drops it when that is the entity's type itself.
- `save`/`load` keep them. The Turtle export does not include them.

**Communities and broad questions**

```python
store.communities(min_size=2, resolution=1.0)            # groups of linked entities
store.summarize_communities(llm)                         # a cited summary for each
print(store.global_context("Tell me about the Bangalore team", embedder, llm, k=3, tokens=2000))
```

Communities come from a pure-Python Louvain algorithm, with any group that is not connected inside itself split afterwards. It is not Leiden, and there is one flat level, not a hierarchy. Direction and relation names are ignored, and several facts between the same pair add weight. Summaries are cached by the exact facts they cover, so an unchanged community is not sent to the LLM again. A community larger than `max_facts` (default 60) is summarised from its first facts only, and `global_context` says so.

**Ask (text-to-query)**

```python
result = store.ask("Which team did Dhoni captain in 2016?", llm)   # needs a schema
result.query                  # the validated query that ran, with graph entity names
result.rows                   # for "match": bindings plus the facts and provenance behind them
result.chains                 # for root_cause, blast_radius and paths
print(result.to_context(tokens=2000))
```

The LLM writes a small JSON query. juuri checks it against the schema, links entity names to real graph entities, and runs it. The LLM never writes code. `store.query(spec)` runs the same JSON directly. There are four operations:

```python
{"op": "match", "patterns": [{"subject": "Dhoni", "predicate": "CAPTAINED", "object": "?team"},
                             {"subject": "?player", "predicate": "PLAYED_FOR", "object": "?team"}],
 "as_of": "2010-05-01", "limit": 50}
{"op": "root_cause",   "entity": "Login timeout", "relation": "CAUSED_BY"}
{"op": "blast_radius", "entity": "Disk full",     "relation": "CAUSED_BY"}
{"op": "paths", "source": "Login timeout", "target": "Disk full", "predicates": ["CAUSED_BY"]}
```

Two more forms work with classes. A match can add `"types": {"?p": "Player"}`, so `?p` only binds to Player entities (subclasses included, unless `"subclasses": false`). `{"op": "instances", "class": "Team"}` lists a class's entities. The `ask()` prompt lists the class hierarchy and both forms.

A term starting with `?` is a variable. Unknown keys, undeclared relations, relation variables and partial dates raise `jr.QueryError`. A name that matches no entity raises `QueryError`, and so does a name that matches several, with the candidates listed. It never guesses. There is no OR, NOT or counting. Check the output of `ask` for your own model: a wrong query that is still valid runs and returns wrong rows.

**SPARQL subset**

```python
result = store.sparql("""
    SELECT ?player ?team WHERE {
        ?player rel:PLAYED_FOR ?team .
        ?player a class:Player .
        ?captain rel:CAPTAINED ?team .
        ?captain rdfs:label "MS Dhoni"
    } LIMIT 10
""")
result.rows[0].bindings       # {'?player': 'Jadeja', '?team': 'CSK'}
print(result.to_context())    # the facts behind the rows, cited
```

`sparql()` runs a SELECT over the graph with the IRIs of the Turtle export, so queries written against an export also work here. Pass the same `base` as `to_turtle()`. The built-in prefixes are `rel:`, `class:` and `entity:` under that base (entity names percent-encoded, e.g. `entity:MS%20Dhoni`), plus `rdf:` and `rdfs:`. `PREFIX` declares more.

- Supported: `PREFIX`, `SELECT [DISTINCT] ?vars` or `*`, `WHERE { ... }` with triple patterns separated by `.`, and `LIMIT`.
- `?x a class:Player` (or `rdf:type`) includes subclasses and memberships.
- `?x rdfs:label "MS Dhoni"` finds an entity by name or synonym, and `?x rdfs:label ?name` binds its name.
- `as_of=` limits facts and memberships to one day. With inference on, inferred facts match too.
- Anything else raises `jr.SparqlError` (a `QueryError`) with what is not supported. That includes `FILTER`, `OPTIONAL`, `UNION`, `ORDER BY`, aggregates, property paths, blank nodes, `ASK`/`CONSTRUCT`, and variables in place of a relation or class. Nothing is silently ignored.
- The result is the same `QueryResult` as `query()`, with each row's facts and provenance.

**Evaluate retrieval**

```python
cases = [{"question": "Who led CSK?",
          "triples": [["MS Dhoni", "CAPTAINED", "Chennai Super Kings"]],
          "as_of": "2010-05-01"}]                          # as_of is optional
ev = store.evaluate(embedder, cases, seeds=2, hops=1)
print(ev.summary())
for run in store.tune(embedder, cases, {"hops": [0, 1, 2], "seeds": [1, 3]}):   # best first
    print(run.params, run.coverage, run.precision)
```

Metrics are hit rate, coverage (recall), precision, mean reciprocal rank, and context coverage (how many gold facts survive the `to_context` token budget). Gold facts that are not in the graph at all are counted separately, so an ingestion miss is not blamed on retrieval. Precision is low by design, because retrieval returns neighbouring facts. `tune` sorts by coverage, then hit rate, then fewest context tokens. With few cases many settings tie, so read the other columns before trusting the top row.

**Inference**

```python
store = jr.TripleStore(schema=schema, inference="auto")   # or store.set_inference("auto")
store.add("Ranchi", "PART_OF", "Jharkhand", "Place", "Place")
store.add("Jharkhand", "PART_OF", "India")
list(store.find("Ranchi", "PART_OF"))          # includes ('Ranchi', 'PART_OF', 'India')
store.is_inferred("Ranchi", "PART_OF", "India")              # True
store.derivations("Ranchi", "PART_OF", "India")
# [Derivation(rule='transitive', relation='PART_OF', parents=(('Ranchi', 'PART_OF', 'Jharkhand'), ('Jharkhand', 'PART_OF', 'India')))]
list(store.find(inferred=False))               # stated facts only

print(store.explain("Asia", "HAS_PART", "Ranchi").to_context())
# - Asia HAS_PART Ranchi [inferred: HAS_PART is the inverse of PART_OF]
#   - Ranchi PART_OF Asia [inferred: PART_OF is transitive]
#     - Ranchi PART_OF India [inferred: PART_OF is transitive]
#       - Ranchi PART_OF Jharkhand [geo.txt#0]
#       - Jharkhand PART_OF India (valid from 2000-01-01) [geo.txt#1]
#     - India PART_OF Asia [atlas.csv]

store.set_inference("manual"); store.ingest(docs, llm); store.infer()   # bulk load, then one pass
store.set_inference("off")                     # drops every inferred triple
```

The schema's rules are applied as stored, inferred triples: `transitive`, `symmetric`, `inverse:REL` (both ways) and `implies:REL`. You choose when.

| Mode | Behaviour |
|---|---|
| `"off"` (default) | Nothing is inferred. |
| `"auto"` | Computed now and kept up to date. Adding a fact fires only the rules it touches. Removing, merging, retyping, `remove_source`, `unload_module` and schema changes recompute everything. |
| `"manual"` | Computed by `set_inference("manual")` and each `infer()`. An addition sets `inference_stale`. A removal or rewrite drops the inferred triples until the next `infer()`, so stale inferences never outlive their parents. |

Inferred triples are kept apart from stated ones. Their provenance records have `inferred=True` and no source, and citations show them as `[inferred]`. They are never saved: `save()` writes stated facts and the mode, and `load()` recomputes them. `drop_inferred()` removes them at any time. A triple that is also stated keeps only its stated evidence, but `derivations()` still lists how the rules reach it, up to 3 per triple.

- **Dates.** An inferred triple holds while its parents hold. `implies`, `inverse` and `symmetric` copy the parent's periods. A `transitive` step keeps only the overlap of both parents' periods, and nothing is inferred if they never overlap. A parent without dates counts as always valid. `find(as_of=...)` and `history()` use these periods.
- **Schema.** An inference that breaks a relation's domain or range is skipped and counted in `InferenceStats.skipped`. An example is a `symmetric` rule on a relation whose domain and range differ. A `transitive` cycle does not produce `A PART_OF A`.
- **Explanations.** `explain(s, p, o, as_of=None)` returns an `Explanation` tree. A stated fact is a leaf with its provenance. An inferred one names its rule and explains each parent the same way. `facts()` lists the stated facts it rests on, `evidence()` their records, and `depth` the number of inferred steps. The first derivation stored for a triple always comes from parents that existed before it, so the chain always reaches stated facts. With `as_of`, only derivations whose parents all hold on that day are used. A triple that does not hold then raises `ValueError`, and an unknown one raises `KeyError`.
- **Who sees them.** `find`, `history`, `retrieve`, `query`/`ask`, `verify`, `conflicts` and `validate` include inferred triples. Pass `inferred=False` to `find`, `history` or `validate` to leave them out. Traversals (`paths`, `root_cause`, `blast_radius`) and `communities` follow stated facts only, because inferred edges are shortcuts along the same chains. The exports leave them out unless `include_inferred=True`. `enforce_cardinality` only moves stated facts.

**Conflicts**

```python
schema = jr.Schema(
    classes=["Person", "Team", "City"],
    relations={"BORN_IN": ("Person", "City"), "CAPTAINED": ("Person", "Team"),
               "MANAGES": ("Person", "Team"), "COACHES": ("Person", "Team")},
    constraints={"BORN_IN": "functional",              # one object per subject
                 "CAPTAINED": "inverse_functional",    # one subject per object
                 "MANAGES": ["exclusive:COACHES"]},    # cannot both hold for the same pair
)
for conflict in store.conflicts():     # also: as_of, include_undated, relations, cross_source_only, limit
    print(conflict.to_context())
```

Two facts conflict only if their validity periods overlap, so captaining one team until 2015 and another from 2016 is fine. If either fact has no dated evidence, the conflict is reported with `undated=True`, meaning the facts may not overlap. Each side carries its provenance, and `conflict.cross_source` is true when the two sides share no source. juuri reports conflicts but does not decide which side is right.

A common false conflict is a fact whose end the text never gave: "captained CSK from 2008" and "captained RPS 2016 to 2017". When the overlap only exists because one fact is open-ended and the other starts later, the conflict has `succession=True`, `ends` (the open fact) and `suggested_end` (the day before the later one starts). It prints `(probably a succession: ...)`. Nothing is changed automatically. `store.end_fact(*c.ends, c.suggested_end)` closes the open period. It sets `valid_to` on the fact's open records and marks them `repair="ended"`. Entity names are compared as stored, so merge variants such as `Chennai` and `Chennai, India` first.

**Cardinality**

```python
schema = jr.Schema(
    classes=["Person", "Team", "City"],
    relations={"BORN_IN": ("Person", "City"), "CAPTAINED": ("Person", "Team")},
    constraints={"BORN_IN": ["min:1", "max:1"],    # every Person has exactly one
                 "CAPTAINED": "max:1"},            # at most one team at a time
)
report = store.validate()      # also: as_of, include_undated, relations, limit
report.ok                      # True if nothing was found
for v in report:
    print(v.kind, v.entity, v.relation, v.count, v.at)
print(report.to_context(tokens=2000))
```

Cardinality is checked in a separate pass, not on insert. A `min` cannot be judged while facts are still arriving. A `max` depends on dates: captaining CSK until 2015 and RPS from 2016 is one team at a time, so `max` counts the objects that hold on the same day and `v.at` gives the first such day. A fact with no dated evidence counts as holding every day, and a violation that relies on one has `undated=True`. `min` applies to every typed entity of the relation's domain class or its subclasses. The check is closed-world: a missing fact counts as absent, as in SHACL. In OWL, by contrast, a missing fact is only unknown. `max:0` and `max:1` are exported as `owl:maxCardinality` restrictions on the domain class. OWL 2 RL does not allow `min` or a larger `max`, so those are not exported.

**Quarantine and repairs**

```python
store.ingest(docs, llm)                              # violations are quarantined, not dropped
store.ingest(docs, llm, on_violation={"domain": "swap", "range": "swap",
                                      "disjoint": "keep_type", "undeclared_relation": "reject"})
store.ingest(docs, llm, on_violation="reject")       # drop every violation, as before

for q in store.quarantined(kind="domain"):           # also: source, predicate, entity
    print(q.to_context())                            # QUARANTINED #3 (domain): CSK [Team] PLAYED_FOR Kohli [Person] ...
store.release(3)                                     # into the graph, if it now fits
store.release(4, object_type="City")                 # with corrections
store.discard(5)
store.load_module(awards); store.retry_quarantine()  # release what the new schema accepts
store.enforce_cardinality(keep="confidence")         # move facts above a max:N into quarantine
```

A triple that breaks the ontology during `ingest` is kept in a separate quarantine. Nothing else reads it: `find`, `retrieve`, `paths`, `verify`, `query`, `validate` and the exports only see the graph. Each entry has a stable `id`, the triple and types as extracted, a `kind`, a `reason`, and one provenance record per extraction, so the same bad triple from three chunks is one entry. The chunk text is kept for review. `remove_source` and re-ingesting a source remove that source's entries. `save`/`load` keep the quarantine.

| Kind | Meaning | Actions |
|---|---|---|
| `undeclared_relation` | the predicate is not in the schema | quarantine, reject |
| `undeclared_class` | a type is not in the schema | quarantine, reject |
| `missing_type` | an entity has no type, given or known | quarantine, reject |
| `domain` | the subject's type does not fit the relation | quarantine, reject, swap |
| `range` | the object's type does not fit the relation | quarantine, reject, swap |
| `type_conflict` | the entity is already typed differently | quarantine, reject, keep_type |
| `disjoint` | ... and the two classes are disjoint | quarantine, reject, keep_type |
| `cardinality` | moved by `enforce_cardinality()` | |

- `swap` stores the triple with subject and object reversed, which fixes a common extraction mistake, but only if the reversed triple fits.
- `keep_type` uses the entity's known type instead of the extracted one, but only if the triple then fits.
- A repair that does not fit quarantines the triple. A repaired fact records how it was repaired in `Provenance.repair` (`"swap"` or `"keep_type"`). Released ones record `"review"` or `"retry"`.
- `release(id, ...)` takes corrected `subject`, `predicate`, `obj`, `subject_type` or `object_type`. `subject_type=None` uses the entity's known type. If the triple still breaks the schema, it raises `SchemaError` and stays in quarantine.
- `retry_quarantine()` releases every entry the current schema accepts, for example after `load_module` added the missing relation. It skips `cardinality` entries, which would break the same max again.
- Cardinality is still not checked on insert (see Cardinality). `enforce_cardinality(keep=..., relations=None, as_of=None, include_undated=False)` keeps the N best facts of each `max:N` violation and moves the rest, with all their provenance, to quarantine. `keep` is `"confidence"` (then the most recently recorded), `"newest"` or `"oldest"`. By default it only acts on proven violations, so undated facts are never moved. A `min` violation is not repaired, because juuri will not make up a missing fact.
- `add()` is unchanged: it raises `SchemaError` and quarantines nothing. Quarantined names are stored as they were at quarantine time. `release` resolves later merges.

**Ontology learning**

```python
store.ingest(docs, llm, learn=True)          # the LLM may propose new relation and class names
for s in store.suggest_ontology(min_support=3, min_sources=1):
    print(s.to_context())
# RELATION CAPTAINED: seen in 4 chunk(s) from 2 source(s)
#   proposed: Person -> Team
#   seen as: Person -> Team x4, Player -> Team x4
store.accept(s)                              # use the proposal, if s.ready
store.accept_relation("CAPTAINED", "Person", "Team")
store.accept_class("Town", parent="City")
store.dismiss_suggestion("relation", "COACHED_BY")
```

Constrained output limits the LLM to the schema's names, so by default it can never propose anything new. `ingest(learn=True)` opens the vocabulary and adds a prompt rule (from `prompts/learn.txt`) that allows a new `UPPER_SNAKE_CASE` relation or `CamelCase` class only when no listed one fits. Those triples are quarantined as `undeclared_relation` or `undeclared_class`, so `learn=True` refuses an `on_violation` that rejects those kinds.

- `suggest_ontology()` groups those quarantine entries by name and counts **support**: the number of distinct chunks the name appears in. A name is suggested once it reaches `min_support` chunks (default 3) from `min_sources` sources (default 1). Nothing changes until you accept.
- A relation suggestion proposes as domain the closest declared class shared by every subject type seen, and the same for the range. A class suggestion proposes as parent the closest class shared by the classes the relations expected where it was used, so `Town` seen as the object of `BORN_IN` (range `City`) is proposed under `City`.
- `s.needs` lists undeclared classes a relation depends on. `s.ready` is false until those are accepted, or when no shared class exists. `accept(s)` then raises, and you call `accept_relation` or `accept_class` with your own values.
- Accepting adds the name with `Schema.extend()`, checks every fact, and releases the quarantined triples that now fit, with `repair="retry"`. Triples that still break the schema stay, relabelled with their new problem. In a schema built from modules, accepted names go into a module called `learned`, which requires the modules whose classes it uses.
- `dismiss_suggestion` discards the entries. Nothing remembers the dismissal, so text that uses the name again builds a new suggestion.
- Names are grouped exactly as the LLM wrote them, so `PLAYED_IN` and `played_in` are two suggestions.

**Command line**

```
juuri suggest graph.json --min-support 3
juuri accept-relation graph.json CAPTAINED --domain Person --range Team
juuri accept-class graph.json Town --parent City
juuri dismiss graph.json relation COACHED_BY
juuri quarantine graph.json --kind domain
juuri release graph.json 12 --object-type City
juuri discard graph.json 13
```

The `juuri` command (also `python -m juuri`) reviews a store saved with `save()`. Commands that change it write it back to the same file atomically. Errors print one line and exit with status 1.

**Versioning and migration**

```python
schema = jr.Schema(classes=[...], relations={...}, version="v1")   # any label, juuri does not order them
store = jr.TripleStore(schema=schema)
store.add(...)                                   # each provenance record stores schema_version="v1"

store.rename_class("Team", "Club", version="v2")                 # schema and entity types
store.merge_classes(["Team", "Org"], "Group", version="v2")
store.split_class("Person", {"Dhoni": "Player", "Ella": "Coach"}, version="v2")
store.migrate(new_schema, classes={"Team": "Club"}, entities={"CSK": "Franchise"})   # any other change
store.stale_sources()                            # sources with facts added under another version
```

Each fact's evidence records the `version` of the schema it was added under. `stale_sources()` lists the sources to re-ingest after the ontology changes. Re-ingesting replaces the old evidence, and so does adding the same evidence again.

`migrate()` checks every stored fact against the new schema before changing anything. If any fact breaks it, `SchemaError` lists the facts and the store stays as it was. Migration retypes entities but does not rewrite facts, and it leaves `schema_version` on old evidence unchanged, because those facts were extracted under the old ontology.

- `rename_class(old, new)`: `new` must not exist yet. Use `merge_classes` to combine two existing classes.
- `merge_classes(classes, into)`: relations, subclasses and disjoint pairs are rewritten to use `into`. It refuses to merge disjoint classes, or classes with different parent classes.
- `split_class(old, assign)`: the new classes become subclasses of `old`, so every relation that accepted `old` still accepts them. Entities not in `assign` keep `old`.
- `Schema.rename_class`, `Schema.merge_classes` and `Schema.split_class` return a new schema without touching a store.
- A relation that is renamed or removed is not migrated. `migrate()` reports the facts that use it.

**Ontology modules**

```python
cricket = jr.Module(
    "cricket",
    classes=["Player", "Team", "Match"],
    subclasses={"Player": "Agent", "Team": "Agent", "Match": "Event"},
    relations={"PLAYED_FOR": ("Player", "Team"), "PLAYED_IN": ("Player", "Match")},
    requires=["core"],
)
schema = jr.Schema([], {}, modules=[jr.CORE, cricket])   # base layer, then modules in order
store = jr.TripleStore(schema=schema)

store.load_module(awards)                         # at runtime, every fact stays
result = store.unload_module("awards")            # SchemaError if facts still need it
result = store.unload_module("awards", drop_facts=True)
result.removed, result.retyped                    # facts deleted, {entity: (old class, new class)}
```

`jr.CORE` is the minimal core ontology juuri ships. Nothing uses it unless you load it.

| Class | Parent | Meaning |
|---|---|---|
| `Entity` | | anything the graph talks about |
| `Agent` | `Entity` | something that acts: a person, team, company or program |
| `Event` | `Entity` | something that happens: a match, an incident, a release |
| `Document` | `Entity` | a text the facts come from or refer to |

Its relations are `PARTICIPATED_IN` (Agent → Event), `AUTHORED_BY` (Document → Agent) and `MENTIONS` (Document → Entity). `Agent`, `Event` and `Document` are disjoint.

A `Module` takes the same arguments as `Schema`, plus a name and the modules it `requires`. A schema stacks modules on its own classes and relations, which form the base layer. The schema's `classes`, `relations` and other attributes show the combined result.

- A module may only use classes and relations from the base, from itself, and from modules it requires, directly or through them. It may only give a parent class to classes it declares. These rules mean removing a module can never break another one.
- Two layers may declare the same class or relation if they agree on it. It stays while any layer still has it. If they disagree on a relation's domain or range, a rule or a parent class, `SchemaError` names both layers. Constraints on one relation from several layers are combined.
- Missing required modules, duplicate names and require cycles raise `SchemaError`.

`load_module` keeps every fact and type. `unload_module` needs no re-ingest. It retypes each entity whose class goes away to the nearest parent class that remains, so a `Player` becomes an `Agent` when `cricket` is removed. Facts that would then break the schema make it fail with nothing changed, unless `drop_facts=True` deletes them. A module that another loaded module requires cannot be removed. Removed facts and the old types are not kept anywhere, so loading the module again does not restore them.

`Schema.with_module`, `without_module` and `flatten` return new schemas. `rename_class`, `merge_classes` and `split_class` refuse a schema built from modules, because they cannot tell which layer to change. Change the module, or call `flatten()` first. `save`/`load` keep the modules. The Turtle export writes the combined ontology, so `import_turtle` gives back a schema without modules.

**Save and load**

```python
store.save("graph.json")                    # a name ending in .gz is gzipped
store = jr.TripleStore.load("graph.json")   # the schema comes from the file
store.save("small.json.gz", include_embeddings=False)   # vectors are most of a large file
```

The file holds the schema, facts, provenance and dates, entity types, merged aliases, chunk text, entity vectors and cached community summaries, so a loaded store answers queries the same as the saved one. Re-ingest, merges and `ask()` keep working after a load.

- It is JSON, not pickle, so loading a file cannot run code, and you can read or diff it. Output is deterministic.
- Saving is atomic: the file is written to a temporary name and moved into place, so a failed save leaves an existing file as it was. A new file is readable by its owner only (mode 0600).
- The file format is version 3. Version 2 added `schema_version` to each provenance record, and version 3 added `repair` and the quarantine. Version 1 and 2 files still load, with those fields empty. Older juuri releases cannot read newer files.
- `load` checks the whole file before it builds a store. A damaged or hand-edited file raises `jr.PersistenceError`, as does a file written by a newer juuri. This includes facts that break the schema, an entity with the wrong type and aliases that point at nothing. Nothing is repaired or guessed. A missing file raises `FileNotFoundError`.
- Without vectors, call `embed()` again after loading.
- It saves the whole store each time. It does not append, and it is not safe for two processes writing the same file.
- A saved file is plain text of your data. Anyone who can read it can read your facts and source text.

**Import an ontology**

```python
result = jr.import_turtle("onto.ttl")            # or data="...turtle text...", needs: pip install juuri[rdf]
store = jr.TripleStore(schema=result.schema)

result = jr.import_turtle("onto.ttl", strict=False)
result.skipped                                   # one line per construct that was not imported
result.data_triples                              # individuals and facts in the file, not read
```

Only the ontology is read. Individuals, facts and provenance in the file are counted in `data_triples` and not loaded. A file written by `to_turtle()` reads back to a schema with the same classes, relations, rules, constraints and disjoint classes.

| Turtle / OWL | juuri |
|---|---|
| `owl:Class`, `rdfs:Class` | class |
| `rdfs:subClassOf` a named class | subclass (one parent) |
| `owl:ObjectProperty` with one `rdfs:domain` and one `rdfs:range` | relation |
| `owl:TransitiveProperty`, `owl:SymmetricProperty`, `owl:inverseOf`, `rdfs:subPropertyOf` | rules (one per relation) |
| `owl:FunctionalProperty`, `owl:InverseFunctionalProperty`, `owl:propertyDisjointWith` | constraints |
| `owl:Restriction` with `owl:maxCardinality`, `owl:minCardinality` or `owl:cardinality`, on the relation's domain class | `max:N` / `min:N` |
| `owl:disjointWith`, `owl:AllDisjointClasses` | disjoint |

A single `owl:versionInfo` on the ontology becomes the schema's `version`. Names come from the `rdfs:label` if there is exactly one. Otherwise juuri uses the last part of the IRI. Comments, `rdfs:seeAlso`, `rdfs:isDefinedBy` and `owl:versionInfo` are ignored.

By default, anything else makes the import fail with `jr.OntologyError`, and the error lists every unsupported construct. Examples are `owl:imports`, `owl:equivalentClass`, `owl:someValuesFrom`, property chains, datatype properties, a relation without exactly one domain and range, and a class with a second parent. `strict=False` skips each of these and records it in `skipped`. A skipped construct is left out, never approximated. For example, a second parent class is dropped, while the first parent by name is kept. An `owl:inverseOf` that does not fit because the relation already has a rule is stored on the other relation when that one is free. A result that is not a valid schema, such as a subclass cycle or two classes with the same name, raises `OntologyError` even with `strict=False`. `OntologyError` is a subclass of `SchemaError`.

**SHACL shapes**

```python
print(schema.to_shacl())                                 # constraints as SHACL (Turtle)
result = jr.import_shacl(schema, data=shapes_ttl)        # or path=..., needs: pip install juuri[rdf]
store = jr.TripleStore(schema=result.schema)
jr.import_shacl(schema, path="shapes.ttl", strict=False).skipped
```

SHACL is another way to write juuri's constraints. Shapes become ordinary constraints on a copy of the schema, so `validate()` and `conflicts()` check them.

| juuri | SHACL |
|---|---|
| `min:N` / `max:N` on R | `sh:targetClass <domain of R>` with `sh:property [ sh:path R ; sh:minCount / sh:maxCount N ]` |
| `functional` on R | the same with `sh:maxCount 1` and `juuri:constraint "functional"` |
| `inverse_functional` on R | `sh:targetClass <range of R>` with `[ sh:path [ sh:inversePath R ] ; sh:maxCount 1 ]` |
| `exclusive:S` on R | `[ sh:path R ; sh:disjoint S ]` |

Classes and relations are matched by `rdfs:label` or the end of their IRI, so `to_shacl()` output reads back under any base. A shape must target a relation's domain class, or its range on an inverse path. That is where juuri attaches constraints. `sh:class` is accepted when it names the declared range. Other targets and constraints make the import fail with `jr.OntologyError`, and the error lists them. Examples are `sh:targetNode`, `sh:datatype`, `sh:closed`, `sh:pattern`, `sh:or` and `sh:node`. `strict=False` skips them and lists each one in `skipped`. Constraints that clash with the schema's own, such as two different `max` values, raise `OntologyError`. In a schema built from modules, the shapes go into a module called `shapes`. juuri does not run SHACL itself: `validate()` and `conflicts()` check the imported constraints, and you can give the exported shapes to a SHACL engine.

**Export**

```python
store.to_turtle("graph.ttl", base="https://data.acme.com/kg/")   # OWL 2 vocabulary, loads in Protégé
g = store.to_networkx()          # networkx.MultiDiGraph, needs: pip install juuri[networkx]
```

The Turtle file contains the schema as an ontology (classes, subclasses, relations with domain and range, transitive, symmetric, inverse and implies rules, functional constraints, `max:0`/`max:1` restrictions, disjoint classes, the schema version as `owl:versionInfo`), the entities, merged aliases and synonyms as `owl:sameAs` and `skos:altLabel`, and the facts. With `include_provenance=True` (the default) each evidence record becomes an `rdf:Statement` with its source, chunk, confidence, dates and recording time, which you can query in SPARQL. `min:N` and `max:N` above 1 are outside OWL 2 RL, so they are written as a `juuri:cardinality` annotation, which OWL tools ignore and `import_turtle` reads back. The output is deterministic. In the networkx graph each fact is an edge keyed by its predicate, with `sources`, `chunks`, `confidence`, `periods` and `provenance` attributes. Both exports are copies, and both accept `as_of`.

## Limitations

- The store lives in memory while you use it. `save()` and `load()` write and read the whole thing, so a big graph is slow to save and load, and there is no incremental or multi-process storage.
- Vector search compares the query with every entity. There is no ANN index.
- Only entities are embedded, not edges.
- Merges and source removals rebuild the store, and `suggest_merges` compares every pair within a type, so they are slow on large graphs.
- `verify` applies rules one step at a time and ignores time, so retrieve with `as_of` first. With inference on, retrieved hits already include chained, dated inferences.
- Inference handles `transitive`, `symmetric`, `inverse` and `implies` only. There are no property chains. Removing or rewriting facts recomputes every inferred triple.
- Constraints are checked on demand by `conflicts()` and `validate()`, and exported to OWL where OWL 2 RL allows it, but never enforced by `add()`.
- Community detection is Louvain, not Leiden, and untested on large graphs.
- Ollama is the only built-in backend.

## Roadmap

See `juuri-base.md` for the design notes and the v0.1 to v0.3 roadmap.
