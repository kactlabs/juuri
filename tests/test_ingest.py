import pytest

from juuri import ExtractionError, TripleStore

from conftest import FakeLLM, triple

GOOD = triple("Ann", "PLAYS_FOR", "Reds", "Person", "Team")
SWAPPED = triple("Reds", "PLAYS_FOR", "Ann", "Team", "Person")
UNKNOWN_REL = triple("Ann", "LOVES", "Reds", "Person", "Team")


def test_ingest_stores_valid_triples_with_source(store):
    assert store.ingest("text", FakeLLM([GOOD]), source="doc1") == 1
    assert store.sources() == ["doc1"]
    assert store.provenance("Ann", "PLAYS_FOR", "Reds")[0].chunk_id == "doc1#0"


def test_prompt_lists_the_class_hierarchy_and_relations(store):
    llm = FakeLLM([])
    store.ingest("text", llm)
    prompt = llm.prompts[0]
    assert "PLAYS_FOR" in prompt and "Player" in prompt and "Person" in prompt


def test_violations_are_quarantined_by_default(store):
    assert store.ingest("text", FakeLLM([GOOD, SWAPPED, UNKNOWN_REL])) == 1
    kinds = sorted(q.kind for q in store.quarantined())
    assert kinds == ["domain", "undeclared_relation"]
    assert list(store.find("Reds", "PLAYS_FOR")) == []


def test_reject_policy_drops_violations(store):
    store.ingest("text", FakeLLM([SWAPPED]), on_violation="reject")
    assert store.quarantined() == []
    assert len(store) == 0


def test_swap_repair_stores_flipped_triple(store):
    assert store.ingest("text", FakeLLM([SWAPPED]), on_violation={"domain": "swap"}) == 1
    assert list(store.find("Ann", "PLAYS_FOR", "Reds"))
    assert store.provenance("Ann", "PLAYS_FOR", "Reds")[0].repair == "swap"
    assert store.quarantined() == []


def test_release_and_discard(store):
    store.ingest("text", FakeLLM([SWAPPED, UNKNOWN_REL]))
    domain = store.quarantined(kind="domain")[0]
    store.release(domain.id, subject="Ann", obj="Reds", subject_type="Person", object_type="Team")
    assert list(store.find("Ann", "PLAYS_FOR", "Reds"))
    store.discard(store.quarantined()[0].id)
    assert store.quarantined() == []
    with pytest.raises(KeyError):
        store.discard(999)


def test_quarantine_survives_save_and_load(store, tmp_path):
    store.ingest("text", FakeLLM([SWAPPED]))
    store.save(tmp_path / "g.json")
    loaded = TripleStore.load(tmp_path / "g.json")
    assert [q.kind for q in loaded.quarantined()] == ["domain"]


def test_quarantined_triples_are_invisible_to_queries(store):
    store.ingest("text", FakeLLM([SWAPPED]))
    assert len(store) == 0
    assert "Reds" not in store.entities()


def test_reingest_replaces_a_sources_facts(store):
    store.ingest("a", FakeLLM([GOOD]), source="doc1")
    store.ingest("b", FakeLLM([triple("Bob", "PLAYS_FOR", "Blues", "Person", "Team")]), source="doc1")
    assert [t[0] for t in store.find()] == ["Bob"]


def test_min_confidence_filters(store):
    low = dict(GOOD, confidence=0.2)
    assert store.ingest("text", FakeLLM([low]), min_confidence=0.5) == 0


def test_bad_json_raises_and_changes_nothing(store):
    class Bad:
        def complete(self, prompt):
            return "not json"

    with pytest.raises(ExtractionError):
        store.ingest("text", Bad(), source="doc1")
    assert len(store) == 0


def test_constrained_output_used_when_llm_supports_it(store):
    class Json(FakeLLM):
        schemas = []

        def complete_json(self, prompt, schema):
            self.schemas.append(schema)
            return self.raw

    llm = Json([GOOD])
    store.ingest("text", llm)
    assert llm.schemas and "PLAYS_FOR" in str(llm.schemas[0])
    assert llm.prompts == []


def test_unconstrained_flag_uses_complete(store):
    class Json(FakeLLM):
        def complete_json(self, prompt, schema):
            raise AssertionError("must not be called")

    store.ingest("text", Json([GOOD]), constrained=False)
    assert len(store) == 1


def test_ingest_requires_schema():
    from juuri import SchemaError
    with pytest.raises(SchemaError):
        TripleStore().ingest("text", FakeLLM([]))


def test_learn_turns_unknown_names_into_suggestions_and_accept_releases(store):
    mentors = triple("Ann", "MENTORS", "Bob", "Person", "Person")
    store.ingest({"a": "x", "b": "y", "c": "z"}, FakeLLM([mentors]), learn=True)
    (sug,) = store.suggest_ontology(min_support=3, min_sources=3)
    assert sug.name == "MENTORS" and sug.support == 3
    assert store.suggest_ontology(min_support=4) == []
    store.accept_relation("MENTORS", "Person", "Person")
    assert "MENTORS" in store.schema.relations
    assert list(store.find("Ann", "MENTORS", "Bob"))
    assert store.quarantined() == []


def test_learn_conflicts_with_reject_policy(store):
    with pytest.raises(ValueError):
        store.ingest("text", FakeLLM([]), learn=True, on_violation="reject")


def test_enforce_cardinality_moves_extras_to_quarantine(store):
    store.add("Ann", "CAPTAINS", "Reds", "Person", "Team", valid_from="2010", confidence=0.9)
    store.add("Ann", "CAPTAINS", "Blues", "Person", "Team", valid_from="2010", confidence=0.4)
    store.enforce_cardinality()
    assert [q.kind for q in store.quarantined()] == ["cardinality"]
    assert store.quarantined()[0].triple == ("Ann", "CAPTAINS", "Blues")
    assert store.validate(relations=["CAPTAINS"]).ok


def test_linking_clear_match_becomes_synonym(store):
    store.add("Anna Smith", "PLAYS_FOR", "Reds", "Person", "Team")
    store.ingest("text", FakeLLM([triple("anna smith", "PLAYS_FOR", "Blues", "Person", "Team")]), link=True)
    assert store.canonical("anna smith") == "Anna Smith"


def test_synonym_lookup(store):
    store.add("Ann", "PLAYS_FOR", "Reds", "Person", "Team")
    store.add_synonym("Ann", "Annie")
    assert list(store.find("Annie", "PLAYS_FOR"))
    assert store.link("Annie")[0].entity == "Ann"
