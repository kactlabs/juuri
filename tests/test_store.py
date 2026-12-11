import pytest

from juuri import (DisjointClassError, DomainError, SchemaError, TripleStore, TypeConflictError,
                   UndeclaredRelationError)

from conftest import FakeLLM, triple


def add_player(store, name="Ann", team="Reds", **kw):
    return store.add(name, "PLAYS_FOR", team, "Person", "Team", **kw)


def test_add_dedupes_and_records_provenance(store):
    a = add_player(store, source="doc1")
    b = add_player(store, source="doc2")
    assert a == b and len(store) == 1
    assert {p.source for p in store.provenance("Ann", "PLAYS_FOR", "Reds")} == {"doc1", "doc2"}
    assert all(p.schema_version == "v1" for p in store.provenance("Ann", "PLAYS_FOR", "Reds"))


def test_add_rejects_bad_input(store):
    with pytest.raises(ValueError):
        store.add("", "PLAYS_FOR", "Reds", "Person", "Team")
    with pytest.raises(ValueError):
        add_player(store, confidence=1.5)
    with pytest.raises(ValueError):
        add_player(store, valid_from="2020", valid_to="2019")


def test_add_raises_typed_errors(store):
    with pytest.raises(UndeclaredRelationError):
        store.add("Ann", "LOVES", "Reds", "Person", "Team")
    with pytest.raises(DomainError):
        store.add("Reds", "PLAYS_FOR", "Reds", "Team", "Team")
    assert len(store) == 0


def test_entity_type_is_remembered_and_conflicts_raise(store):
    add_player(store)
    assert store.type_of("Ann") == "Person"
    with pytest.raises(TypeConflictError):
        store.add("Ann", "BORN_IN", "Oslo", "Team", "Place")


def test_same_entity_with_two_types_raises(store):
    with pytest.raises(SchemaError):
        store.add("X", "KNOWS", "X", "Person", "Player")


def test_disjoint_types_raise_disjoint_error(store):
    add_player(store)
    with pytest.raises(DisjointClassError):
        store.add("Ann", "PLAYS_FOR", "Reds", "Team", "Team")


def test_as_of_filters_by_validity(store):
    add_player(store, valid_from="2010", valid_to="2015")
    assert list(store.find("Ann", "PLAYS_FOR", as_of="2012-06-01"))
    assert not list(store.find("Ann", "PLAYS_FOR", as_of="2020-01-01"))
    assert not list(store.find("Ann", "PLAYS_FOR", as_of="2000-01-01"))


def test_validate_min_and_max(store):
    store.add("Ann", "CAPTAINS", "Reds", "Person", "Team")
    store.add("Ann", "CAPTAINS", "Blues", "Person", "Team")
    report = store.validate()
    kinds = {(v.kind, v.entity, v.relation) for v in report}
    assert ("max", "Ann", "CAPTAINS") in kinds
    assert ("min", "Ann", "BORN_IN") in kinds
    assert not report.ok


def test_validate_max_respects_validity_dates(store):
    store.add("Ann", "CAPTAINS", "Reds", "Person", "Team", valid_from="2010", valid_to="2015")
    store.add("Ann", "CAPTAINS", "Blues", "Person", "Team", valid_from="2016", valid_to="2020")
    store.add("Ann", "BORN_IN", "Oslo", "Person", "Place")
    assert store.validate().ok


def test_instances_include_subclasses(store):
    store.add("Ann", "KNOWS", "Bob", "Player", "Person")
    assert set(store.instances("Person")) == {"Ann", "Bob"}
    assert store.instances("Person", subclasses=False) == ["Bob"]


def test_membership_is_temporal(store):
    store.add("Ann", "KNOWS", "Bob", "Person", "Person")
    store.add_membership("Ann", "Player", valid_from="2010", valid_to="2015")
    assert store.is_member("Ann", "Player", as_of="2012-01-01")
    assert not store.is_member("Ann", "Player", as_of="2020-01-01")
    assert "Ann" in store.instances("Player", as_of="2012-01-01")


def test_save_and_load_round_trip(store, tmp_path):
    add_player(store, source="doc1", valid_from="2010")
    store.add_synonym("Ann", "Annie")
    path = tmp_path / "g.json.gz"
    store.save(path)
    loaded = TripleStore.load(path)
    assert len(loaded) == 1
    assert loaded.schema.to_dict() == store.schema.to_dict()
    assert loaded.synonyms("Ann") == ["Annie"]
    assert loaded.provenance("Ann", "PLAYS_FOR", "Reds")[0].valid_from == "2010-01-01"


def test_rename_class_migrates_facts_and_schema(store):
    add_player(store)
    store.rename_class("Team", "Club")
    assert "Club" in store.schema.classes
    assert store.type_of("Reds") == "Club"
    assert store.schema.relations["PLAYS_FOR"] == ("Person", "Club")


def test_failed_migration_changes_nothing(store):
    add_player(store)
    before = store.schema.to_dict()
    with pytest.raises(SchemaError):
        store.rename_class("Team", "Person")
    assert store.schema.to_dict() == before
    assert store.type_of("Reds") == "Team"


def test_new_version_marks_old_sources_stale(store):
    add_player(store, source="doc1")
    assert store.stale_sources() == []
    store.rename_class("Team", "Club", version="v2")
    assert store.stale_sources() == ["doc1"]


def test_end_fact_closes_open_period(store):
    add_player(store, valid_from="2010", source="doc1")
    store.end_fact("Ann", "PLAYS_FOR", "Reds", "2015-12-31", source="doc1")
    assert not list(store.find("Ann", as_of="2020-01-01"))
    assert list(store.find("Ann", as_of="2012-01-01"))


def test_merge_resolves_alias(store):
    add_player(store)
    store.add("Annie", "BORN_IN", "Oslo", "Person", "Place")
    store.merge("Annie", "Ann")
    assert store.canonical("Annie") == "Ann"
    assert list(store.find("Annie", "BORN_IN"))


def test_remove_source_drops_only_its_facts(store):
    add_player(store, source="a")
    store.add("Bob", "PLAYS_FOR", "Blues", "Person", "Team", source="b")
    store.remove_source("a")
    assert [t[0] for t in store.find()] == ["Bob"]


def test_unknown_inference_mode_rejected(schema):
    with pytest.raises(ValueError):
        TripleStore(schema, inference="sometimes")
