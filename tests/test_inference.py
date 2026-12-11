from juuri import TripleStore


def build(schema, mode="auto"):
    store = TripleStore(schema, inference=mode)
    store.add("Oslo", "PART_OF", "Norway", "Place", "Place", source="d1")
    store.add("Norway", "PART_OF", "Europe", "Place", "Place", source="d1")
    return store


def test_transitive_rule_infers_in_auto_mode(schema):
    store = build(schema)
    assert list(store.find("Oslo", "PART_OF", "Europe"))
    assert store.is_inferred("Oslo", "PART_OF", "Europe")
    assert not store.is_inferred("Oslo", "PART_OF", "Norway")


def test_off_mode_infers_nothing(schema):
    store = build(schema, "off")
    assert not list(store.find("Oslo", "PART_OF", "Europe"))


def test_manual_mode_waits_for_infer(schema):
    store = build(schema, "manual")
    assert not list(store.find("Oslo", "PART_OF", "Europe"))
    store.infer()
    assert list(store.find("Oslo", "PART_OF", "Europe"))


def test_symmetric_rule(schema):
    store = TripleStore(schema, inference="auto")
    store.add("Ann", "KNOWS", "Bob", "Person", "Person")
    assert list(store.find("Bob", "KNOWS", "Ann"))


def test_inferred_triples_can_be_excluded_and_dropped(schema):
    store = build(schema)
    assert not list(store.find("Oslo", "PART_OF", "Europe", inferred=False))
    store.drop_inferred()
    assert not list(store.find("Oslo", "PART_OF", "Europe"))


def test_inferred_triples_are_not_saved(schema, tmp_path):
    store = build(schema)
    store.save(tmp_path / "g.json")
    loaded = TripleStore.load(tmp_path / "g.json")
    assert loaded.inference == "auto"
    assert list(loaded.find("Oslo", "PART_OF", "Europe"))  # rebuilt on load, not read from the file


def test_derivation_names_rule_and_parents(schema):
    store = build(schema)
    (d,) = store.derivations("Oslo", "PART_OF", "Europe")
    assert d.rule == "transitive" and d.relation == "PART_OF"
    assert set(d.parents) == {("Oslo", "PART_OF", "Norway"), ("Norway", "PART_OF", "Europe")}


def test_explain_walks_down_to_stated_facts(schema):
    store = build(schema)
    exp = store.explain("Oslo", "PART_OF", "Europe")
    assert not exp.stated and exp.rule == "transitive" and exp.depth == 1
    assert set(exp.facts()) == {("Oslo", "PART_OF", "Norway"), ("Norway", "PART_OF", "Europe")}
    assert exp.parents[0].provenance[0].source == "d1"


def test_inference_respects_dates(schema):
    store = TripleStore(schema, inference="auto")
    store.add("Oslo", "PART_OF", "Norway", "Place", "Place", valid_from="2000", valid_to="2010")
    store.add("Norway", "PART_OF", "Europe", "Place", "Place", valid_from="2005")
    assert list(store.find("Oslo", "PART_OF", "Europe", as_of="2007-01-01"))
    assert not list(store.find("Oslo", "PART_OF", "Europe", as_of="2012-01-01"))
    assert not list(store.find("Oslo", "PART_OF", "Europe", as_of="2001-01-01"))


def test_removing_a_source_removes_what_it_inferred(schema):
    store = build(schema)
    store.remove_source("d1")
    assert len(store) == 0
