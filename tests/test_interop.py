import pytest

pytest.importorskip("rdflib")

from juuri import (OntologyError, Schema, SparqlError, TripleStore, import_shacl, import_turtle)

from conftest import FakeLLM  # noqa: F401


def test_turtle_export_has_owl_2_rl_constructs(store):
    store.add("Ann", "PLAYS_FOR", "Reds", "Person", "Team")
    ttl = store.to_turtle()
    assert "owl:disjointWith" in ttl
    assert "owl:maxCardinality" in ttl
    assert "PLAYS_FOR" in ttl


def test_schema_survives_turtle_round_trip(store):
    imported = import_turtle(data=store.to_turtle())
    schema = imported.schema
    assert set(schema.classes) >= {"Person", "Team", "Place"}
    assert schema.relations["PLAYS_FOR"] == ("Person", "Team")
    assert schema.are_disjoint("Person", "Team")
    assert schema.cardinality("CAPTAINS") == (None, 1)


def test_import_fails_on_unsupported_constructs_by_default():
    data = """
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix ex: <http://example.org/> .
    ex:A a owl:Class .
    ex:B a owl:Class ;
        owl:unionOf ( ex:A ex:C ) .
    """
    with pytest.raises(OntologyError):
        import_turtle(data=data)
    lenient = import_turtle(data=data, strict=False)
    assert lenient.skipped


def test_import_needs_exactly_one_source(tmp_path):
    with pytest.raises(Exception):
        import_turtle()
    with pytest.raises(Exception):
        import_turtle(path=tmp_path / "x.ttl", data="")


def test_shacl_round_trip_keeps_constraints(schema):
    shacl = schema.to_shacl()
    stripped = Schema(schema.classes, schema.relations, subclasses=schema.subclasses)
    rebuilt = import_shacl(stripped, data=shacl).schema
    assert rebuilt.cardinality("CAPTAINS") == (None, 1)
    assert rebuilt.cardinality("BORN_IN")[0] == 1


def test_sparql_select_with_type_and_pattern(store):
    store.add("Ann", "PLAYS_FOR", "Reds", "Person", "Team")
    store.add("Bob", "PLAYS_FOR", "Reds", "Person", "Team")
    result = store.sparql("""
        PREFIX c: <http://example.org/juuri/class/>
        PREFIX r: <http://example.org/juuri/rel/>
        PREFIX e: <http://example.org/juuri/entity/>
        SELECT ?p WHERE { ?p a c:Person . ?p r:PLAYS_FOR e:Reds }
    """)
    assert len(result.rows) == 2


def test_sparql_rejects_unsupported_syntax(store):
    with pytest.raises(SparqlError):
        store.sparql("SELECT ?s WHERE { ?s ?p ?o } ORDER BY ?s GROUP BY ?s")
    with pytest.raises(SparqlError):
        store.sparql("this is not sparql")


def test_structured_query_instances_and_types(store):
    store.add("Ann", "KNOWS", "Bob", "Player", "Person")
    res = store.query({"op": "instances", "class": "Person"})
    names = {v for row in res.rows for v in row.bindings.values()}
    assert names == {"Ann", "Bob"}
