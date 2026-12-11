import pytest

from juuri import (Class, DomainError, Module, Ontology, RangeError, Relation, Schema, SchemaBuilder, SchemaError,
                   SchemaViolation, UndeclaredRelationError)


def test_subclass_helpers(schema):
    assert schema.is_a("Player", "Person")
    assert "Player" in schema.descendants("Person")


def test_disjoint_is_symmetric_and_inherited(schema):
    assert schema.are_disjoint("Person", "Team")
    assert schema.are_disjoint("Team", "Player")
    assert not schema.are_disjoint("Person", "Place")


def test_disjoint_rejects_subclass_pair():
    with pytest.raises(SchemaError):
        Schema(["A", "B"], {}, subclasses={"B": "A"}, disjoint=[("A", "B")])


def test_cardinality_parsing(schema):
    assert schema.cardinality("BORN_IN") == (1, None)
    assert schema.cardinality("CAPTAINS") == (None, 1)
    assert schema.cardinality("KNOWS") == (None, None)


@pytest.mark.parametrize("bad", ["min:x", "max:-1", "bogus", "exclusive:NOPE"])
def test_invalid_constraint_rejected(bad):
    with pytest.raises(SchemaError):
        Schema(["A"], {"R": ("A", "A")}, constraints={"R": bad})


def test_min_above_max_rejected():
    with pytest.raises(SchemaError):
        Schema(["A"], {"R": ("A", "A")}, constraints={"R": ["min:3", "max:1"]})


def test_subclass_cycle_rejected():
    with pytest.raises(SchemaError):
        Schema(["A", "B"], {}, subclasses={"A": "B", "B": "A"})


def test_invalid_rule_rejected():
    with pytest.raises(SchemaError):
        Schema(["A"], {"R": ("A", "A")}, rules={"R": "implies:MISSING"})


def test_empty_version_rejected():
    with pytest.raises(SchemaError):
        Schema(["A"], {}, version=" ")


def test_to_dict_round_trip(schema):
    again = Schema.from_dict(schema.to_dict())
    assert again.to_dict() == schema.to_dict()
    assert again.version == "v1"


def test_typed_violations_carry_hints(schema):
    with pytest.raises(UndeclaredRelationError) as info:
        schema.check("Person", "PLAYS_FRO", "Team")
    err = info.value
    assert isinstance(err, SchemaViolation) and isinstance(err, SchemaError)
    assert err.kind == "undeclared_relation"
    assert "Hint:" in str(err)
    with pytest.raises(DomainError):
        schema.check("Team", "PLAYS_FOR", "Team")
    with pytest.raises(RangeError):
        schema.check("Person", "PLAYS_FOR", "Person")


def test_diagnose_valid_returns_none(schema):
    assert schema.diagnose("Player", "PLAYS_FOR", "Team") is None


def test_modules_layer_on_schema(schema):
    mod = Module("sport", classes=["Match"], relations={"WON": ("Team", "Match")})
    layered = schema.with_module(mod)
    assert "Match" in layered.classes and "WON" in layered.relations
    assert "Match" not in layered.without_module("sport").classes


def test_class_rename_on_schema(schema):
    renamed = schema.rename_class("Place", "Location")
    assert "Location" in renamed.classes and "Place" not in renamed.classes
    assert renamed.relations["BORN_IN"] == ("Person", "Location")


def test_builder_and_class_style_build_the_same_schema():
    built = (SchemaBuilder("v1").cls("Person").cls("Team")
             .relation("PLAYS_FOR", "Person", "Team", max=3).build())

    class Sport(Ontology):
        version = "v1"

        class Person(Class):
            pass

        class Team(Class):
            pass

        PLAYS_FOR = Relation(Person, Team, max=3)

    assert Sport.schema().to_dict() == built.to_dict()


def test_builder_rejects_duplicates_and_two_rules():
    with pytest.raises(SchemaError):
        SchemaBuilder().cls("A").cls("A")
    with pytest.raises(SchemaError):
        SchemaBuilder().cls("A").relation("R", "A", "A", transitive=True, symmetric=True)
